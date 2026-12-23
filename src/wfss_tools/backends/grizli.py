"""
Grizli MultiBeam implementation of `SpectralDataModel`.

This includes direct CSC dispersion, making it much faster than the
regular grizli dispersion model for multiregion fitting.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np
import scipy.sparse as sp
from astropy.io import fits
from astropy.wcs import WCS
from grizli.model import BeamCutout
from grizli.multifit import MultiBeam, drizzle_to_wavelength
from grizli.utils_numba.interp import interp_conserve_c
from numba import jit
from numpy.typing import NDArray
from reproject import reproject_interp

from wfss_tools.backends.base import LineModelData, SpectralDataModel
from wfss_tools.config import (
    ConfigSection,
    WFSSConfig,
    load_config,
    resolve_n_cores,
    validate_bool,
    validate_mapping,
    validate_number,
)
from wfss_tools.utils import (
    atomic_write_path,
    dumps_numpy_json,
    float_dtype,
    limit_threadpools,
    loads_numpy_json,
    recursive_merge,
)

__all__ = [
    "DEFAULT_PLINE",
    "GrizliBackendConfig",
    "GrizliBeamBackend",
]

DEFAULT_PLINE: dict[str, Any] = {
    "pixscale": 0.06,
    "pixfrac": 1.0,
    "size": 5,
    "kernel": "lanczos3",
}

DEFAULT_MULTIBEAM_KWARGS: dict[str, Any] = {
    "min_mask": 0.0,
    "min_sens": 0.0,
    "mask_resid": False,
    "verbose": False,
    "fcontam": 0.2,
}


# =========================================================================
# GIL-free Numba kernels (precomputation, sparse CSC, and dense paths)
# =========================================================================


@jit(nopython=True, cache=True)
def _collect_active_cols(
    pix_offs: NDArray[np.int64],
    flat_index: NDArray[np.int64],
    pix_to_col: NDArray[np.int32],
    shg_x: int,
    nl: int,
    seen: NDArray[np.bool_],
    col_start: int,
) -> NDArray[np.int32]:
    """
    Collect sorted unique pixel indices touched by one (region, beam).

    Parameters
    ----------
    pix_offs : ndarray of int, shape (n_pix,)
        Flattened 2D pixel offsets ``y_off * shg_x + x_off`` for the
        spatial region.
    flat_index : ndarray of int, shape (n_trace,)
        The flattened trace indices along the dispersion axis.
    pix_to_col : ndarray of int, shape (nl,)
        A mapping from flattened 2D detector pixel index to global active
        column index (or ``-1`` if masked).
    shg_x : int
        Width (stride along x) of the 2D dispersed cutout.
    nl : int
        The total number of pixels ``ny * nx`` in the 2D dispersed cutout.
    seen : ndarray of bool, shape (n_fit,)
        A reusable scratch mask tracking visited columns within the beam;
        reset to ``False`` before returning.
    col_start : int
        The starting active-pixel column offset for this beam.

    Returns
    -------
    cols : ndarray of int, shape (n_found,)
        Sorted unique active-pixel indices illuminated by the region.
    """
    n_found = 0
    n_trace = len(flat_index)
    for p in range(len(pix_offs)):
        off = pix_offs[p]
        for k in range(n_trace):
            k1 = flat_index[k] + off
            if 0 <= k1 < nl:
                c1 = pix_to_col[k1]
                if c1 >= 0:
                    lc1 = c1 - col_start
                    if not seen[lc1]:
                        seen[lc1] = True
                        n_found += 1
            k2 = k1 - shg_x
            if 0 <= k2 < nl:
                c2 = pix_to_col[k2]
                if c2 >= 0:
                    lc2 = c2 - col_start
                    if not seen[lc2]:
                        seen[lc2] = True
                        n_found += 1

    cols = np.empty(n_found, dtype=np.int32)
    idx = 0
    for i in range(len(seen)):
        if seen[i]:
            cols[idx] = i + col_start
            seen[i] = False
            idx += 1
    return cols


@jit(nopython=True, fastmath=True, nogil=True, cache=True)
def _disperse_to_csc_chunk(
    seg_chunk: NDArray[np.int64],
    keep_mask: NDArray[np.bool_],
    col_map: NDArray[np.int32],
    spec_beam: NDArray[np.floating],
    pix_indptr: NDArray[np.int64],
    pix_fluxes: NDArray[np.floating],
    pix_offs: NDArray[np.int64],
    col_indptr: NDArray[np.int64],
    active_cols: NDArray[np.int32],
    active_pix: NDArray[np.int32],
    flat_index: NDArray[np.int64],
    yfrac_beam: NDArray[np.floating],
    sivar: NDArray[np.floating],
    shg_x: int,
    nl: int,
    csc_beam_offset: NDArray[np.int64],
    csc_data: NDArray[np.floating],
    csc_indices: NDArray[np.int32],
    col_norm_sq: NDArray[np.float64],
    weight_by_sivar: bool,
    buf: NDArray[np.floating],
) -> None:
    """
    Disperse one beam for a chunk of regions directly into CSC arrays.

    Uses a scratch buffer, clears only pixels inside each region's active
    footprint, optionally multiplies by ``sivar``, and accumulates
    per-column squared L2 norms in ``float64``.

    Parameters
    ----------
    seg_chunk : ndarray of int, shape (n_chunk,)
        Region indices assigned to this worker chunk.
    keep_mask : ndarray of bool, shape (n_regions, n_samples)
        Mask indicating which template draws are active.
    col_map : ndarray of int, shape (n_regions, n_samples)
        Mapping from ``(seg_idx, sample_idx)`` to CSC column index (or
        ``-1`` if masked).
    spec_beam : ndarray of float, shape (n_regions * n_samples, n_active_trace)
        The sensitivity-weighted spectra resampled onto the beam trace
        grid.
    pix_indptr : ndarray of int, shape (n_regions + 1,)
        CSR index pointers into ``pix_fluxes`` and ``pix_offs``.
    pix_fluxes : ndarray of float, shape (total_pix,)
        Normalised direct-image pixel weights for all regions.
    pix_offs : ndarray of int, shape (total_pix,)
        Flattened 2D detector offsets ``y_off * shg_x + x_off`` per pixel.
    col_indptr : ndarray of int, shape (n_regions + 1,)
        CSR index pointers into ``active_cols`` and ``active_pix``.
    active_cols : ndarray of int, shape (total_active_cols,)
        Sorted global active-pixel row indices touched per region.
    active_pix : ndarray of int, shape (total_active_cols,)
        Corresponding flattened 2D cutout indices in ``[0, nl)``.
    flat_index : ndarray of int, shape (n_active_trace,)
        Base flattened trace indices for active sensitivity steps.
    yfrac_beam : ndarray of float, shape (n_active_trace,)
        Subpixel cross-dispersion interpolation weights along the trace.
    sivar : ndarray of float, shape (n_active,)
        Square-root inverse-variance vector across all active pixels.
    shg_x : int
        Width (stride along x) of the 2D dispersed cutout.
    nl : int
        Total pixel count of the 2D dispersed cutout.
    csc_beam_offset : ndarray of int, shape (n_cols,)
        Starting write positions in ``csc_data`` and ``csc_indices`` for
        this beam.
    csc_data : ndarray of float, shape (max_nnz,)
        Output CSC non-zero value buffer populated in place.
    csc_indices : ndarray of int, shape (max_nnz,)
        Output CSC row-index buffer populated in place.
    col_norm_sq : ndarray of float, shape (n_cols,)
        An accumulator for per-column squared L2 norms across beams.
    weight_by_sivar : bool
        If ``True``, multiply dispersed pixel values by ``sivar``.
    buf : ndarray of float, shape (max_nl,)
        A thread-local 2D scratch buffer of length at least ``nl``.
    """
    n_samples = keep_mask.shape[1]
    n_trace = len(flat_index)

    for idx in range(len(seg_chunk)):
        seg_idx = seg_chunk[idx]
        p_start = pix_indptr[seg_idx]
        p_end = pix_indptr[seg_idx + 1]
        c_start = col_indptr[seg_idx]
        c_end = col_indptr[seg_idx + 1]
        if p_start == p_end or c_start == c_end:
            continue

        row_base = seg_idx * n_samples
        n_act = c_end - c_start

        for s in range(n_samples):
            if not keep_mask[seg_idx, s]:
                continue

            col_j = col_map[seg_idx, s]
            out_pos = csc_beam_offset[col_j]
            spec_s = spec_beam[row_base + s]

            for ci in range(c_start, c_end):
                buf[active_pix[ci]] = 0.0

            # Keep p outer, k inner for unit-stride sequential writes along trace
            for p in range(p_start, p_end):
                fl = pix_fluxes[p]
                off = pix_offs[p]
                for k in range(n_trace):
                    ysk = spec_s[k]
                    if ysk == 0.0:
                        continue
                    scl = ysk * fl
                    yfk = yfrac_beam[k]
                    k1 = flat_index[k] + off
                    if 0 <= k1 < nl:
                        buf[k1] += scl * yfk
                    k2 = k1 - shg_x
                    if 0 <= k2 < nl:
                        buf[k2] += scl * (1.0 - yfk)

            acc_norm_sq = 0.0
            if weight_by_sivar:
                for i in range(n_act):
                    ci = c_start + i
                    row_i = active_cols[ci]
                    val = buf[active_pix[ci]] * sivar[row_i]
                    csc_data[out_pos + i] = val
                    csc_indices[out_pos + i] = row_i
                    acc_norm_sq += float(val) * float(val)
            else:
                for i in range(n_act):
                    ci = c_start + i
                    row_i = active_cols[ci]
                    val = buf[active_pix[ci]]
                    csc_data[out_pos + i] = val
                    csc_indices[out_pos + i] = row_i
                    acc_norm_sq += float(val) * float(val)

            col_norm_sq[col_j] += acc_norm_sq


@jit(nopython=True, nogil=True, cache=True)
def _normalise_csc_cols(
    col_indices: NDArray[np.int32],
    indptr: NDArray[np.int32],
    data: NDArray[np.floating],
    col_norms: NDArray[np.float64],
) -> None:
    """
    Normalise selected CSC columns in place to unit L2 norm.

    Parameters
    ----------
    col_indices : ndarray of int, shape (n_subset,)
        The column indices to normalise.
    indptr : ndarray of int, shape (n_cols + 1,)
        CSC column index pointers.
    data : ndarray of float, shape (total_nnz,)
        CSC non-zero values modified in place.
    col_norms : ndarray of float, shape (n_cols,)
        The precomputed L2 norm of each column.
    """
    for idx in range(len(col_indices)):
        j = col_indices[idx]
        norm = col_norms[j]
        if norm > 0.0:
            inv_n = 1.0 / norm
            for pos in range(indptr[j], indptr[j + 1]):
                data[pos] *= inv_n


@jit(nopython=True, fastmath=True, nogil=True, cache=True)
def _disperse_beam_chunk_dense(
    seg_indices: NDArray[np.int64],
    n_samples: int,
    spec_beam: NDArray[np.floating],
    pix_indptr: NDArray[np.int64],
    pix_fluxes: NDArray[np.floating],
    pix_offs: NDArray[np.int64],
    col_indptr: NDArray[np.int64],
    active_cols: NDArray[np.int32],
    flat_index: NDArray[np.int64],
    yfrac_beam: NDArray[np.floating],
    pix_to_col: NDArray[np.int32],
    shg_x: int,
    nl: int,
    out: NDArray[np.floating],
    clear_active: bool,
) -> None:
    """
    Disperse one beam for a chunk of regions into a dense design matrix.

    This a fallback only used by `forward_model`, as the CSC approach is
    far more efficient generally.

    Parameters
    ----------
    seg_indices : ndarray of int, shape (n_chunk,)
        Region indices assigned to this worker chunk.
    n_samples : int
        Number of template draws per spatial region.
    spec_beam : ndarray of float, shape (n_regions * n_samples, n_active_trace)
        Sensitivity-weighted spectra resampled onto the beam trace grid.
    pix_indptr : ndarray of int, shape (n_regions + 1,)
        CSR index pointers into ``pix_fluxes`` and ``pix_offs``.
    pix_fluxes : ndarray of float, shape (total_pix,)
        Normalised direct-image pixel weights for all regions.
    pix_offs : ndarray of int, shape (total_pix,)
        Flattened 2D detector offsets ``y_off * shg_x + x_off`` per pixel.
    col_indptr : ndarray of int, shape (n_regions + 1,)
        CSR index pointers into ``active_cols``.
    active_cols : ndarray of int, shape (total_active_cols,)
        Sorted global active-pixel column indices touched per region.
    flat_index : ndarray of int, shape (n_active_trace,)
        Base flattened trace indices for active sensitivity steps.
    yfrac_beam : ndarray of float, shape (n_active_trace,)
        Subpixel cross-dispersion interpolation weights along the trace.
    pix_to_col : ndarray of int, shape (nl,)
        Mapping from flattened 2D cutout index to active column index (or ``-1``).
    shg_x : int
        Width (stride along x) of the 2D dispersed cutout.
    nl : int
        Total pixel count of the 2D dispersed cutout.
    out : ndarray of float, shape (n_regions * n_samples, n_active)
        Dense output buffer populated in place.
    clear_active : bool
        If ``True``, zero only the active columns of each region before
        accumulating dispersed flux.
    """
    n_trace = len(flat_index)
    for idx in range(len(seg_indices)):
        seg_idx = seg_indices[idx]
        p_start = pix_indptr[seg_idx]
        p_end = pix_indptr[seg_idx + 1]
        if p_start == p_end:
            continue

        row_base = seg_idx * n_samples
        if clear_active:
            c_start = col_indptr[seg_idx]
            c_end = col_indptr[seg_idx + 1]
            for s in range(n_samples):
                row = row_base + s
                for ci in range(c_start, c_end):
                    out[row, active_cols[ci]] = 0.0

        for s in range(n_samples):
            row = row_base + s
            spec_s = spec_beam[row]
            for p in range(p_start, p_end):
                fl = pix_fluxes[p]
                off = pix_offs[p]
                for k in range(n_trace):
                    ysk = spec_s[k]
                    if ysk == 0.0:
                        continue
                    scl = ysk * fl
                    yfk = yfrac_beam[k]
                    k1 = flat_index[k] + off
                    if 0 <= k1 < nl:
                        c1 = pix_to_col[k1]
                        if c1 >= 0:
                            out[row, c1] += scl * yfk
                    k2 = k1 - shg_x
                    if 0 <= k2 < nl:
                        c2 = pix_to_col[k2]
                        if c2 >= 0:
                            out[row, c2] += scl * (1.0 - yfk)


def _to_canonical_csc(
    mat_rows: NDArray[np.floating],
) -> tuple[sp.csc_matrix, NDArray[np.float64]]:
    """
    Convert a row-wise nuisance basis to a canonical CSC matrix.

    Parameters
    ----------
    mat_rows : ndarray of float, shape (n_rows, n_active)
        Dense nuisance basis vectors stored row-wise.

    Returns
    -------
    csc : scipy.sparse.csc_matrix, shape (n_active, n_rows)
        Canonical CSC matrix with ``int32`` indices and index pointers.
    norms : ndarray of float, shape (n_rows,)
        L2 norm of each nuisance basis vector.
    """
    norms = np.linalg.norm(mat_rows.astype(np.float64, copy=False), axis=1)
    csc = sp.csc_matrix(mat_rows.T, dtype=float_dtype)
    csc.sort_indices()
    csc.sum_duplicates()
    csc.indices = csc.indices.astype(np.int32, copy=False)
    csc.indptr = csc.indptr.astype(np.int32, copy=False)
    return csc, norms


# =========================================================================
# GrizliBackendConfig & GrizliBeamBackend
# =========================================================================
@dataclass
class GrizliBackendConfig(ConfigSection):
    """
    Plugin-specific config schema for ``[backend.grizli_multibeam]``.

    Attributes
    ----------
    use_stacks : bool
        If ``True``, stack beams by filter/grism/PA in Stage 1.
    bad_pa_threshold : float | None
        Chi-squared threshold for bad-PA rejection (``None`` disables it;
        TOML ``false`` normalises to ``None``).
    multibeam_kwargs : dict[str, Any]
        Any additional keyword arguments forwarded to
        `grizli.multifit.MultiBeam`.
    stack_beam_kwargs : dict[str, Any]
        Additional keyword arguments forwarded to
        `~wfss_tools.backends.grizli_utils.gen_stacked_beams`.
    pline : dict[str, Any]
        Drizzle parameters for 2D emission-line maps.
    """

    use_stacks: bool = True
    bad_pa_threshold: float | bool | None = 1.6
    multibeam_kwargs: dict[str, Any] = field(default_factory=dict)
    stack_beam_kwargs: dict[str, Any] = field(default_factory=dict)
    pline: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.use_stacks = validate_bool(
            self.use_stacks, "backend.grizli_multibeam.use_stacks"
        )
        if self.bad_pa_threshold is False or self.bad_pa_threshold is None:
            self.bad_pa_threshold = None
        elif self.bad_pa_threshold is True:
            raise ValueError(
                "`backend.grizli_multibeam.bad_pa_threshold` cannot be True; "
                "pass a positive float or false to disable PA rejection."
            )
        else:
            self.bad_pa_threshold = validate_number(
                self.bad_pa_threshold,
                "backend.grizli_multibeam.bad_pa_threshold",
                strictly_positive=True,
                as_float=True,
            )
        self.multibeam_kwargs = validate_mapping(
            self.multibeam_kwargs, "backend.grizli_multibeam.multibeam_kwargs"
        )
        self.stack_beam_kwargs = validate_mapping(
            self.stack_beam_kwargs, "backend.grizli_multibeam.stack_beam_kwargs"
        )
        self.pline = validate_mapping(self.pline, "backend.grizli_multibeam.pline")

    def to_dict(self, *, drop_none: bool = False) -> dict[str, Any]:
        """
        Serialise to a plain dictionary, preserving disabled PA rejection.

        This is only necessary because TOML doesn't have a null type!

        Parameters
        ----------
        drop_none : bool, optional
            If ``True``, omit ``None`` fields except ``bad_pa_threshold``,
            which is emitted as ``False`` when ``None`` so TOML round-trips
            preserve disabled PA rejection. Default is ``False``.

        Returns
        -------
        dict[str, Any]
            Plain dictionary representation of `GrizliBackendConfig`.
        """
        out = super().to_dict(drop_none=drop_none)
        if drop_none and self.bad_pa_threshold is None:
            out["bad_pa_threshold"] = False
        return out


class GrizliBeamBackend(SpectralDataModel):
    """
    A `SpectralDataModel` wrapper around `grizli.multifit.MultiBeam`.

    This provides both `build_weighted_csc` for zero-dense-matrix sparse
    CSC dispersion (compatible with `adelie.matrix.sparse` and sparse
    Gram-matrix solvers) and `forward_model` for standard dense projection.
    It uses a GIL-free Numba kernel over a persistent `ThreadPoolExecutor`
    with zero shared-memory copies (fork-safe for multi-object
    parallelisation).

    Parameters
    ----------
    beams : MultiBeam, PathLike, or list of PathLike
        An initialised `grizli.multifit.MultiBeam` instance, or path(s) to
        ``*beams.fits`` files.
    multibeam_kwargs : dict, optional
        Any keyword arguments forwarded to `grizli.multifit.MultiBeam` when
        loading from file paths.
    bad_pa_threshold : float, optional
        The chi-squared threshold for rejecting bad position angles in
        `prepare_fit`, by default ``1.6``. If ``None``, all PAs are kept.
    pline : dict, optional
        Default drizzle parameters passed to
        `grizli.multifit.drizzle_to_wavelength`, by default
        `DEFAULT_PLINE`.
    beam_path : PathLike, optional
        The optional source path recorded in HDF5 metadata when ``beams``
        is passed as an already-constructed `MultiBeam` instance.
    """

    backend_type: str = "grizli_multibeam"
    config_cls: type[ConfigSection] = GrizliBackendConfig

    def __init__(
        self,
        beams: MultiBeam | PathLike | list[PathLike],
        multibeam_kwargs: dict[str, Any] | None = None,
        bad_pa_threshold: float | None = 1.6,
        pline: dict[str, Any] | None = None,
        beam_path: PathLike | None = None,
    ) -> None:
        """Initialise the `SpectralDataModel`."""

        self.multibeam_kwargs = recursive_merge(
            DEFAULT_MULTIBEAM_KWARGS, multibeam_kwargs or {}
        )
        self.bad_pa_threshold = bad_pa_threshold
        self.pline = dict(pline) if pline is not None else dict(DEFAULT_PLINE)
        self.beam_path: Path | None = (
            Path(beam_path)
            if beam_path is not None
            else (Path(beams) if isinstance(beams, (str, PathLike)) else None)
        )

        if isinstance(beams, MultiBeam):
            self.mb = beams
        elif isinstance(beams, (str, PathLike)):
            self.mb = MultiBeam(beams=str(beams), **self.multibeam_kwargs)
        else:
            self.mb = MultiBeam(beams=[str(b) for b in beams], **self.multibeam_kwargs)

        self.fit_bg: bool = True
        self.poly_order: int = 0
        self.n_bg_rows: int = 0

        # Cached masked 1D observed vectors
        self._sci_masked: NDArray[np.floating] | None = None
        self._ivar_masked: NDArray[np.floating] | None = None
        self._sivar_masked: NDArray[np.floating] | None = None
        self._weight_masked: NDArray[np.floating] | None = None

        # Precomputed static nuisance CSC bases
        self._A_nuis_unweighted_csc: sp.csc_matrix | None = None
        self._nuis_unweighted_norms: NDArray[np.float64] | None = None
        self._A_nuis_weighted_csc: sp.csc_matrix | None = None
        self._nuis_weighted_norms: NDArray[np.float64] | None = None

        # Precomputed sparse trace & region CSR structures
        self._beam_data: list[dict[str, Any]] = []
        self._region_nnz: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._region_work: list[tuple[int, int]] = []
        self._max_nl: int = 1

        # Reusable thread pool, scratch buffers, and CSC backing storage
        self._thread_pool: ThreadPoolExecutor | None = None
        self._thread_pool_size: int = 0
        self._thread_buckets: list[NDArray[np.int64]] = []
        self._thread_bufs: list[NDArray[np.floating]] = []
        self._scratch_buf: NDArray[np.floating] | None = None
        self._csc_data: NDArray[np.floating] | None = None
        self._csc_indices: NDArray[np.int32] | None = None
        self._last_out_key: tuple[int, tuple[int, ...], tuple[int, ...]] | None = None

    @classmethod
    def _from_config(
        cls,
        config: WFSSConfig | Mapping[str, Any],
        beam_path: PathLike | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Construct a `GrizliBeamBackend` from a parsed config.

        Parameters
        ----------
        config : WFSSConfig | Mapping[str, Any]
            Normalised configuration dataclass or raw configuration
            mapping.
        beam_path : PathLike, optional
            Path to the ``*beams.fits`` file when ``beams`` is not supplied
            explicitly in ``kwargs``.
        **kwargs : dict
            Optional overrides (``beams``, ``multibeam_kwargs``,
            ``bad_pa_threshold``, ``pline``).

        Returns
        -------
        Self
            An initialised `GrizliBeamBackend` instance.

        Raises
        ------
        FileNotFoundError
            If ``beams`` is ``None`` or points to a non-existent file.
        """
        cfg = load_config(config)
        grizli_cfg = cfg.backend.plugin_config(cls.backend_type, cls.config_cls)

        field_name = cfg.workflow.field_name
        eff_mb_kwargs: dict[str, Any] = {}
        if field_name:
            eff_mb_kwargs["group_name"] = field_name
        eff_mb_kwargs = recursive_merge(eff_mb_kwargs, grizli_cfg.multibeam_kwargs)
        eff_mb_kwargs = recursive_merge(
            eff_mb_kwargs, kwargs.pop("multibeam_kwargs", None) or {}
        )

        if "bad_pa_threshold" in kwargs:
            eff_pa = kwargs.pop("bad_pa_threshold")
        else:
            eff_pa = grizli_cfg.bad_pa_threshold

        kw_pline = kwargs.pop("pline", None)
        if kw_pline is not None:
            eff_pline = recursive_merge(DEFAULT_PLINE, kw_pline)
        elif grizli_cfg.pline:
            eff_pline = recursive_merge(DEFAULT_PLINE, grizli_cfg.pline)
        else:
            eff_pline = dict(DEFAULT_PLINE)

        beams = kwargs.pop("beams", beam_path)
        if beams is None or (
            isinstance(beams, (str, PathLike)) and not Path(beams).is_file()
        ):
            raise FileNotFoundError(f"Aligned beams file does not exist: {beams}")

        return cls(
            beams=beams,
            multibeam_kwargs=eff_mb_kwargs,
            bad_pa_threshold=eff_pa,
            pline=eff_pline,
            beam_path=beam_path,
        )

    # ---------------------------------------------------------------------
    # Observed 1D vectors
    # ---------------------------------------------------------------------

    def _refresh_masked_vectors(self) -> None:
        """
        Cache contiguous 1D science, inverse-variance, and weight vectors.
        """
        mask = self.mb.fit_mask
        self._sci_masked = np.ascontiguousarray(self.mb.scif[mask], dtype=float_dtype)
        self._ivar_masked = np.ascontiguousarray(self.mb.ivarf[mask], dtype=float_dtype)
        self._sivar_masked = np.ascontiguousarray(
            self.mb.sivarf[mask], dtype=float_dtype
        )
        self._weight_masked = np.ascontiguousarray(
            self.mb.weightf[mask], dtype=float_dtype
        )

    @property
    def sci(self) -> NDArray[np.floating]:
        """
        Flattened observed science values (e.g. fluxes).

        Returns
        -------
        ndarray of float, shape (n_active,)
            Observed science values over active pixels.
        """
        if self._sci_masked is None:
            self._refresh_masked_vectors()
        return self._sci_masked

    @property
    def ivar(self) -> NDArray[np.floating]:
        """
        Flattened inverse-variance array.

        Returns
        -------
        ndarray of float, shape (n_active,)
            Inverse-variances for all active pixels.
        """
        if self._ivar_masked is None:
            self._refresh_masked_vectors()
        return self._ivar_masked

    @property
    def sivar(self) -> NDArray[np.floating]:
        """
        Flattened square-root inverse variance.

        Returns
        -------
        ndarray of float, shape (n_active,)
            The square-root inverse-variances for all active pixels.
        """
        if self._sivar_masked is None:
            self._refresh_masked_vectors()
        return self._sivar_masked

    @property
    def weight(self) -> NDArray[np.floating]:
        """
        Flattened pixel weights (e.g. contamination down-weighting).

        Returns
        -------
        ndarray of float, shape (n_active,)
            The weights for all active pixels.
        """
        if self._weight_masked is None:
            self._refresh_masked_vectors()
        return self._weight_masked

    @property
    def dof(self) -> int:
        """The degrees of freedom prior to subtracting active templates."""
        return int(self.mb.DoF)

    @property
    def ra(self) -> float:
        """The target Right Ascension in degrees."""
        return float(self.mb.ra)

    @property
    def dec(self) -> float:
        """The target Declination in degrees."""
        return float(self.mb.dec)

    @property
    def active_region_mask(self) -> NDArray[np.bool_]:
        """
        Get the regions with a non-zero dispersed footprint.

        Returns
        -------
        ndarray of bool, shape (n_regions,)
            A boolean mask indicating which spatial regions have non-zero
            dispersed footprint.
        """
        return self._region_nnz > 0

    @property
    def supports_sparse(self) -> bool:
        """Whether this backend implements `build_weighted_csc`."""
        return True

    @property
    def background_pedestal(self) -> float:
        """Additive pedestal applied during NNLS background fitting."""
        return 0.04

    @property
    def wavelength_intervals(self) -> list[tuple[float, float]]:
        """
        Observed-frame wavelength intervals with non-zero throughput.

        Returns
        -------
        list of tuple of float
            Merged ``(lam_min, lam_max)`` intervals in Angstroms.
        """
        raw_intervals: list[tuple[float, float]] = []
        for beam in self.mb.beams:
            b = beam.beam
            lam = np.asarray(b.lam_beam, dtype=np.float64)
            sens = np.asarray(b.sensitivity_beam, dtype=np.float64)
            active = (sens > 0.0) & np.isfinite(lam)
            if np.any(active):
                raw_intervals.append(
                    (float(np.min(lam[active])), float(np.max(lam[active])))
                )

        if not raw_intervals:
            return []

        raw_intervals.sort(key=lambda x: x[0])
        merged: list[tuple[float, float]] = [raw_intervals[0]]
        for lo, hi in raw_intervals[1:]:
            prev_lo, prev_hi = merged[-1]
            if lo <= prev_hi:
                merged[-1] = (prev_lo, max(prev_hi, hi))
            else:
                merged.append((lo, hi))
        return merged

    @property
    def default_spec_wavs(self) -> NDArray[np.floating]:
        """
        Compute the default observed-frame template wavelength grid.

        Uses a 2x-oversampled median trace dispersion step across active
        pixels, padded by two steps on either end. Falls back to
        ``np.arange(10000.0, 23000.0, 22.5)`` Angstroms if no active
        trace pixels exist.

        Returns
        -------
        ndarray of float, shape (n_wavs,)
            The observed-frame wavelength grid in Angstroms.
        """
        intervals = self.wavelength_intervals
        diff_chunks: list[NDArray[np.float64]] = []
        for beam in self.mb.beams:
            b = beam.beam
            lam = np.asarray(b.lam_beam, dtype=np.float64)
            sens = np.asarray(b.sensitivity_beam, dtype=np.float64)
            active = (sens > 0.0) & np.isfinite(lam)
            if np.count_nonzero(active) > 1:
                diffs = np.diff(np.sort(lam[active]))
                pos_diffs = diffs[diffs > 0.0]
                if len(pos_diffs) > 0:
                    diff_chunks.append(pos_diffs)

        if not intervals or not diff_chunks:
            return np.arange(10000.0, 23000.0, 22.5, dtype=np.float64)

        dlam = float(np.median(np.concatenate(diff_chunks)))
        step = max(dlam / 2.0, 1.0)
        lo_pad = max(0.0, min(lo for lo, _ in intervals) - 2.0 * step)
        hi_pad = max(hi for _, hi in intervals) + 2.0 * step
        return np.arange(lo_pad, hi_pad + 0.5 * step, step, dtype=np.float64)

    @property
    def reference_wcs(self) -> WCS:
        """
        Get the reference astrometric WCS from the first direct cutout.

        Returns
        -------
        WCS
            The astrometric WCS of the first beam's direct image.

        Raises
        ------
        RuntimeError
            If the `MultiBeam` instance contains no beams.
        """
        if not self.mb.beams:
            raise RuntimeError("No beams available to determine `reference_wcs`.")
        return self.mb.beams[0].direct.wcs

    @property
    def reference_shape(self) -> tuple[int, int]:
        """
        Get the reference direct image shape from the first cutout.

        Returns
        -------
        tuple of int
            The ``(ny, nx)`` dimensions of the first beam's direct image.

        Raises
        ------
        RuntimeError
            If the `MultiBeam` instance contains no beams.
        """
        if not self.mb.beams:
            raise RuntimeError("No beams available to determine `reference_shape`.")
        return tuple(int(s) for s in self.mb.beams[0].direct.sh)

    @property
    def reference_seg_map(self) -> NDArray[np.integer] | None:
        """
        Get the direct-frame segmentation map from the first cutout.

        Returns
        -------
        ndarray of int or None
            The 2D integer segmentation map of the first beam, or
            ``None`` if no beams are present.
        """
        if not self.mb.beams:
            return None
        return np.asarray(self.mb.beams[0].beam.seg)

    # ---------------------------------------------------------------------
    # Fit preparation & sparse trace/CSR precomputation
    # ---------------------------------------------------------------------

    def _reproject_seg_maps(self, seg_map: NDArray[np.integer], seg_wcs: WCS) -> None:
        """
        Reproject the region segmentation map onto each beam's direct WCS.

        Parameters
        ----------
        seg_map : ndarray of int, shape (ny, nx)
            The 2D integer segmentation map defining the spatial regions.
        seg_wcs : WCS
            Astropy WCS for ``seg_map``.
        """
        for beam in self.mb.beams:
            repr_seg = reproject_interp(
                (seg_map, seg_wcs),
                beam.direct.wcs,
                beam.beam.sh,
                return_footprint=False,
                order=0,
            )
            repr_seg[~np.isfinite(repr_seg)] = 0
            beam.regions_seg_map = repr_seg

    def _precompute_trace_structures(
        self,
        spec_wavs: NDArray[np.floating],
        seg_ids: NDArray[np.integer],
    ) -> None:
        """
        Precompute 1D resampling matrices and CSR sparse trace structures.

        Parameters
        ----------
        spec_wavs : ndarray of float, shape (n_wavs,)
            The observed-frame template wavelength grid in Angstroms.
        seg_ids : ndarray of int, shape (n_regions,)
            An ordered 1D array of spatial region IDs.
        """
        spec_wavs = np.asarray(spec_wavs, dtype=np.float64)
        n_wavs = len(spec_wavs)
        n_regions = len(seg_ids)

        self._beam_data = []
        region_pix_totals = np.zeros(n_regions, dtype=np.int64)
        self._region_nnz = np.zeros(n_regions, dtype=np.int64)
        col_idx = 0

        for beam in self.mb.beams:
            b = beam.beam
            fit_mask_flat = np.asarray(beam.fit_mask, dtype=bool).ravel()
            n_fit = int(fit_mask_flat.sum())
            col_start = col_idx
            col_idx += n_fit

            sens = b.sensitivity_beam.astype(np.float64)
            active_k = sens != 0.0
            if n_fit == 0 or not np.any(active_k):
                continue

            # 1. Build sensitivity-folded 1D resampling matrix (C-contiguous transpose)
            lam_beam = b.lam_beam
            n_lam = len(lam_beam)
            r_mat = np.zeros((n_lam, n_wavs), dtype=np.float64)
            so = np.argsort(lam_beam)

            unit_spec = np.zeros(n_wavs, dtype=np.float64)
            res = np.zeros(n_lam, dtype=np.float64)
            for w in range(n_wavs):
                unit_spec[w] = 1.0
                res[so] = interp_conserve_c(
                    lam_beam[so],
                    spec_wavs,
                    unit_spec,
                    integrate=0,
                    left=0,
                    right=0,
                )
                r_mat[:, w] = res
                unit_spec[w] = 0.0

            r_weighted = r_mat[active_k, :] * sens[active_k, np.newaxis]
            r_T = np.ascontiguousarray(r_weighted.T, dtype=float_dtype)

            flat_index = b.flat_index[active_k].astype(np.int64)
            yfrac_beam = b.yfrac_beam[active_k].astype(float_dtype)
            shg_x = int(b.sh_beam[1])
            nl = int(np.prod(b.sh_beam))

            pix_to_col = np.full(nl, -1, dtype=np.int32)
            col_to_pix = np.flatnonzero(fit_mask_flat).astype(np.int32)
            pix_to_col[col_to_pix] = np.arange(
                col_start, col_start + n_fit, dtype=np.int32
            )

            # 2. Pack sparse region pixels and exact active columns into CSR arrays
            thumb = b.direct
            seg_map = beam.regions_seg_map
            x0 = b.x0

            pix_indptr = np.zeros(n_regions + 1, dtype=np.int64)
            col_indptr = np.zeros(n_regions + 1, dtype=np.int64)
            flux_chunks: list[NDArray[np.floating]] = []
            off_chunks: list[NDArray[np.int64]] = []
            col_chunks: list[NDArray[np.int32]] = []
            seen = np.zeros(n_fit, dtype=np.bool_)

            for seg_idx, seg_id in enumerate(seg_ids):
                j_idx, i_idx = np.where((seg_map == seg_id) & (thumb != 0.0))
                if len(j_idx) == 0:
                    pix_indptr[seg_idx + 1] = pix_indptr[seg_idx]
                    col_indptr[seg_idx + 1] = col_indptr[seg_idx]
                    continue

                fluxes = thumb[j_idx, i_idx].astype(float_dtype)
                total_flux = float(np.sum(fluxes))
                if total_flux > 0.0:
                    fluxes /= total_flux

                offs = ((j_idx - x0[0]) * shg_x + (i_idx - x0[1])).astype(np.int64)
                touched_cols = _collect_active_cols(
                    offs, flat_index, pix_to_col, shg_x, nl, seen, col_start
                )

                flux_chunks.append(fluxes)
                off_chunks.append(offs)
                col_chunks.append(touched_cols)
                pix_indptr[seg_idx + 1] = pix_indptr[seg_idx] + len(fluxes)
                col_indptr[seg_idx + 1] = col_indptr[seg_idx] + len(touched_cols)
                region_pix_totals[seg_idx] += len(fluxes)

            active_cols = (
                np.concatenate(col_chunks)
                if col_chunks
                else np.empty(0, dtype=np.int32)
            )
            active_pix = (
                col_to_pix[active_cols - col_start]
                if len(active_cols) > 0
                else np.empty(0, dtype=np.int32)
            )
            beam_region_nnz = np.diff(col_indptr)
            self._region_nnz += beam_region_nnz

            self._beam_data.append(
                {
                    "r_T": r_T,
                    "flat_index": flat_index,
                    "yfrac_beam": yfrac_beam,
                    "pix_to_col": pix_to_col,
                    "shg_x": shg_x,
                    "nl": nl,
                    "pix_indptr": pix_indptr,
                    "pix_fluxes": (
                        np.concatenate(flux_chunks)
                        if flux_chunks
                        else np.empty(0, dtype=float_dtype)
                    ),
                    "pix_offs": (
                        np.concatenate(off_chunks)
                        if off_chunks
                        else np.empty(0, dtype=np.int64)
                    ),
                    "col_indptr": col_indptr,
                    "region_nnz": beam_region_nnz,
                    "active_cols": active_cols,
                    "active_pix": active_pix,
                }
            )

        self._max_nl = max((bd["nl"] for bd in self._beam_data), default=1)
        self._scratch_buf = np.zeros(self._max_nl, dtype=float_dtype)

        # Longest-processing-time-first ordering for balanced thread buckets
        self._region_work = sorted(
            [(int(region_pix_totals[i]), i) for i in range(n_regions)],
            reverse=True,
        )
        self._thread_buckets = []
        self._thread_bufs = []
        self._last_out_key = None

    def prepare_fit(
        self,
        spec_wavs: NDArray[np.floating],
        seg_map: NDArray[np.integer],
        seg_wcs: WCS,
        seg_ids: NDArray[np.integer],
        fit_background: bool = True,
        poly_order: int = 0,
        run_qc: bool = True,
        bad_pa_threshold: float | None = None,
        **kwargs: Any,
    ) -> tuple[NDArray[np.floating], int]:
        """
        Prepare for the forward-model fit.

        This prepares any nuisance basis vectors (e.g. polynomials,
        background components) that do not depend on the iteration, and
        precomputes the forward-model operators. Optionally, this also
        runs PA quality control.

        Parameters
        ----------
        spec_wavs : ndarray of float, shape (n_wavs,)
            Observed-frame template wavelength grid in Angstroms.
        seg_map : ndarray of int, shape (ny, nx)
            The 2D integer segmentation map defining the spatial regions.
        seg_wcs : WCS
            An astropy WCS instance corresponding to ``seg_map``.
        seg_ids : ndarray of int, shape (n_regions,)
            Ordered 1D array of spatial region IDs.
        fit_background : bool, optional
            Include per-beam constant background basis rows, by default
            ``True``.
        poly_order : int, optional
            Polynomial continuum nuisance order, by default ``0``.
        run_qc : bool, optional
            Run `MultiBeam.check_for_bad_PAs` before initialising basis
            vectors, by default ``True``.
        bad_pa_threshold : float, optional
            Override ``self.bad_pa_threshold`` for PA rejection, by default
            ``None``.
        **kwargs : dict
            Any additional keyword arguments, accepted for interface
            compatibility.

        Returns
        -------
        a_nuis_masked : ndarray of float, shape (n_nuisance, n_active)
            Masked background and polynomial nuisance basis rows.
        n_bg_rows : int
            Number of leading rows in ``a_nuis_masked`` corresponding to
            per-beam background terms.
        """
        self.close()

        eff_pa_thresh = (
            self.bad_pa_threshold if bad_pa_threshold is None else bad_pa_threshold
        )
        if run_qc and eff_pa_thresh is not None:
            fit_log, keep_dict, has_bad = self.mb.check_for_bad_PAs(
                chi2_threshold=eff_pa_thresh,
                poly_order=1,
                reinit=True,
                fit_background=True,
            )
            if has_bad:
                print(f"Has bad PA! Final list: {keep_dict}\n{fit_log}")

        self.fit_bg = bool(fit_background)
        self.poly_order = int(poly_order)
        self.mb.init_poly_coeffs(poly_order=self.poly_order)

        if self.fit_bg:
            a_nuis_full = np.vstack((self.mb.A_bg, self.mb.A_poly))
            self.n_bg_rows = int(self.mb.N)
        else:
            a_nuis_full = self.mb.A_poly.copy()
            self.n_bg_rows = 0

        self._refresh_masked_vectors()
        a_nuis_masked = np.ascontiguousarray(
            a_nuis_full[:, self.mb.fit_mask], dtype=float_dtype
        )

        # Precompute canonical CSC representations of nuisance rows
        self._A_nuis_unweighted_csc, self._nuis_unweighted_norms = _to_canonical_csc(
            a_nuis_masked
        )
        self._A_nuis_weighted_csc, self._nuis_weighted_norms = _to_canonical_csc(
            a_nuis_masked * self.sivar[np.newaxis, :]
        )

        self._reproject_seg_maps(seg_map=seg_map, seg_wcs=seg_wcs)
        self._precompute_trace_structures(spec_wavs=spec_wavs, seg_ids=seg_ids)

        return a_nuis_masked, self.n_bg_rows

    # ---------------------------------------------------------------------
    # Thread-pool bucket management
    # ---------------------------------------------------------------------

    def _ensure_thread_pool(self, cpu_count: int) -> None:
        """
        Initialise or resize the persistent thread pool and region buckets.

        Parameters
        ----------
        cpu_count : int
            Number of worker threads to allocate.
        """
        if (
            self._thread_pool is not None
            and self._thread_pool_size == cpu_count
            and self._thread_buckets
        ):
            return

        if self._thread_pool is not None:
            self._thread_pool.shutdown(wait=True)

        self._thread_pool = ThreadPoolExecutor(max_workers=cpu_count)
        self._thread_pool_size = cpu_count

        k = max(1, min(cpu_count, len(self._region_work)))
        loads = [0] * k
        buckets: list[list[int]] = [[] for _ in range(k)]
        for work, seg_idx in self._region_work:
            b = int(np.argmin(loads))
            buckets[b].append(seg_idx)
            loads[b] += work

        self._thread_buckets = [np.asarray(b, dtype=np.int64) for b in buckets if b]
        # Zero-initialise once per thread so unmasked scratch pixels never hold NaNs
        self._thread_bufs = [
            np.zeros(self._max_nl, dtype=float_dtype)
            for _ in range(len(self._thread_buckets))
        ]

    # ---------------------------------------------------------------------
    # Direct Sparse CSC Dispersion (e.g. for adelie.matrix.sparse)
    # ---------------------------------------------------------------------

    def build_weighted_csc(
        self,
        model_spectra: NDArray[np.floating],
        keep_mask: NDArray[np.bool_] | None = None,
        cpu_count: int = 1,
        weight_by_sivar: bool = True,
        normalise_cols: bool = True,
        include_nuisance: bool = True,
    ) -> tuple[sp.csc_matrix, NDArray[np.float64], NDArray[np.bool_]]:
        """
        Disperse templates directly into a pre-allocated sparse CSC matrix.

        Optionally prepends nuisance columns, multiplies entries by
        ``sivar``, and L2-normalises columns in place.

        Parameters
        ----------
        model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
            Template spectra per spatial region.
        keep_mask : ndarray of bool, shape (n_regions, n_samples), optional
            Boolean mask specifying which templates to disperse (e.g. after
            per-region deduplication). If ``None`` (default), all non-empty
            regions are dispersed.
        cpu_count : int, optional
            The number of worker threads. ``1`` runs on only a single
            process, and does not construct any pool of workers, whilst
            ``cpu_count < 0`` uses all CPUs. By default ``1``.
        weight_by_sivar : bool, optional
            Multiply entries by ``self.sivar``, by default ``True``.
        normalise_cols : bool, optional
            L2-normalise every column of ``X_csc`` to unit norm, by default
            ``True``. Original norms are returned in ``col_norms``.
        include_nuisance : bool, optional
            Prepend background and polynomial columns ahead of templates,
            by default ``True``.

        Returns
        -------
        X_csc : scipy.sparse.csc_matrix, shape (n_active, n_ok)
            Canonical CSC matrix with ``int32`` indices and index pointers.
        col_norms : ndarray of float, shape (n_ok,)
            Pre-normalisation L2 column norms.
        full_ok_mask : ndarray of bool, shape (n_total_cols,)
            Boolean mask over ``(n_nuis + n_regions * n_samples,)`` mapping
            ``X_csc`` columns back into the full coefficient vector.

        Notes
        -----
        The returned ``X_csc`` wraps internal reusable backing buffers
        (``self._csc_data`` and ``self._csc_indices``) with zero copy.
        Finish consuming ``X_csc`` before calling `build_weighted_csc`
        again.
        """

        cpu_count = resolve_n_cores(cpu_count)

        spectra = np.ascontiguousarray(model_spectra, dtype=float_dtype)
        n_regions, n_samples, n_wavs = spectra.shape

        if keep_mask is None:
            eff_keep = np.broadcast_to(
                self._region_nnz[:, np.newaxis] > 0, (n_regions, n_samples)
            ).copy()
        else:
            eff_keep = np.asarray(keep_mask, dtype=bool) & (
                self._region_nnz[:, np.newaxis] > 0
            )

        if include_nuisance:
            nuis_csc = (
                self._A_nuis_weighted_csc
                if weight_by_sivar
                else self._A_nuis_unweighted_csc
            )
            nuis_norms = (
                self._nuis_weighted_norms
                if weight_by_sivar
                else self._nuis_unweighted_norms
            )
            n_nuis = nuis_csc.shape[1]
        else:
            nuis_csc = None
            nuis_norms = np.empty(0, dtype=np.float64)
            n_nuis = 0

        # Map kept (seg_idx, sample_i) -> contiguous CSC column index
        col_map = np.full((n_regions, n_samples), -1, dtype=np.int32)
        kept_r, kept_s = np.nonzero(eff_keep)
        n_tmpl_ok = len(kept_r)
        n_cols = n_nuis + n_tmpl_ok
        col_map[kept_r, kept_s] = np.arange(n_nuis, n_cols, dtype=np.int32)

        # Prefix sum for CSC indptr + per-beam write offsets
        col_nnz = np.empty(n_cols, dtype=np.int64)
        if n_nuis > 0:
            col_nnz[:n_nuis] = np.diff(nuis_csc.indptr)
        col_nnz[n_nuis:] = self._region_nnz[kept_r]

        indptr64 = np.empty(n_cols + 1, dtype=np.int64)
        indptr64[0] = 0
        np.cumsum(col_nnz, out=indptr64[1:])
        total_nnz = int(indptr64[-1])

        if total_nnz > np.iinfo(np.int32).max:
            raise OverflowError(
                f"CSC non-zero count ({total_nnz}) exceeds int32 index limit."
            )
        indptr = indptr64.astype(np.int32)

        # Lazily grow reusable backing arrays (allocated once at peak nnz)
        if self._csc_data is None or len(self._csc_data) < total_nnz:
            self._csc_data = np.empty(total_nnz, dtype=float_dtype)
            self._csc_indices = np.empty(total_nnz, dtype=np.int32)

        csc_data = self._csc_data
        csc_indices = self._csc_indices

        if n_nuis > 0:
            nuis_nnz = int(indptr[n_nuis])
            csc_data[:nuis_nnz] = nuis_csc.data
            csc_indices[:nuis_nnz] = nuis_csc.indices

        # Per-beam write start inside each column (beams are ordered in increasing row idx)
        beam_offsets: list[NDArray[np.int64]] = []
        running = indptr64[:-1].copy()
        for bd in self._beam_data:
            beam_offsets.append(running.copy())
            if n_tmpl_ok > 0:
                running[n_nuis:] += bd["region_nnz"][kept_r]

        col_norm_sq = np.zeros(n_cols, dtype=np.float64)
        if n_nuis > 0:
            col_norm_sq[:n_nuis] = nuis_norms**2

        if n_tmpl_ok > 0:
            # 1 batched GEMM per beam (6 calls total, zero worker thread contention)
            spectra_2d = spectra.reshape(n_regions * n_samples, n_wavs)
            with limit_threadpools(cpu_count, user_api="blas"):
                spec_beams = [spectra_2d @ bd["r_T"] for bd in self._beam_data]
            sivar = self.sivar

            def _run_bucket(
                seg_chunk: NDArray[np.int64], buf: NDArray[np.floating]
            ) -> None:
                for bd, spec_b, b_off in zip(self._beam_data, spec_beams, beam_offsets):
                    _disperse_to_csc_chunk(
                        seg_chunk,
                        eff_keep,
                        col_map,
                        spec_b,
                        bd["pix_indptr"],
                        bd["pix_fluxes"],
                        bd["pix_offs"],
                        bd["col_indptr"],
                        bd["active_cols"],
                        bd["active_pix"],
                        bd["flat_index"],
                        bd["yfrac_beam"],
                        sivar,
                        bd["shg_x"],
                        bd["nl"],
                        b_off,
                        csc_data,
                        csc_indices,
                        col_norm_sq,
                        weight_by_sivar,
                        buf,
                    )

            if cpu_count <= 1:
                _run_bucket(np.arange(n_regions, dtype=np.int64), self._scratch_buf)
            else:
                self._ensure_thread_pool(cpu_count)
                futs = [
                    self._thread_pool.submit(_run_bucket, ch, buf)
                    for ch, buf in zip(self._thread_buckets, self._thread_bufs)
                ]
                for fut in futs:
                    fut.result()

        col_norms = np.sqrt(col_norm_sq)

        if normalise_cols and n_cols > 0:
            all_cols = np.arange(n_cols, dtype=np.int32)
            if cpu_count <= 1:
                _normalise_csc_cols(all_cols, indptr, csc_data, col_norms)
            else:
                self._ensure_thread_pool(cpu_count)
                splits = np.array_split(all_cols, min(cpu_count, n_cols))
                futs = [
                    self._thread_pool.submit(
                        _normalise_csc_cols, sp_c, indptr, csc_data, col_norms
                    )
                    for sp_c in splits
                    if len(sp_c) > 0
                ]
                for fut in futs:
                    fut.result()

        # Zero-copy CSC wrap (indices are strictly sorted & unique by beam order)
        X_csc = sp.csc_matrix(
            (csc_data[:total_nnz], csc_indices[:total_nnz], indptr),
            shape=(self.n_active, n_cols),
            copy=False,
        )
        X_csc.has_sorted_indices = True
        X_csc.has_canonical_format = True

        full_ok_mask = np.zeros(n_nuis + n_regions * n_samples, dtype=bool)
        if n_nuis > 0:
            full_ok_mask[:n_nuis] = True
        full_ok_mask[n_nuis:] = eff_keep.ravel()

        # Drop any column whose dispersed flux vanished (e.g. out-of-band line)
        nonzero_cols = col_norms > 0.0
        if not np.all(nonzero_cols):
            X_csc = X_csc[:, nonzero_cols]
            X_csc.indices = X_csc.indices.astype(np.int32, copy=False)
            X_csc.indptr = X_csc.indptr.astype(np.int32, copy=False)
            col_norms = col_norms[nonzero_cols]
            ok_indices = np.flatnonzero(full_ok_mask)
            full_ok_mask[ok_indices[~nonzero_cols]] = False

        return X_csc, col_norms, full_ok_mask

    # ---------------------------------------------------------------------
    # Dense `SpectralDataModel.forward_model` (fallback / post-processing)
    # ---------------------------------------------------------------------

    def _run_dense_chunk(
        self,
        seg_chunk: NDArray[np.int64],
        n_samples: int,
        spec_beams: list[NDArray[np.floating]],
        out_arr: NDArray[np.floating],
        full_clear: bool,
    ) -> None:
        """
        Disperse all beams for a chunk of regions into a dense array.

        Parameters
        ----------
        seg_chunk : ndarray of int, shape (n_chunk,)
            Region indices assigned to this worker chunk.
        n_samples : int
            Number of template draws per spatial region.
        spec_beams : list of ndarray of float, shape (n_regions * n_samples, n_active_trace)
            Resampled sensitivity-weighted spectra per beam.
        out_arr : ndarray of float, shape (n_regions * n_samples, n_active)
            The dense output design matrix, populated in place.
        full_clear : bool
            If ``True``, zero full region row slices before dispersing.
        """
        if full_clear:
            for seg_idx in seg_chunk:
                r0 = int(seg_idx) * n_samples
                out_arr[r0 : r0 + n_samples, :] = 0.0

        clear_active = not full_clear
        for bd, spec_b in zip(self._beam_data, spec_beams):
            _disperse_beam_chunk_dense(
                seg_chunk,
                n_samples,
                spec_b,
                bd["pix_indptr"],
                bd["pix_fluxes"],
                bd["pix_offs"],
                bd["col_indptr"],
                bd["active_cols"],
                bd["flat_index"],
                bd["yfrac_beam"],
                bd["pix_to_col"],
                bd["shg_x"],
                bd["nl"],
                out_arr,
                clear_active,
            )

    def forward_model(
        self,
        model_spectra: NDArray[np.floating],
        out: NDArray[np.floating],
        cpu_count: int = 1,
    ) -> None:
        """
        Project 1D region templates into the flattened observed data space.

        Parameters
        ----------
        model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
            Input template spectra per spatial region.
        out : ndarray of float, shape (n_regions * n_samples, n_active)
            Pre-allocated dense output buffer, populated in place.
        cpu_count : int, optional
            Number of worker threads to use. ``1`` runs on only a single
            process, and does not construct any pool of workers, whilst
            ``cpu_count < 0`` uses all CPUs. By default ``1``.

        Raises
        ------
        ValueError
            If ``out.shape`` does not match
            ``(n_regions * n_samples, n_active)``.
        """
        cpu_count = resolve_n_cores(cpu_count)

        spectra = np.ascontiguousarray(model_spectra, dtype=float_dtype)
        n_regions, n_samples, n_wavs = spectra.shape
        expected_out = (n_regions * n_samples, self.n_active)
        if out.shape != expected_out:
            raise ValueError(f"`out` shape {out.shape} != expected {expected_out}.")

        out_arr = out.view(np.ndarray)
        out_key = (out_arr.ctypes.data, out_arr.shape, out_arr.strides)
        full_clear = out_key != self._last_out_key
        self._last_out_key = out_key

        spectra_2d = spectra.reshape(n_regions * n_samples, n_wavs)
        with limit_threadpools(cpu_count, user_api="blas"):
            spec_beams = [spectra_2d @ bd["r_T"] for bd in self._beam_data]

        if cpu_count <= 1:
            self._run_dense_chunk(
                np.arange(n_regions, dtype=np.int64),
                n_samples,
                spec_beams,
                out_arr,
                full_clear,
            )
            return

        self._ensure_thread_pool(cpu_count)
        futs = [
            self._thread_pool.submit(
                self._run_dense_chunk, ch, n_samples, spec_beams, out_arr, full_clear
            )
            for ch in self._thread_buckets
        ]
        for fut in futs:
            fut.result()

    def apply_nuisance_coeffs(self, nuisance_coeffs: NDArray[np.floating]) -> None:
        """
        Store fitted constant background values on each `BeamCutout`.

        Parameters
        ----------
        nuisance_coeffs : ndarray of float, shape (n_nuisance,)
            The fitted coefficients for the background and polynomial
            nuisance terms.
        """
        if self.fit_bg:
            for ib in range(self.n_bg_rows):
                self.mb.beams[ib].background = float(nuisance_coeffs[ib])

    # ---------------------------------------------------------------------
    # HDF5 serialisation and loading
    # ---------------------------------------------------------------------

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise the `MultiBeam` cutouts and background terms to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group in which datasets and attributes are written.
        """

        group.attrs["backend_type"] = self.backend_type
        group.attrs["fit_background"] = bool(self.fit_bg)
        group.attrs["poly_order"] = int(self.poly_order)
        group.attrs["multibeam_kwargs_json"] = dumps_numpy_json(self.multibeam_kwargs)
        group.attrs["pline_json"] = dumps_numpy_json(self.pline)
        if self.bad_pa_threshold is not None:
            group.attrs["bad_pa_threshold"] = float(self.bad_pa_threshold)
        if self.beam_path is not None:
            group.attrs["beam_path"] = str(self.beam_path)

        beam_hdul = self.mb.write_master_fits(get_hdu=True)
        beam_buf = io.BytesIO()
        beam_hdul.writeto(beam_buf, output_verify="silentfix")
        beam_bytes = np.frombuffer(beam_buf.getvalue(), dtype=np.uint8)

        group.create_dataset("master_fits_bytes", data=beam_bytes, compression="gzip")
        beam_bgs = np.array(
            [getattr(b, "background", 0.0) for b in self.mb.beams],
            dtype=float_dtype,
        )
        group.create_dataset("background", data=beam_bgs)

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct a `GrizliBeamBackend` instance from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group written by `to_hdf5`.

        Returns
        -------
        Self
            The reconstructed `GrizliBeamBackend` instance.
        """

        multibeam_kwargs = loads_numpy_json(group.attrs["multibeam_kwargs_json"])
        pline = loads_numpy_json(group.attrs["pline_json"])
        bad_pa_threshold = (
            float(group.attrs["bad_pa_threshold"])
            if "bad_pa_threshold" in group.attrs
            else None
        )
        beam_path = group.attrs.get("beam_path", None)

        beam_bytes = group["master_fits_bytes"][:].tobytes()
        with fits.open(io.BytesIO(beam_bytes), lazy_load_hdus=False) as hdul:
            n_beams = int(hdul[0].header["COUNT"])
            i0 = 1
            beam_cutouts = []
            for i in range(n_beams):
                key = f"NEXT{i:04d}"
                next_i = int(hdul[0].header[key]) if key in hdul[0].header else 6
                beam_cutouts.append(
                    BeamCutout(
                        fits_file=hdul[i0 : i0 + next_i],
                        min_mask=multibeam_kwargs.get("min_mask", 0.01),
                        min_sens=multibeam_kwargs.get("min_sens", 0.08),
                        mask_resid=multibeam_kwargs.get("mask_resid", True),
                        restore_medfilt=multibeam_kwargs.get("restore_medfilt", False),
                    )
                )
                i0 += next_i

        mb = MultiBeam(beams=beam_cutouts, **multibeam_kwargs)
        backend = cls(
            beams=mb,
            multibeam_kwargs=multibeam_kwargs,
            bad_pa_threshold=bad_pa_threshold,
            pline=pline,
            beam_path=beam_path,
        )
        backend.fit_bg = bool(group.attrs.get("fit_background", True))
        backend.poly_order = int(group.attrs.get("poly_order", 0))
        backend.mb.init_poly_coeffs(poly_order=backend.poly_order)
        for ib, bg_val in enumerate(group["background"][:]):
            backend.mb.beams[ib].background = float(bg_val)
        return backend

    @classmethod
    def warmup_cache(cls) -> list[str]:
        """
        Pre-compile Grizli dispersion and interpolation Numba kernels.

        Returns
        -------
        list[str]
            Names of the Grizli Numba kernels warmed from cache.
        """
        warmed: list[str] = []
        with limit_threadpools(1):
            _collect_active_cols(
                np.zeros(1, dtype=np.int64),
                np.zeros(1, dtype=np.int64),
                np.zeros(1, dtype=np.int32),
                1,
                1,
                np.zeros(1, dtype=np.bool_),
                0,
            )
            warmed.append("_collect_active_cols")

            seg_chunk = np.zeros(0, dtype=np.int64)
            keep_mask = np.zeros((1, 1), dtype=np.bool_)
            col_map = np.full((1, 1), -1, dtype=np.int32)
            spec_b = np.zeros((1, 1), dtype=float_dtype)
            indptr64 = np.zeros(2, dtype=np.int64)
            arr_f = np.zeros(1, dtype=float_dtype)
            arr_i64 = np.zeros(1, dtype=np.int64)
            arr_i32 = np.zeros(1, dtype=np.int32)
            norm_sq = np.zeros(1, dtype=np.float64)

            _disperse_to_csc_chunk(
                seg_chunk,
                keep_mask,
                col_map,
                spec_b,
                indptr64,
                arr_f,
                arr_i64,
                indptr64,
                arr_i32,
                arr_i32,
                arr_i64,
                arr_f,
                arr_f,
                1,
                1,
                arr_i64,
                arr_f,
                arr_i32,
                norm_sq,
                True,
                arr_f,
            )
            warmed.append("_disperse_to_csc_chunk")

            _normalise_csc_cols(
                np.zeros(0, dtype=np.int32),
                np.zeros(2, dtype=np.int32),
                arr_f,
                norm_sq,
            )
            warmed.append("_normalise_csc_cols")

            out_dense = np.zeros((1, 1), dtype=float_dtype)
            _disperse_beam_chunk_dense(
                seg_chunk,
                1,
                spec_b,
                indptr64,
                arr_f,
                arr_i64,
                indptr64,
                arr_i32,
                arr_i64,
                arr_f,
                arr_i32,
                1,
                1,
                out_dense,
                True,
            )
            warmed.append("_disperse_beam_chunk_dense")

            x_grid = np.array([1.0, 2.0], dtype=np.float64)
            y_vals = np.array([1.0, 2.0], dtype=np.float64)
            interp_conserve_c(x_grid, x_grid, y_vals)
            warmed.append("interp_conserve_c")

        return warmed

    # ---------------------------------------------------------------------
    # Grizli-specific science products
    # ---------------------------------------------------------------------

    def _unpack_masked(self, masked_vec: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Expand an active-pixel 1D vector back into the full flattened beam.

        Parameters
        ----------
        masked_vec : ndarray of float, shape (n_active,)
            The values defined over ``self.mb.fit_mask``.

        Returns
        -------
        full : ndarray of float, shape (n_total_pix,)
            The full flattened array with any masked pixels zero-filled.
        """
        full = np.zeros_like(self.mb.scif)
        full[self.mb.fit_mask] = masked_vec
        return full

    @staticmethod
    def _populate_header(
        header: fits.Header,
        fit_meta: dict[str, Any],
        extra_header_items: dict[str, Any] | None = None,
    ) -> fits.Header:
        """
        Populate a FITS header with summary fit statistics and provenance.

        Parameters
        ----------
        header : fits.Header
            The header object, modified in place.
        fit_meta : dict
            Any summary fit statistics (``obj_z``, ``chi2``, ``dof``,
            ``unique_temp``, ``chi2nu``).
        extra_header_items : dict, optional
            Any additional header key-value pairs to insert, by default
            ``None``.

        Returns
        -------
        fits.Header
            The updated FITS header.
        """

        header["REDSHIFT"] = (fit_meta["obj_z"], "Redshift used")
        header["CHI2"] = (fit_meta["chi2"], "Chi^2 statistic")
        header["DOF"] = (fit_meta["dof"], "Degrees of freedom (active pixels)")
        header["NTEMP"] = (fit_meta["unique_temp"], "Number of unique templates")
        header["CHI2NU"] = (fit_meta["chi2nu"], "Reduced chi^2 statistic")
        if extra_header_items:
            for key, val in extra_header_items.items():
                header[key] = val
        return header

    def save_model_products(
        self,
        out_path: Path,
        full_model: NDArray[np.floating],
        cont_model: NDArray[np.floating],
        neb_model: NDArray[np.floating],
        fit_meta: dict[str, Any],
        extra_header_items: dict[str, Any] | None = None,
    ) -> Path:
        """
        Write 2D science, weight, variance, mask, and best-fit model HDUs.

        Parameters
        ----------
        out_path : Path
            The destination path for the output ``*stacked.fits`` file.
        full_model : ndarray of float, shape (n_active,)
            Best-fit full 1D model (templates plus nuisance terms).
        cont_model : ndarray of float, shape (n_active,)
            Best-fit continuum-only 1D model.
        neb_model : ndarray of float, shape (n_active,)
            Best-fit nebular emission-line 1D model.
        fit_meta : dict
            Summary fit statistics recorded in the image extension headers.
        extra_header_items : dict, optional
            Additional FITS header keyword entries, by default ``None``.

        Returns
        -------
        Path
            Path to the written stacked FITS file.
        """
        full_modelf = self._unpack_masked(full_model)
        full_contf = self._unpack_masked(cont_model)
        full_nebularf = self._unpack_masked(neb_model)

        stacked_hdul = fits.HDUList(fits.PrimaryHDU())
        for ib, shape in enumerate(self.mb.shapes):
            slice_beam = self.mb.idf == ib
            beam_i = self.mb.beams[ib]
            grism_name = beam_i.grism.pupil
            conf_file = beam_i.beam.conf.conf_file

            hdus = [
                fits.ImageHDU(data=self.mb.scif[slice_beam].reshape(shape), name="SCI"),
                fits.ImageHDU(
                    data=self.mb.weightf[slice_beam].reshape(shape), name="WHT"
                ),
                fits.ImageHDU(
                    data=self.mb.ivarf[slice_beam].reshape(shape), name="IVAR"
                ),
                fits.ImageHDU(
                    data=self.mb.fit_mask[slice_beam].reshape(shape) * 1.0,
                    name="MASK",
                ),
                fits.ImageHDU(
                    data=full_modelf[slice_beam].reshape(shape), name="MODEL"
                ),
                fits.ImageHDU(data=full_contf[slice_beam].reshape(shape), name="CONT"),
                fits.ImageHDU(
                    data=full_nebularf[slice_beam].reshape(shape), name="NEB"
                ),
            ]
            for hdu in hdus:
                hdu.header["EXTVER"] = ib
                hdu.header["RA"] = (self.ra, "Right ascension")
                hdu.header["DEC"] = (self.dec, "Declination")
                hdu.header["GRISM"] = (grism_name, "Grism")
                hdu.header["CONF"] = (conf_file, "Configuration file")
                self._populate_header(hdu.header, fit_meta, extra_header_items)
            stacked_hdul.extend(hdus)

        out_path = Path(out_path)
        out_path.parent.mkdir(exist_ok=True, parents=True)
        with atomic_write_path(out_path) as tmp_out:
            stacked_hdul.writeto(tmp_out, output_verify="silentfix", overwrite=True)
        return out_path

    def save_line_maps(
        self,
        out_dir: Path,
        lines: list[LineModelData],
        fit_meta: dict[str, Any],
        extra_header_items: dict[str, Any] | None = None,
        save_png: bool = True,
        pline: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Path | None:
        """
        Drizzle 2D emission-line maps and optionally save a summary PNG.

        Parameters
        ----------
        out_dir : Path
            The output directory for the ``*.line.fits`` and PNG files.
        lines : list of LineModelData
            Evaluated continuum and nebular models for each covered line.
        fit_meta : dict
            Summary fit statistics recorded in primary and image headers.
        extra_header_items : dict, optional
            Additional FITS header keyword entries, by default ``None``.
        save_png : bool, optional
            Whether to render a summary figure using
            `grizli.fitting.show_drizzled_lines`, by default ``True``.
        pline : dict, optional
            Drizzle parameters passed to
            `grizli.multifit.drizzle_to_wavelength`. If ``None`` (default),
            uses ``self.pline``.
        **kwargs : dict
            Any dditional keyword arguments, accepted for interface
            compatibility.

        Returns
        -------
        Path or None
            The path to the generated ``*.line.fits`` file, or ``None`` if
            ``lines`` is empty.
        """
        if not lines:
            return None

        eff_pline = dict(self.pline if pline is None else pline)
        obj_z = float(fit_meta["obj_z"])
        obj_id = int(fit_meta["obj_id"])

        line_hdu: fits.HDUList | None = None
        saved_lines: list[str] = []

        for line in lines:
            full_contf = self._unpack_masked(line.cont_model)
            full_nebularf = self._unpack_masked(line.neb_model)

            add_hdu: fits.HDUList | None = None
            line_flux_i = 0.0
            line_err_i = 0.0

            for is_cont in (True, False):
                src = full_contf if is_cont else full_nebularf
                for ib, shape in enumerate(self.mb.shapes):
                    self.mb.beams[ib].beam.model = src[self.mb.idf == ib].reshape(shape)

                hdu = drizzle_to_wavelength(
                    self.mb.beams,
                    ra=self.ra,
                    dec=self.dec,
                    wave=line.rest_wave * (1.0 + obj_z),
                    fcontam=self.mb.fcontam,
                    **eff_pline,
                )
                self._populate_header(hdu[0].header, fit_meta, extra_header_items)

                for e in (-4, -3, -2, -1):
                    hdu[e].header["EXTVER"] = line.name
                    hdu[e].header["REDSHIFT"] = (obj_z, "Redshift used")
                    hdu[e].header["RESTWAVE"] = (line.rest_wave, "Line rest wavelength")

                if add_hdu is None:
                    add_hdu = hdu
                else:
                    hdu[-3].header["EXTNAME"] = "MODEL"
                    add_hdu.append(hdu[-3])
                    line_flux_i = float(np.nansum(hdu[-3].data) * 1e-17)
                    if not np.isfinite(line_flux_i):
                        line_flux_i = 0.0
                    line_err_i = (
                        float(line_flux_i / line.line_sn)
                        if np.isfinite(line.line_sn) and line.line_sn > 0
                        else 0.0
                    )
                    if not np.isfinite(line_err_i):
                        line_err_i = 0.0

            saved_lines.append(line.name)
            if line_hdu is None:
                line_hdu = add_hdu
                line_hdu[0].header["NUMLINES"] = (1, "Number of lines in this file")
            else:
                line_hdu.extend(add_hdu[-5:])
                line_hdu[0].header["NUMLINES"] += 1
                for f_i in range(hdu[0].header["NDFILT"]):
                    filt_i = hdu[0].header[f"DFILT{f_i + 1:02d}"]
                    if hdu["DWHT", filt_i].data.max() != 0:
                        line_hdu["DSCI", filt_i] = hdu["DSCI", filt_i]
                        line_hdu["DWHT", filt_i] = hdu["DWHT", filt_i]

            li = line_hdu[0].header["NUMLINES"]
            line_hdu[0].header[f"LINE{li:03d}"] = line.name
            line_hdu[0].header[f"FLUX{li:03d}"] = (line_flux_i, "Line flux, erg/s/cm2")
            line_hdu[0].header[f"ERR{li:03d}"] = (
                line_err_i,
                "Line flux err, erg/s/cm2",
            )

        line_hdu[0].header["HASLINES"] = (" ".join(saved_lines), "Lines in this file")
        line_wcs = WCS(line_hdu[1].header)
        segm = self.mb.drizzle_segmentation(wcsobj=line_wcs)
        line_hdu.insert(1, fits.ImageHDU(data=segm.astype(np.int32), name="SEG"))

        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True, parents=True)
        pixscale = eff_pline.get("pixscale", 0.06)
        stem = f"regions_{obj_id:05d}_z_{obj_z}_{pixscale}arcsec"
        line_fits_path = out_dir / f"{stem}.line.fits"
        with atomic_write_path(line_fits_path) as tmp_line_fits:
            line_hdu.writeto(tmp_line_fits, output_verify="silentfix", overwrite=True)

        if save_png and "DSCI" in line_hdu:
            import matplotlib.pyplot as plt
            from grizli.fitting import show_drizzled_lines

            scale = 4.0e-19 / max(b.beam.total_flux for b in self.mb.beams)
            scale = float(np.clip(scale, 0.25, 4.0) / ((pixscale / 0.1) ** 2))
            fig = show_drizzled_lines(
                line_hdu,
                size_arcsec=1.6,
                cmap="plasma_r",
                scale=scale,
                dscale=scale * 0.25,
                full_line_list=[
                    "Lya",
                    "OII",
                    "Hb",
                    "OIII",
                    "OIII-5007",
                    "Ha+NII",
                    "Ha",
                    "Ha_broad",
                    "SII",
                    "SIII-9069",
                    "SIII-9531",
                    "PaB",
                    "PaA",
                ],
            )
            if fig is not None:
                try:
                    with atomic_write_path(out_dir / f"{stem}.line.png") as tmp_png:
                        fig.savefig(tmp_png)
                finally:
                    plt.close(fig)

        return line_fits_path

    # ---------------------------------------------------------------------
    # Resource cleanup
    # ---------------------------------------------------------------------

    def close(self) -> None:
        """
        Shut down the worker thread pool and release cached CSC buffers.
        """
        pool = getattr(self, "_thread_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
            self._thread_pool = None
            self._thread_pool_size = 0
        self._thread_buckets = []
        self._thread_bufs = []
        self._csc_data = None
        self._csc_indices = None
        self._last_out_key = None
