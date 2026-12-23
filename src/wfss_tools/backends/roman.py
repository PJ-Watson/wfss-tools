"""
Roman WFI implementation of `SpectralDataModel` using raw rectangular SCA cutouts.

Supports two forward-dispersion engines over the same native cutout model:

- ``"gdps"`` (default): Pure-NumPy/Numba GDPS optical model dispersion directly
  into canonical sparse CSC matrices (zero JAX/STPSF dependencies).
- ``"roman_disperser"``: Optional precomputed sparse operator extraction via
  ``roman_disperser`` and JAX (PSF convolution + Jacobian warping).
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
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
from numba import jit
from numpy.typing import NDArray
from reproject import reproject_interp

from wfss_tools.backends.base import LineModelData, SpectralDataModel
from wfss_tools.backends.roman_utils import (
    RomanOpticalModel,
    RomanRawCutout,
    RomanSensitivity,
    _normalise_order,
    load_roman_cutouts,
    read_roman_cutout_group,
    write_roman_cutout_group,
)
from wfss_tools.config import (
    ConfigSection,
    WFSSConfig,
    load_config,
    resolve_n_cores,
    validate_int,
    validate_mapping,
    validate_number,
    validate_path_str,
    validate_str,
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
    "DEFAULT_LINE_MAP_KWARGS",
    "RomanWFIBackendConfig",
    "RomanWFIBeamBackend",
]

DEFAULT_LINE_MAP_KWARGS: dict[str, Any] = {
    "pixscale": 0.11,
    "size_arcsec": 2.5,
    "min_coverage_frac": 0.5,
}


# =========================================================================
# GIL-free Numba kernels (GDPS deposition, sparse CSR -> CSC, and dense)
# =========================================================================


@jit(nopython=True, cache=True)
def _collect_gdps_touched_pixels(
    trace_x: NDArray[np.float64],
    trace_y: NDArray[np.float64],
    pix_to_col: NDArray[np.int32],
    x0: int,
    y0: int,
    ny: int,
    nx: int,
    seen: NDArray[np.bool_],
) -> NDArray[np.int32]:
    """
    Collect sorted unique local active-pixel indices touched by one region.

    Parameters
    ----------
    trace_x : ndarray of float, shape (n_pix, n_sub)
        Dispersed detector X coordinates in 0-based SCA pixels.
    trace_y : ndarray of float, shape (n_pix, n_sub)
        Dispersed detector Y coordinates in 0-based SCA pixels.
    pix_to_col : ndarray of int, shape (ny, nx)
        Mapping from cutout pixel ``(iy, ix)`` to local active column index
        in ``[0, n_fit)``, or ``-1`` if masked.
    x0 : int
        Lower-left X origin of the cutout on the full SCA.
    y0 : int
        Lower-left Y origin of the cutout on the full SCA.
    ny : int
        Cutout height in pixels.
    nx : int
        Cutout width in pixels.
    seen : ndarray of bool, shape (n_fit,)
        Reusable scratch mask reset to ``False`` before returning.

    Returns
    -------
    ndarray of int, shape (n_touched,)
        Sorted unique local active-pixel indices touched by the trace.
    """
    n_pix, n_sub = trace_x.shape
    n_found = 0
    for p in range(n_pix):
        for s in range(n_sub):
            tx = trace_x[p, s]
            ty = trace_y[p, s]
            if not (np.isfinite(tx) and np.isfinite(ty)):
                continue
            ux = tx - x0
            uy = ty - y0
            ix0 = int(np.floor(ux))
            iy0 = int(np.floor(uy))
            for dy in (0, 1):
                iy = iy0 + dy
                if 0 <= iy < ny:
                    for dx in (0, 1):
                        ix = ix0 + dx
                        if 0 <= ix < nx:
                            col = pix_to_col[iy, ix]
                            if col >= 0 and not seen[col]:
                                seen[col] = True
                                n_found += 1

    touched = np.empty(n_found, dtype=np.int32)
    idx = 0
    for i in range(len(seen)):
        if seen[i]:
            touched[idx] = i
            seen[i] = False
            idx += 1
    return touched


@jit(nopython=True, fastmath=True, cache=True)
def _deposit_gdps_region_dense(
    trace_x: NDArray[np.float64],
    trace_y: NDArray[np.float64],
    pix_fluxes: NDArray[np.float64],
    sub_weights: NDArray[np.float64],
    n_wavs: int,
    n_sub: int,
    pix_to_col: NDArray[np.int32],
    col_to_touched: NDArray[np.int32],
    x0: int,
    y0: int,
    ny: int,
    nx: int,
    out_dense: NDArray[np.float64],
) -> None:
    """
    Deposit one region's GDPS trace bilinearly into ``(n_touched, n_wavs)``.

    Parameters
    ----------
    trace_x : ndarray of float, shape (n_pix, n_wavs * n_sub)
        Dispersed detector X coordinates in 0-based SCA pixels.
    trace_y : ndarray of float, shape (n_pix, n_wavs * n_sub)
        Dispersed detector Y coordinates in 0-based SCA pixels.
    pix_fluxes : ndarray of float, shape (n_pix,)
        Normalised direct-image weights per spatial pixel in the region.
    sub_weights : ndarray of float, shape (n_wavs * n_sub,)
        Integrated sensitivity weights per sub-wavelength sample.
    n_wavs : int
        Number of template wavelength bins.
    n_sub : int
        Number of quadrature sub-samples per template wavelength bin.
    pix_to_col : ndarray of int, shape (ny, nx)
        Mapping from cutout pixel to local active column index (or ``-1``).
    col_to_touched : ndarray of int, shape (n_fit,)
        Mapping from local active column index to row in ``out_dense``.
    x0 : int
        Lower-left X origin of the cutout on the full SCA.
    y0 : int
        Lower-left Y origin of the cutout on the full SCA.
    ny : int
        Cutout height in pixels.
    nx : int
        Cutout width in pixels.
    out_dense : ndarray of float, shape (n_touched, n_wavs)
        Output operator matrix populated in place.
    """
    n_pix = len(pix_fluxes)
    for p in range(n_pix):
        fl = pix_fluxes[p]
        if fl == 0.0:
            continue
        for w in range(n_wavs):
            base = w * n_sub
            for s in range(n_sub):
                k = base + s
                sw = sub_weights[k]
                if sw == 0.0:
                    continue
                tx = trace_x[p, k]
                ty = trace_y[p, k]
                if not (np.isfinite(tx) and np.isfinite(ty)):
                    continue
                ux = tx - x0
                uy = ty - y0
                ix0 = int(np.floor(ux))
                iy0 = int(np.floor(uy))
                fx = ux - ix0
                fy = uy - iy0
                scl = fl * sw

                if 0 <= iy0 < ny:
                    if 0 <= ix0 < nx:
                        c00 = pix_to_col[iy0, ix0]
                        if c00 >= 0:
                            out_dense[col_to_touched[c00], w] += (
                                scl * (1.0 - fy) * (1.0 - fx)
                            )
                    ix1 = ix0 + 1
                    if 0 <= ix1 < nx:
                        c01 = pix_to_col[iy0, ix1]
                        if c01 >= 0:
                            out_dense[col_to_touched[c01], w] += scl * (1.0 - fy) * fx

                iy1 = iy0 + 1
                if 0 <= iy1 < ny:
                    if 0 <= ix0 < nx:
                        c10 = pix_to_col[iy1, ix0]
                        if c10 >= 0:
                            out_dense[col_to_touched[c10], w] += scl * fy * (1.0 - fx)
                    ix1 = ix0 + 1
                    if 0 <= ix1 < nx:
                        c11 = pix_to_col[iy1, ix1]
                        if c11 >= 0:
                            out_dense[col_to_touched[c11], w] += scl * fy * fx


@jit(nopython=True, fastmath=True, nogil=True, cache=True)
def _project_csr_to_csc_chunk(
    seg_chunk: NDArray[np.int64],
    keep_mask: NDArray[np.bool_],
    col_map: NDArray[np.int32],
    spectra: NDArray[np.floating],
    reg_row_indptr: NDArray[np.int64],
    reg_rows: NDArray[np.int32],
    op_indptr: NDArray[np.int64],
    op_indices: NDArray[np.int32],
    op_data: NDArray[np.floating],
    sivar: NDArray[np.floating],
    csc_col_offset: NDArray[np.int64],
    csc_data: NDArray[np.floating],
    csc_indices: NDArray[np.int32],
    col_norm_sq: NDArray[np.float64],
    weight_by_sivar: bool,
) -> None:
    """
    Project region templates through packed CSR operators into CSC arrays.

    Parameters
    ----------
    seg_chunk : ndarray of int, shape (n_chunk,)
        Region indices assigned to this worker chunk.
    keep_mask : ndarray of bool, shape (n_regions, n_samples)
        Mask indicating which template draws are active.
    col_map : ndarray of int, shape (n_regions, n_samples)
        Mapping from ``(seg_idx, sample_idx)`` to CSC column index (or
        ``-1``).
    spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
        Input template spectra per spatial region.
    reg_row_indptr : ndarray of int, shape (n_regions + 1,)
        CSR index pointers mapping each region to its slice in ``reg_rows``
        and ``op_indptr``.
    reg_rows : ndarray of int, shape (total_active_rows,)
        Concatenated sorted global active-pixel indices per region.
    op_indptr : ndarray of int, shape (total_active_rows + 1,)
        CSR row pointers into ``op_indices`` and ``op_data``.
    op_indices : ndarray of int, shape (total_op_nnz,)
        Wavelength-bin column indices for every non-zero operator entry.
    op_data : ndarray of float, shape (total_op_nnz,)
        Operator weights mapping template wavelengths to active pixels.
    sivar : ndarray of float, shape (n_active,)
        Square-root inverse-variance vector across all active pixels.
    csc_col_offset : ndarray of int, shape (n_cols,)
        Starting write position in ``csc_data`` and ``csc_indices`` per
        column.
    csc_data : ndarray of float, shape (max_nnz,)
        Output CSC non-zero value buffer populated in place.
    csc_indices : ndarray of int, shape (max_nnz,)
        Output CSC row-index buffer populated in place.
    col_norm_sq : ndarray of float, shape (n_cols,)
        Accumulator for per-column squared L2 norms.
    weight_by_sivar : bool
        If ``True``, multiply projected pixel values by ``sivar``.
    """
    n_samples = keep_mask.shape[1]
    for idx in range(len(seg_chunk)):
        seg_idx = seg_chunk[idx]
        r_start = reg_row_indptr[seg_idx]
        r_end = reg_row_indptr[seg_idx + 1]
        n_act = r_end - r_start
        if n_act <= 0:
            continue

        for s in range(n_samples):
            if not keep_mask[seg_idx, s]:
                continue
            col_j = col_map[seg_idx, s]
            out_pos = csc_col_offset[col_j]
            spec_s = spectra[seg_idx, s]
            acc_norm_sq = 0.0

            for i in range(n_act):
                rp = r_start + i
                row_i = reg_rows[rp]
                p_start = op_indptr[rp]
                p_end = op_indptr[rp + 1]
                acc = 0.0
                for p in range(p_start, p_end):
                    acc += op_data[p] * spec_s[op_indices[p]]
                if weight_by_sivar:
                    acc *= sivar[row_i]
                csc_data[out_pos + i] = acc
                csc_indices[out_pos + i] = row_i
                acc_norm_sq += float(acc) * float(acc)

            col_norm_sq[col_j] += acc_norm_sq


@jit(nopython=True, fastmath=True, nogil=True, cache=True)
def _project_csr_to_dense_chunk(
    seg_chunk: NDArray[np.int64],
    n_samples: int,
    spectra: NDArray[np.floating],
    reg_row_indptr: NDArray[np.int64],
    reg_rows: NDArray[np.int32],
    op_indptr: NDArray[np.int64],
    op_indices: NDArray[np.int32],
    op_data: NDArray[np.floating],
    out: NDArray[np.floating],
    full_clear: bool,
) -> None:
    """
    Project region templates through CSR operators into a dense buffer.

    Parameters
    ----------
    seg_chunk : ndarray of int, shape (n_chunk,)
        Region indices assigned to this worker chunk.
    n_samples : int
        Number of template draws per spatial region.
    spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
        Input template spectra per spatial region.
    reg_row_indptr : ndarray of int, shape (n_regions + 1,)
        CSR index pointers mapping each region to its slice in
        ``reg_rows``.
    reg_rows : ndarray of int, shape (total_active_rows,)
        Concatenated sorted global active-pixel indices per region.
    op_indptr : ndarray of int, shape (total_active_rows + 1,)
        CSR row pointers into ``op_indices`` and ``op_data``.
    op_indices : ndarray of int, shape (total_op_nnz,)
        Wavelength-bin column indices for every non-zero operator entry.
    op_data : ndarray of float, shape (total_op_nnz,)
        Operator weights mapping template wavelengths to active pixels.
    out : ndarray of float, shape (n_regions * n_samples, n_active)
        Dense output buffer populated in place.
    full_clear : bool
        If ``True``, zero all active columns in each region's rows prior to
        writing; otherwise overwrite only active region rows.
    """
    n_active = out.shape[1]
    for idx in range(len(seg_chunk)):
        seg_idx = seg_chunk[idx]
        row_base = seg_idx * n_samples
        r_start = reg_row_indptr[seg_idx]
        r_end = reg_row_indptr[seg_idx + 1]

        if full_clear:
            for s in range(n_samples):
                row = row_base + s
                for c in range(n_active):
                    out[row, c] = 0.0

        for s in range(n_samples):
            row = row_base + s
            spec_s = spectra[seg_idx, s]
            for rp in range(r_start, r_end):
                col_i = reg_rows[rp]
                p_start = op_indptr[rp]
                p_end = op_indptr[rp + 1]
                acc = 0.0
                for p in range(p_start, p_end):
                    acc += op_data[p] * spec_s[op_indices[p]]
                out[row, col_i] = acc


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
        Column indices to normalise.
    indptr : ndarray of int, shape (n_cols + 1,)
        CSC column index pointers.
    data : ndarray of float, shape (total_nnz,)
        CSC non-zero values modified in place.
    col_norms : ndarray of float, shape (n_cols,)
        Precomputed L2 norm of each column.
    """
    for idx in range(len(col_indices)):
        j = col_indices[idx]
        norm = col_norms[j]
        if norm > 0.0:
            inv_n = 1.0 / norm
            for pos in range(indptr[j], indptr[j + 1]):
                data[pos] *= inv_n


def _to_canonical_csc(
    mat_rows: NDArray[np.floating],
) -> tuple[sp.csc_matrix, NDArray[np.float64]]:
    """Convert a row-wise dense nuisance basis to a canonical CSC matrix."""
    norms = np.linalg.norm(mat_rows.astype(np.float64, copy=False), axis=1)
    csc = sp.csc_matrix(mat_rows.T, dtype=float_dtype)
    csc.sort_indices()
    csc.sum_duplicates()
    csc.indices = csc.indices.astype(np.int32, copy=False)
    csc.indptr = csc.indptr.astype(np.int32, copy=False)
    return csc, norms


def _compute_bin_edges(
    spec_wavs: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute contiguous ``(wav_lo, wav_hi)`` bin edges from bin centres."""
    n = len(spec_wavs)
    if n == 1:
        half = 10.0
        return spec_wavs - half, spec_wavs + half
    mids = 0.5 * (spec_wavs[:-1] + spec_wavs[1:])
    lo = np.empty(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.float64)
    lo[1:] = mids
    hi[:-1] = mids
    lo[0] = spec_wavs[0] - (mids[0] - spec_wavs[0])
    hi[-1] = spec_wavs[-1] + (spec_wavs[-1] - mids[-1])
    return lo, hi


def _to_yaml_compatible(obj: Any) -> Any:
    """Convert NumPy objects and mappings into YAML-safe primitives."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Mapping):
        return {k: _to_yaml_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_yaml_compatible(v) for v in obj]
    return obj


# =========================================================================
# RomanWFIBackendConfig & RomanWFIBeamBackend
# =========================================================================


@dataclass
class RomanWFIBackendConfig(ConfigSection):
    """
    Plugin-specific configuration schema for ``[backend.roman_wfi]``.

    Attributes
    ----------
    optmodel_path : str or None
        Path to the Roman GDPS or CRDS optical model YAML file.
    absflux_path : str or None
        Optional path to the Roman ABSFLUX ASDF sensitivity reference file.
    absflux_convention : str
        Sensitivity interpretation convention (``"auto"``, ``"crds"``, or
        ``"gdps"``).
    dispersion_engine : str
        Forward-dispersion operator builder (``"gdps"`` or
        ``"roman_disperser"``).
    orders : list of str
        Spectral orders included in the forward model (e.g. ``["1"]`` or
        ``["1", "0"]``).
    fcontam : float
        Exponential contamination down-weighting factor.
    bad_bits : int
        Data-quality bitmask rejected from ``fit_mask``.
    background_pedestal : float
        Additive pedestal applied during NNLS background fitting.
    oversample : int
        Spatial oversampling factor expected by ``roman_disperser``.
    impulse_tol : float
        Relative pruning threshold below which dispersed pixels are dropped
        from each region's sparse CSR operator.
    roman_disperser_data_dir : str or None
        Optional ``roman_disperser`` hydrated reference data directory.
    line_map_kwargs : dict[str, Any]
        Default projection settings passed to
        `RomanWFIBeamBackend.save_line_maps`.
    """

    optmodel_path: str | None = None
    absflux_path: str | None = None
    absflux_convention: str = "auto"
    dispersion_engine: str = "gdps"
    orders: list[str] = field(default_factory=lambda: ["1"])
    fcontam: float = 0.2
    bad_bits: int = 0xFFFFFFFF
    background_pedestal: float = 0.0
    oversample: int = 4
    impulse_tol: float = 1e-6
    roman_disperser_data_dir: str | None = None
    line_map_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.optmodel_path is not None:
            self.optmodel_path = validate_path_str(
                self.optmodel_path, "backend.roman_wfi.optmodel_path"
            )
        if self.absflux_path is not None:
            self.absflux_path = validate_path_str(
                self.absflux_path, "backend.roman_wfi.absflux_path"
            )
        self.absflux_convention = (
            validate_str(
                self.absflux_convention,
                "backend.roman_wfi.absflux_convention",
                allow_empty=False,
            )
            .strip()
            .lower()
        )
        if self.absflux_convention not in {"auto", "crds", "gdps"}:
            raise ValueError(
                "`backend.roman_wfi.absflux_convention` must be 'auto', 'crds', "
                f"or 'gdps', got {self.absflux_convention!r}."
            )

        self.dispersion_engine = (
            validate_str(
                self.dispersion_engine,
                "backend.roman_wfi.dispersion_engine",
                allow_empty=False,
            )
            .strip()
            .lower()
        )
        if self.dispersion_engine not in {"gdps", "roman_disperser"}:
            raise ValueError(
                "`backend.roman_wfi.dispersion_engine` must be 'gdps' or "
                f"'roman_disperser', got {self.dispersion_engine!r}."
            )

        if isinstance(self.orders, str) or not isinstance(self.orders, Sequence):
            raise ValueError(
                "`backend.roman_wfi.orders` must be a non-empty sequence of "
                "order names."
            )
        norm_orders = [_normalise_order(o) for o in self.orders]
        if not norm_orders:
            raise ValueError("`backend.roman_wfi.orders` must not be empty.")
        self.orders = norm_orders

        self.fcontam = validate_number(
            self.fcontam,
            "backend.roman_wfi.fcontam",
            min_value=0.0,
            as_float=True,
        )
        self.bad_bits = validate_int(
            self.bad_bits,
            "backend.roman_wfi.bad_bits",
            min_value=0,
        )
        self.background_pedestal = validate_number(
            self.background_pedestal,
            "backend.roman_wfi.background_pedestal",
            min_value=0.0,
            as_float=True,
        )
        self.oversample = validate_int(
            self.oversample,
            "backend.roman_wfi.oversample",
            min_value=1,
        )
        self.impulse_tol = validate_number(
            self.impulse_tol,
            "backend.roman_wfi.impulse_tol",
            min_value=0.0,
            as_float=True,
        )
        if self.roman_disperser_data_dir is not None:
            self.roman_disperser_data_dir = validate_path_str(
                self.roman_disperser_data_dir,
                "backend.roman_wfi.roman_disperser_data_dir",
            )
        self.line_map_kwargs = validate_mapping(
            self.line_map_kwargs, "backend.roman_wfi.line_map_kwargs"
        )


class RomanWFIBeamBackend(SpectralDataModel):
    """
    Roman WFI `SpectralDataModel` backed by raw rectangular SCA cutouts.

    Parameters
    ----------
    cutouts : PathLike or str or sequence of RomanRawCutout
        Either a path to a Roman HDF5 cutout archive written by
        `~wfss_tools.backends.roman_utils.save_roman_cutouts`, or a
        sequence of
        `~wfss_tools.backends.roman_utils.RomanRawCutout` objects.
    optical_model : RomanOpticalModel or PathLike or Mapping or None, optional
        Optical model instance, YAML path, or parsed dictionary. If
        ``None`` and ``cutouts`` is an archive path with an embedded model,
        loads the embedded model.
    sensitivity : RomanSensitivity or PathLike or Mapping or None, optional
        Spectral sensitivity table, ABSFLUX ASDF path, or serialised dict.
        If ``None``, uses an embedded table when available or unit
        count-rate sensitivity.
    absflux_convention : {'auto', 'crds', 'gdps'}, optional
        ABSFLUX calibration convention used when loading ``sensitivity``
        from an ASDF path, by default ``"auto"``.
    dispersion_engine : {'gdps', 'roman_disperser'}, optional
        Forward-dispersion operator engine, by default ``"gdps"``.
    orders : sequence of int or str, optional
        Spectral orders to include in the forward model, by default
        ``("1",)``.
    fcontam : float, optional
        Exponential contamination down-weighting factor, by default
        ``0.2``.
    bad_bits : int, optional
        Data-quality bitmask rejected from ``fit_mask``, by default
        ``0xFFFFFFFF``.
    background_pedestal : float, optional
        Additive pedestal applied during NNLS background fitting, by
        default ``0.0``.
    oversample : int, optional
        Spatial oversampling factor expected by ``roman_disperser``, by
        default ``4``.
    impulse_tol : float, optional
        Relative amplitude threshold below which dispersed pixels are
        pruned from each region's sparse CSR operator, by default ``1e-6``.
    flux_unit : float, optional
        Multiplicative scale converting input template spectra to
        ``erg/s/cm^2/A`` (or matching rate units), by default ``1.0``.
    roman_disperser_data_dir : PathLike or str or None, optional
        Optional directory containing hydrated ``roman_disperser`` caches,
        by default ``None``.
    line_map_kwargs : dict[str, Any] or None, optional
        Default projection settings for `save_line_maps`, by default
        ``None``.
    ra : float or None, optional
        Target Right Ascension in degrees (used when ``cutouts`` is a
        sequence).
    dec : float or None, optional
        Target Declination in degrees (used when ``cutouts`` is a
        sequence).
    direct_sci : ndarray of float or None, optional
        Optional direct-image reference cutout for intra-region flux
        weighting.
    direct_wcs : WCS or None, optional
        Optional celestial WCS matching ``direct_sci`` (and
        ``direct_seg``).
    direct_seg : ndarray of int or None, optional
        Optional segmentation map aligned to ``direct_wcs``.
    beam_path : PathLike or str or None, optional
        Optional source archive path recorded in HDF5 metadata.
    """

    backend_type: str = "roman_wfi"
    config_cls: type[ConfigSection] = RomanWFIBackendConfig

    def __init__(
        self,
        cutouts: PathLike | str | Sequence[RomanRawCutout],
        optical_model: RomanOpticalModel | PathLike | Mapping[str, Any] | None = None,
        sensitivity: RomanSensitivity | PathLike | Mapping[str, Any] | None = None,
        absflux_convention: str = "auto",
        dispersion_engine: str = "gdps",
        orders: Sequence[int | str] = ("1",),
        fcontam: float = 0.2,
        bad_bits: int = 0xFFFFFFFF,
        background_pedestal: float = 0.0,
        oversample: int = 4,
        impulse_tol: float = 1e-6,
        flux_unit: float = 1.0,
        roman_disperser_data_dir: PathLike | str | None = None,
        line_map_kwargs: dict[str, Any] | None = None,
        ra: float | None = None,
        dec: float | None = None,
        direct_sci: NDArray[np.floating] | None = None,
        direct_wcs: WCS | None = None,
        direct_seg: NDArray[np.integer] | None = None,
        beam_path: PathLike | str | None = None,
    ) -> None:
        self.absflux_convention = str(absflux_convention).strip().lower()
        self.dispersion_engine = str(dispersion_engine).strip().lower()
        if self.dispersion_engine not in {"gdps", "roman_disperser"}:
            raise ValueError(
                "`dispersion_engine` must be 'gdps' or 'roman_disperser', "
                f"got {dispersion_engine!r}."
            )

        self.orders: tuple[str, ...] = tuple(_normalise_order(o) for o in orders)
        if not self.orders:
            raise ValueError("`orders` must contain at least one spectral order.")

        self.fcontam = float(fcontam)
        self.bad_bits = int(bad_bits)
        self._background_pedestal = float(background_pedestal)
        self.oversample = int(oversample)
        self.impulse_tol = float(impulse_tol)
        self.flux_unit = float(flux_unit)
        self.roman_disperser_data_dir: Path | None = (
            Path(roman_disperser_data_dir)
            if roman_disperser_data_dir is not None
            else None
        )
        self.line_map_kwargs: dict[str, Any] = recursive_merge(
            DEFAULT_LINE_MAP_KWARGS, line_map_kwargs or {}
        )

        embedded: dict[str, Any] = {}
        if isinstance(cutouts, (str, PathLike)):
            self.beam_path: Path | None = (
                Path(beam_path) if beam_path is not None else Path(cutouts)
            )
            embedded = load_roman_cutouts(
                cutouts, fcontam=self.fcontam, bad_bits=self.bad_bits
            )
            self.cutouts: list[RomanRawCutout] = list(embedded["cutouts"])
            self._ra = float(embedded["ra"] if ra is None else ra)
            self._dec = float(embedded["dec"] if dec is None else dec)
        else:
            self.beam_path = Path(beam_path) if beam_path is not None else None
            self.cutouts = list(cutouts)
            for c in self.cutouts:
                c.refresh_weights(fcontam=self.fcontam, bad_bits=self.bad_bits)
            self._ra = float(ra) if ra is not None else 0.0
            self._dec = float(dec) if dec is not None else 0.0

        if not self.cutouts:
            raise ValueError("`RomanWFIBeamBackend` requires at least one cutout.")

        eff_model = (
            optical_model
            if optical_model is not None
            else embedded.get("optical_model")
        )
        if isinstance(eff_model, RomanOpticalModel):
            self.optical_model: RomanOpticalModel | None = eff_model
        elif isinstance(eff_model, (str, PathLike, Mapping)):
            self.optical_model = RomanOpticalModel(eff_model)
        elif eff_model is None:
            self.optical_model = None
        else:
            raise TypeError(
                f"Unsupported `optical_model` type: {type(eff_model).__name__}."
            )

        eff_sens = (
            sensitivity if sensitivity is not None else embedded.get("sensitivity")
        )
        if isinstance(eff_sens, RomanSensitivity):
            self.sensitivity: RomanSensitivity | None = eff_sens
        elif isinstance(eff_sens, (str, PathLike)):
            self.sensitivity = RomanSensitivity.from_asdf(
                eff_sens, convention=self.absflux_convention
            )
        elif isinstance(eff_sens, Mapping):
            self.sensitivity = RomanSensitivity.from_dict(eff_sens)
        elif eff_sens is None:
            self.sensitivity = None
        else:
            raise TypeError(
                f"Unsupported `sensitivity` type: {type(eff_sens).__name__}."
            )

        eff_dir_sci = (
            direct_sci if direct_sci is not None else embedded.get("direct_sci")
        )
        eff_dir_wcs = (
            direct_wcs if direct_wcs is not None else embedded.get("direct_wcs")
        )
        eff_dir_seg = (
            direct_seg if direct_seg is not None else embedded.get("direct_seg")
        )

        self.direct_sci: NDArray[np.floating] | None = (
            np.asarray(eff_dir_sci, dtype=float_dtype)
            if eff_dir_sci is not None
            else None
        )
        self.direct_wcs: WCS | None = eff_dir_wcs
        self.direct_seg: NDArray[np.integer] | None = None
        if eff_dir_seg is not None:
            seg_arr = np.asarray(eff_dir_seg)
            self.direct_seg = (
                seg_arr
                if np.issubdtype(seg_arr.dtype, np.integer)
                else seg_arr.astype(np.int64)
            )

        self.fit_bg: bool = True
        self.poly_order: int = 0
        self.n_bg_rows: int = 0

        self._sci_masked: NDArray[np.floating] | None = None
        self._ivar_masked: NDArray[np.floating] | None = None
        self._sivar_masked: NDArray[np.floating] | None = None
        self._weight_masked: NDArray[np.floating] | None = None
        self._beam_col_slices: list[tuple[int, int]] = []

        self._A_nuis_unweighted_csc: sp.csc_matrix | None = None
        self._nuis_unweighted_norms: NDArray[np.float64] | None = None
        self._A_nuis_weighted_csc: sp.csc_matrix | None = None
        self._nuis_weighted_norms: NDArray[np.float64] | None = None
        self._A_nuis_masked: NDArray[np.floating] | None = None
        self._fitted_nuisance_1d: NDArray[np.floating] | None = None

        # Precomputed packed CSR operators across all regions
        self._reg_row_indptr: NDArray[np.int64] = np.zeros(1, dtype=np.int64)
        self._reg_rows: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._op_indptr: NDArray[np.int64] = np.zeros(1, dtype=np.int64)
        self._op_indices: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._op_data: NDArray[np.floating] = np.empty(0, dtype=float_dtype)
        self._region_nnz: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._region_work: list[tuple[int, int]] = []

        self._thread_pool: ThreadPoolExecutor | None = None
        self._thread_pool_size: int = 0
        self._thread_buckets: list[NDArray[np.int64]] = []
        self._csc_data: NDArray[np.floating] | None = None
        self._csc_indices: NDArray[np.int32] | None = None
        self._last_out_key: tuple[int, tuple[int, ...], tuple[int, ...]] | None = None

    @classmethod
    def _resolve_optional_path(
        cls, raw_path: PathLike | str | None, root_dir: Path
    ) -> Path | None:
        """Resolve a path relative to ``root_dir`` if not absolute."""
        if raw_path is None or not str(raw_path).strip():
            return None
        p = Path(raw_path)
        return p if p.is_absolute() else (root_dir / p)

    @classmethod
    def _from_config(
        cls,
        config: WFSSConfig | Mapping[str, Any],
        beam_path: PathLike | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Construct a `RomanWFIBeamBackend` from a normalised configuration.

        Parameters
        ----------
        config : WFSSConfig or Mapping[str, Any]
            Normalised workflow configuration or raw mapping.
        beam_path : PathLike or None, optional
            Path to the Roman HDF5 cutout archive when ``cutouts`` is not
            supplied in ``kwargs``, by default ``None``.
        **kwargs : Any
            Optional constructor overrides.

        Returns
        -------
        Self
            Initialised `RomanWFIBeamBackend` instance.

        Raises
        ------
        FileNotFoundError
            If ``cutouts`` resolves to a missing file path.
        """
        cfg = load_config(config)
        roman_cfg = cfg.backend.plugin_config(cls.backend_type, cls.config_cls)
        root_dir = Path(cfg.paths.root_dir)

        cutouts = kwargs.pop("cutouts", beam_path)
        if cutouts is None or (
            isinstance(cutouts, (str, PathLike)) and not Path(cutouts).is_file()
        ):
            raise FileNotFoundError(f"Roman cutout archive does not exist: {cutouts}.")

        eff_opt = kwargs.pop(
            "optical_model",
            cls._resolve_optional_path(roman_cfg.optmodel_path, root_dir),
        )
        eff_abs = kwargs.pop(
            "sensitivity",
            cls._resolve_optional_path(roman_cfg.absflux_path, root_dir),
        )
        eff_rd_dir = kwargs.pop(
            "roman_disperser_data_dir",
            cls._resolve_optional_path(roman_cfg.roman_disperser_data_dir, root_dir),
        )
        eff_lm_kwargs = recursive_merge(
            roman_cfg.line_map_kwargs, kwargs.pop("line_map_kwargs", None) or {}
        )

        return cls(
            cutouts=cutouts,
            optical_model=eff_opt,
            sensitivity=eff_abs,
            absflux_convention=kwargs.pop(
                "absflux_convention", roman_cfg.absflux_convention
            ),
            dispersion_engine=kwargs.pop(
                "dispersion_engine", roman_cfg.dispersion_engine
            ),
            orders=kwargs.pop("orders", roman_cfg.orders),
            fcontam=kwargs.pop("fcontam", roman_cfg.fcontam),
            bad_bits=kwargs.pop("bad_bits", roman_cfg.bad_bits),
            background_pedestal=kwargs.pop(
                "background_pedestal", roman_cfg.background_pedestal
            ),
            oversample=kwargs.pop("oversample", roman_cfg.oversample),
            impulse_tol=kwargs.pop("impulse_tol", roman_cfg.impulse_tol),
            roman_disperser_data_dir=eff_rd_dir,
            line_map_kwargs=eff_lm_kwargs,
            beam_path=beam_path,
            **kwargs,
        )

    # ---------------------------------------------------------------------
    # Observed 1D vectors & metadata properties
    # ---------------------------------------------------------------------

    def _refresh_masked_vectors(self) -> None:
        """Flatten active science, inverse-variance, and weight vectors."""
        sci_parts: list[NDArray[np.floating]] = []
        ivar_parts: list[NDArray[np.floating]] = []
        wht_parts: list[NDArray[np.floating]] = []
        self._beam_col_slices = []
        offset = 0

        for cutout in self.cutouts:
            if cutout.fit_mask is None or cutout.ivar is None or cutout.weight is None:
                cutout.refresh_weights(fcontam=self.fcontam, bad_bits=self.bad_bits)
            mask = cutout.fit_mask
            n_fit = int(np.count_nonzero(mask))
            self._beam_col_slices.append((offset, offset + n_fit))
            offset += n_fit
            sci_parts.append(
                (cutout.sci - np.where(np.isfinite(cutout.contam), cutout.contam, 0.0))[
                    mask
                ]
            )
            ivar_parts.append(cutout.ivar[mask])
            wht_parts.append(cutout.weight[mask])

        self._sci_masked = np.ascontiguousarray(
            np.concatenate(sci_parts) if sci_parts else np.empty(0),
            dtype=float_dtype,
        )
        self._ivar_masked = np.ascontiguousarray(
            np.concatenate(ivar_parts) if ivar_parts else np.empty(0),
            dtype=float_dtype,
        )
        self._sivar_masked = np.ascontiguousarray(
            np.sqrt(np.maximum(self._ivar_masked, 0.0)),
            dtype=float_dtype,
        )
        self._weight_masked = np.ascontiguousarray(
            np.concatenate(wht_parts) if wht_parts else np.empty(0),
            dtype=float_dtype,
        )

    @property
    def sci(self) -> NDArray[np.floating]:
        """
        Flattened observed science values across active cutout pixels.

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
        Flattened inverse-variance array across active cutout pixels.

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
        Flattened square-root inverse-variance vector.

        Returns
        -------
        ndarray of float, shape (n_active,)
            Square-root inverse-variances for all active pixels.
        """
        if self._sivar_masked is None:
            self._refresh_masked_vectors()
        return self._sivar_masked

    @property
    def weight(self) -> NDArray[np.floating]:
        """
        Flattened contamination-aware pixel weights.

        Returns
        -------
        ndarray of float, shape (n_active,)
            Weights for all active pixels.
        """
        if self._weight_masked is None:
            self._refresh_masked_vectors()
        return self._weight_masked

    @property
    def dof(self) -> int:
        """
        Return degrees of freedom prior to subtracting active templates.

        Returns
        -------
        int
            Number of unmasked active pixels.
        """
        return int(self.n_active)

    @property
    def ra(self) -> float:
        """
        Target Right Ascension in degrees.

        Returns
        -------
        float
            Target Right Ascension.
        """
        return self._ra

    @property
    def dec(self) -> float:
        """
        Target Declination in degrees.

        Returns
        -------
        float
            Target Declination.
        """
        return self._dec

    @property
    def supports_sparse(self) -> bool:
        """
        Whether this backend implements `build_weighted_csc`.

        Returns
        -------
        bool
            Always ``True`` for `RomanWFIBeamBackend`.
        """
        return True

    @property
    def active_region_mask(self) -> NDArray[np.bool_]:
        """
        Boolean mask of spatial regions with non-zero dispersed footprint.

        Returns
        -------
        ndarray of bool, shape (n_regions,)
            Mask indicating active regions.
        """
        return self._region_nnz > 0

    @property
    def background_pedestal(self) -> float:
        """
        Additive pedestal applied during NNLS background fitting.

        Returns
        -------
        float
            Background pedestal scalar.
        """
        return self._background_pedestal

    @property
    def wavelength_intervals(self) -> list[tuple[float, float]] | None:
        """
        Observed-frame wavelength intervals covered in Angstroms.

        Returns
        -------
        list of tuple of float or None
            Merged ``(lam_min, lam_max)`` intervals in Angstroms, or
            ``None`` if no optical model is attached.
        """
        if self.optical_model is None:
            return None

        om_lo = self.optical_model.wavelength_min
        om_hi = self.optical_model.wavelength_max
        raw_intervals: list[tuple[float, float]] = []

        for cutout in self.cutouts:
            lo, hi = om_lo, om_hi
            if self.sensitivity is not None and cutout.sca in self.sensitivity.curves:
                sr = self.sensitivity.wavelength_range(cutout.sca)
                if sr is None:
                    continue
                lo = max(lo, sr[0])
                hi = min(hi, sr[1])
            if hi > lo:
                raw_intervals.append((float(lo), float(hi)))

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
        Compute the default 2x-oversampled observed-frame wavelength grid.

        Returns
        -------
        ndarray of float
            Uniform observed-frame wavelength grid in Angstroms.
        """
        elem = self.cutouts[0].element
        if self.optical_model is None:
            if elem == "P127":
                return np.arange(7500.0, 18000.0, 20.0, dtype=np.float64)
            return np.arange(10000.0, 19300.0, 5.5, dtype=np.float64)

        intervals = self.wavelength_intervals or [
            (self.optical_model.wavelength_min, self.optical_model.wavelength_max)
        ]
        lo = min(a for a, _ in intervals)
        hi = max(b for _, b in intervals)
        probe_wavs = np.linspace(lo, hi, 256)
        primary_order = self.orders[0]
        if primary_order not in self.optical_model.order_coeffs:
            primary_order = self.optical_model.orders[0]

        disp_rates: list[float] = []
        for cutout in self.cutouts:
            try:
                tx, ty = self.optical_model.trace_from_sky(
                    cutout.pointing,
                    cutout.sca,
                    self.ra,
                    self.dec,
                    probe_wavs,
                    order=primary_order,
                    trace_offset=cutout.offset_for_order(primary_order),
                )
            except ValueError:
                continue
            finite = np.isfinite(tx) & np.isfinite(ty)
            if np.count_nonzero(finite) > 2:
                ds = np.hypot(np.diff(tx[finite]), np.diff(ty[finite]))
                dl = np.diff(probe_wavs[finite])
                pos = ds > 0.0
                if np.any(pos):
                    disp_rates.append(float(np.median(dl[pos] / ds[pos])))

        default_disp = 40.0 if elem == "P127" else 11.0
        dlam_px = float(np.median(disp_rates)) if disp_rates else default_disp
        step = max(dlam_px / 2.0, 2.0)
        lo_pad = max(self.optical_model.wavelength_min, lo - 2.0 * step)
        hi_pad = min(self.optical_model.wavelength_max, hi + 2.0 * step)
        return np.arange(lo_pad, hi_pad + 0.5 * step, step, dtype=np.float64)

    @property
    def reference_wcs(self) -> WCS:
        """
        Reference astrometric WCS used to align ancillary direct imaging.

        Returns
        -------
        WCS
            Celestial WCS aligned to the direct reference stamp.

        Raises
        ------
        RuntimeError
            If no ``direct_wcs`` was provided on the backend.
        """
        if self.direct_wcs is None:
            raise RuntimeError(
                "No `direct_wcs` is configured on `RomanWFIBeamBackend`."
            )
        return self.direct_wcs

    @property
    def reference_shape(self) -> tuple[int, int]:
        """
        Reference ``(ny, nx)`` image shape matching `reference_wcs`.

        Returns
        -------
        tuple of int
            Reference image dimensions ``(ny, nx)``.

        Raises
        ------
        RuntimeError
            If neither ``direct_sci`` nor ``direct_seg`` is available.
        """
        if self.direct_sci is not None:
            return tuple(int(v) for v in self.direct_sci.shape)
        if self.direct_seg is not None:
            return tuple(int(v) for v in self.direct_seg.shape)
        raise RuntimeError(
            "No `direct_sci` or `direct_seg` is available to determine "
            "`reference_shape`."
        )

    @property
    def reference_seg_map(self) -> NDArray[np.integer] | None:
        """
        Optional 2D segmentation map aligned to `reference_wcs`.

        Returns
        -------
        ndarray of int or None
            Reference segmentation map, or ``None`` if unset.
        """
        return self.direct_seg

    # ---------------------------------------------------------------------
    # Fit preparation & dispersion operator precomputation
    # ---------------------------------------------------------------------

    def _build_nuisance_basis(
        self, fit_background: bool, poly_order: int
    ) -> tuple[NDArray[np.floating], int]:
        """
        Build per-cutout constant background and dispersion-axis poly rows.
        """
        n_active = self.n_active
        rows: list[NDArray[np.floating]] = []
        n_bg = 0

        if fit_background:
            for col_start, col_end in self._beam_col_slices:
                bg_row = np.zeros(n_active, dtype=float_dtype)
                bg_row[col_start:col_end] = 1.0
                rows.append(bg_row)
            n_bg = len(self.cutouts)

        start_order = 1 if fit_background else 0
        for order in range(start_order, poly_order + 1):
            for cutout, (col_start, col_end) in zip(
                self.cutouts, self._beam_col_slices
            ):
                ny = cutout.shape[0]
                y_norm = np.broadcast_to(
                    np.linspace(-1.0, 1.0, ny, dtype=float_dtype)[:, np.newaxis],
                    cutout.shape,
                )
                poly_row = np.zeros(n_active, dtype=float_dtype)
                poly_row[col_start:col_end] = (y_norm[cutout.fit_mask]) ** order
                rows.append(poly_row)

        if not rows:
            return np.zeros((0, n_active), dtype=float_dtype), 0
        return np.ascontiguousarray(np.vstack(rows), dtype=float_dtype), n_bg

    def _align_direct_to_seg(
        self,
        seg_map: NDArray[np.integer],
        seg_wcs: WCS,
    ) -> NDArray[np.float64] | None:
        """Align `direct_sci` onto `(seg_wcs, seg_map.shape)` if present."""
        if self.direct_sci is None:
            return None
        if self.direct_wcs is None or self.direct_sci.shape == seg_map.shape:
            if self.direct_wcs is None:
                return np.asarray(self.direct_sci, dtype=np.float64)
            # Check WCS pixel consistency before skipping reprojection
            h0, w0 = seg_map.shape
            pts_x = np.array([0.0, w0 - 1.0, w0 * 0.5])
            pts_y = np.array([0.0, h0 - 1.0, h0 * 0.5])
            r0, d0 = seg_wcs.pixel_to_world_values(pts_x, pts_y)
            x1, y1 = self.direct_wcs.world_to_pixel_values(r0, d0)
            if np.allclose(x1, pts_x, atol=1e-3) and np.allclose(y1, pts_y, atol=1e-3):
                return np.asarray(self.direct_sci, dtype=np.float64)

        reprojected = reproject_interp(
            (self.direct_sci, self.direct_wcs),
            seg_wcs,
            seg_map.shape,
            return_footprint=False,
            order=1,
        )
        reprojected = np.asarray(reprojected, dtype=np.float64)
        reprojected[~np.isfinite(reprojected)] = 0.0
        return reprojected

    def _region_pixel_lists(
        self,
        seg_map: NDArray[np.integer],
        seg_wcs: WCS,
        seg_ids: NDArray[np.integer],
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
        """Extract ``(ra, dec, norm_flux)`` arrays for each spatial region."""
        direct_aligned = self._align_direct_to_seg(seg_map, seg_wcs)
        regions: list[
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ] = []

        for seg_id in seg_ids:
            j_idx, i_idx = np.where(seg_map == seg_id)
            if len(j_idx) == 0:
                empty = np.empty(0, dtype=np.float64)
                regions.append((empty, empty, empty))
                continue

            if direct_aligned is not None:
                fluxes = np.maximum(direct_aligned[j_idx, i_idx], 0.0)
                keep = fluxes > 0.0
                if not np.any(keep):
                    fluxes = np.ones(len(j_idx), dtype=np.float64)
                else:
                    j_idx = j_idx[keep]
                    i_idx = i_idx[keep]
                    fluxes = fluxes[keep]
            else:
                fluxes = np.ones(len(j_idx), dtype=np.float64)

            total = float(np.sum(fluxes))
            if total > 0.0:
                fluxes = fluxes / total
            ra_p, dec_p = seg_wcs.pixel_to_world_values(i_idx, j_idx)
            regions.append(
                (
                    np.asarray(ra_p, dtype=np.float64),
                    np.asarray(dec_p, dtype=np.float64),
                    np.asarray(fluxes, dtype=np.float64),
                )
            )
        return regions

    def _pack_csr_operators(
        self,
        n_regions: int,
        region_row_chunks: list[list[NDArray[np.int32]]],
        region_op_chunks: list[list[sp.csr_matrix]],
    ) -> None:
        """
        Pack per-region CSR operator blocks into contiguous Numba arrays.
        """
        self._reg_row_indptr = np.zeros(n_regions + 1, dtype=np.int64)
        self._region_nnz = np.zeros(n_regions, dtype=np.int64)

        all_rows: list[NDArray[np.int32]] = []
        all_indptr: list[NDArray[np.int64]] = []
        all_indices: list[NDArray[np.int32]] = []
        all_data: list[NDArray[np.floating]] = []

        op_offset = 0
        for r in range(n_regions):
            if not region_row_chunks[r]:
                self._reg_row_indptr[r + 1] = self._reg_row_indptr[r]
                continue
            rows_r = np.concatenate(region_row_chunks[r]).astype(np.int32, copy=False)
            csr_r = sp.vstack(region_op_chunks[r], format="csr")
            csr_r.sort_indices()
            csr_r.sum_duplicates()

            n_r = len(rows_r)
            self._region_nnz[r] = n_r
            self._reg_row_indptr[r + 1] = self._reg_row_indptr[r] + n_r
            all_rows.append(rows_r)
            all_indptr.append(csr_r.indptr[:-1].astype(np.int64) + op_offset)
            op_offset += int(csr_r.nnz)
            all_indices.append(csr_r.indices.astype(np.int32, copy=False))
            all_data.append(np.asarray(csr_r.data, dtype=float_dtype))

        self._reg_rows = (
            np.ascontiguousarray(np.concatenate(all_rows), dtype=np.int32)
            if all_rows
            else np.empty(0, dtype=np.int32)
        )
        if all_indptr:
            indptr_full = np.concatenate(
                [*all_indptr, np.array([op_offset], dtype=np.int64)]
            )
            self._op_indptr = np.ascontiguousarray(indptr_full, dtype=np.int64)
            self._op_indices = np.ascontiguousarray(
                np.concatenate(all_indices), dtype=np.int32
            )
            self._op_data = np.ascontiguousarray(
                np.concatenate(all_data), dtype=float_dtype
            )
        else:
            self._op_indptr = np.zeros(1, dtype=np.int64)
            self._op_indices = np.empty(0, dtype=np.int32)
            self._op_data = np.empty(0, dtype=float_dtype)

        region_op_nnz = [
            int(
                self._op_indptr[self._reg_row_indptr[r + 1]]
                - self._op_indptr[self._reg_row_indptr[r]]
            )
            for r in range(n_regions)
        ]
        self._region_work = sorted(
            [(region_op_nnz[r], r) for r in range(n_regions)],
            reverse=True,
        )
        self._thread_buckets = []

    def _precompute_operators_gdps(
        self,
        spec_wavs: NDArray[np.float64],
        regions: list[
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ],
    ) -> None:
        """
        Build pruned sparse CSR dispersion operators via `RomanOpticalModel`.
        """
        if self.optical_model is None:
            raise ValueError(
                "`optical_model` is required when `dispersion_engine='gdps'`."
            )

        n_wavs = len(spec_wavs)
        n_regions = len(regions)
        wav_lo, wav_hi = _compute_bin_edges(spec_wavs)
        dlam = wav_hi - wav_lo

        # Choose sub-sampling count per wavelength bin so steps <= ~0.4 detector px
        max_px_step = 0.0
        probe_ord = self.orders[0]
        if probe_ord in self.optical_model.order_coeffs:
            for c in self.cutouts:
                tx_c, ty_c = self.optical_model.trace_from_sky(
                    c.pointing,
                    c.sca,
                    self.ra,
                    self.dec,
                    spec_wavs,
                    order=probe_ord,
                    trace_offset=c.offset_for_order(probe_ord),
                )
                fin = np.isfinite(tx_c) & np.isfinite(ty_c)
                if np.count_nonzero(fin) > 1:
                    step_px = np.hypot(np.diff(tx_c[fin]), np.diff(ty_c[fin]))
                    max_px_step = max(max_px_step, float(np.max(step_px)))
        n_sub = (
            int(np.clip(np.ceil(max_px_step / 0.4), 1, 32)) if max_px_step > 0 else 2
        )

        sub_offsets = (np.arange(n_sub, dtype=np.float64) + 0.5) / n_sub
        sub_wavs = (wav_lo[:, np.newaxis] + dlam[:, np.newaxis] * sub_offsets).ravel()
        sub_dlam = np.repeat(dlam / n_sub, n_sub)

        region_row_chunks: list[list[NDArray[np.int32]]] = [
            [] for _ in range(n_regions)
        ]
        region_op_chunks: list[list[sp.csr_matrix]] = [[] for _ in range(n_regions)]

        for c, (col_start, col_end) in zip(self.cutouts, self._beam_col_slices):
            ny, nx = c.shape
            n_fit = col_end - col_start
            if n_fit == 0:
                continue

            pix_to_col = np.full((ny, nx), -1, dtype=np.int32)
            pix_to_col[c.fit_mask] = np.arange(n_fit, dtype=np.int32)
            seen = np.zeros(n_fit, dtype=np.bool_)
            col_to_touched = np.full(n_fit, -1, dtype=np.int32)

            if self.sensitivity is not None:
                sub_weights = (
                    self.sensitivity.response(c.sca, sub_wavs, bin_width=sub_dlam)
                    * self.flux_unit
                )
            else:
                sub_weights = sub_dlam * self.flux_unit

            for seg_idx, (ra_p, dec_p, flux_p) in enumerate(regions):
                if len(ra_p) == 0:
                    continue

                order_traces: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
                touched_parts: list[NDArray[np.int32]] = []
                for ord_key in self.orders:
                    if ord_key not in self.optical_model.order_coeffs:
                        continue
                    tx, ty = self.optical_model.trace_from_sky(
                        c.pointing,
                        c.sca,
                        ra_p,
                        dec_p,
                        sub_wavs,
                        order=ord_key,
                        trace_offset=c.offset_for_order(ord_key),
                        bounds_mode="mask",
                    )
                    order_traces.append((tx, ty))
                    touched_parts.append(
                        _collect_gdps_touched_pixels(
                            tx, ty, pix_to_col, c.x0, c.y0, ny, nx, seen
                        )
                    )

                if not touched_parts:
                    continue
                touched_local = np.unique(np.concatenate(touched_parts))
                if len(touched_local) == 0:
                    continue

                n_touched = len(touched_local)
                col_to_touched[touched_local] = np.arange(n_touched, dtype=np.int32)
                dense_op = np.zeros((n_touched, n_wavs), dtype=np.float64)

                for tx, ty in order_traces:
                    _deposit_gdps_region_dense(
                        tx,
                        ty,
                        flux_p,
                        sub_weights,
                        n_wavs,
                        n_sub,
                        pix_to_col,
                        col_to_touched,
                        c.x0,
                        c.y0,
                        ny,
                        nx,
                        dense_op,
                    )

                col_to_touched[touched_local] = -1

                row_peak = np.max(np.abs(dense_op), axis=1)
                global_peak = float(np.max(row_peak)) if len(row_peak) else 0.0
                if global_peak <= 0.0:
                    continue

                keep_mask = row_peak > self.impulse_tol * global_peak
                if not np.any(keep_mask):
                    continue

                kept_local = touched_local[keep_mask]
                kept_dense = dense_op[keep_mask, :]
                if self.impulse_tol > 0.0:
                    thresh = self.impulse_tol * global_peak
                    kept_dense[np.abs(kept_dense) <= thresh] = 0.0

                csr_block = sp.csr_matrix(kept_dense, dtype=float_dtype)
                region_row_chunks[seg_idx].append(
                    (col_start + kept_local).astype(np.int32)
                )
                region_op_chunks[seg_idx].append(csr_block)

        self._pack_csr_operators(n_regions, region_row_chunks, region_op_chunks)

    def _build_region_stamp_oversampled(
        self,
        seg_map: NDArray[np.integer],
        seg_wcs: WCS,
        seg_id: int,
        fluxes: NDArray[np.float64],
    ) -> tuple[NDArray[np.float32], float, float] | None:
        """
        Build an oversampled stamp and sky centroid for one region.
        """
        mask = seg_map == seg_id
        if not np.any(mask):
            return None
        j_idx, i_idx = np.where(mask)
        if len(j_idx) != len(fluxes):
            # Re-read aligned direct flux if filtered
            direct_aligned = self._align_direct_to_seg(seg_map, seg_wcs)
            weights = (
                np.maximum(direct_aligned[j_idx, i_idx], 0.0)
                if direct_aligned is not None
                else np.ones(len(j_idx), dtype=np.float64)
            )
        else:
            weights = fluxes.copy()

        total = float(np.sum(weights))
        if total <= 0.0:
            weights = np.ones(len(j_idx), dtype=np.float64) / len(j_idx)
        else:
            weights = weights / total

        yc = float(np.sum(j_idx * weights))
        xc = float(np.sum(i_idx * weights))
        ra_c, dec_c = seg_wcs.pixel_to_world_values(xc, yc)

        stamp_native = np.zeros(seg_map.shape, dtype=np.float32)
        stamp_native[j_idx, i_idx] = weights.astype(np.float32)

        osamp = self.oversample
        if osamp > 1:
            stamp_os = np.repeat(np.repeat(stamp_native, osamp, axis=0), osamp, axis=1)
            stamp_os /= float(osamp * osamp)
        else:
            stamp_os = stamp_native
        return stamp_os, float(ra_c), float(dec_c)

    def _load_roman_disperser_optical_model(
        self,
        rd_om: Any,
        rd_paths: Any,
        rd_elem: Any,
    ) -> Any:
        """Load the GDPS optical model for ``roman_disperser``."""
        if self.optical_model is not None:
            if self.optical_model._legacy:
                raise ValueError(
                    "`dispersion_engine='roman_disperser'` requires a GDPS-format "
                    "optical model (not a legacy ctx0001 model)."
                )
            if (
                self.optical_model.source_path is not None
                and self.optical_model.source_path.is_file()
            ):
                return rd_om.RomanOpticalModel(str(self.optical_model.source_path))

            import yaml

            payload = _to_yaml_compatible(self.optical_model.to_dict())
            with tempfile.TemporaryDirectory() as tmp_dir:
                yaml_path = Path(tmp_dir) / "gdps_optical_model.yaml"
                with open(yaml_path, "w", encoding="utf-8") as fh:
                    yaml.safe_dump(payload, fh, sort_keys=False)
                return rd_om.RomanOpticalModel(str(yaml_path))

        om_path = str(rd_paths.optical_model_path(element=rd_elem))
        return rd_om.RomanOpticalModel(om_path)

    def _extract_roman_disperser_operator(
        self,
        cutout: RomanRawCutout,
        stamp_os: NDArray[np.float32],
        ra_cen: float,
        dec_cen: float,
        spec_wavs: NDArray[np.float64],
    ) -> NDArray[np.floating]:
        """
        Evaluate a linear dispersion matrix via ``roman_disperser`` and JAX.

        This method is isolated as a clean integration boundary so it can
        be updated independently as ``roman_disperser`` evolves.
        """
        try:
            import jax
            import jax.numpy as jnp
            from roman_disperser import elements as rd_elements
            from roman_disperser import linear_operator as rd_linop
            from roman_disperser import optical_model as rd_om
            from roman_disperser import optical_model_jax as rd_omj
            from roman_disperser import paths as rd_paths
            from roman_disperser import psf_model as rd_psf
        except ImportError as exc:
            raise ImportError(
                "`dispersion_engine='roman_disperser'` requires `jax` and "
                "`roman_disperser` to be installed."
            ) from exc

        elem_name = "grism" if cutout.element == "G150" else "prism"
        rd_elem = rd_elements.get_element(elem_name)
        rd_model = self._load_roman_disperser_optical_model(rd_om, rd_paths, rd_elem)

        cache_dir = (
            str(self.roman_disperser_data_dir)
            if self.roman_disperser_data_dir is not None
            else str(rd_paths.psf_cache_dir())
        )

        wav_lo, wav_hi = _compute_bin_edges(spec_wavs)
        dlam = wav_hi - wav_lo
        spec_wavs_um = (spec_wavs * 1e-4).astype(np.float32)

        p_ra, p_dec, p_pa, _ = cutout.pointing.wfi_cen_frame()
        order_setups: dict[str, Any] = {}
        gal_xy_list: list[tuple[float, float]] = []

        for ord_key in self.orders:
            opt_pay = rd_omj.make_sca_payload(rd_model, sca=cutout.sca, order=ord_key)
            psf_pay = rd_psf.get_or_make_psf_payload(
                detector=cutout.detector,
                order=ord_key,
                element=rd_elem,
                cache_dir=cache_dir,
            )
            if self.sensitivity is not None:
                sens_arr = (
                    self.sensitivity.response(cutout.sca, spec_wavs, bin_width=1.0)
                    * self.flux_unit
                ).astype(np.float32)
            else:
                sens_arr = np.full(len(spec_wavs), self.flux_unit, dtype=np.float32)

            order_setups[ord_key] = rd_linop.make_order_setup(
                psf_pay, opt_pay, sens_arr, spec_wavs_um, rebin=1
            )
            if not gal_xy_list:
                x1, y1 = rd_omj.get_sca_pos_f64(
                    np.array([ra_cen]),
                    np.array([dec_cen]),
                    payload=opt_pay,
                    pointing_ra=p_ra,
                    pointing_dec=p_dec,
                    pointing_pa=p_pa,
                    focal_pa=0.0,
                )
                dx, dy = cutout.offset_for_order(ord_key)
                gal_xy_list.append((float(x1[0] + dx), float(y1[0] + dy)))

        scene = rd_linop.SceneOperator(
            orders=order_setups,
            wavelengths=spec_wavs_um,
            dlam_angstroms=float(np.median(dlam)),
            galaxy_xy=np.asarray(gal_xy_list, dtype=np.float32),
            galaxy_images=stamp_os[np.newaxis, :, :],
            window=cutout.window,
            flux_unit=1.0,
        )

        n_wavs = len(spec_wavs)
        n_fit = int(np.count_nonzero(cutout.fit_mask))
        D_active = np.zeros((n_fit, n_wavs), dtype=float_dtype)
        fit_mask = cutout.fit_mask
        batched_fwd = jax.jit(jax.vmap(scene.forward, in_axes=0))

        chunk_size = 64
        for w0 in range(0, n_wavs, chunk_size):
            w1 = min(w0 + chunk_size, n_wavs)
            impulses = np.zeros((w1 - w0, 1, n_wavs), dtype=np.float32)
            impulses[np.arange(w1 - w0), 0, np.arange(w0, w1)] = 1.0
            disp_chunk = np.asarray(batched_fwd(jnp.asarray(impulses)))
            D_active[:, w0:w1] = disp_chunk[:, fit_mask].T.astype(float_dtype)

        return D_active

    def _precompute_operators_roman_disperser(
        self,
        spec_wavs: NDArray[np.float64],
        seg_map: NDArray[np.integer],
        seg_wcs: WCS,
        seg_ids: NDArray[np.integer],
        regions: list[
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ],
    ) -> None:
        """Build pruned sparse CSR operators using ``roman_disperser``."""
        n_regions = len(seg_ids)
        region_row_chunks: list[list[NDArray[np.int32]]] = [
            [] for _ in range(n_regions)
        ]
        region_op_chunks: list[list[sp.csr_matrix]] = [[] for _ in range(n_regions)]

        for seg_idx, (seg_id, (_, _, flux_p)) in enumerate(zip(seg_ids, regions)):
            if len(flux_p) == 0:
                continue
            built = self._build_region_stamp_oversampled(
                seg_map, seg_wcs, int(seg_id), flux_p
            )
            if built is None:
                continue
            stamp_os, ra_cen, dec_cen = built

            for c, (col_start, _) in zip(self.cutouts, self._beam_col_slices):
                D_active = self._extract_roman_disperser_operator(
                    c, stamp_os, ra_cen, dec_cen, spec_wavs
                )
                row_peak = np.max(np.abs(D_active), axis=1)
                global_peak = float(np.max(row_peak)) if len(row_peak) else 0.0
                if global_peak <= 0.0:
                    continue

                keep_local = np.flatnonzero(row_peak > self.impulse_tol * global_peak)
                if len(keep_local) == 0:
                    continue

                kept_dense = D_active[keep_local, :].copy()
                if self.impulse_tol > 0.0:
                    thresh = self.impulse_tol * global_peak
                    kept_dense[np.abs(kept_dense) <= thresh] = 0.0

                csr_block = sp.csr_matrix(kept_dense, dtype=float_dtype)
                region_row_chunks[seg_idx].append(
                    (col_start + keep_local).astype(np.int32)
                )
                region_op_chunks[seg_idx].append(csr_block)

        self._pack_csr_operators(n_regions, region_row_chunks, region_op_chunks)

    def prepare_fit(
        self,
        spec_wavs: NDArray[np.floating],
        seg_map: NDArray[np.integer],
        seg_wcs: WCS,
        seg_ids: NDArray[np.integer],
        fit_background: bool = True,
        poly_order: int = 0,
        run_qc: bool = True,
        **kwargs: Any,
    ) -> tuple[NDArray[np.floating], int]:
        """
        Prepare nuisance basis rows and sparse dispersion operators.

        Parameters
        ----------
        spec_wavs : ndarray of float, shape (n_wavs,)
            Observed-frame template wavelength grid in Angstroms.
        seg_map : ndarray of int, shape (ny, nx)
            2D integer segmentation map defining spatial regions.
        seg_wcs : WCS
            Astropy WCS matching ``seg_map``.
        seg_ids : ndarray of int, shape (n_regions,)
            Ordered 1D array of spatial region IDs.
        fit_background : bool, optional
            Include per-cutout constant background rows, by default
            ``True``.
        poly_order : int, optional
            Polynomial continuum nuisance order, by default ``0``.
        run_qc : bool, optional
            Compatibility flag (unused), by default ``True``.
        **kwargs : Any
            Additional compatibility keyword arguments.

        Returns
        -------
        a_nuis_masked : ndarray of float, shape (n_nuisance, n_active)
            Masked background and polynomial nuisance basis rows.
        n_bg_rows : int
            Number of leading rows corresponding to per-cutout backgrounds.
        """
        del run_qc, kwargs
        self.close()
        self.fit_bg = bool(fit_background)
        self.poly_order = int(poly_order)

        self._refresh_masked_vectors()
        a_nuis_masked, self.n_bg_rows = self._build_nuisance_basis(
            fit_background=self.fit_bg, poly_order=self.poly_order
        )
        self._A_nuis_masked = a_nuis_masked
        self._fitted_nuisance_1d = None

        self._A_nuis_unweighted_csc, self._nuis_unweighted_norms = _to_canonical_csc(
            a_nuis_masked
        )
        self._A_nuis_weighted_csc, self._nuis_weighted_norms = _to_canonical_csc(
            a_nuis_masked * self.sivar[np.newaxis, :]
        )

        wav_arr = np.asarray(spec_wavs, dtype=np.float64)
        ids_arr = np.asarray(seg_ids, dtype=np.int64)
        regions = self._region_pixel_lists(seg_map, seg_wcs, ids_arr)

        if self.dispersion_engine == "gdps":
            self._precompute_operators_gdps(wav_arr, regions)
        else:
            self._precompute_operators_roman_disperser(
                wav_arr, seg_map, seg_wcs, ids_arr, regions
            )

        return a_nuis_masked, self.n_bg_rows

    # ---------------------------------------------------------------------
    # Thread-pool management, sparse CSC, and dense forward projection
    # ---------------------------------------------------------------------

    def _ensure_thread_pool(self, cpu_count: int) -> None:
        """
        Initialise or resize the persistent thread pool and region buckets.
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

        Parameters
        ----------
        model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
            Template spectra per spatial region.
        keep_mask : ndarray of bool or None, optional
            Boolean mask specifying which templates to disperse, by default
            ``None``.
        cpu_count : int, optional
            Worker thread count (``< 0`` resolves via system affinity), by
            default ``1``.
        weight_by_sivar : bool, optional
            Multiply entries by ``self.sivar``, by default ``True``.
        normalise_cols : bool, optional
            L2-normalise columns to unit norm, by default ``True``.
        include_nuisance : bool, optional
            Prepend nuisance columns ahead of templates, by default
            ``True``.

        Returns
        -------
        X_csc : scipy.sparse.csc_matrix, shape (n_active, n_ok)
            Canonical CSC design matrix.
        col_norms : ndarray of float, shape (n_ok,)
            Pre-normalisation L2 column norms.
        full_ok_mask : ndarray of bool, shape (n_total_cols,)
            Boolean mask mapping kept columns back to total columns.
        """
        cpu_count = resolve_n_cores(cpu_count)
        spectra = np.ascontiguousarray(model_spectra, dtype=float_dtype)
        n_regions, n_samples, _ = spectra.shape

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

        col_map = np.full((n_regions, n_samples), -1, dtype=np.int32)
        kept_r, kept_s = np.nonzero(eff_keep)
        n_tmpl_ok = len(kept_r)
        n_cols = n_nuis + n_tmpl_ok
        col_map[kept_r, kept_s] = np.arange(n_nuis, n_cols, dtype=np.int32)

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

        if self._csc_data is None or len(self._csc_data) < total_nnz:
            self._csc_data = np.empty(total_nnz, dtype=float_dtype)
            self._csc_indices = np.empty(total_nnz, dtype=np.int32)

        csc_data = self._csc_data
        csc_indices = self._csc_indices

        if n_nuis > 0:
            nuis_nnz = int(indptr[n_nuis])
            csc_data[:nuis_nnz] = nuis_csc.data
            csc_indices[:nuis_nnz] = nuis_csc.indices

        col_norm_sq = np.zeros(n_cols, dtype=np.float64)
        if n_nuis > 0:
            col_norm_sq[:n_nuis] = nuis_norms**2

        if n_tmpl_ok > 0:
            col_offsets = indptr64[:-1]
            sivar = self.sivar

            def _run_bucket(seg_chunk: NDArray[np.int64]) -> None:
                _project_csr_to_csc_chunk(
                    seg_chunk,
                    eff_keep,
                    col_map,
                    spectra,
                    self._reg_row_indptr,
                    self._reg_rows,
                    self._op_indptr,
                    self._op_indices,
                    self._op_data,
                    sivar,
                    col_offsets,
                    csc_data,
                    csc_indices,
                    col_norm_sq,
                    weight_by_sivar,
                )

            if cpu_count <= 1:
                _run_bucket(np.arange(n_regions, dtype=np.int64))
            else:
                self._ensure_thread_pool(cpu_count)
                futs = [
                    self._thread_pool.submit(_run_bucket, ch)
                    for ch in self._thread_buckets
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

        nonzero_cols = col_norms > 0.0
        if not np.all(nonzero_cols):
            X_csc = X_csc[:, nonzero_cols]
            X_csc.indices = X_csc.indices.astype(np.int32, copy=False)
            X_csc.indptr = X_csc.indptr.astype(np.int32, copy=False)
            col_norms = col_norms[nonzero_cols]
            ok_indices = np.flatnonzero(full_ok_mask)
            full_ok_mask[ok_indices[~nonzero_cols]] = False

        return X_csc, col_norms, full_ok_mask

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
            Pre-allocated dense output buffer populated in place.
        cpu_count : int, optional
            Worker thread count, by default ``1``.

        Raises
        ------
        ValueError
            If ``out.shape`` does not match
            ``(n_regions * n_samples, n_active)``.
        """
        cpu_count = resolve_n_cores(cpu_count)
        spectra = np.ascontiguousarray(model_spectra, dtype=float_dtype)
        n_regions, n_samples, _ = spectra.shape
        expected_out = (n_regions * n_samples, self.n_active)
        if out.shape != expected_out:
            raise ValueError(f"`out` shape {out.shape} != expected {expected_out}.")

        out_arr = out.view(np.ndarray)
        out_key = (out_arr.ctypes.data, out_arr.shape, out_arr.strides)
        full_clear = out_key != self._last_out_key
        self._last_out_key = out_key

        def _run_dense(seg_chunk: NDArray[np.int64]) -> None:
            _project_csr_to_dense_chunk(
                seg_chunk,
                n_samples,
                spectra,
                self._reg_row_indptr,
                self._reg_rows,
                self._op_indptr,
                self._op_indices,
                self._op_data,
                out_arr,
                full_clear,
            )

        if cpu_count <= 1:
            _run_dense(np.arange(n_regions, dtype=np.int64))
            return

        self._ensure_thread_pool(cpu_count)
        futs = [self._thread_pool.submit(_run_dense, ch) for ch in self._thread_buckets]
        for fut in futs:
            fut.result()

    def apply_nuisance_coeffs(self, nuisance_coeffs: NDArray[np.floating]) -> None:
        """
        Store fitted background offsets and nuisance vector on the backend.

        Parameters
        ----------
        nuisance_coeffs : ndarray of float, shape (n_nuisance,)
            Fitted coefficients corresponding to the rows of ``A_nuisance``.
        """
        coeffs = np.asarray(nuisance_coeffs, dtype=float_dtype)
        if self.fit_bg and self.n_bg_rows > 0:
            for ib in range(min(self.n_bg_rows, len(coeffs))):
                self.cutouts[ib].background = float(coeffs[ib])
        if (
            self._A_nuis_masked is not None
            and len(coeffs) == self._A_nuis_masked.shape[0]
            and len(coeffs) > 0
        ):
            self._fitted_nuisance_1d = np.asarray(
                np.dot(coeffs, self._A_nuis_masked), dtype=float_dtype
            )
        else:
            self._fitted_nuisance_1d = None

    # ---------------------------------------------------------------------
    # HDF5 serialisation and loading
    # ---------------------------------------------------------------------

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise the Roman cutouts, calibration, and settings to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group populated with datasets and attributes.
        """
        group.attrs["backend_type"] = self.backend_type
        group.attrs["ra"] = float(self._ra)
        group.attrs["dec"] = float(self._dec)
        group.attrs["absflux_convention"] = self.absflux_convention
        group.attrs["dispersion_engine"] = self.dispersion_engine
        group.attrs["orders_json"] = dumps_numpy_json(list(self.orders))
        group.attrs["fcontam"] = float(self.fcontam)
        group.attrs["bad_bits"] = int(self.bad_bits)
        group.attrs["background_pedestal"] = float(self._background_pedestal)
        group.attrs["oversample"] = int(self.oversample)
        group.attrs["impulse_tol"] = float(self.impulse_tol)
        group.attrs["flux_unit"] = float(self.flux_unit)
        group.attrs["fit_background"] = bool(self.fit_bg)
        group.attrs["poly_order"] = int(self.poly_order)
        group.attrs["line_map_kwargs_json"] = dumps_numpy_json(self.line_map_kwargs)
        if self.beam_path is not None:
            group.attrs["beam_path"] = str(self.beam_path)
        if self.roman_disperser_data_dir is not None:
            group.attrs["roman_disperser_data_dir"] = str(self.roman_disperser_data_dir)
        if self.optical_model is not None:
            group.attrs["optical_model_json"] = dumps_numpy_json(
                self.optical_model.to_dict()
            )
        if self.sensitivity is not None:
            group.attrs["sensitivity_json"] = dumps_numpy_json(
                self.sensitivity.to_dict()
            )

        grp_cut = group.create_group("cutouts")
        for idx, cutout in enumerate(self.cutouts):
            write_roman_cutout_group(grp_cut.create_group(f"{idx:04d}"), cutout)

        if self.direct_sci is not None:
            group.create_dataset("direct_sci", data=self.direct_sci, compression="gzip")
        if self.direct_wcs is not None:
            group.attrs["direct_wcs_header"] = self.direct_wcs.to_header().tostring()
        if self.direct_seg is not None:
            group.create_dataset("direct_seg", data=self.direct_seg, compression="gzip")

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct a `RomanWFIBeamBackend` instance from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group written by `to_hdf5`.

        Returns
        -------
        Self
            Reconstructed `RomanWFIBeamBackend` instance.
        """
        fcontam = float(group.attrs.get("fcontam", 0.2))
        bad_bits = int(group.attrs.get("bad_bits", 0xFFFFFFFF))
        grp_cut = group["cutouts"]
        cutouts = [
            read_roman_cutout_group(grp_cut[k], fcontam=fcontam, bad_bits=bad_bits)
            for k in sorted(grp_cut.keys())
        ]

        optical_model = (
            RomanOpticalModel.from_dict(
                loads_numpy_json(group.attrs["optical_model_json"])
            )
            if "optical_model_json" in group.attrs
            else None
        )
        sensitivity = (
            RomanSensitivity.from_dict(
                loads_numpy_json(group.attrs["sensitivity_json"])
            )
            if "sensitivity_json" in group.attrs
            else None
        )
        direct_sci = group["direct_sci"][:] if "direct_sci" in group else None
        direct_seg = group["direct_seg"][:] if "direct_seg" in group else None
        direct_wcs = (
            WCS(fits.Header.fromstring(group.attrs["direct_wcs_header"]))
            if "direct_wcs_header" in group.attrs
            else None
        )

        backend = cls(
            cutouts=cutouts,
            optical_model=optical_model,
            sensitivity=sensitivity,
            absflux_convention=str(group.attrs.get("absflux_convention", "auto")),
            dispersion_engine=str(group.attrs.get("dispersion_engine", "gdps")),
            orders=loads_numpy_json(group.attrs.get("orders_json", '["1"]')),
            fcontam=fcontam,
            bad_bits=bad_bits,
            background_pedestal=float(group.attrs.get("background_pedestal", 0.0)),
            oversample=int(group.attrs.get("oversample", 4)),
            impulse_tol=float(group.attrs.get("impulse_tol", 1e-6)),
            flux_unit=float(group.attrs.get("flux_unit", 1.0)),
            roman_disperser_data_dir=group.attrs.get("roman_disperser_data_dir", None),
            line_map_kwargs=loads_numpy_json(
                group.attrs.get("line_map_kwargs_json", "{}")
            ),
            ra=float(group.attrs["ra"]),
            dec=float(group.attrs["dec"]),
            direct_sci=direct_sci,
            direct_wcs=direct_wcs,
            direct_seg=direct_seg,
            beam_path=group.attrs.get("beam_path", None),
        )
        backend.fit_bg = bool(group.attrs.get("fit_background", True))
        backend.poly_order = int(group.attrs.get("poly_order", 0))
        return backend

    @classmethod
    def warmup_cache(cls) -> list[str]:
        """
        Pre-compile Roman dispersion and CSC Numba kernels.

        Returns
        -------
        list[str]
            Names of the Numba kernels warmed from cache.
        """
        warmed: list[str] = []
        with limit_threadpools(1):
            tx = np.zeros((1, 1), dtype=np.float64)
            ty = np.zeros((1, 1), dtype=np.float64)
            pix_to_col = np.zeros((1, 1), dtype=np.int32)
            seen = np.zeros(1, dtype=np.bool_)
            _collect_gdps_touched_pixels(tx, ty, pix_to_col, 0, 0, 1, 1, seen)
            warmed.append("_collect_gdps_touched_pixels")

            col_to_touched = np.zeros(1, dtype=np.int32)
            dense_op = np.zeros((1, 1), dtype=np.float64)
            _deposit_gdps_region_dense(
                tx,
                ty,
                np.ones(1, dtype=np.float64),
                np.ones(1, dtype=np.float64),
                1,
                1,
                pix_to_col,
                col_to_touched,
                0,
                0,
                1,
                1,
                dense_op,
            )
            warmed.append("_deposit_gdps_region_dense")

            seg_chunk = np.zeros(0, dtype=np.int64)
            keep_mask = np.zeros((1, 1), dtype=np.bool_)
            col_map = np.full((1, 1), -1, dtype=np.int32)
            spectra = np.zeros((1, 1, 1), dtype=float_dtype)
            indptr64 = np.zeros(2, dtype=np.int64)
            arr_f = np.zeros(1, dtype=float_dtype)
            arr_i32 = np.zeros(1, dtype=np.int32)
            norm_sq = np.zeros(1, dtype=np.float64)

            _project_csr_to_csc_chunk(
                seg_chunk,
                keep_mask,
                col_map,
                spectra,
                indptr64,
                arr_i32,
                indptr64,
                arr_i32,
                arr_f,
                arr_f,
                indptr64,
                arr_f,
                arr_i32,
                norm_sq,
                True,
            )
            warmed.append("_project_csr_to_csc_chunk")

            out_dense = np.zeros((1, 1), dtype=float_dtype)
            _project_csr_to_dense_chunk(
                seg_chunk,
                1,
                spectra,
                indptr64,
                arr_i32,
                indptr64,
                arr_i32,
                arr_f,
                out_dense,
                True,
            )
            warmed.append("_project_csr_to_dense_chunk")

            _normalise_csc_cols(
                np.zeros(0, dtype=np.int32),
                np.zeros(2, dtype=np.int32),
                arr_f,
                norm_sq,
            )
            warmed.append("_normalise_csc_cols")

        return warmed

    # ---------------------------------------------------------------------
    # Science products & 2D emission-line map projection
    # ---------------------------------------------------------------------

    def _unpack_cutout(
        self,
        masked_vec: NDArray[np.floating],
        ib: int,
        *,
        fill_value: float = 0.0,
    ) -> NDArray[np.floating]:
        """Expand a slice of a flattened 1D active-pixel vector into 2D."""
        cutout = self.cutouts[ib]
        col_start, col_end = self._beam_col_slices[ib]
        full = np.full(cutout.shape, fill_value, dtype=float_dtype)
        full[cutout.fit_mask] = masked_vec[col_start:col_end]
        return full

    @staticmethod
    def _populate_header(
        header: fits.Header,
        fit_meta: dict[str, Any],
        extra_header_items: dict[str, Any] | None = None,
    ) -> fits.Header:
        """
        Populate standard fit statistics and provenance into a FITS header.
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
        Write per-cutout FITS stacks.

        These incorporate 2D science, weight, variance, mask, and model
        arrays.

        Parameters
        ----------
        out_path : Path
            Destination filepath for the ``*stacked.fits`` archive.
        full_model : ndarray of float, shape (n_active,)
            Best-fit full 1D model (templates plus nuisance terms).
        cont_model : ndarray of float, shape (n_active,)
            Best-fit continuum-only 1D model.
        neb_model : ndarray of float, shape (n_active,)
            Best-fit nebular emission-line 1D model.
        fit_meta : dict[str, Any]
            Summary fit statistics recorded in image extension headers.
        extra_header_items : dict[str, Any] or None, optional
            Additional FITS header entries, by default ``None``.

        Returns
        -------
        Path
            Written FITS stack path.
        """
        stacked_hdul = fits.HDUList(fits.PrimaryHDU())
        for ib, c in enumerate(self.cutouts):
            hdus = [
                fits.ImageHDU(data=c.sci, name="SCI"),
                fits.ImageHDU(data=c.contam, name="CONTAM"),
                fits.ImageHDU(data=c.weight, name="WHT"),
                fits.ImageHDU(data=c.ivar, name="IVAR"),
                fits.ImageHDU(data=c.fit_mask.astype(float_dtype), name="MASK"),
                fits.ImageHDU(data=self._unpack_cutout(full_model, ib), name="MODEL"),
                fits.ImageHDU(data=self._unpack_cutout(cont_model, ib), name="CONT"),
                fits.ImageHDU(data=self._unpack_cutout(neb_model, ib), name="NEB"),
            ]
            for hdu in hdus:
                hdu.header["EXTVER"] = ib
                hdu.header["TELESCOP"] = ("ROMAN", "Telescope")
                hdu.header["INSTRUME"] = ("WFI", "Instrument")
                hdu.header["DETECTOR"] = (c.detector, "WFI detector")
                hdu.header["SCA"] = (c.sca, "Roman WFI SCA number")
                hdu.header["ELEMENT"] = (c.element, "Dispersing element")
                hdu.header["RA"] = (self.ra, "Target right ascension")
                hdu.header["DEC"] = (self.dec, "Target declination")
                hdu.header["PA_APER"] = (c.roll_pa, "Aperture PA (deg)")
                hdu.header["WIN_Y0"] = (c.y0, "0-based SCA cutout Y origin")
                hdu.header["WIN_X0"] = (c.x0, "0-based SCA cutout X origin")
                hdu.header["TRACE_DX"] = (c.trace_offset[0], "Trace X offset (px)")
                hdu.header["TRACE_DY"] = (c.trace_offset[1], "Trace Y offset (px)")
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
        Project continuum-subtracted 2D emission-line maps.

        The emission line maps will be projected onto a North-aligned WCS.

        Parameters
        ----------
        out_dir : Path
            Output directory for the ``*.line.fits`` and diagnostic PNG files.
        lines : list of LineModelData
            Evaluated continuum and nebular models for each covered line.
        fit_meta : dict[str, Any]
            Summary fit statistics recorded in FITS headers.
        extra_header_items : dict[str, Any] or None, optional
            Additional FITS header keyword entries, by default ``None``.
        save_png : bool, optional
            Whether to save a diagnostic PNG figure, by default ``True``.
        pline : dict[str, Any] or None, optional
            Optional map projection overrides (``pixscale``, ``size_arcsec``,
            ``min_coverage_frac``), by default ``None``.
        **kwargs : Any
            Additional keyword overrides merged into map projection options.

        Returns
        -------
        Path or None
            Path to the written ``*.line.fits`` file, or ``None`` if ``lines``
            is empty.
        """
        if not lines:
            return None
        if self.optical_model is None:
            raise ValueError(
                "`optical_model` is required to project 2D emission-line maps."
            )

        eff_opts = recursive_merge(self.line_map_kwargs, pline or {})
        eff_opts = recursive_merge(eff_opts, kwargs)
        pixscale = float(eff_opts.get("pixscale", 0.11))
        size_arcsec = float(eff_opts.get("size_arcsec", 2.5))
        min_cov_frac = float(eff_opts.get("min_coverage_frac", 0.5))

        half_pix = max(1, int(round((0.5 * size_arcsec) / pixscale)))
        side = 2 * half_pix + 1
        grid_idx = np.arange(-half_pix, half_pix + 1, dtype=np.float64)
        west_arcsec, north_arcsec = np.meshgrid(
            grid_idx * pixscale, grid_idx * pixscale
        )

        line_wcs = WCS(naxis=2)
        line_wcs.wcs.crpix = [half_pix + 1.0, half_pix + 1.0]
        line_wcs.wcs.cdelt = [-pixscale / 3600.0, pixscale / 3600.0]
        line_wcs.wcs.crval = [self.ra, self.dec]
        line_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        line_wcs.wcs.cunit = ["deg", "deg"]
        line_wcs.wcs.set()
        line_wcs._naxis = [side, side]

        obj_z = float(fit_meta["obj_z"])
        obj_id = int(fit_meta["obj_id"])
        primary_hdr = line_wcs.to_header()
        primary_hdr["OBJECT"] = str(obj_id)
        primary_hdr["PIXSCALE"] = (pixscale, "Output pixel scale (arcsec)")
        self._populate_header(primary_hdr, fit_meta, extra_header_items)

        line_hdul = fits.HDUList([fits.PrimaryHDU(header=primary_hdr)])
        if self.direct_seg is not None and self.direct_wcs is not None:
            segm = reproject_interp(
                (self.direct_seg, self.direct_wcs),
                line_wcs,
                (side, side),
                return_footprint=False,
                order=0,
            )
            segm[~np.isfinite(segm)] = 0
            line_hdul.append(
                fits.ImageHDU(
                    data=segm.astype(np.int32),
                    header=line_wcs.to_header(),
                    name="SEG",
                )
            )

        primary_order = self.orders[0]
        if primary_order not in self.optical_model.order_coeffs:
            primary_order = self.optical_model.orders[0]

        saved_lines: list[str] = []
        preview_panels: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]] = []
        nuis_1d = self._fitted_nuisance_1d

        for line in lines:
            obs_wave = float(line.rest_wave) * (1.0 + obj_z)
            if (
                obs_wave < self.optical_model.wavelength_min
                or obs_wave > self.optical_model.wavelength_max
            ):
                continue

            proj_flux: list[NDArray[np.float64]] = []
            proj_var: list[NDArray[np.float64]] = []
            proj_model: list[NDArray[np.float64]] = []
            proj_cont: list[NDArray[np.float64]] = []

            for ib, c in enumerate(self.cutouts):
                tx_arr, ty_arr = self.optical_model.trace_from_sky(
                    c.pointing,
                    c.sca,
                    self.ra,
                    self.dec,
                    np.array([obs_wave], dtype=np.float64),
                    order=primary_order,
                    trace_offset=c.offset_for_order(primary_order),
                    bounds_mode="mask",
                )
                x_cen = float(tx_arr.item())
                y_cen = float(ty_arr.item())
                if not (np.isfinite(x_cen) and np.isfinite(y_cen)):
                    continue

                if self.sensitivity is not None:
                    sens_per_a = float(
                        self.sensitivity.response(c.sca, obs_wave, bin_width=1.0).item()
                    )
                    if sens_per_a <= 0.0:
                        continue
                    flux_scale = 1.0 / (sens_per_a * self.flux_unit)
                else:
                    flux_scale = 1.0 / self.flux_unit

                jac = self.optical_model.sky_to_detector_jacobian(
                    c.pointing,
                    c.sca,
                    self.ra,
                    self.dec,
                    obs_wave,
                    order=primary_order,
                )
                det_jac = abs(float(np.linalg.det(jac)))
                if not np.isfinite(det_jac) or det_jac <= 0.0:
                    continue

                cont_2d = self._unpack_cutout(line.cont_model, ib, fill_value=0.0)
                neb_2d = self._unpack_cutout(line.neb_model, ib, fill_value=0.0)
                if nuis_1d is not None:
                    bg_2d = self._unpack_cutout(nuis_1d, ib, fill_value=0.0)
                else:
                    bg_2d = np.full(c.shape, c.background, dtype=float_dtype)

                obs_line_2d = np.where(
                    c.fit_mask,
                    (c.sci - c.contam - bg_2d - cont_2d) * flux_scale,
                    np.nan,
                )
                var_2d = np.where(
                    c.fit_mask & (c.ivar > 0.0),
                    (1.0 / np.where(c.ivar > 0.0, c.ivar, 1.0)) * (flux_scale**2),
                    np.nan,
                )
                mod_line_2d = np.where(c.fit_mask, neb_2d * flux_scale, np.nan)
                mod_cont_2d = np.where(c.fit_mask, cont_2d * flux_scale, np.nan)

                # Bilinear interpolation in native cutout detector coordinates
                u = (
                    jac[0, 0] * (-west_arcsec)
                    + jac[0, 1] * north_arcsec
                    + (x_cen - c.x0)
                )
                v = (
                    jac[1, 0] * (-west_arcsec)
                    + jac[1, 1] * north_arcsec
                    + (y_cen - c.y0)
                )
                ix0 = np.floor(u).astype(np.int64)
                iy0 = np.floor(v).astype(np.int64)

                ny, nx = c.shape
                f_acc = np.zeros((side, side), dtype=np.float64)
                v_acc = np.zeros((side, side), dtype=np.float64)
                m_acc = np.zeros((side, side), dtype=np.float64)
                c_acc = np.zeros((side, side), dtype=np.float64)
                sup = np.zeros((side, side), dtype=np.float64)

                for dj in (0, 1):
                    for di in (0, 1):
                        yy = iy0 + dj
                        xx = ix0 + di
                        in_box = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
                        yy_c = np.clip(yy, 0, ny - 1)
                        xx_c = np.clip(xx, 0, nx - 1)
                        coeff = (1.0 - np.abs(u - xx)) * (1.0 - np.abs(v - yy))
                        ok = (
                            in_box
                            & np.isfinite(obs_line_2d[yy_c, xx_c])
                            & np.isfinite(var_2d[yy_c, xx_c])
                        )
                        w_ok = np.where(ok, coeff, 0.0)
                        f_acc += w_ok * np.where(ok, obs_line_2d[yy_c, xx_c], 0.0)
                        v_acc += (w_ok**2) * np.where(ok, var_2d[yy_c, xx_c], 0.0)
                        m_acc += w_ok * np.where(ok, mod_line_2d[yy_c, xx_c], 0.0)
                        c_acc += w_ok * np.where(ok, mod_cont_2d[yy_c, xx_c], 0.0)
                        sup += w_ok

                valid_sup = sup >= 0.5
                area = np.where(
                    valid_sup,
                    det_jac * (pixscale**2) / np.where(valid_sup, sup, 1.0),
                    np.nan,
                )
                proj_flux.append(f_acc * area)
                proj_var.append(v_acc * (area**2))
                proj_model.append(m_acc * area)
                proj_cont.append(c_acc * area)

            if not proj_flux:
                continue

            f_stack = np.asarray(proj_flux, dtype=np.float64)
            v_stack = np.asarray(proj_var, dtype=np.float64)
            m_stack = np.asarray(proj_model, dtype=np.float64)
            c_stack = np.asarray(proj_cont, dtype=np.float64)

            ok = np.isfinite(f_stack) & np.isfinite(v_stack) & (v_stack > 0.0)
            if not np.any(ok):
                continue

            med_var = np.array(
                [
                    float(np.nanmedian(v_stack[k][ok[k]])) if np.any(ok[k]) else np.nan
                    for k in range(len(f_stack))
                ],
                dtype=np.float64,
            )
            inv_med = np.where(
                np.isfinite(med_var) & (med_var > 0.0), 1.0 / med_var, 0.0
            )
            w_raw = np.where(ok, inv_med[:, np.newaxis, np.newaxis], 0.0)
            nexp = np.sum(ok, axis=0).astype(np.int32)
            denom = np.sum(w_raw, axis=0)
            min_req = max(1, int(np.ceil(min_cov_frac * len(f_stack))))
            keep_pix = (nexp >= min_req) & (denom > 0.0)
            w_norm = np.divide(
                w_raw,
                denom[np.newaxis, :, :],
                out=np.zeros_like(w_raw),
                where=keep_pix[np.newaxis, :, :],
            )

            line_map = np.where(
                keep_pix,
                np.sum(w_norm * np.where(ok, f_stack, 0.0), axis=0),
                np.nan,
            )
            err_map = np.where(
                keep_pix,
                np.sqrt(np.sum((w_norm**2) * np.where(ok, v_stack, 0.0), axis=0)),
                np.nan,
            )
            mod_map = np.where(
                keep_pix,
                np.sum(w_norm * np.where(ok, m_stack, 0.0), axis=0),
                np.nan,
            )
            cont_map = np.where(
                keep_pix,
                np.sum(w_norm * np.where(ok, c_stack, 0.0), axis=0),
                np.nan,
            )

            saved_lines.append(line.name)
            li = len(saved_lines)
            line_flux = float(np.nansum(mod_map))
            if not np.isfinite(line_flux):
                line_flux = 0.0
            line_err = (
                float(abs(line_flux) / line.line_sn)
                if np.isfinite(line.line_sn) and line.line_sn > 0.0
                else 0.0
            )
            primary_hdr[f"LINE{li:03d}"] = line.name
            primary_hdr[f"FLUX{li:03d}"] = (line_flux, "Integrated line flux")
            primary_hdr[f"ERR{li:03d}"] = (line_err, "Integrated line flux error")

            bunit = (
                "erg s-1 cm-2 pix-1" if self.sensitivity is not None else "DN s-1 pix-1"
            )
            for ext_name, data_arr, ext_unit in (
                ("LINE", line_map, bunit),
                ("STAT_ERR", err_map, bunit),
                ("NEXP", nexp, "count"),
                ("MODEL", mod_map, bunit),
                ("CONT", cont_map, bunit),
            ):
                ehdr = line_wcs.to_header()
                ehdr["EXTVER"] = line.name
                ehdr["REDSHIFT"] = (obj_z, "Redshift used")
                ehdr["RESTWAVE"] = (float(line.rest_wave), "Rest wavelength (A)")
                ehdr["OBSWAVE"] = (obs_wave, "Observed wavelength (A)")
                ehdr["BUNIT"] = ext_unit
                line_hdul.append(
                    fits.ImageHDU(
                        data=data_arr.astype(
                            np.int32 if ext_name == "NEXP" else float_dtype
                        ),
                        header=ehdr,
                        name=ext_name,
                    )
                )

            preview_panels.append((line.name, line_map, mod_map))

        if not saved_lines:
            return None

        line_hdul[0].header["NUMLINES"] = (len(saved_lines), "Number of lines")
        line_hdul[0].header["HASLINES"] = (" ".join(saved_lines), "Lines in this file")

        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True, parents=True)
        stem = f"regions_{obj_id:05d}_z_{obj_z}_{pixscale}arcsec"
        line_fits_path = out_dir / f"{stem}.line.fits"
        with atomic_write_path(line_fits_path) as tmp_line_fits:
            line_hdul.writeto(tmp_line_fits, output_verify="silentfix", overwrite=True)

        if save_png and preview_panels:
            import matplotlib.pyplot as plt

            n_panels = len(preview_panels)
            fig, axes = plt.subplots(
                2,
                n_panels,
                figsize=(3.2 * n_panels, 6.2),
                squeeze=False,
                constrained_layout=True,
            )
            lim = (half_pix + 0.5) * pixscale
            try:
                for idx, (lname, lmap, mmap) in enumerate(preview_panels):
                    vmax = (
                        float(np.nanpercentile(np.abs(lmap), 98))
                        if np.isfinite(lmap).any()
                        else 1.0
                    )
                    vmax = max(vmax, 1e-30)
                    axes[0, idx].imshow(
                        lmap,
                        origin="lower",
                        extent=[lim, -lim, -lim, lim],
                        cmap="plasma_r",
                        vmin=-0.1 * vmax,
                        vmax=vmax,
                    )
                    axes[0, idx].set_title(f"{lname} (Data)")
                    axes[1, idx].imshow(
                        mmap,
                        origin="lower",
                        extent=[lim, -lim, -lim, lim],
                        cmap="plasma_r",
                        vmin=-0.1 * vmax,
                        vmax=vmax,
                    )
                    axes[1, idx].set_title(f"{lname} (Model)")
                with atomic_write_path(out_dir / f"{stem}.line.png") as tmp_png:
                    fig.savefig(tmp_png, dpi=150)
            finally:
                plt.close(fig)

        return line_fits_path

    # ---------------------------------------------------------------------
    # Resource cleanup
    # ---------------------------------------------------------------------

    def close(self) -> None:
        """Shut down the worker thread pool and release cached CSC buffers."""
        pool = getattr(self, "_thread_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
            self._thread_pool = None
            self._thread_pool_size = 0
        self._thread_buckets = []
        self._csc_data = None
        self._csc_indices = None
        self._last_out_key = None
