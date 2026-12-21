"""Core routines for orchestrating a Stage 3 multi-region spectral fit."""

from __future__ import annotations

import io
import os
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from time import time
from types import TracebackType
from typing import Any, Self

import h5py
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray
from tqdm import tqdm

from wfss_tools.backends.base import LineModelData, SpectralDataModel
from wfss_tools.config import WFSSConfig, load_config, resolve_n_cores, resolve_paths
from wfss_tools.fitting.nnls import _solve_nnls
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.lines import CLOUDY_LINE_MAP
from wfss_tools.sed.base import SEDFitResult
from wfss_tools.utils import (
    LINE_UP,
    atomic_write_path,
    available_ram_bytes,
    dumps_numpy_json,
    float_dtype,
    limit_threadpools,
    loads_numpy_json,
    log_with_offset,
    tqdm_disabled,
)

__all__ = [
    "MultiRegionFit",
    "deduplicate_region_spectra",
]


def _safe_invert(
    matrix: NDArray[np.floating], rcond: float = 1e-12
) -> NDArray[np.floating]:
    """
    Invert a symmetric matrix, falling back to the pseudo-inverse.

    Parameters
    ----------
    matrix : ndarray of float, shape (n, n)
        Square symmetric matrix to invert.
    rcond : float, optional
        Cutoff for small singular values passed to `numpy.linalg.pinv`
        if ``matrix`` is singular, by default ``1e-12``.

    Returns
    -------
    inv_matrix : ndarray of float, shape (n, n)
        The inverse or pseudo-inverse of ``matrix``.
    """
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix, rcond=rcond)


def deduplicate_region_spectra(
    model_spectra: NDArray[np.floating],
    template_ids: NDArray[np.integer] | None = None,
) -> NDArray[np.bool_]:
    """
    Build a mask of unique positive templates within each spatial region.

    This should be run prior to dispersion, identifying the first
    occurrence of each unique, strictly positive template *within*
    each spatial region.

    Parameters
    ----------
    model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
        The 3D array of model template spectra per spatial region.
    template_ids : ndarray of int, shape (n_regions, n_samples), optional
        An optional 2D array of integer template IDs, enabling an exact
        lookup without comparing template spectra. By default ``None``.

    Returns
    -------
    ndarray of bool, shape (n_regions, n_samples)
        A boolean mask selecting the first occurrence of each unique,
        strictly positive template in each region.
    """
    n_regions, n_samples, _ = model_spectra.shape
    keep = np.zeros((n_regions, n_samples), dtype=bool)
    has_flux = np.any(model_spectra > 0.0, axis=-1)

    if template_ids is not None and template_ids.shape == (n_regions, n_samples):
        for r in range(n_regions):
            seen: set[int] = set()
            for s in range(n_samples):
                if not has_flux[r, s]:
                    continue
                tid = int(template_ids[r, s])
                if tid not in seen:
                    seen.add(tid)
                    keep[r, s] = True
        return keep

    sums = np.sum(model_spectra, axis=-1)
    for r in range(n_regions):
        for s in range(n_samples):
            if not has_flux[r, s] or sums[r, s] <= 0.0:
                continue
            is_dup = False
            for prev in range(s):
                if keep[r, prev] and sums[r, prev] == sums[r, s]:
                    if np.array_equal(model_spectra[r, prev], model_spectra[r, s]):
                        is_dup = True
                        break
            if not is_dup:
                keep[r, s] = True
    return keep


class MultiRegionFit:
    """
    A multi-region spectral fitter for WFSS data.

    This does not depend on any specific instrument or data format, and
    primarily serves to link together other modules (such as a template
    sampler and a data backend).

    If the data backend supports sparse matrices for forward modelling
    (currently implemented in `GrizliBeamBackend`), spectral templates
    are dispersed directly into a reusable compressed sparse column (CSC)
    matrix for `adelie.matrix.sparse`, avoiding the allocation of a large,
    dense array (previously named `stacked_A`).

    Parameters
    ----------
    config : dict or PathLike
        Either a dictionary, or the TOML-formatted configuration file
        containing the parameters to use for the grism fit.
    obj_id : int
        The object ID number to fit.
    obj_z : float
        The redshift at which the object should be fitted.
    beam_path : PathLike, optional
        The location of the aligned/stacked ``*beams.fits`` file produced
        by Stage 1. If ``None`` (default), defaults to
        ``<out_dir>/binned_data/<field_name>_<obj_id:0>5>.beams.fits``.
    binned_data_path : PathLike, optional
        The location of the binned photometry and segmentation map FITS
        file produced by Stage 1. Required before calling `run_all` or
        `fit_at_z`.
    template_sampler : TemplateSampler, optional
        An initialised `~wfss_tools.samplers.TemplateSampler`
        subclass providing spectral templates for each spatial region.
    sed_fit_result : SEDFitResult, optional
        Optional Stage 2 output dataclass used to record SED fitting
        provenance in output FITS headers.
    data_model : SpectralDataModel, optional
        Explicit observational data backend (e.g. `GrizliBeamBackend` or a
        custom IFU or slitless backend). If ``None`` (default), a
        `GrizliBeamBackend` is constructed lazily from ``beam_path``.
    run_all : bool, optional
        If ``True`` (default), the fit will proceed automatically based on
        the setup described in the configuration file. If ``False``, the
        configuration file and inputs will be loaded, but `fit_at_z`
        must be called manually.
    """

    def __init__(
        self,
        config: dict | PathLike,
        obj_id: int,
        obj_z: float,
        beam_path: PathLike | None = None,
        binned_data_path: PathLike | None = None,
        template_sampler: TemplateSampler | None = None,
        sed_fit_result: SEDFitResult | None = None,
        data_model: SpectralDataModel | None = None,
        run_all: bool = True,
    ) -> None:
        """Initialise the multi-region fitting class."""

        self.obj_id = int(obj_id)
        self.obj_z = float(obj_z)
        self.import_config(config)

        self.beam_path: Path | None = (
            Path(beam_path)
            if beam_path is not None
            else self.binned_data_dir
            / f"{self.field_name}_{self.obj_id:0>5}.beams.fits"
        )
        self.binned_data_path: Path | None = (
            Path(binned_data_path)
            if binned_data_path is not None
            else (
                Path(sed_fit_result.binned_data_path)
                if sed_fit_result is not None
                else None
            )
        )

        self.data_model: SpectralDataModel | None = data_model
        self.template_sampler: TemplateSampler | None = template_sampler
        self.sed_fit_result: SEDFitResult | None = sed_fit_result

        # Internal fallback buffer (used only if backend lacks `build_weighted_csc`)
        self._stacked_A: NDArray[np.floating] | None = None
        self._memmap_path: Path | None = None
        self._A_nuis: NDArray[np.floating] | None = None
        self._backend_prepared: bool = False

        # Best-fit evaluation caches (prevents redundant post-fit dispersion)
        self._cached_spec_key: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._cached_best_full_model: NDArray[np.floating] | None = None
        self._cached_best_tmpl_model: NDArray[np.floating] | None = None

        if self.binned_data_path is not None:
            self.load_inputs()

        if run_all:
            self.run_all()

    # ---------------------------------------------------------------------
    # Configuration & input loading
    # ---------------------------------------------------------------------

    def import_config(self, config: WFSSConfig | Mapping | PathLike) -> None:
        """
        Parse and normalise a configuration file, setting class attributes.

        Parameters
        ----------
        config : WFSSConfig, Mapping, or PathLike
            A `~wfss_tools.config.WFSSConfig`, mapping, or TOML-formatted
            configuration file containing the parameters to use for the
            grism fit.
        """
        cfg = load_config(config)
        paths = resolve_paths(cfg)

        self.config = cfg
        self.root_dir = paths["root_dir"]
        self.out_dir = paths["out_dir"]
        self.out_dir.mkdir(exist_ok=True, parents=True)
        self.binned_data_dir = paths["binned_data_dir"]
        self.multiregion_dir = paths["multiregion_dir"]

        self.field_name = cfg.workflow.field_name

        fit_cfg = cfg.fitting
        nnls_cfg = fit_cfg.nnls
        sampler_cfg = cfg.sampler

        self.grism_fit_kwargs: dict[str, Any] = {
            "fit_background": fit_cfg.fit_background,
            "poly_order": fit_cfg.poly_order,
            "n_samples": fit_cfg.n_region_samples,
            "n_iters": fit_cfg.n_iters,
            "bad_pa_threshold": None,
            "spec_wavs": sampler_cfg.spec_wavs,
            "veldisp": sampler_cfg.veldisp,
            "out_dir": None,
            "temp_dir": paths["temp_dir"],
            "memmap": fit_cfg.memmap,
            "cpu_count": fit_cfg.n_cores,
            "nnls_threads": nnls_cfg.threads,
            "overwrite": fit_cfg.overwrite,
            "use_lines": (
                fit_cfg.use_lines if fit_cfg.use_lines is not None else CLOUDY_LINE_MAP
            ),
            "save_lines": fit_cfg.save_lines,
            "save_stacks": fit_cfg.save_stacks,
            "pline": None,
            "seed": fit_cfg.seed,
            "nnls_method": nnls_cfg.method,
            "nnls_iters": nnls_cfg.iters,
            "nnls_tol": nnls_cfg.tol,
            "gram_polish": nnls_cfg.gram_polish,
            "n_shifted": fit_cfg.n_shifted,
            "n_shifted_samples": fit_cfg.n_shifted_samples,
            "cache_spec": sampler_cfg.cache_all_spectra,
            "checkpoint_interval": fit_cfg.checkpoint_interval,
        }

    def _build_default_data_model(self) -> SpectralDataModel:
        """
        Construct the default `SpectralDataModel` backend from a config.

        Selects the backend from ``config.backend.type``
        (defaulting to ``"grizli_multibeam"``).

        Returns
        -------
        SpectralDataModel
            An initialised observational data backend.
        """
        return SpectralDataModel.from_config(
            self.config,
            beam_path=self.beam_path,
        )

    def load_inputs(
        self,
        beam_path: PathLike | None = None,
        binned_data_path: PathLike | None = None,
        data_model: SpectralDataModel | None = None,
    ) -> None:
        """
        Load the aligned beams, binned photometry, and segmentation map.

        Parameters
        ----------
        beam_path : PathLike, optional
            Override ``self.beam_path``.
        binned_data_path : PathLike, optional
            Override ``self.binned_data_path``.
        data_model : SpectralDataModel, optional
            Override ``self.data_model`` instead of constructing a default
            `GrizliBeamBackend` from ``beam_path``.

        Raises
        ------
        FileNotFoundError
            If either ``beam_path`` or ``binned_data_path`` does not exist.
        ValueError
            If ``binned_data_path`` has not been set.
        """
        if beam_path is not None:
            self.beam_path = Path(beam_path)
        if binned_data_path is not None:
            self.binned_data_path = Path(binned_data_path)
        if data_model is not None:
            self.data_model = data_model

        if self.binned_data_path is None:
            raise ValueError(
                "`binned_data_path` must be supplied to load Stage 1 inputs."
            )
        if not self.binned_data_path.is_file():
            raise FileNotFoundError(
                f"Binned photometry file does not exist: {self.binned_data_path}"
            )

        if self.data_model is None:
            self.data_model = self._build_default_data_model()

        self.ra = self.data_model.ra
        self.dec = self.data_model.dec

        self.regions_phot_cat = Table.read(self.binned_data_path, "PHOT_CAT")
        self.n_regions = len(self.regions_phot_cat)

        with fits.open(self.binned_data_path) as hdul:
            self.regions_seg_map = hdul["SEG_MAP"].data.copy()
            self.regions_seg_hdr = hdul["SEG_MAP"].header.copy()
            self.regions_seg_wcs = WCS(self.regions_seg_hdr)

        self.regions_seg_ids = np.asarray(self.regions_phot_cat["bin_id"], dtype=int)
        self._backend_prepared = False

    def _sed_header_items(self) -> dict[str, Any]:
        """
        Collect provenance header entries for downstream FITS products.

        Returns
        -------
        dict
            A dictionary mapping FITS header keywords to
            ``(value, comment)`` tuples, recording the binned photometric
            catalogue and 2D SED fit metadata.
        """

        items: dict[str, Any] = {}
        if self.binned_data_path is not None:
            items["MRBPPCAT"] = (
                str(self.binned_data_path),
                "The binned photometric catalogue and segmentation map.",
            )
        if self.sed_fit_result is not None:
            items.update(self.sed_fit_result.metadata)
        return items

    def _fit_summary_meta(self) -> dict[str, Any]:
        """
        Assemble a summary of the fit statistics.

        This can be forwarded to backend product writers, to record
        metadata relating to the fit itself.

        Returns
        -------
        dict
            A cictionary containing ``obj_id``, ``obj_z``, ``chi2``,
            ``dof``, ``unique_temp``, and ``chi2nu``.
        """
        return {
            "obj_id": self.obj_id,
            "obj_z": self.obj_z,
            "chi2": self.best_chi2,
            "dof": self.data_model.dof,
            "unique_temp": self.best_unique_temp,
            "chi2nu": self.chi2nu,
        }

    # ---------------------------------------------------------------------
    # Internal buffer, backend preparation, and sparse projection helpers
    # ---------------------------------------------------------------------

    @property
    def _n_spec_per_region(self) -> int:
        sampler = getattr(self, "template_sampler", None)
        # Some samplers can override the requested number of templates per
        # region (e.g. AGN, unconstrained emission line fits)
        if sampler is not None and hasattr(sampler, "n_templates_per_region"):
            return int(
                sampler.n_templates_per_region(
                    self.n_samples, self.n_shifted, self.n_shifted_samples
                )
            )
        return int(self.n_samples + (self.n_shifted * self.n_shifted_samples))

    @property
    def _supports_sparse_csc(self) -> bool:
        return bool(getattr(self.data_model, "supports_sparse", False))

    def _allocate_dense_buffer(
        self,
        n_rows: int,
        n_cols: int,
        memmap: bool = False,
    ) -> NDArray[np.floating]:
        """
        Allocate the dense forward-model design matrix in RAM or on disk.

        This is used only when the active `SpectralDataModel` backend does
        not support direct sparse CSC assembly (the recommended mode in
        all cases so far).

        Parameters
        ----------
        n_rows : int
            The total number of nuisance plus template rows.
        n_cols : int
            The number of active (unmasked) data pixels.
        memmap : bool, optional
            If ``True``, the array will be backed by a temporary
            `numpy.memmap` file on disk, rather than being held in RAM.
            By default ``False``, as this incurs a heavy performance
            penalty, and should only be used when compute and time are
            vastly more abundant than system memory.

        Returns
        -------
        stacked_A : ndarray of float, shape (n_rows, n_cols)
            A zero-initialised dense design matrix buffer.

        Raises
        ------
        MemoryError
            If ``memmap`` is ``False`` and the required allocation exceeds
            available system memory.
        """
        shape = (n_rows, n_cols)
        if (
            self._stacked_A is not None
            and self._stacked_A.shape == shape
            and isinstance(self._stacked_A, np.memmap) == memmap
        ):
            return self._stacked_A

        if memmap:
            temp_dir = getattr(self, "temp_dir", Path.cwd())
            temp_dir.mkdir(exist_ok=True, parents=True)
            self._memmap_path = (
                temp_dir
                / f"memmap_stacked_A_{self.obj_id}_{os.getpid()}_{id(self)}.dat"
            )
            self._stacked_A = np.memmap(
                self._memmap_path,
                dtype=float_dtype,
                mode="w+",
                shape=shape,
            )
        else:
            total_req = int(np.prod(shape)) * np.dtype(float_dtype).itemsize
            if total_req > available_ram_bytes():
                raise MemoryError(
                    "The required design matrix exceeds available RAM. "
                    "Pass `memmap=True` or reduce the number of samples/regions."
                )
            self._stacked_A = np.zeros(shape, dtype=float_dtype)

        return self._stacked_A

    def _ensure_backend_prepared(
        self,
        run_qc: bool = False,
        memmap: bool = False,
        bad_pa_threshold: float | None = None,
    ) -> None:
        """
        Prepare the backend nuisance basis, trace operators, and buffers.

        Parameters
        ----------
        run_qc : bool, optional
            Whether to run backend quality-control checks (e.g. bad-PA
            rejection), by default ``False``.
        memmap : bool, optional
            Whether to use a memory-mapped file if a dense fallback buffer
            is allocated, by default ``False``.
        bad_pa_threshold : float, optional
            The threshold passed to the backend's bad-PA check when
            ``run_qc`` is ``True``, by default ``None``.
        """
        if self.data_model is None:
            raise RuntimeError("`data_model` is not initialised.")

        if not self._backend_prepared:
            A_nuis, n_bg_rows = self.data_model.prepare_fit(
                spec_wavs=self.spec_wavs,
                seg_map=self.regions_seg_map,
                seg_wcs=self.regions_seg_wcs,
                seg_ids=self.regions_seg_ids,
                fit_background=self.fit_bg,
                poly_order=self.poly_order,
                run_qc=run_qc,
                bad_pa_threshold=bad_pa_threshold,
            )
            self._A_nuis = A_nuis
            self.temp_offset = int(A_nuis.shape[0])
            self.n_bg_rows = int(n_bg_rows)
            self._backend_prepared = True

        # Only allocate dense `stacked_A` when the backend lacks CSC support
        if not self._supports_sparse_csc:
            n_rows = self.temp_offset + self.n_regions * self._n_spec_per_region
            stacked_A = self._allocate_dense_buffer(
                n_rows=n_rows,
                n_cols=self.data_model.n_active,
                memmap=memmap,
            )
            stacked_A[: self.temp_offset] = self._A_nuis

    def _get_spectra_for_seeds(
        self,
        model_seeds: NDArray[np.integer],
        id_shifts: NDArray[np.integer],
    ) -> NDArray[np.floating]:
        """
        Get the 3D template spectra for a given set of sample seeds.

        These spectra are either generated, or reused from the cache if one
        is available.

        Parameters
        ----------
        model_seeds : ndarray of int, shape (n_samples,)
            The sample indices within each region's posterior to evaluate.
        id_shifts : ndarray of int, shape (n_shifted,)
            The region index offsets used to draw additional cross-region
            posterior samples.

        Returns
        -------
        spectra : ndarray of float, shape (n_regions, n_spec_per_region, n_wavs)
            The reshaped 3D template spectra on ``self.spec_wavs``.
        """
        key = (
            tuple(int(s) for s in np.atleast_1d(model_seeds)),
            tuple(int(s) for s in np.atleast_1d(id_shifts)),
        )
        if (
            self._cached_spec_key != key
            or getattr(self.template_sampler, "model_spectra", None) is None
        ):
            self.template_sampler.gen_all_spectra_from_seeds(
                model_seeds=model_seeds,
                extra_region_idxs=id_shifts,
                n_extra_samples=self.n_shifted_samples,
            )
            self._cached_spec_key = key

        return np.asarray(
            self.template_sampler.model_spectra, dtype=float_dtype
        ).reshape(self.n_regions, self._n_spec_per_region, len(self.spec_wavs))

    def _evaluate_model_from_spectra(
        self,
        spectra: NDArray[np.floating],
        coeffs: NDArray[np.floating],
        cpu_count: int = 1,
        memmap: bool = False,
        include_nuisance: bool = True,
    ) -> NDArray[np.floating]:
        """
        Evaluate ``A @ coeffs`` in unweighted space for non-zero templates.

        When used with a sparse-capable backend, only templates with
        non-zero coefficients are dispersed.

        Parameters
        ----------
        spectra : ndarray of float, shape (n_regions, n_spec_per_region, n_wavs)
            The 3D array of template spectra per spatial region.
        coeffs : ndarray of float, shape (n_total_cols,)
            The full coefficient vector including leading nuisance terms.
        cpu_count : int, optional
            The number of worker threads for forward modelling, by default
            ``1``.
        memmap : bool, optional
            Whether to use a memory-mapped fallback buffer, by default
            ``False``.
        include_nuisance : bool, optional
            If ``True`` (default), include background and polynomial
            nuisance components in the evaluated model.

        Returns
        -------
        model : ndarray of float, shape (n_active,)
            The evaluated 1D model vector across active data pixels.
        """
        self._ensure_backend_prepared(run_qc=False, memmap=memmap)

        if self._supports_sparse_csc:
            tmpl_coeffs = coeffs[self.temp_offset :]
            nz_tmpl = (tmpl_coeffs != 0.0).reshape(
                self.n_regions, self._n_spec_per_region
            )
            X_sub, _, ok_sub = self.data_model.build_weighted_csc(
                spectra,
                keep_mask=nz_tmpl,
                cpu_count=cpu_count,
                weight_by_sivar=False,
                normalise_cols=False,
                include_nuisance=include_nuisance,
            )
            active_coeffs = coeffs[ok_sub] if include_nuisance else tmpl_coeffs[ok_sub]
            return np.asarray(X_sub @ active_coeffs, dtype=float_dtype)

        stacked_A = self._stacked_A
        self.data_model.forward_model(
            spectra,
            out=stacked_A[self.temp_offset :],
            cpu_count=cpu_count,
        )
        if include_nuisance:
            return np.dot(coeffs, stacked_A)
        return np.dot(coeffs[self.temp_offset :], stacked_A[self.temp_offset :])

    def _evaluate_best_fit_models(
        self,
        cpu_count: int = 1,
        memmap: bool = False,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """
        Evaluate and cache the best-fit full and template-only 1D models.

        Parameters
        ----------
        cpu_count : int, optional
            The number of worker threads for forward modelling, by default
            ``1``.
        memmap : bool, optional
            Whether to use a memory-mapped fallback buffer, by default
            ``False``.

        Returns
        -------
        full_model : ndarray of float, shape (n_active,)
            The best-fit model, including background and polynomial
            nuisance terms.
        tmpl_model : ndarray of float, shape (n_active,)
            The best-fit model from the spatial region templates alone.
        """
        if (
            self._cached_best_full_model is not None
            and self._cached_best_tmpl_model is not None
        ):
            return self._cached_best_full_model, self._cached_best_tmpl_model

        spectra = self._get_spectra_for_seeds(
            self.best_model_seeds, self.best_id_shifts
        )
        tmpl_model = self._evaluate_model_from_spectra(
            spectra,
            self.out_coeffs,
            cpu_count=cpu_count,
            memmap=memmap,
            include_nuisance=False,
        )
        if self.temp_offset > 0:
            nuis_model = np.dot(self.out_coeffs[: self.temp_offset], self._A_nuis)
            full_model = tmpl_model + nuis_model
        else:
            full_model = tmpl_model.copy()

        self._cached_best_full_model = full_model
        self._cached_best_tmpl_model = tmpl_model
        return full_model, tmpl_model

    # ---------------------------------------------------------------------
    # Core fitting loop
    # ---------------------------------------------------------------------

    def run_all(self) -> Path:
        """
        Run the multi-region grism fit based on the current configuration.

        Returns
        -------
        Path
            The path to the self-contained HDF5 fit output, written by
            `save_fit`.
        """
        if self.data_model is None or not hasattr(self, "regions_seg_ids"):
            self.load_inputs()
        return self.fit_at_z(self.obj_z, **self.grism_fit_kwargs)

    def fit_at_z(
        self,
        z: float = 0.0,
        template_sampler: TemplateSampler | None = None,
        fit_background: bool = True,
        poly_order: int = 0,
        n_samples: int = 3,
        n_iters: int = 10,
        bad_pa_threshold: float | None = None,
        spec_wavs: ArrayLike | None = None,
        veldisp: float = 50.0,
        out_dir: PathLike | None = None,
        temp_dir: PathLike | None = None,
        memmap: bool = False,
        cpu_count: int = -1,
        nnls_threads: int | None = None,
        overwrite: bool = False,
        use_lines: ArrayLike = CLOUDY_LINE_MAP,
        save_lines: bool = True,
        save_stacks: bool = True,
        pline: dict[str, Any] | None = None,
        seed: int = 2744,
        nnls_method: str = "adelie",
        nnls_iters: int | ArrayLike = 100,
        nnls_tol: float | ArrayLike = 1e-4,
        gram_polish: bool = True,
        n_shifted: int = 2,
        n_shifted_samples: int = 1,
        checkpoint_interval: int = 1,
        verbose: bool = True,
        logfile: PathLike | None = None,
        disable_tqdm: bool | None = None,
        **extra_kwargs: Any,
    ) -> Path:
        """
        Fit the object at a specified redshift.

        Parameters
        ----------
        z : float, optional
            The redshift at which the object will be fitted, by default
            ``0.0``.
        template_sampler : TemplateSampler, optional
            An initialised `~wfss_tools.samplers.TemplateSampler`
            providing spectral templates for each spatial region. If
            ``None`` (default), uses ``self.template_sampler``.
        fit_background : bool, optional
            Fit a constant background level, by default ``True``.
        poly_order : int, optional
            Fit a polynomial function to the spectrum, with a default order
            of ``0``.
        n_samples : int, optional
            The number of samples to draw from the joint posterior
            distributions in each region, by default ``3``.
        n_iters : int, optional
            The number of iterations to perform when fitting, by default
            ``10``.
        bad_pa_threshold : float, optional
            Optional override for the backend bad-PA rejection threshold.
            If ``None`` (default), uses
            ``self.data_model.bad_pa_threshold``.
        spec_wavs : array_like of float, shape (n_wavs,), optional
            The wavelength sampling to use when generating the template
            spectra from the posterior distributions. The default value
            of ``None`` sets this to ``self.template_sampler.spec_wavs`` or
            the :math:`1.0 - 2.3\\,\\mu\\mathrm{m}` range in
            :math:`22.5\\,\\text{\\AA}` steps.
        veldisp : float, optional
            The velocity dispersion of the template spectra in km/s, by
            default ``50.0``.
        out_dir : PathLike, optional
            Where the output files will be written. If ``None`` (default),
            files will be written to ``self.out_dir / "multiregion"``.
        temp_dir : PathLike, optional
            The temporary directory to use for memmapped files (if
            ``memmap=True``). If ``None`` (default), the current working
            directory will be used.
        memmap : bool, optional
            Whether to use a memmap to store the dense design matrix on
            disk. By default ``False``.
        cpu_count : int, optional
            The number of worker threads to use for forward modelling, by
            default ``-1`` (all available cores).
        nnls_threads : int, optional
            The number of OpenMP threads passed to the NNLS solver. If
            ``None`` (default), capped at ``min(cpu_count, 8)``.
        overwrite : bool, optional
            If ``True``, overwrite any existing fit. By default ``False``,
            which resumes from or loads an existing iteration table.
        use_lines : array_like of dict, optional
            A sequence of emission-line dictionaries for which 2D maps will
            be generated based on the multi-region fit. Each item should
            contain ``"cloudy"``, ``"grizli"``, and ``"wave"`` keys.
            Defaults to ``CLOUDY_LINE_MAP``.
        save_lines : bool, optional
            Save the drizzled emission line maps, matching the `grizli`
            output format. By default ``True``.
        save_stacks : bool, optional
            Save the stacked beams, full models, and continuum models. The
            output format differs from `grizli` in that these stacks are
            not drizzled to account for subpixel shifts, nor are they
            rectified. By default ``True``.
            TODO: implement the rectification in the grizli backend.
        pline : dict, optional
            Backend-specific parameters for generating emission-line maps.
            Defaults to ``None`` (delegated to the backend).
        seed : int, optional
            The base seed for random sampling, by default ``2744``.
        nnls_method : {"adelie", "scipy"}, optional
            The solver used for finding the best-fit non-negative template
            coefficients, by default ``"adelie"``.
        nnls_iters : int or array_like of int, optional
            The maximum number of iterations for the NNLS solver. If two
            values are passed, a two-stage fit is run, refitting the best
            initial draw with ``nnls_iters[-1]`` iterations. By default
            ``100``.
        nnls_tol : float or array_like of float, optional
            The desired convergence tolerance for the NNLS solver. As with
            ``nnls_iters``, a second value refines the best-fit draw on the
            final stage. By default ``1e-4``.
        gram_polish : bool, optional
            If ``True`` (default), refine the sparse BVLS solution on the
            final stage via active-set Gram-matrix coordinate descent.
        n_shifted : int, optional
            The number of additional spatial regions from which to draw
            extra posterior samples, in order to reduce SED template
            mismatch. By default ``2``.
        n_shifted_samples : int, optional
            The number of samples drawn from each additional region
            (yielding ``n_samples + n_shifted * n_shifted_samples``
            templates per region). By default ``1``.
        checkpoint_interval : int, optional
            Write progress to ``self.output_table_path`` every
            ``checkpoint_interval`` iterations, by default ``1``.
        verbose : bool, optional
            Whether to print fitting progress via
            `~wfss_tools.utils.log_with_offset`, by default ``True``.
        logfile : PathLike or None, optional
            Optional path to a log file passed to
            `~wfss_tools.utils.log_with_offset`, by default ``None``.
        disable_tqdm : bool or None, optional
            Explicit override controlling nested ``tqdm`` progress bars in
            `gen_line_maps`. If ``None`` (default), delegates to
            `~wfss_tools.utils.tqdm_disabled`.
        **extra_kwargs : dict
            Any additional keyword arguments accepted for configuration
            compatibility.

        Returns
        -------
        Path
            The path to the self-contained HDF5 fit output, written by
            `save_fit`.
        """

        if self.data_model is None or not hasattr(self, "regions_seg_ids"):
            self.load_inputs()

        if template_sampler is not None:
            self.template_sampler = template_sampler
        if self.template_sampler is None:
            raise ValueError(
                "`template_sampler` must be supplied to `MultiRegionFit` or `fit_at_z()`."
            )

        eff_logfile = Path(logfile) if logfile is not None else None
        self.obj_z = float(z)
        eff_cpu_count = resolve_n_cores(cpu_count)
        eff_nnls_threads = (
            min(eff_cpu_count, 8)
            if nnls_threads is None
            else resolve_n_cores(nnls_threads)
        )

        nnls_iters_arr = np.atleast_1d(nnls_iters).astype(int)
        nnls_tol_arr = np.atleast_1d(nnls_tol).astype(float)
        two_stage = (len(nnls_iters_arr) > 1) or (len(nnls_tol_arr) > 1)

        # Prioritise sampler wavelengths
        if spec_wavs is None:
            spec_wavs = getattr(self.template_sampler, "spec_wavs", None)
        # Fallback to data model default
        if spec_wavs is None:
            spec_wavs = self.data_model.default_spec_wavs
        # NIRISS last resort fallback
        if spec_wavs is None:
            spec_wavs = np.arange(10000.0, 23000.0, 22.5)
        self.spec_wavs = np.asarray(spec_wavs, dtype=np.float64)
        self.seed = int(seed)
        self.fit_bg = bool(fit_background)
        self.poly_order = int(poly_order)
        self.n_samples = int(n_samples)
        self.n_shifted = int(n_shifted)
        self.n_shifted_samples = int(n_shifted_samples)
        self.veldisp = float(veldisp)
        self.pline = dict(pline) if pline is not None else {}

        self.temp_dir = Path(temp_dir) if temp_dir is not None else Path.cwd()
        if memmap:
            self.temp_dir.mkdir(exist_ok=True, parents=True)

        if not out_dir:
            multireg_out_dir = getattr(
                self, "multiregion_dir", self.out_dir / "multiregion"
            )
        else:
            out_path = Path(out_dir)
            multireg_out_dir = (
                out_path if out_path.is_absolute() else self.out_dir / out_path
            )
        multireg_out_dir.mkdir(exist_ok=True, parents=True)
        self.multireg_out_dir = multireg_out_dir

        self._backend_prepared = False
        self._cached_spec_key = None
        self._cached_best_full_model = None
        self._cached_best_tmpl_model = None
        self._ensure_backend_prepared(
            run_qc=True,
            memmap=memmap,
            bad_pa_threshold=bad_pa_threshold,
        )

        # Allow for background fitting by including a backend-defined offset
        pedestal = float(self.data_model.background_pedestal) if self.fit_bg else 0.0
        self.pedestal = pedestal

        sci = self.data_model.sci
        ivar = self.data_model.ivar
        sivar = self.data_model.sivar
        weight = self.data_model.weight

        sci_weighted = (sci * sivar).astype(float_dtype, copy=False)
        y = ((sci + pedestal) * sivar).astype(float_dtype)
        y_norm = float(np.linalg.norm(y.astype(np.float64)))
        y_scaled = (y / y_norm).astype(float_dtype, copy=False) if y_norm > 0.0 else y

        total_cols = self.temp_offset + self.n_regions * self._n_spec_per_region

        # TODO: make the output name a parameter?
        self.output_table_path = multireg_out_dir / (
            f"{self.obj_id}_{len(np.unique(self.regions_phot_cat['bin_id']))}"
            f"bins_{n_iters}iters_{n_samples}samples_z_{self.obj_z}_sig_{veldisp}.ecsv"
        )

        # These column names should be fixed for all objects
        init_col_names = [
            "iteration",
            "chi2",
            "max_nnls_iters",
            "solve_nnls_iters",
            "nnls_tol",
            "model_seeds",
            "id_shifts",
            "n_shifted_samples",
            "fitting_time",
            "total_time",
            "unique_temp",
        ]
        total_iters = int(n_iters) + int(two_stage)

        output_table: Table | None = None
        if not overwrite and self.output_table_path.is_file():
            try:
                output_table = Table.read(self.output_table_path, format="ascii.ecsv")
            except Exception:
                output_table = None

        # Guard against resuming from a fit with a different number of columns
        # (i.e. namespace collision). If this happens, just reset the table
        if output_table is not None and len(self.regions_phot_cat) > 0:
            first_bin_col = f"bin_{self.regions_phot_cat['bin_id'][0]}"
            if first_bin_col not in output_table.colnames:
                output_table = None
            else:
                bin_arr = np.asarray(output_table[first_bin_col])
                col_width = 1 if bin_arr.ndim == 1 else int(bin_arr.shape[-1])
                if col_width != self._n_spec_per_region:
                    output_table = None

        if output_table is None:
            output_table = Table(
                [
                    np.zeros(total_iters, dtype=int),
                    np.full(total_iters, np.nan, dtype=float),
                    np.zeros(total_iters, dtype=int),
                    np.zeros(total_iters, dtype=int),
                    np.zeros(total_iters, dtype=float),
                    np.zeros((total_iters, self.n_samples), dtype=int),
                    np.zeros((total_iters, max(self.n_shifted, 1)), dtype=int),
                    np.zeros(total_iters, dtype=int),
                    np.zeros(total_iters, dtype=float),
                    np.zeros(total_iters, dtype=float),
                    np.zeros(total_iters, dtype=int),
                    *np.zeros((self.temp_offset, total_iters), dtype=float),
                    *np.zeros(
                        (self.n_regions, total_iters, self._n_spec_per_region),
                        dtype=float,
                    ),
                ],
                names=init_col_names
                + [f"base_coeffs_{b}" for b in range(self.temp_offset)]
                + [f"bin_{p}" for p in self.regions_phot_cat["bin_id"]],
            )

        if "RNGSEED" in output_table.meta:
            prev_seed = output_table.meta["RNGSEED"]
            self.seed = int(
                prev_seed[0] if isinstance(prev_seed, (list, tuple)) else prev_seed
            )
        output_table.meta["RNGSEED"] = (self.seed, "Random seed")
        output_table.meta["ID"] = (self.obj_id, "Object ID")
        output_table.meta["RA"] = (self.ra, "Right Ascension")
        output_table.meta["DEC"] = (self.dec, "Declination")
        output_table.meta["Z"] = (self.obj_z, "Best-fit redshift")
        output_table.meta["DOF"] = (self.data_model.dof, "Degrees of freedom")

        finite_mask = np.isfinite(output_table["chi2"])
        n_prev_iters = int(
            np.max((output_table["iteration"] + 1)[finite_mask], initial=0)
        )

        with (
            limit_threadpools(eff_cpu_count, user_api="blas"),
            limit_threadpools(eff_nnls_threads, user_api="openmp"),
        ):
            if n_prev_iters < total_iters:
                with atomic_write_path(self.output_table_path) as tmp_table_path:
                    output_table.write(
                        tmp_table_path, overwrite=True, format="ascii.ecsv"
                    )
                iterations = np.arange(n_prev_iters, total_iters)

                # Pass `verbose` parameter as 0, 1, 2:
                # 0 : No info printed anywhere
                # 1 : tqdm progress bars
                # 2 : all info printed
                # Look into using logging module as well

                for iteration in iterations:
                    if np.any(np.isfinite(output_table["chi2"])):
                        curr_min_idx = int(np.nanargmin(output_table["chi2"]))
                        curr_line = (
                            f"Minimum chi2: {output_table['chi2'][curr_min_idx]:.3f}"
                            f"\t\t(Iteration {curr_min_idx})"
                        )
                    else:
                        curr_line = "Minimum chi2: ---"
                    log_with_offset(
                        "",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )

                    # On the final iteration, reuse the samples from the current
                    # best-fit solution
                    is_final_stage = two_stage and (iteration == iterations[-1])
                    if is_final_stage:
                        best_so_far = int(np.nanargmin(output_table["chi2"]))
                        model_seeds = np.asarray(
                            output_table["model_seeds"][best_so_far], dtype=int
                        )
                        id_shifts = (
                            np.asarray(
                                output_table["id_shifts"][best_so_far], dtype=int
                            )[: self.n_shifted]
                            if self.n_shifted > 0
                            else np.empty(0, dtype=int)
                        )
                    else:
                        model_seeds, id_shifts = (
                            self.template_sampler.gen_model_seeds_from_iter(
                                int(iteration), self.n_samples, self.n_shifted
                            )
                        )

                    log_with_offset(
                        f"Iteration {iteration}, {model_seeds=}, {id_shifts=}",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )
                    t0 = time()

                    log_with_offset(
                        "Generating models...",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )
                    model_spectra = self._get_spectra_for_seeds(model_seeds, id_shifts)
                    t0p5 = time()
                    log_with_offset(
                        LINE_UP + f"Generating models...    DONE in {t0p5 - t0:.3f}s",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )

                    log_with_offset(
                        "Forward modelling...",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )
                    keep_mask = deduplicate_region_spectra(
                        model_spectra,
                        template_ids=getattr(
                            self.template_sampler, "last_model_ids", None
                        ),
                    )

                    if self._supports_sparse_csc:
                        X_design, col_norms, ok_temp = (
                            self.data_model.build_weighted_csc(
                                model_spectra,
                                keep_mask=keep_mask,
                                cpu_count=eff_cpu_count,
                                weight_by_sivar=True,
                                normalise_cols=True,
                                include_nuisance=True,
                            )
                        )
                    else:
                        stacked_A = self._stacked_A
                        self.data_model.forward_model(
                            model_spectra,
                            out=stacked_A[self.temp_offset :],
                            cpu_count=eff_cpu_count,
                        )
                        if memmap:
                            stacked_A.flush()

                        ok_temp = np.ones(total_cols, dtype=bool)
                        ok_temp[self.temp_offset :] = keep_mask.ravel()

                        stacked_A_ok = stacked_A[ok_temp]
                        stacked_A_ok *= sivar[np.newaxis, :]
                        col_norms = np.linalg.norm(
                            stacked_A_ok.astype(np.float64, copy=False), axis=1
                        )
                        valid_norm = col_norms > 0.0
                        if not np.all(valid_norm):
                            ok_indices = np.flatnonzero(ok_temp)
                            ok_temp[ok_indices[~valid_norm]] = False
                            stacked_A_ok = stacked_A_ok[valid_norm]
                            col_norms = col_norms[valid_norm]

                        stacked_A_ok /= col_norms[:, np.newaxis].astype(float_dtype)
                        X_design = stacked_A_ok.T  # Zero-copy F-contiguous

                    t1 = time()
                    log_with_offset(
                        LINE_UP + f"Forward modelling...    DONE in {t1 - t0p5:.3f}s",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )

                    # Change the max iters and tolerance for the final iteration
                    if is_final_stage:
                        log_with_offset(
                            "Final iteration",
                            curr_line=curr_line,
                            logfile=eff_logfile,
                            verbose=verbose,
                        )
                        _nnls_i = int(nnls_iters_arr[-1])
                        _nnls_t = float(nnls_tol_arr[-1])
                    else:
                        _nnls_i = int(nnls_iters_arr[0])
                        _nnls_t = float(nnls_tol_arr[0])

                    log_with_offset(
                        "NNLS fitting...         ",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )
                    coeffs_scaled, solve_iters = _solve_nnls(
                        X_design,
                        y_scaled,
                        method=nnls_method,
                        max_iters=_nnls_i,
                        tol=_nnls_t,
                        nnls_threads=eff_nnls_threads,
                        gram_polish=gram_polish and (is_final_stage or not two_stage),
                    )
                    t2 = time()
                    log_with_offset(
                        LINE_UP + f"NNLS fitting...         DONE in {t2 - t1:.3f}s",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )

                    out_coeffs = np.zeros(total_cols, dtype=float_dtype)
                    if len(col_norms) > 0:
                        scale_back = (
                            (y_norm / col_norms) if y_norm > 0.0 else (1.0 / col_norms)
                        )
                        out_coeffs[ok_temp] = (coeffs_scaled * scale_back).astype(
                            float_dtype
                        )
                    if self.fit_bg and self.n_bg_rows > 0:
                        out_coeffs[: self.n_bg_rows] -= pedestal

                    if self._supports_sparse_csc:
                        weighted_model = X_design @ (
                            out_coeffs[ok_temp].astype(np.float64) * col_norms
                        ).astype(float_dtype)
                        chi2 = float(
                            np.nansum(weight * (sci_weighted - weighted_model) ** 2)
                        )
                    else:
                        stacked_modelf = np.dot(out_coeffs, self._stacked_A)
                        chi2 = float(
                            np.nansum(weight * (sci - stacked_modelf) ** 2 * ivar)
                        )

                    stored_shifts = (
                        id_shifts if self.n_shifted > 0 else np.zeros(1, dtype=int)
                    )
                    output_table[iteration] = [
                        int(iteration),
                        chi2,
                        _nnls_i,
                        solve_iters,
                        _nnls_t,
                        model_seeds,
                        stored_shifts,
                        self.n_shifted_samples,
                        t2 - t1,
                        time() - t0,
                        int(ok_temp.sum()),
                        *out_coeffs[: self.temp_offset],
                        *out_coeffs[self.temp_offset :].reshape(self.n_regions, -1),
                    ]

                    if (
                        checkpoint_interval <= 1
                        or (iteration - iterations[0] + 1) % checkpoint_interval == 0
                        or iteration == iterations[-1]
                    ):
                        with atomic_write_path(
                            self.output_table_path
                        ) as tmp_table_path:
                            output_table.write(
                                tmp_table_path, overwrite=True, format="ascii.ecsv"
                            )

                    log_with_offset(
                        f"Iteration {iteration}: chi2={chi2:.3f}",
                        curr_line=curr_line,
                        logfile=eff_logfile,
                        verbose=verbose,
                    )

            # Safely extract best-fit solution
            best_iter = int(np.nanargmin(output_table["chi2"]))
            out_coeffs = np.asarray(
                [
                    val
                    for col in output_table[best_iter][len(init_col_names) :]
                    for val in np.atleast_1d(col)
                ],
                dtype=float_dtype,
            ).ravel()

            # Repopulate the background parameters for MultiBeam
            self.data_model.apply_nuisance_coeffs(out_coeffs[: self.temp_offset])

            self.best_model_seeds = np.asarray(
                output_table["model_seeds"][best_iter], dtype=int
            )
            self.best_id_shifts = (
                np.asarray(output_table["id_shifts"][best_iter], dtype=int)[
                    : self.n_shifted
                ]
                if self.n_shifted > 0
                else np.empty(0, dtype=int)
            )

            # Compute covariance only over the sparse active support (out_coeffs != 0)
            print("Calculating covariance array...")
            best_spectra = self._get_spectra_for_seeds(
                self.best_model_seeds, self.best_id_shifts
            )
            nz_tmpl_best = (out_coeffs[self.temp_offset :] != 0.0).reshape(
                self.n_regions, self._n_spec_per_region
            )

            if self._supports_sparse_csc:
                X_cov, _, ok_cov = self.data_model.build_weighted_csc(
                    best_spectra,
                    keep_mask=nz_tmpl_best,
                    cpu_count=eff_cpu_count,
                    weight_by_sivar=True,
                    normalise_cols=False,
                    include_nuisance=True,
                )
                # Restrict nuisance columns to those with non-zero coefficients
                nz_nuis = out_coeffs[: self.temp_offset] != 0.0
                if not np.all(nz_nuis):
                    keep_cov_cols = np.concatenate(
                        [
                            nz_nuis,
                            np.ones(X_cov.shape[1] - self.temp_offset, dtype=bool),
                        ]
                    )
                    X_cov = X_cov[:, keep_cov_cols]
                    ok_cov[: self.temp_offset] &= nz_nuis

                gram_cov = (X_cov.T @ X_cov).toarray().astype(np.float64, copy=False)
            else:
                stacked_A = self._stacked_A
                self.data_model.forward_model(
                    best_spectra,
                    out=stacked_A[self.temp_offset :],
                    cpu_count=eff_cpu_count,
                )
                ok_cov = (np.sum(np.abs(stacked_A), axis=1) > 0.0) & (out_coeffs != 0.0)
                stacked_Ax = np.ascontiguousarray(stacked_A[ok_cov].T)
                np.multiply(stacked_Ax, sivar[:, np.newaxis], out=stacked_Ax)
                gram_cov = stacked_Ax.T @ stacked_Ax

            try:
                covar = _safe_invert(gram_cov)
                covard = np.sqrt(np.maximum(np.diag(covar), 0.0))
            except Exception:
                covard = np.zeros(int(ok_cov.sum()), dtype=float_dtype)

            coeffs_errs = np.zeros_like(out_coeffs)
            coeffs_errs[ok_cov] = covard.astype(float_dtype)

            best_chi2 = float(output_table["chi2"][best_iter])
            best_unique_temp = int(output_table["unique_temp"][best_iter])
            eff_dof = max(self.data_model.dof - best_unique_temp, 1)

            self.out_coeffs = out_coeffs
            self.coeffs_errs = coeffs_errs
            self.best_iter = best_iter
            self.best_chi2 = best_chi2
            self.best_unique_temp = best_unique_temp
            self.chi2nu = float(best_chi2 / eff_dof)

            # Populate post-fit model cache so save_fit / stacks / line maps reuse it
            self._evaluate_best_fit_models(cpu_count=eff_cpu_count, memmap=memmap)

            fit_hdf5_path = self.save_fit()

            if save_stacks:
                self.gen_stacked_spectra(
                    out_dir=multireg_out_dir,
                    cpu_count=eff_cpu_count,
                    memmap=memmap,
                )

            if save_lines:
                self.gen_line_maps(
                    use_lines=use_lines,
                    pline=pline,
                    out_dir=multireg_out_dir,
                    cpu_count=eff_cpu_count,
                    memmap=memmap,
                    disable_tqdm=disable_tqdm,
                )

            return fit_hdf5_path

    # ---------------------------------------------------------------------
    # Self-contained HDF5 archiving and loading
    # ---------------------------------------------------------------------

    def save_fit(
        self,
        filepath: PathLike | None = None,
        overwrite: bool = True,
    ) -> Path:
        """
        Save a self-contained HDF5 archive of the multi-region fit.

        The saved file embeds the observational `SpectralDataModel`
        backend, the region segmentation map, the photometric catalogue,
        the best-fit NNLS coefficients, and a serialised `TemplateSampler`
        state. Therefore, the stacked models and emission-line maps can be
        regenerated on any pixel scale without requiring the original input
        files, or re-running the fit.

        Parameters
        ----------
        filepath : PathLike, optional
            The destination path for the HDF5 file. If ``None`` (default),
            writes to
            ``<multireg_out_dir>/regions_<obj_id:05d>_z_<obj_z>_fit.hdf5``.
        overwrite : bool, optional
            If ``True`` (default), overwrite an existing file at
            ``filepath``.

        Returns
        -------
        Path
            The location of the written HDF5 file.

        Raises
        ------
        RuntimeError
            If `fit_at_z()` has not yet been run to populate
            ``out_coeffs``.
        """
        if not hasattr(self, "out_coeffs"):
            raise RuntimeError(
                "No fit results found. Run `fit_at_z()` before calling `save_fit()`."
            )

        if filepath is None:
            out_dir = getattr(
                self,
                "multireg_out_dir",
                getattr(self, "multiregion_dir", self.out_dir / "multiregion"),
            )
            out_dir.mkdir(exist_ok=True, parents=True)
            filepath = out_dir / f"regions_{self.obj_id:05d}_z_{self.obj_z}_fit.hdf5"
        else:
            filepath = Path(filepath)
            filepath.parent.mkdir(exist_ok=True, parents=True)

        if filepath.is_file() and not overwrite:
            return filepath

        self._get_spectra_for_seeds(self.best_model_seeds, self.best_id_shifts)

        phot_buf = io.StringIO()
        self.regions_phot_cat.write(phot_buf, format="ascii.ecsv")

        with (
            atomic_write_path(filepath) as tmp_filepath,
            h5py.File(tmp_filepath, "w") as f,
        ):
            grp_meta = f.create_group("meta")
            grp_meta.attrs["format_version"] = 2
            grp_meta.attrs["obj_id"] = int(self.obj_id)
            grp_meta.attrs["obj_z"] = float(self.obj_z)
            grp_meta.attrs["ra"] = float(self.ra)
            grp_meta.attrs["dec"] = float(self.dec)
            grp_meta.attrs["field_name"] = str(self.field_name)
            grp_meta.attrs["seed"] = int(self.seed)
            grp_meta.attrs["fit_background"] = bool(self.fit_bg)
            grp_meta.attrs["poly_order"] = int(self.poly_order)
            grp_meta.attrs["pedestal"] = float(self.pedestal)
            grp_meta.attrs["temp_offset"] = int(self.temp_offset)
            grp_meta.attrs["n_bg_rows"] = int(self.n_bg_rows)
            grp_meta.attrs["n_samples"] = int(self.n_samples)
            grp_meta.attrs["n_shifted"] = int(self.n_shifted)
            grp_meta.attrs["n_shifted_samples"] = int(self.n_shifted_samples)
            grp_meta.attrs["veldisp"] = float(self.veldisp)
            grp_meta.attrs["best_iter"] = int(self.best_iter)
            grp_meta.attrs["chi2"] = float(self.best_chi2)
            grp_meta.attrs["chi2nu"] = float(self.chi2nu)
            grp_meta.attrs["dof"] = int(self.data_model.dof)
            grp_meta.attrs["unique_temp"] = int(self.best_unique_temp)
            grp_meta.attrs["pline_json"] = dumps_numpy_json(self.pline)
            if self.binned_data_path is not None:
                grp_meta.attrs["binned_data_path"] = str(self.binned_data_path)
            if self.sed_fit_result is not None:
                grp_meta.attrs["sed_metadata_json"] = dumps_numpy_json(
                    self.sed_fit_result.metadata
                )

            self.data_model.to_hdf5(f.create_group("data_model"))

            grp_reg = f.create_group("regions")
            grp_reg.create_dataset(
                "seg_map", data=self.regions_seg_map, compression="gzip"
            )
            grp_reg.create_dataset("seg_ids", data=self.regions_seg_ids)
            grp_reg.attrs["seg_header"] = self.regions_seg_hdr.tostring()
            grp_reg.attrs["phot_cat_ecsv"] = phot_buf.getvalue()

            grp_res = f.create_group("fit_results")
            grp_res.create_dataset("out_coeffs", data=self.out_coeffs)
            grp_res.create_dataset("coeffs_errs", data=self.coeffs_errs)
            grp_res.create_dataset("best_model_seeds", data=self.best_model_seeds)
            grp_res.create_dataset("best_id_shifts", data=self.best_id_shifts)
            grp_res.create_dataset("spec_wavs", data=self.spec_wavs)
            if (
                hasattr(self, "output_table_path")
                and Path(self.output_table_path).is_file()
            ):
                grp_res.attrs["iterations_ecsv"] = Path(
                    self.output_table_path
                ).read_text()

            self.template_sampler.to_hdf5(f.create_group("template_sampler"))

        return filepath

    @classmethod
    def load_fit(
        cls,
        filepath: PathLike,
        out_dir: PathLike | None = None,
    ) -> Self:
        """
        Reconstruct a `MultiRegionFit` instance from an HDF5 file.

        Parameters
        ----------
        filepath : PathLike
            The path to the HDF5 archive written by `save_fit`.
        out_dir : PathLike, optional
            Override the output directory used when regenerating line maps
            or stacked spectra. If ``None`` (default), uses the parent
            directory of ``filepath``.

        Returns
        -------
        MultiRegionFit
            A restored fitter instance.
        """

        filepath = Path(filepath)
        obj = cls.__new__(cls)
        obj._stacked_A = None
        obj._memmap_path = None
        obj._A_nuis = None
        obj._backend_prepared = False
        obj._cached_spec_key = None
        obj._cached_best_full_model = None
        obj._cached_best_tmpl_model = None
        obj.beam_path = None

        with h5py.File(filepath, "r") as f:
            meta = f["meta"]
            obj.obj_id = int(meta.attrs["obj_id"])
            obj.obj_z = float(meta.attrs["obj_z"])
            obj.ra = float(meta.attrs["ra"])
            obj.dec = float(meta.attrs["dec"])
            obj.field_name = str(meta.attrs["field_name"])
            obj.seed = int(meta.attrs["seed"])
            obj.fit_bg = bool(meta.attrs["fit_background"])
            obj.poly_order = int(meta.attrs["poly_order"])
            obj.pedestal = float(meta.attrs["pedestal"])
            obj.temp_offset = int(meta.attrs["temp_offset"])
            obj.n_bg_rows = int(meta.attrs.get("n_bg_rows", 0))
            obj.n_samples = int(meta.attrs["n_samples"])
            obj.n_shifted = int(meta.attrs["n_shifted"])
            obj.n_shifted_samples = int(meta.attrs["n_shifted_samples"])
            obj.veldisp = float(meta.attrs["veldisp"])
            obj.best_iter = int(meta.attrs["best_iter"])
            obj.best_chi2 = float(meta.attrs["chi2"])
            obj.chi2nu = float(meta.attrs["chi2nu"])
            obj.best_unique_temp = int(meta.attrs["unique_temp"])
            obj.pline = loads_numpy_json(meta.attrs["pline_json"])

            obj.binned_data_path = (
                Path(meta.attrs["binned_data_path"])
                if "binned_data_path" in meta.attrs
                else None
            )
            if "sed_metadata_json" in meta.attrs:
                obj.sed_fit_result = SEDFitResult(
                    fitter_name="restored",
                    run_name=filepath.stem,
                    binned_data_path=obj.binned_data_path or filepath,
                    metadata=loads_numpy_json(meta.attrs["sed_metadata_json"]),
                )
            else:
                obj.sed_fit_result = None

            if "data_model" in f:
                obj.data_model = SpectralDataModel.load_from_hdf5(f["data_model"])
            else:
                raise KeyError("HDF5 archive does not contain 'data_model' group.")

            grp_reg = f["regions"]
            obj.regions_seg_map = grp_reg["seg_map"][:]
            obj.regions_seg_ids = grp_reg["seg_ids"][:]
            obj.regions_seg_hdr = fits.Header.fromstring(grp_reg.attrs["seg_header"])
            obj.regions_seg_wcs = WCS(obj.regions_seg_hdr)
            obj.regions_phot_cat = Table.read(
                grp_reg.attrs["phot_cat_ecsv"], format="ascii.ecsv"
            )
            obj.n_regions = len(obj.regions_phot_cat)

            grp_res = f["fit_results"]
            obj.out_coeffs = grp_res["out_coeffs"][:]
            obj.coeffs_errs = grp_res["coeffs_errs"][:]
            obj.best_model_seeds = grp_res["best_model_seeds"][:]
            obj.best_id_shifts = grp_res["best_id_shifts"][:]
            obj.spec_wavs = grp_res["spec_wavs"][:]

            obj.template_sampler = TemplateSampler.load_from_hdf5(f["template_sampler"])

        obj.multireg_out_dir = Path(out_dir) if out_dir is not None else filepath.parent
        obj.out_dir = obj.multireg_out_dir.parent
        obj.temp_dir = Path.cwd()
        return obj

    # ---------------------------------------------------------------------
    # Downstream science products (delegated to backend writers)
    # ---------------------------------------------------------------------

    def gen_stacked_spectra(
        self,
        out_dir: PathLike | None = None,
        filename: str | None = None,
        cpu_count: int = -1,
        memmap: bool = False,
    ) -> Path:
        """
        Generate and write stacked science, continuum, and nebular models.

        Parameters
        ----------
        out_dir : PathLike, optional
            The output directory for the FITS file. If ``None`` (default),
            uses ``self.multireg_out_dir``.
        filename : str, optional
            The output filename. If ``None`` (default), defaults to
            ``"regions_<obj_id:05d>_z_<obj_z>_stacked.fits"``.
        cpu_count : int, optional
            The number of worker threads for forward modelling, by default
            ``-1`` (all available).
        memmap : bool, optional
            Whether to use a memory-mapped fallback buffer, by default
            ``False``.

        Returns
        -------
        Path
            The path to the written stacked FITS file.
        """
        eff_cpu_count = resolve_n_cores(cpu_count)
        with limit_threadpools(eff_cpu_count):
            self._ensure_backend_prepared(run_qc=False, memmap=memmap)

            target_dir = (
                Path(out_dir)
                if out_dir is not None
                else getattr(
                    self,
                    "multireg_out_dir",
                    getattr(self, "multiregion_dir", self.out_dir / "multiregion"),
                )
            )
            target_dir.mkdir(exist_ok=True, parents=True)
            out_path = target_dir / (
                filename or f"regions_{self.obj_id:05d}_z_{self.obj_z}_stacked.fits"
            )

            masked_modelf, _ = self._evaluate_best_fit_models(
                cpu_count=eff_cpu_count, memmap=memmap
            )

            print("Generating nebular lines...")
            self.template_sampler.gen_emline_spectra(
                emline=None, cpu_count=eff_cpu_count
            )
            emline_spectra = np.asarray(
                self.template_sampler.model_emline_spectra, dtype=float_dtype
            ).reshape(self.n_regions, self._n_spec_per_region, len(self.spec_wavs))

            masked_nebularf = self._evaluate_model_from_spectra(
                emline_spectra,
                self.out_coeffs,
                cpu_count=eff_cpu_count,
                memmap=memmap,
                include_nuisance=False,
            )
            masked_contf = masked_modelf - masked_nebularf

            return self.data_model.save_model_products(
                out_path=out_path,
                full_model=masked_modelf,
                cont_model=masked_contf,
                neb_model=masked_nebularf,
                fit_meta=self._fit_summary_meta(),
                extra_header_items=self._sed_header_items(),
            )

    def gen_line_maps(
        self,
        use_lines: ArrayLike = CLOUDY_LINE_MAP,
        pline: dict[str, Any] | None = None,
        out_dir: PathLike | None = None,
        save_png: bool = True,
        cpu_count: int = -1,
        memmap: bool = False,
        disable_tqdm: bool | None = None,
        **backend_kwargs: Any,
    ) -> Path | None:
        """
        Generate drizzled 2D emission-line maps from the best-fit model.

        Parameters
        ----------
        use_lines : array_like of dict, optional
            A sequence of emission-line dictionaries containing
            ``"cloudy"``, ``"grizli"``, and ``"wave"`` keys. Defaults to
            ``CLOUDY_LINE_MAP``.
        pline : dict, optional
            Backend-specific parameters passed to the backend (e.g.
            ``{"pixscale": 0.03, "pixfrac": 0.8, "kernel": "lanczos3"}``).
            If ``None`` (default), uses ``self.pline`` when non-empty or
            delegates defaults to the backend.
        out_dir : PathLike, optional
            The output directory for the ``*.line.fits`` and PNG files. If
            ``None`` (default), uses ``self.multireg_out_dir``.
        save_png : bool, optional
            Whether to render a summary PNG figure (if supported by the
            backend), by default ``True``.
        cpu_count : int, optional
            The number of worker threads for forward modelling, by default
            ``-1`` (all available).
        memmap : bool, optional
            Whether to use a memory-mapped fallback buffer, by default
            ``False``.
        disable_tqdm : bool or None, optional
            Explicit override controlling the emission-line ``tqdm``
            progress bar. If ``None`` (default), delegates to
            `~wfss_tools.utils.tqdm_disabled`.
        **backend_kwargs : dict
            Additional keyword arguments forwarded to
            ``self.data_model.save_line_maps``.

        Returns
        -------
        Path or None
            The path to the generated ``*.line.fits`` file, or ``None`` if
            no lines fell within the grism wavelength coverage.
        """
        eff_cpu_count = resolve_n_cores(cpu_count)
        with limit_threadpools(eff_cpu_count):
            self._ensure_backend_prepared(run_qc=False, memmap=memmap)

            raw_pline = pline if pline is not None else getattr(self, "pline", None)
            eff_pline = dict(raw_pline) if raw_pline else None
            target_dir = (
                Path(out_dir)
                if out_dir is not None
                else getattr(
                    self,
                    "multireg_out_dir",
                    getattr(self, "multiregion_dir", self.out_dir / "multiregion"),
                )
            )
            target_dir.mkdir(exist_ok=True, parents=True)

            _, masked_modelf = self._evaluate_best_fit_models(
                cpu_count=eff_cpu_count, memmap=memmap
            )
            self._get_spectra_for_seeds(self.best_model_seeds, self.best_id_shifts)

            tmpl_coeffs = self.out_coeffs[self.temp_offset :]
            tmpl_errs = self.coeffs_errs[self.temp_offset :]
            nz_tmpl = (tmpl_coeffs != 0.0).reshape(
                self.n_regions, self._n_spec_per_region
            )

            line_key = getattr(self.template_sampler, "line_name_key", "cloudy")
            evaluated_lines: list[LineModelData] = []
            for l_v in tqdm(
                use_lines,
                desc="Generating emission line maps",
                total=len(use_lines),
                disable=tqdm_disabled(disable_tqdm),
            ):
                if not self.data_model.covers_wavelength(
                    l_v["wave"] * (1.0 + self.obj_z)
                ):
                    continue

                # Run through all the possible names (so far)
                emline_arg = l_v.get(
                    line_key,
                    l_v.get("cloudy", l_v.get("name", l_v.get("grizli"))),
                )
                self.template_sampler.gen_emline_spectra(
                    emline=emline_arg, cpu_count=eff_cpu_count
                )
                emline_spectra = np.asarray(
                    self.template_sampler.model_emline_spectra, dtype=float_dtype
                ).reshape(self.n_regions, self._n_spec_per_region, len(self.spec_wavs))

                if self._supports_sparse_csc:
                    X_line, _, ok_line = self.data_model.build_weighted_csc(
                        emline_spectra,
                        keep_mask=nz_tmpl,
                        cpu_count=eff_cpu_count,
                        weight_by_sivar=False,
                        normalise_cols=False,
                        include_nuisance=False,
                    )
                    masked_nebularf = np.asarray(
                        X_line @ tmpl_coeffs[ok_line], dtype=float_dtype
                    )
                    err_proj = np.asarray(
                        X_line @ tmpl_errs[ok_line], dtype=float_dtype
                    )
                else:
                    stacked_A = self._stacked_A
                    self.data_model.forward_model(
                        emline_spectra,
                        out=stacked_A[self.temp_offset :],
                        cpu_count=eff_cpu_count,
                    )
                    masked_nebularf = np.dot(tmpl_coeffs, stacked_A[self.temp_offset :])
                    err_proj = np.dot(tmpl_errs, stacked_A[self.temp_offset :])

                var_sum = float(np.nansum(err_proj**2))
                line_sn = (
                    float(np.nansum(masked_nebularf)) / np.sqrt(var_sum)
                    if var_sum > 0.0
                    else 0.0
                )
                masked_contf = masked_modelf - masked_nebularf

                evaluated_lines.append(
                    LineModelData(
                        name=str(l_v.get("name", l_v.get("grizli"))),
                        rest_wave=float(l_v["wave"]),
                        cont_model=masked_contf,
                        neb_model=masked_nebularf,
                        line_sn=line_sn,
                    )
                )

            return self.data_model.save_line_maps(
                out_dir=target_dir,
                lines=evaluated_lines,
                fit_meta=self._fit_summary_meta(),
                extra_header_items=self._sed_header_items(),
                save_png=save_png,
                pline=eff_pline,
                **backend_kwargs,
            )

    # ---------------------------------------------------------------------
    # Lifecycle management
    # ---------------------------------------------------------------------

    def close(self) -> None:
        """
        Release sampler pools, backend pools, and temporary memmap files.

        Ensure that all of these are cleanly destroyed when closing this
        class.
        """
        sampler = getattr(self, "template_sampler", None)
        if sampler is not None:
            sampler.close()
            self.template_sampler = None

        backend = getattr(self, "data_model", None)
        if backend is not None:
            backend.close()

        self._stacked_A = None
        memmap_path = getattr(self, "_memmap_path", None)
        if memmap_path is not None and memmap_path.is_file():
            try:
                memmap_path.unlink()
            except OSError:
                pass
            self._memmap_path = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        """
        Ensure that all attributes are correctly destroyed.
        """
        self.close()
