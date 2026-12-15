"""Abstract interface for instrument-agnostic spectral data models."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

import h5py
import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from wfss_tools.config import (
    ConfigSection,
    WFSSConfig,
    load_config,
    resolve_n_cores,
)

if TYPE_CHECKING:
    import scipy.sparse as sp

__all__ = ["LineModelData", "SpectralDataModel"]


@dataclass(frozen=True)
class LineModelData:
    """
    Evaluated 1D active-pixel models for a single emission line.

    Attributes
    ----------
    name : str
        The name of the emission line (e.g. ``"Ha"``, ``"OIII-5007"``).
    rest_wave : float
        The rest-frame vacuum wavelength of the emission line in Angstroms.
    cont_model : ndarray of float, shape (n_active,)
        The evaluated 1D continuum model across all active pixels.
    neb_model : ndarray of float, shape (n_active,)
        The evaluated 1D emission-line model across all active pixels.
    line_sn : float
        The integrated signal-to-noise ratio of the emission-line model.
    """

    name: str
    rest_wave: float
    cont_model: NDArray[np.floating]
    neb_model: NDArray[np.floating]
    line_sn: float


class SpectralDataModel(ABC):
    """
    The abstract base class handling observed spectral data.

    This encapsulates the observations, forward modelling, serialisation,
    and any instrument-specific post-processing.
    """

    backend_type: str = "base"
    config_cls: type[ConfigSection] = ConfigSection
    prefers_all_cores: bool = False
    _registry: dict[str, type[SpectralDataModel]] = {}
    _builtin_backends: dict[str, tuple[str, str | None]] = {
        "grizli_multibeam": ("wfss_tools.backends.grizli", "grizli"),
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls, "backend_type", "base") != "base":
            SpectralDataModel._registry[cls.backend_type] = cls

    # ---------------------------------------------------------------------
    # Observed 1D vectors over active (unmasked) data points
    # ---------------------------------------------------------------------
    @property
    @abstractmethod
    def sci(self) -> NDArray[np.floating]:
        """
        Flattened observed science values (e.g. fluxes).

        Returns
        -------
        ndarray of float, shape (n_active,)
            Observed science values over active pixels.
        """

    @property
    @abstractmethod
    def ivar(self) -> NDArray[np.floating]:
        """
        Flattened inverse-variance array.

        Returns
        -------
        ndarray of float, shape (n_active,)
            Inverse-variances for all active pixels.
        """

    @property
    def sivar(self) -> NDArray[np.floating]:
        """
        Flattened square-root inverse variance.

        Returns
        -------
        ndarray of float, shape (n_active,)
            The square-root inverse-variances for all active pixels.
        """
        return np.sqrt(np.maximum(self.ivar, 0.0))

    @property
    @abstractmethod
    def weight(self) -> NDArray[np.floating]:
        """
        Flattened pixel weights (e.g. contamination down-weighting).

        Returns
        -------
        ndarray of float, shape (n_active,)
            The weights for all active pixels.
        """

    @property
    def n_active(self) -> int:
        """The number of unmasked pixels/channels used in the fit."""
        return int(self.sci.size)

    @property
    @abstractmethod
    def dof(self) -> int:
        """The degrees of freedom prior to subtracting active templates."""

    @property
    @abstractmethod
    def ra(self) -> float:
        """The target Right Ascension in degrees."""

    @property
    @abstractmethod
    def dec(self) -> float:
        """The target Declination in degrees."""

    # ---------------------------------------------------------------------
    # Instrument capability, coverage, pedestal, and reference geometry
    # ---------------------------------------------------------------------
    @property
    def supports_sparse(self) -> bool:
        """Whether this backend implements `build_weighted_csc`."""
        return False

    @property
    def active_region_mask(self) -> NDArray[np.bool_] | None:
        """
        A mask of spatial regions with non-zero footprint, or ``None``.
        """
        return None

    @property
    def wavelength_intervals(self) -> list[tuple[float, float]] | None:
        """
        Observed-frame wavelength intervals covered by the backend.

        Returns
        -------
        list of tuple of float or None
            Merged ``(lam_min, lam_max)`` intervals in Angstroms, or
            ``None`` if wavelength coverage is not specified.
        """
        return None

    def covers_wavelength(
        self, obs_wave: float | ArrayLike
    ) -> bool | NDArray[np.bool_]:
        """
        Check if observed-frame wavelength(s) fall within backend coverage.

        Parameters
        ----------
        obs_wave : float or array_like of float
            Observed-frame wavelength(s) in Angstroms.

        Returns
        -------
        bool or ndarray of bool
            ``True`` for wavelengths falling inside at least one interval
            in `wavelength_intervals` (or always ``True`` when
            `wavelength_intervals` is ``None``). Returns a scalar ``bool``
            for scalar input.
        """
        intervals = self.wavelength_intervals
        is_scalar = np.ndim(obs_wave) == 0
        arr = np.atleast_1d(np.asarray(obs_wave, dtype=np.float64))

        if intervals is None:
            covered = np.ones(arr.shape, dtype=bool)
        elif len(intervals) == 0:
            covered = np.zeros(arr.shape, dtype=bool)
        else:
            covered = np.zeros(arr.shape, dtype=bool)
            for lo, hi in intervals:
                covered |= (arr >= lo) & (arr <= hi)

        if is_scalar:
            return bool(covered.item())
        return covered

    @property
    def default_spec_wavs(self) -> NDArray[np.floating] | None:
        """
        The default observed-frame template wavelength grid in Angstroms.

        In general, this should be implemented by subclasses. The default
        wavelength spacing of 22.5 Angstroms is an approximate 2x
        oversampling of the JWST/NIRISS trace.

        Returns
        -------
        ndarray of float or None
            A uniform 22.5 Angstroms grid spanning `wavelength_intervals`
            if defined, otherwise ``None``.
        """
        intervals = self.wavelength_intervals
        if not intervals:
            return None
        lo = min(a for a, _ in intervals)
        hi = max(b for _, b in intervals)
        step = 22.5
        return np.arange(lo, hi + 0.5 * step, step, dtype=np.float64)

    @property
    def resolution_curve(self) -> NDArray[np.floating] | None:
        """
        Optional two-column ``(wavelength, R)`` spectral resolution curve.
        """
        return None

    @property
    def background_pedestal(self) -> float:
        """Additive pedestal applied during NNLS background fitting."""
        return 0.0

    @property
    def reference_wcs(self) -> WCS:
        """
        Reference astrometric WCS used to align ancillary direct imaging.

        Returns
        -------
        WCS
            Target astrometric WCS for direct-image alignment.

        Raises
        ------
        NotImplementedError
            If the backend subclass does not define a reference WCS.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define `reference_wcs`."
        )

    @property
    def reference_shape(self) -> tuple[int, int]:
        """
        Reference ``(ny, nx)`` image shape matching `reference_wcs`.

        Returns
        -------
        tuple of int
            Target image dimensions ``(ny, nx)``.

        Raises
        ------
        NotImplementedError
            If the backend subclass does not define a reference image
            shape.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define `reference_shape`."
        )

    @property
    def reference_seg_map(self) -> NDArray[np.integer] | None:
        """Optional 2D segmentation map aligned to `reference_wcs`."""
        return None

    # ---------------------------------------------------------------------
    # Fit preparation & forward modelling
    # ---------------------------------------------------------------------
    @abstractmethod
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
        Prepare for the forward-model fit.

        This should prepare any nuisance basis vectors (e.g. polynomials,
        background components) that do not depend on the iteration, and
        precompute any forward-model operators if required.

        Parameters
        ----------
        spec_wavs : ndarray of float, shape (n_wavs,)
            Observed-frame template wavelength grid in Angstroms.
        seg_map : ndarray of int, shape (ny, nx)
            The 2D integer segmentation map defining the spatial regions.
        seg_wcs : WCS
            An astropy WCS instance corresponding to ``seg_map``.
        seg_ids : ndarray of int, shape (n_regions,)
            Ordered 1D array of region IDs matching the template sampler.
        fit_background : bool, optional
            Include additive background basis rows, by default ``True``.
        poly_order : int, optional
            Polynomial continuum nuisance order, by default ``0``.
        run_qc : bool, optional
            Run backend-specific quality control (e.g. bad-PA rejection).
            Set ``False`` when restoring a saved fit. By default ``True``.
        **kwargs : dict
            Additional backend-specific preparation keyword arguments.

        Returns
        -------
        A_nuisance : ndarray of float, shape (n_nuisance, n_active)
            Nuisance design matrix over active pixels.
        n_bg_rows : int
            Number of leading rows in ``A_nuisance`` corresponding to
            additive background terms (a pedestal component is added to
            these during the NNLS fit, to allow for small negative
            background terms).
        """

    @abstractmethod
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
            Pre-allocated output buffer populated in place.
        cpu_count : int, optional
            Worker processes or threads to use. ``1`` runs on only a single
            process, and does not construct any pool of workers, whilst
            ``cpu_count < 0`` uses all CPUs. By default ``1``.
        """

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
        Disperse templates directly into a sparse CSC design matrix.

        Parameters
        ----------
        model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
            Template spectra per spatial region.
        keep_mask : ndarray of bool, shape (n_regions, n_samples), optional
            Boolean mask specifying which templates to forward-model, by
            default ``None``.
        cpu_count : int, optional
            Number of worker threads or processes, by default ``1``.
        weight_by_sivar : bool, optional
            Multiply entries by `sivar`, by default ``True``.
        normalise_cols : bool, optional
            L2-normalise columns to unit norm, by default ``True``.
        include_nuisance : bool, optional
            Prepend nuisance basis columns ahead of templates, by default
            ``True``.

        Returns
        -------
        X_csc : scipy.sparse.csc_matrix, shape (n_active, n_ok)
            Sparse CSC design matrix.
        col_norms : ndarray of float, shape (n_ok,)
            Pre-normalisation L2 column norms.
        full_ok_mask : ndarray of bool, shape (n_total_cols,)
            Boolean mask mapping ``X_csc`` columns back to the full
            coefficients.

        Raises
        ------
        NotImplementedError
            If the backend subclass does not support sparse CSC assembly.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement `build_weighted_csc()`."
        )

    def apply_nuisance_coeffs(self, nuisance_coeffs: NDArray[np.floating]) -> None:
        """
        Store fitted nuisance parameters on the underlying data object.

        Parameters
        ----------
        nuisance_coeffs : ndarray of float, shape (n_nuisance,)
            The fitted coefficients corresponding to the rows of
            ``A_nuisance``.
        """

    # ---------------------------------------------------------------------
    # HDF5 serialisation and loading
    # ---------------------------------------------------------------------
    @abstractmethod
    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise the observational data and backend configuration to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group in which datasets and attributes are written.
        """

    @classmethod
    @abstractmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct a backend instance from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group written by `to_hdf5`.

        Returns
        -------
        Self
            The reconstructed backend instance.
        """

    @classmethod
    def _resolve_backend_cls(cls, backend_type: str) -> type[SpectralDataModel]:
        """
        Look up a registered backend class.

        This also lazily imports any built-in modules if needed.

        Parameters
        ----------
        backend_type : str
            Registered backend identifier (e.g. ``"grizli_multibeam"``).

        Returns
        -------
        type of SpectralDataModel
            The resolved backend class.

        Raises
        ------
        ImportError
            If the built-in module for ``backend_type`` cannot be
            imported due to missing optional dependencies.
        ValueError
            If ``backend_type`` is not registered in
            `SpectralDataModel._registry`.
        """
        if backend_type not in cls._registry and backend_type in cls._builtin_backends:
            module_path, extra_name = cls._builtin_backends[backend_type]
            try:
                importlib.import_module(module_path)
            except ImportError as exc:
                extra_hint = (
                    " Install the optional dependency with "
                    f"`pip install wfss-tools[{extra_name}]`."
                    if extra_name
                    else ""
                )
                raise ImportError(
                    f"Cannot load `backend_type` '{backend_type}': failed to import "
                    f"'{module_path}'.{extra_hint}"
                ) from exc
        if backend_type not in cls._registry:
            raise ValueError(
                f"Unknown `backend_type` '{backend_type}'. "
                f"Registered backends: {list(cls._registry.keys())}"
            )
        return cls._registry[backend_type]

    @classmethod
    def validate_plugin_config(cls, config: WFSSConfig) -> ConfigSection:
        """
        Validate the plugin-specific ``[backend.<type>]`` config subtable.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        ConfigSection
            The validated plugin configuration dataclass.
        """
        return cls.config_cls.from_dict(config.backend.plugin_dict(cls.backend_type))

    @classmethod
    def warmup_cache(cls) -> list[str]:
        """
        Warm compiled kernels or runtime caches before forking/spawning.

        Subclasses using JIT/XLA runtimes (e.g. Numba or JAX) may override
        this hook to pre-compile kernels once in the parent process.

        Returns
        -------
        list[str]
            Identifiers of the warmed kernels or caches.
        """
        return []

    @classmethod
    def plan_fitting_resources(
        cls,
        config: WFSSConfig,
        *,
        n_items: int = 1,
        worker_cap: int | None = None,
    ) -> tuple[int, int, int, int]:
        """
        Plan Stage 3 worker processes, per-worker cores, and NNLS threads.

        Whilst unlikely, this can also be modified by subclasses if the
        default core/thread slicing is suboptimal for any particular
        backend.

        Parameters
        ----------
        config : WFSSConfig
            Normalised workflow configuration dataclass.
        n_items : int, optional
            Number of objects queued for Stage 3 fitting, by default ``1``.
        worker_cap : int | None, optional
            Optional worker cap combining ``resources.max_workers`` and
            ``fitting.n_workers``, by default ``None``.

        Returns
        -------
        total_cores : int
            Resolved Stage 3 CPU core budget.
        n_workers : int
            Number of parallel Stage 3 worker processes.
        threads_per_worker : int
            CPU core/thread slice allocated to each Stage 3 worker.
        nnls_threads : int
            OpenMP thread limit forwarded to the Stage 3 NNLS solver.
        """
        fit_spec = (
            config.fitting.n_cores
            if config.fitting.n_cores is not None
            else config.resources.n_cores
        )
        total_cores = resolve_n_cores(fit_spec)
        nnls_spec = config.fitting.nnls.threads

        if n_items <= 0:
            nnls_threads = (
                min(resolve_n_cores(nnls_spec), total_cores)
                if nnls_spec is not None
                else min(total_cores, 8)
            )
            return total_cores, 0, total_cores, max(1, nnls_threads)

        if n_items == 1 or cls.prefers_all_cores:
            n_workers = 1
        else:
            limits = [total_cores, n_items]
            if worker_cap is not None:
                limits.append(int(worker_cap))
            n_workers = max(1, min(limits))

        threads_per_worker = max(1, total_cores // n_workers)
        nnls_threads = (
            min(resolve_n_cores(nnls_spec), threads_per_worker)
            if nnls_spec is not None
            else min(threads_per_worker, 8)
        )
        return total_cores, n_workers, threads_per_worker, max(1, nnls_threads)

    @classmethod
    def apply_worker_core_budget(
        cls,
        cfg_dict: dict[str, Any],
        n_cores: int,
        *,
        nnls_threads: int = 1,
        **overrides: Any,
    ) -> dict[str, Any]:
        """
        Apply per-worker core and NNLS thread limits to a config dict.

        Parameters
        ----------
        cfg_dict : dict[str, Any]
            A mutable deep-copied serialised `WFSSConfig` dictionary.
        n_cores : int
            The CPU core count assigned to this worker.
        nnls_threads : int, optional
            OpenMP thread count passed to ``fitting.nnls.threads``, by
            default ``1``.
        **overrides : Any, optional
            Any additional backend-specific worker overrides.

        Returns
        -------
        dict[str, Any]
            Updated configuration dictionary.
        """
        del overrides
        cfg_dict.setdefault("resources", {})["n_cores"] = int(n_cores)
        fit_dict = cfg_dict.setdefault("fitting", {})
        fit_dict["n_cores"] = int(n_cores)
        fit_dict.setdefault("nnls", {})["threads"] = int(nnls_threads)
        return cfg_dict

    @classmethod
    def _from_config(cls, config: WFSSConfig, **kwargs: Any) -> Self:
        """
        Construct an instance of this backend subclass from a config.

        Parameters
        ----------
        config : WFSSConfig
            Normalised configuration dataclass.
        **kwargs : dict, optional
            Additional backend-specific construction keyword arguments.

        Returns
        -------
        Self
            An initialised backend subclass instance.

        Raises
        ------
        NotImplementedError
            If the backend subclass does not implement ``_from_config()``.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement `_from_config()`."
        )

    @classmethod
    def from_config(
        cls,
        config: WFSSConfig | Mapping[str, Any] | PathLike | str,
        backend_type: str | None = None,
        **kwargs: Any,
    ) -> SpectralDataModel:
        """
        Construct a registered backend subclass from a configuration.

        Parameters
        ----------
        config : WFSSConfig, Mapping, PathLike, or str
            Configuration dataclass, mapping, or path to a TOML file.
        backend_type : str, optional
            Explicit backend identifier overriding ``config.backend.type``,
            by default ``None``.
        **kwargs : dict, optional
            Additional keyword arguments forwarded to the backend's
            ``_from_config`` constructor.

        Returns
        -------
        SpectralDataModel
            An initialised backend subclass instance.

        Raises
        ------
        ImportError
            If the requested built-in backend requires missing optional
            dependencies.
        ValueError
            If the resolved ``backend_type`` is not registered.
        NotImplementedError
            If the resolved backend class does not implement
            ``_from_config()``.
        """
        cfg = load_config(config)
        eff_type = backend_type if backend_type is not None else cfg.backend.type
        backend_cls = cls._resolve_backend_cls(str(eff_type))
        return backend_cls._from_config(cfg, **kwargs)

    @classmethod
    def load_from_hdf5(cls, group: h5py.Group) -> SpectralDataModel:
        """
        Reconstruct the appropriate registered backend subclass from HDF5.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group written by `to_hdf5`.

        Returns
        -------
        SpectralDataModel
            An initialised backend subclass instance.

        Raises
        ------
        ValueError
            If ``group.attrs["backend_type"]`` is not registered in
            `SpectralDataModel._registry`.
        """
        backend_type = group.attrs["backend_type"]
        if isinstance(backend_type, bytes):
            backend_type = backend_type.decode("utf-8")
        return cls._resolve_backend_cls(backend_type).from_hdf5(group)

    # ---------------------------------------------------------------------
    # Optional instrument-specific post-processing
    # ---------------------------------------------------------------------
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
        Write instrument-native 2D/3D model products (e.g. stacked FITS).

        Parameters
        ----------
        out_path : Path
            The destination filepath for the output product.
        full_model : ndarray of float, shape (n_active,)
            The best-fit full 1D model (templates plus nuisance terms) over
            active pixels.
        cont_model : ndarray of float, shape (n_active,)
            The best-fit continuum-only 1D model over active pixels.
        neb_model : ndarray of float, shape (n_active,)
            The best-fit nebular emission-line 1D model over active pixels.
        fit_meta : dict
            Summary fit statistics (e.g. ``obj_id``, ``obj_z``, ``chi2``,
            ``dof``, ``unique_temp``, ``chi2nu``).
        extra_header_items : dict, optional
            Any additional keyword entries to record (e.g. in FITS headers
            or HDF5 metadata), by default ``None``.

        Returns
        -------
        Path
            The path to the written model product file.

        Raises
        ------
        NotImplementedError
            If the backend subclass does not support model product export.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement `save_model_products()`."
        )

    def save_line_maps(
        self,
        out_dir: Path,
        lines: list[LineModelData],
        fit_meta: dict[str, Any],
        extra_header_items: dict[str, Any] | None = None,
        save_png: bool = True,
        **kwargs: Any,
    ) -> Path | None:
        """
        Write 2D emission-line maps (e.g. drizzled line FITS and PNG).

        Parameters
        ----------
        out_dir : Path
            The output directory for the generated line-map files.
        lines : list of LineModelData
            Evaluated continuum and nebular models for each covered line.
        fit_meta : dict
            Summary fit statistics recorded in output headers.
        extra_header_items : dict, optional
            Any additional keyword entries to record (e.g. in FITS headers
            or HDF5 metadata), by default ``None``.
        save_png : bool, optional
            Whether to render a summary diagnostic PNG figure (if
            supported), by default ``True``.
        **kwargs : dict
            Any additional backend-specific export options.

        Returns
        -------
        Path or None
            The path to the written line-map file, or ``None`` if ``lines``
            is empty.

        Raises
        ------
        NotImplementedError
            If the backend subclass does not support emission-line map
            export.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement `save_line_maps()`."
        )

    # ---------------------------------------------------------------------
    # Lifecycle management
    # ---------------------------------------------------------------------
    def close(self) -> None:
        """Release any worker pools or shared-memory allocations."""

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
        self.close()
