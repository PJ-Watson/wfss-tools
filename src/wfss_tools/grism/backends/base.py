"""Abstract interface for instrument-agnostic spectral data models."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import h5py
import numpy as np
from astropy.wcs import WCS
from numpy.typing import NDArray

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
    _registry: dict[str, type[SpectralDataModel]] = {}
    _builtin_backends: dict[str, tuple[str, str | None]] = {
        "grizli_multibeam": ("wfss_tools.grism.backends.grizli", "grizli"),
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
        return cls._registry[backend_type].from_hdf5(group)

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
