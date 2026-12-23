"""Shared synthetic datasets, mock plugins, and pytest fixtures."""

from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from wfss_tools.backends.base import LineModelData, SpectralDataModel
from wfss_tools.config import (
    ConfigSection,
    WFSSConfig,
    load_config,
    resolve_paths,
    validate_bool,
    validate_int,
    validate_number,
)
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.grizli import GrizliTemplateSampler
from wfss_tools.sed.base import SEDFitResult, SEDFitter2D
from wfss_tools.utils import atomic_write_path, dumps_numpy_json, loads_numpy_json


def make_tan_wcs(
    shape: tuple[int, int] = (24, 24),
    crval: tuple[float, float] = (10.0, -20.0),
    pixscale_arcsec: float = 0.06,
) -> WCS:
    """
    Create a simple North-aligned TAN celestial WCS for synthetic tests.

    Parameters
    ----------
    shape : tuple of int, optional
        Image dimensions ``(ny, nx)``. By default ``(24, 24)``.
    crval : tuple of float, optional
        Reference sky coordinates ``(ra, dec)`` in degrees. By default
        ``(10.0, -20.0)``.
    pixscale_arcsec : float, optional
        Pixel scale in arcseconds per pixel. By default ``0.06``.

    Returns
    -------
    WCS
        Initialised 2D celestial `~astropy.wcs.WCS`.
    """
    ny, nx = shape
    scale_deg = pixscale_arcsec / 3600.0
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    wcs.wcs.crval = [float(crval[0]), float(crval[1])]
    wcs.wcs.cdelt = [-scale_deg, scale_deg]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.set()
    wcs._naxis = [nx, ny]
    return wcs


def create_synthetic_imaging_dataset(
    base_dir: Path,
    obj_ids: tuple[int, ...] = (101,),
    shape: tuple[int, int] = (24, 24),
) -> dict[str, Any]:
    """
    Write multi-band synthetic FITS cutouts, seg map, and YAML index.

    Parameters
    ----------
    base_dir : Path
        Root directory in which synthetic inputs are written.
    obj_ids : tuple of int, optional
        Object IDs painted into the segmentation map. By default ``(101,)``.
    shape : tuple of int, optional
        Image dimensions ``(ny, nx)``. By default ``(24, 24)``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``wcs``, ``shape``, ``seg_map``,
        ``seg_path``, ``info_yaml_path``, and ``info_dict``.
    """
    base_dir = Path(base_dir)
    img_dir = base_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    wcs = make_tan_wcs(shape=shape)
    header = wcs.to_header()
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]

    seg_map = np.zeros(shape, dtype=np.int32)
    for idx, oid in enumerate(obj_ids):
        cy = ny * 0.5 + (idx - (len(obj_ids) - 1) / 2.0) * 6.0
        cx = nx * 0.5
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 4.5**2
        seg_map[mask] = int(oid)

    seg_path = base_dir / "seg_map.fits"
    fits.writeto(seg_path, seg_map, header=header, overwrite=True)

    # Distinct colour profiles across three bands for colour-space binning
    band_specs = {
        "band-a": (
            20.0
            + 15.0 * np.exp(-((yy - ny * 0.45) ** 2 + (xx - nx * 0.45) ** 2) / 10.0),
            "F115W",
        ),
        "band-b": (
            35.0
            + 20.0 * np.exp(-((yy - ny * 0.50) ** 2 + (xx - nx * 0.50) ** 2) / 12.0),
            "F150W",
        ),
        "band-c": (
            25.0
            + 18.0 * np.exp(-((yy - ny * 0.55) ** 2 + (xx - nx * 0.55) ** 2) / 10.0),
            "F200W",
        ),
    }

    rel_info: dict[str, dict[str, Any]] = {}
    abs_info: dict[str, dict[str, Any]] = {}
    for band_name, (sci_arr, filt_code) in band_specs.items():
        sci = np.where(seg_map > 0, sci_arr, 1.0).astype(np.float32)
        var = np.full(shape, 0.25, dtype=np.float32)

        band_hdr = header.copy()
        band_hdr["TELESCOP"] = "TEST"
        band_hdr["INSTRUME"] = "CAM"
        band_hdr["DETECTOR"] = "DET1"
        band_hdr["FILTER"] = filt_code

        sci_rel = Path("images") / f"{band_name}_{filt_code.lower()}_sci.fits"
        var_rel = Path("images") / f"{band_name}_{filt_code.lower()}_var.fits"
        fits.writeto(base_dir / sci_rel, sci, header=band_hdr, overwrite=True)
        fits.writeto(base_dir / var_rel, var, header=band_hdr, overwrite=True)

        meta_base = {
            "filt": filt_code,
            "pupil": "CLEAR",
            "detector": "DET1",
            "instrument": "CAM",
            "telescope": "TEST",
        }
        rel_info[band_name] = {
            **meta_base,
            "sci": str(sci_rel),
            "var": str(var_rel),
        }
        abs_info[band_name] = {
            **meta_base,
            "sci": str(base_dir / sci_rel),
            "var": str(base_dir / var_rel),
        }

    info_yaml_path = base_dir / "photometry_info.yaml"
    with open(info_yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(rel_info, fh, sort_keys=False)

    return {
        "wcs": wcs,
        "shape": shape,
        "seg_map": seg_map,
        "seg_path": seg_path,
        "info_yaml_path": info_yaml_path,
        "info_dict": abs_info,
        "rel_info_dict": rel_info,
    }


def write_three_region_binned_fits(
    out_path: Path,
    *,
    ra: float = 150.0,
    dec: float = 2.0,
    pixscale_arcsec: float = 0.06,
) -> dict[str, Any]:
    """
    Write a minimal 3-region binned photometry and ``SEG_MAP`` FITS file.

    Parameters
    ----------
    out_path : Path
        Destination FITS path (parent directories are created as needed).
    ra : float, optional
        Reference Right Ascension in degrees. By default ``150.0``.
    dec : float, optional
        Reference Declination in degrees. By default ``2.0``.
    pixscale_arcsec : float, optional
        Pixel scale in arcseconds per pixel. By default ``0.06``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``wcs``, ``shape``, and ``seg_map``.
    """
    shape = (24, 24)
    wcs = make_tan_wcs(shape=shape, crval=(ra, dec), pixscale_arcsec=pixscale_arcsec)
    seg_map = np.zeros(shape, dtype=np.int32)
    # Region 1: central nucleus; Regions 2 & 3: east and west wings
    seg_map[10:15, 10:15] = 1
    seg_map[10:15, 15:20] = 2
    seg_map[10:15, 5:10] = 3

    phot_tbl = Table(
        {
            "bin_id": np.array([1, 2, 3], dtype=np.int32),
            "flux_band_a": np.array([10.0, 5.0, 5.0]),
            "err_band_a": np.array([0.5, 0.5, 0.5]),
        }
    )

    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU(phot_tbl, name="PHOT_CAT"),
            fits.ImageHDU(data=seg_map, header=wcs.to_header(), name="SEG_MAP"),
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdul.writeto(out_path, overwrite=True)
    return {"wcs": wcs, "shape": shape, "seg_map": seg_map}


def make_standalone_grizli_sampler(
    tmp_path: Path,
    line_names: list[str] | tuple[str, ...],
    spec_wavs: NDArray[np.floating],
    *,
    region_ids: list[str] | tuple[str, ...] = ("1",),
    line_fluxes: list[NDArray[np.floating]] | None = None,
    veldisp: float = 50.0,
    seed: int = 42,
    filename: str = "grizli_standalone.h5",
) -> GrizliTemplateSampler:
    """
    Create a standalone `GrizliTemplateSampler` by round-tripping through HDF5.

    Prepends a flat continuum template (``"fsps_cont_0"``) ahead of the
    requested emission-line templates.

    Parameters
    ----------
    tmp_path : Path
        Directory in which the temporary HDF5 archive is written.
    line_names : list or tuple of str
        Native `grizli` emission-line template names (e.g. ``"line Ha"``).
    spec_wavs : ndarray of float
        Observed-frame wavelength grid in Angstroms.
    region_ids : list or tuple of str, optional
        Ordered spatial region IDs. By default ``("1",)``.
    line_fluxes : list of ndarray or None, optional
        Optional explicit flux arrays matching ``line_names``. If ``None``
        (default), distinct delta-spike templates are generated.
    veldisp : float, optional
        Stored velocity dispersion in km/s. By default ``50.0``.
    seed : int, optional
        Base PRNG seed stored in HDF5 attributes. By default ``42``.
    filename : str, optional
        Output HDF5 filename inside ``tmp_path``. By default
        ``"grizli_standalone.h5"``.

    Returns
    -------
    GrizliTemplateSampler
        Reconstructed standalone empirical template sampler.
    """
    wavs_arr = np.asarray(spec_wavs, dtype=np.float64)
    n_t = 1 + len(line_names)
    flux_arr = np.zeros((n_t, len(wavs_arr)), dtype=np.float64)
    flux_arr[0] = 1.0  # continuum

    if line_fluxes is not None:
        if len(line_fluxes) != len(line_names):
            raise ValueError(
                f"`line_fluxes` length ({len(line_fluxes)}) must match "
                f"`line_names` length ({len(line_names)})."
            )
        for idx, arr in enumerate(line_fluxes, start=1):
            flux_arr[idx] = np.asarray(arr, dtype=np.float64)
    else:
        for idx in range(1, n_t):
            flux_arr[idx, (idx * 5) % len(wavs_arr)] = float(idx)

    names = ["fsps_cont_0", *line_names]
    is_line = np.array([False] + [True] * len(line_names), dtype=bool)
    h5_path = tmp_path / filename

    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as f:
        grp = f.create_group("sampler")
        grp.attrs["sampler_type"] = "grizli"
        grp.attrs["veldisp"] = float(veldisp)
        grp.attrs["seed"] = int(seed)
        grp.create_dataset(
            "posterior_ids",
            data=np.asarray(region_ids, dtype=object),
            dtype=str_dtype,
        )
        grp.create_dataset(
            "temp_names",
            data=np.asarray(names, dtype=object),
            dtype=str_dtype,
        )
        grp.create_dataset("spec_wavs", data=wavs_arr)
        grp.create_dataset("temp_flux_arr", data=flux_arr)
        grp.create_dataset("temp_is_line", data=is_line)

    with h5py.File(h5_path, "r") as f:
        return GrizliTemplateSampler.from_hdf5(f["sampler"], cpu_count=1)


@dataclass
class MockBackendConfig(ConfigSection):
    """
    Plugin configuration schema for ``[backend.mock_spectral]``.

    Attributes
    ----------
    n_channels : int
        Number of active spectral pixels simulated by the backend.
    sparse : bool
        If ``True``, advertise ``supports_sparse = True`` and expose
        ``build_weighted_csc``.
    pedestal : float
        Additive background pedestal returned by ``background_pedestal``.
    """

    n_channels: int = 48
    sparse: bool = False
    pedestal: float = 0.05

    def __post_init__(self) -> None:
        self.n_channels = validate_int(
            self.n_channels, "backend.mock_spectral.n_channels", min_value=8
        )
        self.sparse = validate_bool(self.sparse, "backend.mock_spectral.sparse")
        self.pedestal = validate_number(
            self.pedestal,
            "backend.mock_spectral.pedestal",
            min_value=0.0,
            as_float=True,
        )


class MockDataModel(SpectralDataModel):
    """
    Instrument-agnostic mock ``SpectralDataModel`` for core tests.

    Parameters
    ----------
    sci : ndarray of float, shape (n_active,), optional
        Observed 1D data vector. If ``None``, a zero vector of length
        ``n_channels`` is created.
    ivar : ndarray of float, shape (n_active,), optional
        Inverse-variance vector. Defaults to ones.
    weight : ndarray of float, shape (n_active,), optional
        Pixel weight vector. Defaults to ones.
    n_channels : int, optional
        Number of active pixels when ``sci`` is ``None``. By default ``48``.
    sparse : bool, optional
        Whether `build_weighted_csc` is enabled. By default ``False``.
    pedestal : float, optional
        Background pedestal value. By default ``0.05``.
    ref_wcs : WCS, optional
        Reference astrometric WCS. Defaults to a `(24, 24)` TAN WCS.
    ref_shape : tuple of int, optional
        Reference `(ny, nx)` image shape. By default ``(24, 24)``.
    ref_seg_map : ndarray of int, optional
        Optional 2D segmentation map aligned with ``ref_wcs``.
    """

    backend_type: str = "mock_spectral"
    config_cls: type[ConfigSection] = MockBackendConfig

    def __init__(
        self,
        sci: NDArray[np.floating] | None = None,
        ivar: NDArray[np.floating] | None = None,
        weight: NDArray[np.floating] | None = None,
        n_channels: int = 48,
        sparse: bool = False,
        pedestal: float = 0.05,
        ref_wcs: WCS | None = None,
        ref_shape: tuple[int, int] = (24, 24),
        ref_seg_map: NDArray[np.integer] | None = None,
    ) -> None:
        n_act = int(n_channels) if sci is None else int(len(sci))
        self._sci = (
            np.zeros(n_act, dtype=np.float64)
            if sci is None
            else np.asarray(sci, dtype=np.float64)
        )
        self._ivar = (
            np.ones(n_act, dtype=np.float64)
            if ivar is None
            else np.asarray(ivar, dtype=np.float64)
        )
        self._weight = (
            np.ones(n_act, dtype=np.float64)
            if weight is None
            else np.asarray(weight, dtype=np.float64)
        )
        self._sparse = bool(sparse)
        self._pedestal = float(pedestal)
        self._ref_shape = tuple(int(s) for s in ref_shape)
        self._ref_wcs = (
            ref_wcs if ref_wcs is not None else make_tan_wcs(self._ref_shape)
        )
        self._ref_seg_map = (
            None if ref_seg_map is None else np.asarray(ref_seg_map, dtype=np.int32)
        )
        self.fit_bg = True
        self.poly_order = 0
        self.n_bg_rows = 0
        self.nuisance_coeffs: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._A_nuis: NDArray[np.float64] = np.empty((0, n_act), dtype=np.float64)
        self._n_regions = 0
        self._region_slices: list[slice] = []
        self._spec_wavs: NDArray[np.float64] = self.default_spec_wavs

    @classmethod
    def _from_config(
        cls,
        config: WFSSConfig,
        beam_path: PathLike | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Construct `MockDataModel` from ``[backend.mock_spectral]``.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.
        beam_path : PathLike or None, optional
            Unused compatibility parameter. By default ``None``.
        **kwargs : Any
            Optional constructor overrides.

        Returns
        -------
        Self
            Initialised `MockDataModel` instance.
        """
        del beam_path
        cfg = load_config(config)
        b_cfg = cfg.backend.plugin_config(cls.backend_type, MockBackendConfig)
        return cls(
            n_channels=kwargs.pop("n_channels", b_cfg.n_channels),
            sparse=kwargs.pop("sparse", b_cfg.sparse),
            pedestal=kwargs.pop("pedestal", b_cfg.pedestal),
            **kwargs,
        )

    @property
    def sci(self) -> NDArray[np.floating]:
        """
        Return flattened observed science values.

        Returns
        -------
        ndarray of float
            Observed 1D science vector.
        """
        return self._sci

    @property
    def ivar(self) -> NDArray[np.floating]:
        """
        Return flattened inverse-variance values.

        Returns
        -------
        ndarray of float
            Observed 1D inverse-variance vector.
        """
        return self._ivar

    @property
    def weight(self) -> NDArray[np.floating]:
        """
        Return flattened pixel weights.

        Returns
        -------
        ndarray of float
            Observed 1D pixel weight vector.
        """
        return self._weight

    @property
    def dof(self) -> int:
        """
        Return active pixel count as degrees of freedom.

        Returns
        -------
        int
            Degrees of freedom prior to subtracting templates.
        """
        return int(self._sci.size)

    @property
    def ra(self) -> float:
        """
        Return target Right Ascension in degrees.

        Returns
        -------
        float
            Target Right Ascension.
        """
        return float(self._ref_wcs.wcs.crval[0])

    @property
    def dec(self) -> float:
        """
        Return target Declination in degrees.

        Returns
        -------
        float
            Target Declination.
        """
        return float(self._ref_wcs.wcs.crval[1])

    @property
    def supports_sparse(self) -> bool:
        """
        Return whether sparse CSC assembly is enabled.

        Returns
        -------
        bool
            ``True`` when sparse CSC dispersion is active.
        """
        return self._sparse

    @property
    def background_pedestal(self) -> float:
        """
        Return additive pedestal applied during background fitting.

        Returns
        -------
        float
            Background pedestal scalar.
        """
        return self._pedestal

    @property
    def wavelength_intervals(self) -> list[tuple[float, float]]:
        """
        Return observed wavelength coverage in Angstroms.

        Returns
        -------
        list of tuple of float
            Single ``(10000.0, 20000.0)`` wavelength interval.
        """
        return [(10000.0, 20000.0)]

    @property
    def default_spec_wavs(self) -> NDArray[np.floating]:
        """
        Return default observed-frame wavelength grid.

        Returns
        -------
        ndarray of float
            Uniform grid from 10000 to 20000 Angstroms.
        """
        return np.linspace(10000.0, 20000.0, 48, dtype=np.float64)

    @property
    def reference_wcs(self) -> WCS:
        """
        Return the reference astrometric WCS.

        Returns
        -------
        WCS
            Reference celestial WCS.
        """
        return self._ref_wcs

    @property
    def reference_shape(self) -> tuple[int, int]:
        """
        Return the reference ``(ny, nx)`` image shape.

        Returns
        -------
        tuple of int
            Reference image shape.
        """
        return self._ref_shape

    @property
    def reference_seg_map(self) -> NDArray[np.integer] | None:
        """
        Return the optional reference segmentation map.

        Returns
        -------
        ndarray of int or None
            2D segmentation array, or ``None``.
        """
        return self._ref_seg_map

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
        Build synthetic nuisance rows and per-region projection windows.

        Parameters
        ----------
        spec_wavs : ndarray of float
            Observed wavelength grid.
        seg_map : ndarray of int
            2D spatial region segmentation map.
        seg_wcs : WCS
            WCS for ``seg_map``.
        seg_ids : ndarray of int
            Ordered 1D region identifiers.
        fit_background : bool, optional
            Include a constant background row. By default ``True``.
        poly_order : int, optional
            Continuum polynomial order. By default ``0``.
        run_qc : bool, optional
            Unused QC flag. By default ``True``.
        **kwargs : Any
            Additional compatibility keyword arguments.

        Returns
        -------
        A_nuis : ndarray of float, shape (n_nuis, n_active)
            Nuisance design matrix.
        n_bg_rows : int
            Number of leading background rows.
        """
        del seg_map, seg_wcs, run_qc, kwargs
        self._spec_wavs = np.asarray(spec_wavs, dtype=np.float64)
        self._n_regions = len(seg_ids)
        self.fit_bg = bool(fit_background)
        self.poly_order = int(poly_order)

        n_act = self.n_active
        rows: list[NDArray[np.float64]] = []
        if self.fit_bg:
            rows.append(np.ones(n_act, dtype=np.float64))
            self.n_bg_rows = 1
        else:
            self.n_bg_rows = 0

        if self.poly_order > 0:
            x_norm = np.linspace(-1.0, 1.0, n_act, dtype=np.float64)
            for deg in range(1, self.poly_order + 1):
                rows.append(x_norm**deg)

        if rows:
            self._A_nuis = np.vstack(rows)
        else:
            self._A_nuis = np.empty((0, n_act), dtype=np.float64)

        step = max(1, n_act // max(1, self._n_regions))
        self._region_slices = []
        for r in range(self._n_regions):
            lo = (r * step) % n_act
            hi = min(n_act, lo + step)
            if hi <= lo:
                lo = 0
                hi = min(n_act, step)
            self._region_slices.append(slice(lo, hi))

        return self._A_nuis.copy(), self.n_bg_rows

    def _project_single(
        self, spectrum: NDArray[np.floating], region_idx: int
    ) -> NDArray[np.float64]:
        """Project one 1D spectrum into its region's active pixel slice."""
        out = np.zeros(self.n_active, dtype=np.float64)
        sl = self._region_slices[region_idx]
        width = sl.stop - sl.start
        if len(spectrum) >= self.n_active:
            vals = np.interp(
                np.linspace(0.0, 1.0, width),
                np.linspace(0.0, 1.0, len(spectrum)),
                spectrum,
            )
        else:
            vals = np.resize(spectrum, width)
        out[sl] = vals
        return out

    def forward_model(
        self,
        model_spectra: NDArray[np.floating],
        out: NDArray[np.floating],
        cpu_count: int = 1,
    ) -> None:
        """
        Project 3D region templates into the dense output buffer.

        Parameters
        ----------
        model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
            Input template spectra per spatial region.
        out : ndarray of float, shape (n_regions * n_samples, n_active)
            Pre-allocated dense output buffer populated in place.
        cpu_count : int, optional
            Unused worker count parameter. By default ``1``.
        """
        del cpu_count
        n_regions, n_samples, _ = model_spectra.shape
        if out.shape != (n_regions * n_samples, self.n_active):
            raise ValueError(f"Unexpected `out` shape {out.shape}.")
        for r in range(n_regions):
            for s in range(n_samples):
                out[r * n_samples + s, :] = self._project_single(model_spectra[r, s], r)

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
        Assemble a canonical sparse CSC design matrix for mock templates.

        Parameters
        ----------
        model_spectra : ndarray of float, shape (n_regions, n_samples, n_wavs)
            Template spectra per spatial region.
        keep_mask : ndarray of bool or None, optional
            Boolean mask selecting active templates. By default ``None``.
        cpu_count : int, optional
            Unused worker count parameter. By default ``1``.
        weight_by_sivar : bool, optional
            Multiply columns by `sivar`. By default ``True``.
        normalise_cols : bool, optional
            L2-normalise columns to unit norm. By default ``True``.
        include_nuisance : bool, optional
            Prepend nuisance basis columns. By default ``True``.

        Returns
        -------
        X_csc : scipy.sparse.csc_matrix
            Canonical CSC design matrix.
        col_norms : ndarray of float
            Pre-normalisation column L2 norms.
        full_ok_mask : ndarray of bool
            Boolean mask mapping kept columns back to total columns.
        """
        del cpu_count
        n_regions, n_samples, _ = model_spectra.shape
        n_nuis = self._A_nuis.shape[0] if include_nuisance else 0
        eff_keep = (
            np.ones((n_regions, n_samples), dtype=bool)
            if keep_mask is None
            else np.asarray(keep_mask, dtype=bool)
        )

        cols: list[NDArray[np.float64]] = []
        full_ok_mask = np.zeros(n_nuis + n_regions * n_samples, dtype=bool)

        if n_nuis > 0:
            for j in range(n_nuis):
                vec = self._A_nuis[j].copy()
                if weight_by_sivar:
                    vec *= self.sivar
                cols.append(vec)
                full_ok_mask[j] = True

        for r in range(n_regions):
            for s in range(n_samples):
                if not eff_keep[r, s]:
                    continue
                vec = self._project_single(model_spectra[r, s], r)
                if weight_by_sivar:
                    vec *= self.sivar
                cols.append(vec)
                full_ok_mask[n_nuis + r * n_samples + s] = True

        if not cols:
            empty_csc = sp.csc_matrix((self.n_active, 0), dtype=np.float64)
            return empty_csc, np.empty(0, dtype=np.float64), full_ok_mask

        mat = np.column_stack(cols)
        col_norms = np.linalg.norm(mat, axis=0)
        nonzero = col_norms > 0.0
        if not np.all(nonzero):
            ok_idx = np.flatnonzero(full_ok_mask)
            full_ok_mask[ok_idx[~nonzero]] = False
            mat = mat[:, nonzero]
            col_norms = col_norms[nonzero]

        if normalise_cols and mat.shape[1] > 0:
            mat = mat / col_norms[np.newaxis, :]

        X_csc = sp.csc_matrix(mat, dtype=np.float64)
        X_csc.sort_indices()
        X_csc.indices = X_csc.indices.astype(np.int32, copy=False)
        X_csc.indptr = X_csc.indptr.astype(np.int32, copy=False)
        return X_csc, col_norms, full_ok_mask

    def apply_nuisance_coeffs(self, nuisance_coeffs: NDArray[np.floating]) -> None:
        """
        Record fitted nuisance coefficients on the mock backend.

        Parameters
        ----------
        nuisance_coeffs : ndarray of float
            Fitted nuisance parameters.
        """
        self.nuisance_coeffs = np.asarray(nuisance_coeffs, dtype=np.float64)

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise the mock observational data and state to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group.
        """
        group.attrs["backend_type"] = self.backend_type
        group.attrs["sparse"] = bool(self._sparse)
        group.attrs["pedestal"] = float(self._pedestal)
        group.attrs["fit_bg"] = bool(self.fit_bg)
        group.attrs["poly_order"] = int(self.poly_order)
        group.attrs["n_bg_rows"] = int(self.n_bg_rows)
        group.attrs["ref_shape"] = self._ref_shape
        group.attrs["ref_wcs_header"] = self._ref_wcs.to_header().tostring()
        group.create_dataset("sci", data=self._sci)
        group.create_dataset("ivar", data=self._ivar)
        group.create_dataset("weight", data=self._weight)
        group.create_dataset("nuisance_coeffs", data=self.nuisance_coeffs)
        if self._ref_seg_map is not None:
            group.create_dataset("ref_seg_map", data=self._ref_seg_map)

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct `MockDataModel` from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group written by `to_hdf5`.

        Returns
        -------
        Self
            Reconstructed `MockDataModel`.
        """
        wcs_hdr = fits.Header.fromstring(group.attrs["ref_wcs_header"])
        ref_shape = tuple(int(v) for v in group.attrs["ref_shape"])
        seg = group["ref_seg_map"][:] if "ref_seg_map" in group else None
        obj = cls(
            sci=group["sci"][:],
            ivar=group["ivar"][:],
            weight=group["weight"][:],
            sparse=bool(group.attrs["sparse"]),
            pedestal=float(group.attrs["pedestal"]),
            ref_wcs=WCS(wcs_hdr),
            ref_shape=ref_shape,
            ref_seg_map=seg,
        )
        obj.fit_bg = bool(group.attrs["fit_bg"])
        obj.poly_order = int(group.attrs["poly_order"])
        obj.n_bg_rows = int(group.attrs["n_bg_rows"])
        obj.nuisance_coeffs = group["nuisance_coeffs"][:]
        return obj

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
        Write mock stacked 1D model products to FITS.

        Parameters
        ----------
        out_path : Path
            Output FITS filepath.
        full_model : ndarray of float
            Full best-fit 1D model.
        cont_model : ndarray of float
            Continuum-only 1D model.
        neb_model : ndarray of float
            Nebular-only 1D model.
        fit_meta : dict[str, Any]
            Fit summary metadata.
        extra_header_items : dict[str, Any] or None, optional
            Extra FITS header items. By default ``None``.

        Returns
        -------
        Path
            Written FITS file path.
        """
        primary = fits.PrimaryHDU()
        primary.header["REDSHIFT"] = fit_meta["obj_z"]
        primary.header["CHI2"] = fit_meta["chi2"]
        if extra_header_items:
            for k, v in extra_header_items.items():
                primary.header[k] = v

        hdul = fits.HDUList(
            [
                primary,
                fits.ImageHDU(data=np.asarray(full_model), name="MODEL"),
                fits.ImageHDU(data=np.asarray(cont_model), name="CONT"),
                fits.ImageHDU(data=np.asarray(neb_model), name="NEB"),
            ]
        )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write_path(out_path) as tmp_out:
            hdul.writeto(tmp_out, overwrite=True)
        return out_path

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
        Write mock emission-line maps to FITS.

        Parameters
        ----------
        out_dir : Path
            Target output directory.
        lines : list of LineModelData
            Evaluated emission lines.
        fit_meta : dict[str, Any]
            Fit summary metadata.
        extra_header_items : dict[str, Any] or None, optional
            Extra header cards. By default ``None``.
        save_png : bool, optional
            Unused PNG flag. By default ``True``.
        **kwargs : Any
            Additional compatibility keyword arguments.

        Returns
        -------
        Path or None
            Written FITS path, or ``None`` if ``lines`` is empty.
        """
        del save_png, kwargs
        if not lines:
            return None

        primary = fits.PrimaryHDU()
        primary.header["HASLINES"] = " ".join(line.name for line in lines)
        primary.header["NUMLINES"] = len(lines)
        primary.header["REDSHIFT"] = float(fit_meta["obj_z"])
        if extra_header_items:
            for k, v in extra_header_items.items():
                primary.header[k] = v

        hdus: list[fits.ExtensionHDU | fits.PrimaryHDU] = [primary]
        for line in lines:
            hdu = fits.ImageHDU(data=np.asarray(line.neb_model), name="LINE")
            hdu.header["EXTVER"] = line.name
            hdu.header["RESTWAVE"] = line.rest_wave
            hdus.append(hdu)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = (
            out_dir
            / f"regions_{int(fit_meta['obj_id']):05d}_z_{fit_meta['obj_z']}.line.fits"
        )
        with atomic_write_path(out_path) as tmp_out:
            fits.HDUList(hdus).writeto(tmp_out, overwrite=True)
        return out_path


class MockTemplateSampler(TemplateSampler):
    """
    Deterministic mock ``TemplateSampler`` for core fitting tests.

    Parameters
    ----------
    region_ids : ArrayLike
        Ordered array of spatial region IDs.
    spec_wavs : ArrayLike, optional
        Observed wavelength grid in Angstroms.
    obj_z : float, optional
        Target redshift used to place mock emission lines. By default
        ``1.35``.
    seed : int, optional
        Base PRNG seed. By default ``2744``.
    n_templates : int, optional
        Number of distinct templates stored per region. By default ``6``.
    """

    sampler_type: str = "mock"

    def __init__(
        self,
        region_ids: ArrayLike,
        spec_wavs: ArrayLike | None = None,
        obj_z: float = 1.35,
        seed: int = 2744,
        n_templates: int = 6,
    ) -> None:
        self.region_ids = [str(r) for r in region_ids]
        super().__init__(n_regions=len(self.region_ids), seed=seed)
        self.obj_z = float(obj_z)
        self.spec_wavs = (
            np.linspace(10000.0, 20000.0, 48, dtype=np.float64)
            if spec_wavs is None
            else np.asarray(spec_wavs, dtype=np.float64)
        )
        self.n_templates = int(n_templates)

        # Build distinct continuum + Gaussian line templates for each region/sample
        wav = self.spec_wavs
        ha_obs = 6564.697 * (1.0 + self.obj_z)
        oiii_obs = 5008.240 * (1.0 + self.obj_z)
        ha_prof = np.exp(-0.5 * ((wav - ha_obs) / 150.0) ** 2)
        oiii_prof = np.exp(-0.5 * ((wav - oiii_obs) / 150.0) ** 2)

        self._bank = np.zeros(
            (self.n_regions, self.n_templates, len(wav)), dtype=np.float64
        )
        self._line_bank = {
            "Ha": np.zeros_like(self._bank),
            "OIII-5007": np.zeros_like(self._bank),
        }
        for r in range(self.n_regions):
            for t in range(self.n_templates):
                slope = 0.2 + 0.15 * t + 0.05 * r
                cont = slope * (1.0 + 0.3 * np.sin((t + 1) * (wav - wav[0]) / 2000.0))
                ha_amp = 0.5 * (t + 1)
                oiii_amp = 0.3 * (t + 1)
                self._line_bank["Ha"][r, t] = ha_amp * ha_prof
                self._line_bank["OIII-5007"][r, t] = oiii_amp * oiii_prof
                self._bank[r, t] = (
                    cont
                    + self._line_bank["Ha"][r, t]
                    + self._line_bank["OIII-5007"][r, t]
                )

        self._last_seeds: NDArray[np.int_] = np.arange(min(3, self.n_templates))
        self._last_extra_idxs: NDArray[np.int_] = np.empty(0, dtype=int)
        self._last_n_extra: int = 0
        self.last_model_ids: NDArray[np.int_] | None = None
        self.model_spectra: NDArray[np.float64] | None = None
        self.model_emline_spectra: NDArray[np.float64] | None = None

    def gen_model_seeds_from_iter(
        self,
        iter_seed: int,
        n_samples: int,
        n_extra_regions: int = 0,
        **kwargs: Any,
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """
        Generate deterministic template seeds for one iteration.

        Parameters
        ----------
        iter_seed : int
            Iteration index.
        n_samples : int
            Number of seeds per region.
        n_extra_regions : int, optional
            Number of shifted region offsets. By default ``0``.
        **kwargs : Any
            Unused keyword arguments.

        Returns
        -------
        model_seeds : ndarray of int
            Sampled template indices.
        extra_region_idxs : ndarray of int
            Sampled cross-region offset indices.
        """
        del kwargs
        rng = np.random.default_rng(self.seed + int(iter_seed))
        model_seeds = rng.choice(
            self.n_templates, size=int(n_samples), replace=False
        ).astype(int)
        extra_region_idxs = (
            rng.integers(1, max(2, self.n_regions), size=int(n_extra_regions))
            if n_extra_regions > 0
            else np.empty(0, dtype=int)
        )
        return model_seeds, extra_region_idxs

    def _gather_from_bank(
        self,
        bank: NDArray[np.float64],
        model_seeds: NDArray[np.int_],
        extra_region_idxs: NDArray[np.int_] | None,
        n_extra_samples: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
        """Gather per-region spectra and unique integer IDs from ``bank``."""
        seeds = np.atleast_1d(np.asarray(model_seeds, dtype=int))
        rows = [bank[:, seeds, :]]
        id_cols = [
            np.arange(self.n_regions)[:, np.newaxis] * self.n_templates
            + seeds[np.newaxis, :]
        ]
        if (
            extra_region_idxs is not None
            and len(extra_region_idxs) > 0
            and n_extra_samples > 0
        ):
            ext_seeds = seeds[: int(n_extra_samples)]
            for shift in extra_region_idxs:
                shifted_r = (np.arange(self.n_regions) + int(shift)) % self.n_regions
                rows.append(bank[shifted_r][:, ext_seeds, :])
                id_cols.append(
                    shifted_r[:, np.newaxis] * self.n_templates
                    + ext_seeds[np.newaxis, :]
                )
        combined = np.concatenate(rows, axis=1).reshape(-1, len(self.spec_wavs))
        ids = np.concatenate(id_cols, axis=1)
        return combined, ids

    def gen_all_spectra_from_seeds(
        self,
        model_seeds: NDArray[np.int_],
        extra_region_idxs: NDArray[np.int_] | None = None,
        n_extra_samples: int = 0,
        **kwargs: Any,
    ) -> None:
        """
        Populate ``self.model_spectra`` for the supplied seeds and shifts.

        Parameters
        ----------
        model_seeds : ndarray of int
            Template indices within each region.
        extra_region_idxs : ndarray of int or None, optional
            Cross-region offset indices. By default ``None``.
        n_extra_samples : int, optional
            Number of samples drawn per offset. By default ``0``.
        **kwargs : Any
            Unused compatibility arguments.
        """
        del kwargs
        self._last_seeds = np.atleast_1d(np.asarray(model_seeds, dtype=int))
        self._last_extra_idxs = (
            np.empty(0, dtype=int)
            if extra_region_idxs is None
            else np.atleast_1d(np.asarray(extra_region_idxs, dtype=int))
        )
        self._last_n_extra = int(n_extra_samples)
        spectra, ids = self._gather_from_bank(
            self._bank,
            self._last_seeds,
            self._last_extra_idxs,
            self._last_n_extra,
        )
        self.model_spectra = spectra
        self.last_model_ids = ids

    def gen_emline_spectra(
        self,
        emline: str | ArrayLike | None,
        cpu_count: int | None = None,
    ) -> None:
        """
        Populate ``self.model_emline_spectra`` for one or all mock lines.

        Parameters
        ----------
        emline : str or array_like of str or None
            Line name(s) to isolate, or ``None`` for all lines combined.
        cpu_count : int or None, optional
            Unused worker count parameter. By default ``None``.
        """
        del cpu_count
        if emline is None:
            line_bank = self._line_bank["Ha"] + self._line_bank["OIII-5007"]
        else:
            line_bank = np.zeros_like(self._bank)
            for name in np.atleast_1d(emline):
                key = str(name)
                if key in self._line_bank:
                    line_bank += self._line_bank[key]
                else:
                    for part in key.split("+"):
                        part = part.strip()
                        if part in self._line_bank:
                            line_bank += self._line_bank[part]
        spectra, _ = self._gather_from_bank(
            line_bank,
            self._last_seeds,
            self._last_extra_idxs,
            self._last_n_extra,
        )
        self.model_emline_spectra = spectra

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise mock template sampler state to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group.
        """
        group.attrs["sampler_type"] = self.sampler_type
        group.attrs["obj_z"] = float(self.obj_z)
        group.attrs["seed"] = int(self.seed)
        group.attrs["n_templates"] = int(self.n_templates)
        group.attrs["region_ids_json"] = dumps_numpy_json({"ids": self.region_ids})
        group.attrs["last_n_extra"] = int(self._last_n_extra)
        group.create_dataset("spec_wavs", data=self.spec_wavs)
        group.create_dataset("bank", data=self._bank)
        group.create_dataset("ha_bank", data=self._line_bank["Ha"])
        group.create_dataset("oiii_bank", data=self._line_bank["OIII-5007"])
        group.create_dataset("last_seeds", data=self._last_seeds)
        group.create_dataset("last_extra_idxs", data=self._last_extra_idxs)

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct `MockTemplateSampler` from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group written by `to_hdf5`.

        Returns
        -------
        Self
            Reconstructed `MockTemplateSampler`.
        """
        region_ids = loads_numpy_json(group.attrs["region_ids_json"])["ids"]
        obj = cls(
            region_ids=region_ids,
            spec_wavs=group["spec_wavs"][:],
            obj_z=float(group.attrs["obj_z"]),
            seed=int(group.attrs["seed"]),
            n_templates=int(group.attrs["n_templates"]),
        )
        obj._bank = group["bank"][:]
        obj._line_bank = {
            "Ha": group["ha_bank"][:],
            "OIII-5007": group["oiii_bank"][:],
        }
        obj.gen_all_spectra_from_seeds(
            group["last_seeds"][:],
            extra_region_idxs=group["last_extra_idxs"][:],
            n_extra_samples=int(group.attrs["last_n_extra"]),
        )
        return obj


@dataclass
class MockSEDConfig(ConfigSection):
    """
    Plugin configuration schema for ``[sed.mock_sed]``.

    Attributes
    ----------
    fail_obj_ids : list of int
        Optional object IDs that should raise an error during Stage 2.
    fail_stage : str
        Phase in which ``fail_obj_ids`` raises (``"prepare"`` or ``"fit"``).
    """

    fail_obj_ids: list[int] = field(default_factory=list)
    fail_stage: str = "fit"

    def __post_init__(self) -> None:
        self.fail_obj_ids = [int(v) for v in self.fail_obj_ids]
        self.fail_stage = str(self.fail_stage)


class MockSEDFitter(SEDFitter2D):
    """
    Mock Stage 2 SED fitter for testing single and batch workflow orchestration.

    Parameters
    ----------
    obj_z : float or ArrayLike
        Target redshift.
    config : WFSSConfig or Mapping or PathLike or None, optional
        Workflow configuration. By default ``None``.
    """

    fitter_name: str = "mock_sed"
    config_cls: type[ConfigSection] = MockSEDConfig

    def __init__(
        self,
        obj_z: float | ArrayLike,
        config: WFSSConfig | dict[str, Any] | PathLike | None = None,
    ) -> None:
        super().__init__(obj_z=obj_z, config=config)
        self.config = load_config(config)
        self.out_dir = resolve_paths(self.config)["out_dir"]
        self.sed_cfg = self.config.sed.plugin_config(self.fitter_name, MockSEDConfig)

    @classmethod
    def prepare_batch(
        cls,
        config: WFSSConfig,
        targets: list[tuple[int, float, Path, Path | None]],
        *,
        n_cores: int,
        log_to_file: bool = False,
        fail_fast: bool = False,
    ) -> Any:
        """
        Create a shared Stage 2a marker artefact and optional failure map.

        Parameters
        ----------
        config : WFSSConfig
            Normalised configuration dataclass.
        targets : list of tuple
            Target tuples ``(obj_id, obj_z, binned_data_path, log_path)``.
        n_cores : int
            CPU core budget for preparation.
        log_to_file : bool, optional
            Unused log flag. By default ``False``.
        fail_fast : bool, optional
            Raise immediately on first failure when ``True``. By default
            ``False``.

        Returns
        -------
        SEDBatchPreparation
            Preparation metadata and shared marker file.
        """
        from wfss_tools.sed.base import SEDBatchPreparation

        del n_cores, log_to_file
        sed_cfg = config.sed.plugin_config(cls.fitter_name, MockSEDConfig)
        out_dir = resolve_paths(config)["out_dir"]
        artefact = out_dir / "mock_sed_prep.txt"
        artefact.parent.mkdir(parents=True, exist_ok=True)
        artefact.write_text("prepared\n", encoding="utf-8")

        errors: dict[int, Exception] = {}
        if sed_cfg.fail_stage == "prepare":
            for obj_id, _, _, _ in targets:
                if obj_id in sed_cfg.fail_obj_ids:
                    exc = RuntimeError(f"Simulated prepare failure for {obj_id}")
                    errors[obj_id] = exc
                    if fail_fast:
                        raise exc

        return SEDBatchPreparation(
            artefacts=[artefact],
            worker_overrides={"prepared_flag": True},
            errors=errors,
        )

    def fit(self, binned_data_path: PathLike, **kwargs: Any) -> SEDFitResult:
        """
        Write a lightweight mock SED catalogue and return `SEDFitResult`.

        Parameters
        ----------
        binned_data_path : PathLike
            Stage 1 binned photometry FITS path.
        **kwargs : Any
            Additional compatibility keyword arguments.

        Returns
        -------
        SEDFitResult
            Standardised Stage 2 result dataclass.
        """
        del kwargs
        binned_path = Path(binned_data_path)
        obj_id = int(fits.getval(binned_path, "OBJID", ext=0))
        if self.sed_cfg.fail_stage == "fit" and obj_id in self.sed_cfg.fail_obj_ids:
            raise RuntimeError(f"Simulated fit failure for {obj_id}")

        cat_path = self.out_dir / f"{binned_path.stem}_mock_sed.fits"
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        phot = Table.read(binned_path, hdu="PHOT_CAT")
        Table({"bin_id": phot["bin_id"]}).write(cat_path, overwrite=True)

        return SEDFitResult(
            fitter_name=self.fitter_name,
            run_name=f"{binned_path.stem}_mock",
            binned_data_path=binned_path,
            catalogue_path=cat_path,
            posterior_dir=cat_path.parent,
            metadata={"MRSEDFIT": (self.fitter_name, "Mock SED fitting backend")},
        )

    def get_sampler(
        self,
        fit_result: SEDFitResult,
        region_ids: ArrayLike,
        spec_wavs: ArrayLike | None = None,
        veldisp: float = 50.0,
        seed: int = 2744,
        cpu_count: int = -1,
        cache_all_spectra: bool = False,
        **kwargs: Any,
    ) -> MockTemplateSampler:
        """
        Construct a `MockTemplateSampler` for Stage 3 tests.

        Parameters
        ----------
        fit_result : SEDFitResult
            Stage 2 result dataclass.
        region_ids : ArrayLike
            Ordered spatial region identifiers.
        spec_wavs : ArrayLike or None, optional
            Observed wavelength grid. By default ``None``.
        veldisp : float, optional
            Unused velocity dispersion. By default ``50.0``.
        seed : int, optional
            Random seed. By default ``2744``.
        cpu_count : int, optional
            Unused core count. By default ``-1``.
        cache_all_spectra : bool, optional
            Unused cache flag. By default ``False``.
        **kwargs : Any
            Unused compatibility keyword arguments.

        Returns
        -------
        MockTemplateSampler
            Initialised mock template sampler.
        """
        del fit_result, veldisp, cpu_count, cache_all_spectra, kwargs
        return MockTemplateSampler(
            region_ids=region_ids,
            spec_wavs=spec_wavs,
            obj_z=float(np.median(self.obj_z)),
            seed=seed,
        )


class MockJointSEDFitter(MockSEDFitter):
    """
    Mock Stage 2 fitter.

    This exercises `BatchMultiRegionManager`'s ``fit_batch`` hook.
    """

    fitter_name: str = "mock_sed_joint"
    prefers_all_cores: bool = True
    config_cls: type[ConfigSection] = MockSEDConfig

    @classmethod
    def fit_batch(
        cls,
        config: WFSSConfig,
        targets: list[tuple[int, float, Path, Path | None]],
        *,
        n_cores: int,
        log_to_file: bool = False,
        fail_fast: bool = False,
        **kwargs: Any,
    ) -> dict[int, SEDFitResult]:
        """
        Fit all targets jointly in one batch call.

        Parameters
        ----------
        config : WFSSConfig
            Normalised configuration dataclass.
        targets : list of tuple
            Target tuples ``(obj_id, obj_z, binned_data_path, log_path)``.
        n_cores : int
            Allocated CPU core count.
        log_to_file : bool, optional
            Unused log flag. By default ``False``.
        fail_fast : bool, optional
            Unused fail-fast flag. By default ``False``.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        dict[int, SEDFitResult]
            Mapping of ``obj_id`` to `SEDFitResult`.
        """
        del n_cores, log_to_file, fail_fast, kwargs
        out: dict[int, SEDFitResult] = {}
        for obj_id, obj_z, binned_data_path, _ in targets:
            fitter = cls(obj_z=obj_z, config=config)
            out[obj_id] = fitter.fit(binned_data_path=binned_data_path)
        return out


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> dict[str, Any]:
    """
    Provide a reusable single-galaxy synthetic imaging dataset.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.

    Returns
    -------
    dict[str, Any]
        Synthetic dataset metadata and file paths.
    """
    return create_synthetic_imaging_dataset(tmp_path, obj_ids=(101,))
