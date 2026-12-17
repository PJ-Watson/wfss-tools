"""Roman WFI geometry, calibration, raw cutout, and ingestion utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from numpy.polynomial.polynomial import polyval, polyval2d
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import gaussian_filter

from wfss_tools.utils import (
    atomic_write_path,
    dumps_numpy_json,
    float_dtype,
    loads_numpy_json,
)

__all__ = [
    "WFI_CEN_INFLIGHT_SIAF",
    "RomanPointing",
    "RomanOpticalModel",
    "RomanSensitivity",
    "RomanRawCutout",
    "extract_cutout_from_l2",
    "build_roman_contamination",
    "cutouts_from_roman_wfi_grizli",
    "write_roman_cutout_group",
    "read_roman_cutout_group",
    "save_roman_cutouts",
    "load_roman_cutouts",
]

ARCSEC_RAD: float = np.pi / (180.0 * 3600.0)

# In-flight SIAF WFI_CEN definition (2026-10-13; GDPS_optical_model calc_pointing.py)
WFI_CEN_INFLIGHT_SIAF: dict[str, float | int] = {
    "v2_ref": 1686.548,
    "v3_ref": -1014.664,
    "v3_idl_y_angle": -60.14113,
    "parity": -1,
}

_ELEMENT_ALIAS: dict[str, str] = {
    "GRISM": "G150",
    "G150": "G150",
    "PRISM": "P127",
    "P127": "P127",
}

_DEFAULT_LINE_LIST_BANDPASS: dict[str, tuple[float, float]] = {
    "G150": (10000.0, 19300.0),
    "P127": (7500.0, 18000.0),
}


def _normalise_sca(sca: int | str) -> int:
    """
    Parse an integer SCA index in ``1..18`` from an int or detector name.
    """
    if isinstance(sca, (int, np.integer)) and not isinstance(sca, bool):
        num = int(sca)
    elif isinstance(sca, str):
        cleaned = sca.strip().upper()
        for prefix in ("WFI", "SCA"):
            if cleaned.startswith(prefix):
                cleaned = cleaned.removeprefix(prefix)
                break
        num = int(cleaned)
    else:
        raise ValueError(f"Unsupported SCA identifier: {sca!r}.")
    if num < 1 or num > 18:
        raise ValueError(f"Roman WFI SCA must be in 1..18, got {num}.")
    return num


def _normalise_element(element: str) -> str:
    """Map Roman dispersing element names to ``'G150'`` or ``'P127'``."""
    key = str(element).strip().upper()
    if key not in _ELEMENT_ALIAS:
        raise ValueError(
            f"Unsupported Roman dispersing element {element!r}; "
            "expected 'G150'/'GRISM' or 'P127'/'PRISM'."
        )
    return _ELEMENT_ALIAS[key]


def _normalise_order(order: int | str) -> str:
    """
    Normalise a spectral order ID (e.g. ``1 -> '1'``, ``-1 -> 'm1'``).
    """
    name = str(order).strip().lower().removeprefix("+")
    if name.startswith("-"):
        return f"m{name[1:]}"
    return name


def _unit_vec(lon_deg: ArrayLike, lat_deg: ArrayLike) -> NDArray[np.float64]:
    """
    Convert spherical coordinates in degrees to Cartesian unit 3-vectors.
    """
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    cos_lat = np.cos(lat)
    return np.asarray(
        [cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)],
        dtype=np.float64,
    )


def _lonlat_deg(vec: NDArray[np.floating]) -> tuple[float, float]:
    """
    Convert Cartesian 3-vector to ``(lon_deg, lat_deg)`` in ``[0, 360)``.
    """
    arr = np.asarray(vec, dtype=np.float64)
    arr = arr / np.linalg.norm(arr)
    lon = float(np.degrees(np.arctan2(arr[1], arr[0])) % 360.0)
    lat = float(np.degrees(np.arcsin(np.clip(arr[2], -1.0, 1.0))))
    return lon, lat


def _north_east_vectors(
    unit_vec: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute North and East unit vectors at Cartesian sky direction.
    """
    lon_deg, lat_deg = _lonlat_deg(unit_vec)
    ra = np.deg2rad(lon_deg)
    dec = np.deg2rad(lat_deg)
    north = np.array(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)],
        dtype=np.float64,
    )
    east = np.array([-np.sin(ra), np.cos(ra), 0.0], dtype=np.float64)
    return north, east


def _wfi_cen_from_v1(
    ra_v1: float,
    dec_v1: float,
    pa_v3: float,
    va_scale: float,
    *,
    v2_ref: float = float(WFI_CEN_INFLIGHT_SIAF["v2_ref"]),
    v3_ref: float = float(WFI_CEN_INFLIGHT_SIAF["v3_ref"]),
    v3_idl_y_angle: float = float(WFI_CEN_INFLIGHT_SIAF["v3_idl_y_angle"]),
) -> tuple[float, float, float]:
    """
    Compute ``(ra, dec, pa_aperture)`` of WFI_CEN from V1 attitude keywords.
    """
    v1 = _unit_vec(ra_v1, dec_v1)
    north_v1, east_v1 = _north_east_vectors(v1)
    pa_rad = np.deg2rad(pa_v3)
    v3 = np.cos(pa_rad) * north_v1 + np.sin(pa_rad) * east_v1
    att = np.column_stack([v1, np.cross(v3, v1), v3])

    body = _unit_vec(v2_ref / 3600.0, v3_ref / 3600.0)
    scaled_body = np.array(
        [1.0, va_scale * body[1] / body[0], va_scale * body[2] / body[0]],
        dtype=np.float64,
    )
    scaled_body /= np.linalg.norm(scaled_body)
    p0 = att @ scaled_body

    a = v2_ref * ARCSEC_RAD
    b = v3_ref * ARCSEC_RAD
    th = np.deg2rad(v3_idl_y_angle)
    du2 = np.array(
        [-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), 0.0], dtype=np.float64
    )
    du3 = np.array(
        [-np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)],
        dtype=np.float64,
    )
    tangent_body = np.sin(th) * du2 + np.cos(th) * du3
    tangent = att @ tangent_body
    tangent = tangent - np.dot(tangent, p0) * p0

    north_p0, east_p0 = _north_east_vectors(p0)
    pa_y = float(
        np.degrees(np.arctan2(np.dot(tangent, east_p0), np.dot(tangent, north_p0)))
        % 360.0
    )
    ra_cen, dec_cen = _lonlat_deg(p0)
    return ra_cen, dec_cen, pa_y


@dataclass(frozen=True)
class RomanPointing:
    """
    L2 pointing and velocity-aberration metadata for one Roman WFI exposure.

    Attributes
    ----------
    target_aperture : str
        Target SIAF aperture name from ``meta.pointing.target_aperture``.
    target_ra : float or None
        Target aperture Right Ascension in degrees.
    target_dec : float or None
        Target aperture Declination in degrees.
    pa_aperture : float or None
        Position angle of the aperture ``+Y_idl`` axis East of North in
        degrees.
    ra_v1 : float or None
        Telescope V1 boresight Right Ascension in degrees.
    dec_v1 : float or None
        Telescope V1 boresight Declination in degrees.
    pa_v3 : float or None
        Position angle of telescope ``+V3`` East of North in degrees.
    va_scale_factor : float
        Velocity aberration scale factor.
    cal_version : str
        Roman calibration software version string.
    """

    target_aperture: str = "WFI_CEN"
    target_ra: float | None = None
    target_dec: float | None = None
    pa_aperture: float | None = None
    ra_v1: float | None = None
    dec_v1: float | None = None
    pa_v3: float | None = None
    va_scale_factor: float = 1.0
    cal_version: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "target_aperture", str(self.target_aperture or "WFI_CEN")
        )
        for attr in (
            "target_ra",
            "target_dec",
            "pa_aperture",
            "ra_v1",
            "dec_v1",
            "pa_v3",
        ):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, float(val))
        va = float(self.va_scale_factor)
        if not np.isfinite(va) or va <= 0.0:
            raise ValueError(
                "`va_scale_factor` must be finite and positive, "
                f"got {self.va_scale_factor!r}."
            )
        object.__setattr__(self, "va_scale_factor", va)
        object.__setattr__(self, "cal_version", str(self.cal_version or ""))

    def effective_va_scale(self) -> float:
        """
        Return the effective velocity-aberration scale factor.

        RomanCal ``1.0.x`` products already incorporate aberration into V1
        keywords and use a unit scale factor.

        Returns
        -------
        float
            Positive velocity-aberration scale factor.
        """
        if self.cal_version.startswith("1.0."):
            return 1.0
        return float(self.va_scale_factor)

    def wfi_cen_frame(self) -> tuple[float, float, float, float]:
        """
        Resolve the WFI_CEN tangent-plane ref frame for GDPS projection.

        Returns
        -------
        pointing_ra : float
            WFI_CEN Right Ascension in degrees.
        pointing_dec : float
            WFI_CEN Declination in degrees.
        pointing_pa : float
            Position angle of WFI_CEN ``+Y_idl`` East of North in degrees.
        va_scale : float
            Effective velocity-aberration scale factor.

        Raises
        ------
        ValueError
            If neither direct ``WFI_CEN`` keywords nor valid V1 attitude
            keywords are available.
        """
        va_scale = self.effective_va_scale()
        if (
            self.target_aperture.upper() == "WFI_CEN"
            and self.target_ra is not None
            and self.target_dec is not None
            and self.pa_aperture is not None
        ):
            vals = (self.target_ra, self.target_dec, self.pa_aperture, va_scale)
            if not np.all(np.isfinite(vals)):
                raise ValueError("Non-finite WFI_CEN pointing metadata.")
            return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])

        if (
            self.ra_v1 is not None
            and self.dec_v1 is not None
            and self.pa_v3 is not None
        ):
            v1_vals = (self.ra_v1, self.dec_v1, self.pa_v3, va_scale)
            if not np.all(np.isfinite(v1_vals)):
                raise ValueError("Non-finite V1 attitude metadata.")
            ra_cen, dec_cen, pa_cen = _wfi_cen_from_v1(
                self.ra_v1, self.dec_v1, self.pa_v3, va_scale
            )
            return ra_cen, dec_cen, pa_cen, va_scale

        raise ValueError(
            "RomanPointing requires WFI_CEN keywords (target_ra, target_dec, "
            "pa_aperture) or V1 attitude keywords (ra_v1, dec_v1, pa_v3)."
        )

    def sky_to_field(
        self,
        ra: float | ArrayLike,
        dec: float | ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Project ICRS sky coordinates onto the GDPS FPA tangent plane.

        Parameters
        ----------
        ra : float or array_like of float
            ICRS Right Ascension in degrees.
        dec : float or array_like of float
            ICRS Declination in degrees.

        Returns
        -------
        focal_x : ndarray of float
            Apparent focal-plane X coordinates in degrees.
        focal_y : ndarray of float
            Apparent focal-plane Y coordinates in degrees.
        """
        p_ra, p_dec, p_pa, va_scale = self.wfi_cen_frame()
        ra_arr, dec_arr = np.broadcast_arrays(
            np.asarray(ra, dtype=np.float64),
            np.asarray(dec, dtype=np.float64),
        )
        out_shape = ra_arr.shape

        u = _unit_vec(ra_arr, dec_arr).reshape(3, -1)
        p0 = _unit_vec(p_ra, p_dec)
        north, east = _north_east_vectors(p0)
        pa_rad = np.deg2rad(p_pa)
        ty = np.cos(pa_rad) * north + np.sin(pa_rad) * east
        ty = ty - np.dot(ty, p0) * p0
        ty /= np.linalg.norm(ty)
        tx = np.cross(ty, p0)

        w = p0 @ u
        valid = w > 0.0
        w_safe = np.where(valid, w, 1.0)
        inv_scale = 1.0 / va_scale
        fx = np.where(valid, np.degrees((tx @ u) / w_safe) * inv_scale, np.nan)
        fy = np.where(valid, np.degrees((ty @ u) / w_safe) * inv_scale, np.nan)
        return fx.reshape(out_shape), fy.reshape(out_shape)

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise pointing metadata into a JSON-compatible dictionary.

        Returns
        -------
        dict[str, Any]
            Plain dictionary representation of this pointing.
        """
        return {
            "target_aperture": self.target_aperture,
            "target_ra": self.target_ra,
            "target_dec": self.target_dec,
            "pa_aperture": self.pa_aperture,
            "ra_v1": self.ra_v1,
            "dec_v1": self.dec_v1,
            "pa_v3": self.pa_v3,
            "va_scale_factor": self.va_scale_factor,
            "cal_version": self.cal_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RomanPointing:
        """
        Construct a `RomanPointing` from a dictionary mapping.

        Parameters
        ----------
        data : Mapping[str, Any]
            Pointing dictionary produced by `to_dict` or compatible
            metadata.

        Returns
        -------
        RomanPointing
            Reconstructed pointing instance.
        """
        return cls(
            target_aperture=data.get("target_aperture", "WFI_CEN"),
            target_ra=data.get("target_ra"),
            target_dec=data.get("target_dec"),
            pa_aperture=data.get("pa_aperture"),
            ra_v1=data.get("ra_v1"),
            dec_v1=data.get("dec_v1"),
            pa_v3=data.get("pa_v3"),
            va_scale_factor=(
                1.0
                if data.get("va_scale_factor") is None
                else float(data["va_scale_factor"])
            ),
            cal_version=data.get("cal_version", ""),
        )

    @classmethod
    def from_l2_meta(cls, meta: Mapping[str, Any]) -> RomanPointing:
        """
        Extract `RomanPointing` from an L2 Roman ASDF ``meta`` mapping.

        Parameters
        ----------
        meta : Mapping[str, Any]
            The ``roman['meta']`` mapping from an L2 ``_cal.asdf`` or
            ``_wcs.asdf`` file.

        Returns
        -------
        RomanPointing
            Extracted pointing metadata.
        """
        pointing = meta.get("pointing", {}) or {}
        wcsinfo = meta.get("wcsinfo", {}) or {}
        va_meta = meta.get("velocity_aberration", {}) or {}
        pa_ap = pointing.get("pa_aperture", wcsinfo.get("roll_ref"))
        va_scale = va_meta.get("scale_factor", 1.0)
        return cls(
            target_aperture=str(pointing.get("target_aperture", "WFI_CEN")),
            target_ra=pointing.get("target_ra"),
            target_dec=pointing.get("target_dec"),
            pa_aperture=pa_ap,
            ra_v1=pointing.get("ra_v1"),
            dec_v1=pointing.get("dec_v1"),
            pa_v3=pointing.get("pa_v3"),
            va_scale_factor=1.0 if va_scale is None else float(va_scale),
            cal_version=str(meta.get("calibration_software_version", "") or ""),
        )


def _eval_chip_affine(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    aff: NDArray[np.float64],
    d_px: NDArray[np.float64],
    crpix: float,
    *,
    inverse: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply or invert an affine SCA chip distortion map."""
    if not inverse:
        u = x - crpix
        v = y - crpix
        return (
            crpix + aff[0, 0] * u + aff[0, 1] * v + d_px[0],
            crpix + aff[1, 0] * u + aff[1, 1] * v + d_px[1],
        )
    u = x - crpix - d_px[0]
    v = y - crpix - d_px[1]
    det = aff[0, 0] * aff[1, 1] - aff[0, 1] * aff[1, 0]
    return (
        crpix + (aff[1, 1] * u - aff[0, 1] * v) / det,
        crpix + (-aff[1, 0] * u + aff[0, 0] * v) / det,
    )


class RomanOpticalModel:
    """
    Pure-NumPy parser and trace evaluator for Roman GDPS and CRDS optical models.

    Parameters
    ----------
    model : PathLike or str or Mapping[str, Any]
        Path to a Roman optical model YAML file (e.g. GDPS
        ``roman_wfi_grism_optmodel_*.yaml`` or CRDS ``ctx0001`` YAML), or
        an already-parsed configuration dictionary.
    distortion_margin : float, optional
        Valid margin in pixels outside ``[0, naxis]`` for polynomial chip
        distortion evaluation, by default ``1000.0``.
    """

    def __init__(
        self,
        model: PathLike | str | Mapping[str, Any],
        *,
        distortion_margin: float = 1000.0,
    ) -> None:
        import yaml

        self.distortion_margin = float(distortion_margin)
        if isinstance(model, (str, PathLike)):
            self.source_path: Path | None = Path(model)
            with open(self.source_path, "r", encoding="utf-8") as fh:
                raw_doc = yaml.safe_load(fh)
        elif isinstance(model, Mapping):
            self.source_path = None
            raw_doc = deepcopy(dict(model))
        else:
            raise TypeError(
                "`model` must be a YAML filepath or a mapping, "
                f"got {type(model).__name__}."
            )

        self._raw_config: dict[str, Any] = deepcopy(raw_doc)
        self._legacy: bool = "roman" not in raw_doc
        ref = raw_doc if self._legacy else raw_doc["roman"]
        detector = ref["detector_model"]
        optical = ref["optical_model"]

        self.naxis1 = int(detector["naxis1"])
        self.naxis2 = int(detector["naxis2"])
        self.crpix1 = float(detector["crpix1"])
        self.crpix2 = float(detector["crpix2"])
        self.pixel_scale = float(detector["pixel_scale"])
        self.plate_scale = float(
            detector["pixel_per_mm"] if self._legacy else detector["plate_scale"]
        )
        self.sca_centers: dict[int, tuple[float, float]] = {
            _normalise_sca(k): (float(v[0]), float(v[1]))
            for k, v in detector["xy_centers"].items()
        }

        raw_dist = detector.get("chip_distortion")
        self.chip_distortion: dict[int, dict[str, NDArray[np.float64]]] | None = None
        if raw_dist is not None:
            self.chip_distortion = {}
            for key, entry in raw_dist.items():
                sca_id = _normalise_sca(key)
                self.chip_distortion[sca_id] = {
                    k: np.asarray(v, dtype=np.float64)
                    for k, v in entry.items()
                    if v is not None
                }

        # Match GDPS vs ctx0001 origin convention (both produce 0-based SCA pixels)
        self.center = np.array([self.crpix1, self.crpix2], dtype=np.float64)
        if self.chip_distortion is None:
            self.center -= 1.0

        if self._legacy:
            self.optical_element = str(optical["disperser"]).strip().upper()
            self.wavelength_min = float(optical["lambda_min"]) * 1e4
            self.wavelength_max = float(optical["lambda_max"]) * 1e4
            self.reference_wavelength = float(optical["ref_lambda"]) * 1e4
            self.wl_transform = "linear"
            self._x_sign = 1.0
            raw_orders = {
                _normalise_order(name.removeprefix("order_")): entry
                for name, entry in optical.items()
                if name.startswith("order_")
            }
            coeff_keys = ("X_ij", "Y_ij", "C_ijk", "D_ijk")
        else:
            meta = ref["meta"]
            self.optical_element = str(meta["optical_element"]).strip().upper()
            self.wavelength_min = float(optical["wl_min"]) * 1e4
            self.wavelength_max = float(optical["wl_max"]) * 1e4
            self.reference_wavelength = float(optical["wl_reference"]) * 1e4
            self.wl_transform = str(optical["wl_transform"]).strip().lower()
            self._x_sign = -1.0
            raw_orders = {
                _normalise_order(name): entry
                for name, entry in optical["orders"].items()
            }
            coeff_keys = (
                "xmap_ij_coeff",
                "ymap_ij_coeff",
                "crv_ijk_coeff",
                "ids_ijk_coeff",
            )

        if self.optical_element not in {"GRISM", "PRISM"}:
            raise ValueError(
                f"Unsupported Roman optical element {self.optical_element!r}."
            )
        if self.wl_transform not in {"linear", "log"}:
            raise ValueError(
                f"Unsupported wavelength transform {self.wl_transform!r}; "
                "expected 'linear' or 'log'."
            )

        self.element: str = _normalise_element(self.optical_element)
        self.order_coeffs: dict[str, dict[str, NDArray[np.float64]]] = {}
        for ord_name, entry in raw_orders.items():
            if not entry or any(entry.get(k) is None for k in coeff_keys):
                continue
            self.order_coeffs[ord_name] = {
                "xmap": np.asarray(entry[coeff_keys[0]], dtype=np.float64),
                "ymap": np.asarray(entry[coeff_keys[1]], dtype=np.float64),
                "crv": np.asarray(entry[coeff_keys[2]], dtype=np.float64),
                "ids": np.asarray(entry[coeff_keys[3]], dtype=np.float64),
            }

        if not self.order_coeffs:
            raise ValueError("Optical model defines no valid spectral orders.")

    @property
    def has_distortion(self) -> bool:
        """
        Whether this optical model includes per-SCA chip distortion maps.

        Returns
        -------
        bool
            ``True`` when chip distortion coefficients are loaded.
        """
        return self.chip_distortion is not None

    @property
    def orders(self) -> tuple[str, ...]:
        """
        Canonical spectral order names with complete coefficient sets.

        Returns
        -------
        tuple of str
            Available spectral order keys (e.g. ``('1', '0', '2')``).
        """
        return tuple(self.order_coeffs.keys())

    def distortion_valid(
        self,
        x_sca: ArrayLike,
        y_sca: ArrayLike,
    ) -> NDArray[np.bool_]:
        """
        Check whether SCA pixel coordinates fall within the distortion margin.

        Parameters
        ----------
        x_sca : array_like of float
            Detector X coordinates in pixels.
        y_sca : array_like of float
            Detector Y coordinates in pixels.

        Returns
        -------
        ndarray of bool
            Boolean mask marking valid coordinates.
        """
        x = np.asarray(x_sca, dtype=np.float64)
        y = np.asarray(y_sca, dtype=np.float64)
        m = self.distortion_margin
        return (
            np.isfinite(x)
            & np.isfinite(y)
            & (x > -m)
            & (x < self.naxis1 + m)
            & (y > -m)
            & (y < self.naxis2 + m)
        )

    def apply_chip_distortion(
        self,
        sca: int | str,
        x_sca: ArrayLike,
        y_sca: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Apply forward per-SCA detector distortion to undistorted pixel positions.

        Parameters
        ----------
        sca : int or str
            Roman WFI SCA number (``1..18``) or detector name.
        x_sca : array_like of float
            Undistorted SCA X coordinates in pixels.
        y_sca : array_like of float
            Undistorted SCA Y coordinates in pixels.

        Returns
        -------
        x_dist : ndarray of float
            Distorted SCA X coordinates in pixels (``NaN`` outside margin).
        y_dist : ndarray of float
            Distorted SCA Y coordinates in pixels (``NaN`` outside margin).
        """
        sca_id = _normalise_sca(sca)
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x_sca, dtype=np.float64),
            np.asarray(y_sca, dtype=np.float64),
        )
        if self.chip_distortion is None or sca_id not in self.chip_distortion:
            return x_arr.copy(), y_arr.copy()

        entry = self.chip_distortion[sca_id]
        if "xdist_ij_coeff" in entry and "ydist_ij_coeff" in entry:
            valid = self.distortion_valid(x_arr, y_arr)
            u = np.where(valid, (x_arr - self.crpix1) / self.naxis1, np.nan)
            v = np.where(valid, (y_arr - self.crpix2) / self.naxis2, np.nan)
            x_out = self.crpix1 + self.naxis1 * polyval2d(u, v, entry["xdist_ij_coeff"])
            y_out = self.crpix2 + self.naxis2 * polyval2d(u, v, entry["ydist_ij_coeff"])
            return np.where(valid, x_out, np.nan), np.where(valid, y_out, np.nan)

        if "Aff_coeff" in entry and "dpx_coeff" in entry:
            return _eval_chip_affine(
                x_arr,
                y_arr,
                entry["Aff_coeff"],
                entry["dpx_coeff"],
                self.crpix1,
                inverse=False,
            )

        return x_arr.copy(), y_arr.copy()

    def remove_chip_distortion(
        self,
        sca: int | str,
        x_sca: ArrayLike,
        y_sca: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Invert per-SCA detector distortion to recover ideal pixel coordinates.

        Parameters
        ----------
        sca : int or str
            Roman WFI SCA number (``1..18``) or detector name.
        x_sca : array_like of float
            Distorted SCA X coordinates in pixels.
        y_sca : array_like of float
            Distorted SCA Y coordinates in pixels.

        Returns
        -------
        x_undist : ndarray of float
            Undistorted SCA X coordinates in pixels (``NaN`` outside margin).
        y_undist : ndarray of float
            Undistorted SCA Y coordinates in pixels (``NaN`` outside margin).
        """
        sca_id = _normalise_sca(sca)
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x_sca, dtype=np.float64),
            np.asarray(y_sca, dtype=np.float64),
        )
        if self.chip_distortion is None or sca_id not in self.chip_distortion:
            return x_arr.copy(), y_arr.copy()

        entry = self.chip_distortion[sca_id]
        if "xdist_inv_ij_coeff" in entry and "ydist_inv_ij_coeff" in entry:
            valid = self.distortion_valid(x_arr, y_arr)
            u = np.where(valid, (x_arr - self.crpix1) / self.naxis1, np.nan)
            v = np.where(valid, (y_arr - self.crpix2) / self.naxis2, np.nan)
            x_out = self.crpix1 + self.naxis1 * polyval2d(
                u, v, entry["xdist_inv_ij_coeff"]
            )
            y_out = self.crpix2 + self.naxis2 * polyval2d(
                u, v, entry["ydist_inv_ij_coeff"]
            )
            return np.where(valid, x_out, np.nan), np.where(valid, y_out, np.nan)

        if "Aff_coeff" in entry and "dpx_coeff" in entry:
            return _eval_chip_affine(
                x_arr,
                y_arr,
                entry["Aff_coeff"],
                entry["dpx_coeff"],
                self.crpix1,
                inverse=True,
            )

        return x_arr.copy(), y_arr.copy()

    def field_to_sca(
        self,
        sca: int | str,
        focal_x: ArrayLike,
        focal_y: ArrayLike,
        *,
        apply_distortion: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Convert focal-plane angles in degrees to 0-based SCA detector pixels.

        Parameters
        ----------
        sca : int or str
            Target Roman WFI SCA number or detector name.
        focal_x : array_like of float
            Focal-plane X coordinates in degrees.
        focal_y : array_like of float
            Focal-plane Y coordinates in degrees.
        apply_distortion : bool, optional
            If ``True`` (default), apply per-SCA chip distortion when present.

        Returns
        -------
        x_sca : ndarray of float
            Detector X coordinates in pixels.
        y_sca : ndarray of float
            Detector Y coordinates in pixels.
        """
        sca_id = _normalise_sca(sca)
        if sca_id not in self.sca_centers:
            raise ValueError(f"SCA {sca_id} not found in optical model `xy_centers`.")
        xcen, ycen = self.sca_centers[sca_id]
        fx, fy = np.broadcast_arrays(
            np.asarray(focal_x, dtype=np.float64),
            np.asarray(focal_y, dtype=np.float64),
        )
        dx = fx * 3600.0 / self.pixel_scale - xcen * self.plate_scale
        dy = fy * 3600.0 / self.pixel_scale - ycen * self.plate_scale
        x_undist = self.center[0] + self._x_sign * dx
        y_undist = self.center[1] + dy
        if apply_distortion and self.has_distortion:
            return self.apply_chip_distortion(sca_id, x_undist, y_undist)
        return x_undist, y_undist

    def sca_to_field(
        self,
        sca: int | str,
        x_sca: ArrayLike,
        y_sca: ArrayLike,
        *,
        remove_distortion: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Convert 0-based SCA detector pixels to focal-plane angles in degrees.

        Parameters
        ----------
        sca : int or str
            Source Roman WFI SCA number or detector name.
        x_sca : array_like of float
            Detector X coordinates in pixels.
        y_sca : array_like of float
            Detector Y coordinates in pixels.
        remove_distortion : bool, optional
            If ``True`` (default), remove per-SCA chip distortion when
            present.

        Returns
        -------
        focal_x : ndarray of float
            Focal-plane X coordinates in degrees.
        focal_y : ndarray of float
            Focal-plane Y coordinates in degrees.
        """
        sca_id = _normalise_sca(sca)
        if sca_id not in self.sca_centers:
            raise ValueError(f"SCA {sca_id} not found in optical model `xy_centers`.")
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x_sca, dtype=np.float64),
            np.asarray(y_sca, dtype=np.float64),
        )
        if remove_distortion and self.has_distortion:
            x_arr, y_arr = self.remove_chip_distortion(sca_id, x_arr, y_arr)
        xcen, ycen = self.sca_centers[sca_id]
        scale = self.plate_scale * self.pixel_scale / 3600.0
        fx = (xcen + self._x_sign * (x_arr - self.center[0]) / self.plate_scale) * scale
        fy = (ycen + (y_arr - self.center[1]) / self.plate_scale) * scale
        return fx, fy

    def _transform_wavelengths(
        self, wavelengths: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Transform wavelengths in Angstroms into optical-model coordinates."""
        if self.wl_transform == "log":
            return np.log10(wavelengths / self.reference_wavelength)
        return (wavelengths - self.reference_wavelength) / 1e4

    def trace_from_field(
        self,
        sca: int | str,
        focal_x: ArrayLike,
        focal_y: ArrayLike,
        wavelengths: ArrayLike,
        *,
        order: int | str = "1",
        output_sca: int | str | None = None,
        bounds_mode: str = "mask",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Evaluate dispersed 0-based SCA trace coordinates from focal-plane angles.

        Parameters
        ----------
        sca : int or str
            Reference SCA number or detector name.
        focal_x : array_like of float
            Undispersed focal-plane X coordinates in degrees.
        focal_y : array_like of float
            Undispersed focal-plane Y coordinates in degrees.
        wavelengths : array_like of float
            1D array of observed-frame wavelengths in Angstroms.
        order : int or str, optional
            Spectral order to evaluate, by default ``"1"``.
        output_sca : int or str or None, optional
            Target SCA on which trace coordinates are projected. Defaults to
            ``sca``.
        bounds_mode : {'mask', 'raise'}, optional
            How to handle wavelengths outside ``[wavelength_min,
            wavelength_max]``. ``"mask"`` (default) fills out-of-range
            samples with ``NaN``; ``"raise"`` raises `ValueError`.

        Returns
        -------
        trace_x : ndarray of float, shape ``(*pos_shape, n_wavs)``
            Dispersed detector X coordinates in 0-based SCA pixels.
        trace_y : ndarray of float, shape ``(*pos_shape, n_wavs)``
            Dispersed detector Y coordinates in 0-based SCA pixels.
        """
        source_sca = _normalise_sca(sca)
        target_sca = source_sca if output_sca is None else _normalise_sca(output_sca)
        if source_sca not in self.sca_centers or target_sca not in self.sca_centers:
            raise ValueError(f"Unknown Roman WFI SCA in ({source_sca}, {target_sca}).")

        ord_key = _normalise_order(order)
        if ord_key not in self.order_coeffs:
            raise ValueError(
                f"Spectral order {order!r} is not defined in this optical model."
            )
        coeffs = self.order_coeffs[ord_key]

        wav = np.atleast_1d(np.asarray(wavelengths, dtype=np.float64))
        if wav.ndim != 1 or wav.size == 0:
            raise ValueError("`wavelengths` must be a non-empty 1D array.")
        in_bounds = (
            np.isfinite(wav)
            & (wav >= self.wavelength_min)
            & (wav <= self.wavelength_max)
        )
        if bounds_mode == "raise" and not np.all(in_bounds):
            raise ValueError(
                f"Wavelengths fall outside [{self.wavelength_min}, "
                f"{self.wavelength_max}] Angstrom."
            )
        if bounds_mode not in {"mask", "raise"}:
            raise ValueError(
                f"`bounds_mode` must be 'mask' or 'raise', got {bounds_mode!r}."
            )

        fx, fy = np.broadcast_arrays(
            np.asarray(focal_x, dtype=np.float64),
            np.asarray(focal_y, dtype=np.float64),
        )
        pos_shape = fx.shape
        fx_1d = fx.ravel()
        fy_1d = fy.ravel()

        ref_x = polyval2d(fx_1d, fy_1d, coeffs["xmap"])
        ref_y = polyval2d(fx_1d, fy_1d, coeffs["ymap"])

        wav_safe = np.where(in_bounds, wav, self.reference_wavelength)
        spec_coord = self._transform_wavelengths(wav_safe)

        if self._legacy:
            field_x = ref_x * self.plate_scale
            field_y = ref_y * self.plate_scale
            trace_scale = 1.0 / self.plate_scale
        else:
            field_x = fx_1d
            field_y = fy_1d
            trace_scale = 1.0

        # polyval2d returns shape (n_terms, n_pos) when coeffs rolled to axis -1
        ids_coeffs = polyval2d(field_x, field_y, np.rollaxis(coeffs["ids"], 0, 3))
        crv_coeffs = polyval2d(field_x, field_y, np.rollaxis(coeffs["crv"], 0, 3))

        # Ensure shape (n_terms, n_pos) even when n_pos == 1
        ids_coeffs = np.asarray(ids_coeffs, dtype=np.float64).reshape(-1, len(fx_1d))
        crv_coeffs = np.asarray(crv_coeffs, dtype=np.float64).reshape(-1, len(fx_1d))

        # delta_y: shape (n_pos, n_wavs) via tensor polyval
        delta_y = np.asarray(
            polyval(spec_coord, ids_coeffs, tensor=True), dtype=np.float64
        )
        # Vectorised Horner evaluation of crv(delta_y) per spatial position
        delta_x = np.zeros_like(delta_y)
        for k in range(crv_coeffs.shape[0] - 1, -1, -1):
            delta_x = delta_x * delta_y + crv_coeffs[k, :, np.newaxis]

        tx, ty = self.sca_centers[target_sca]
        trace_x = self.center[0] + self._x_sign * self.plate_scale * (
            ref_x[:, np.newaxis] + delta_x * trace_scale - tx
        )
        trace_y = self.center[1] + self.plate_scale * (
            ref_y[:, np.newaxis] + delta_y * trace_scale - ty
        )

        if self.has_distortion:
            trace_x, trace_y = self.apply_chip_distortion(target_sca, trace_x, trace_y)

        if not np.all(in_bounds):
            trace_x[:, ~in_bounds] = np.nan
            trace_y[:, ~in_bounds] = np.nan

        out_shape = (*pos_shape, wav.size)
        return trace_x.reshape(out_shape), trace_y.reshape(out_shape)

    def trace_from_sky(
        self,
        pointing: RomanPointing,
        sca: int | str,
        ra: float | ArrayLike,
        dec: float | ArrayLike,
        wavelengths: ArrayLike,
        *,
        order: int | str = "1",
        output_sca: int | str | None = None,
        trace_offset: tuple[float, float] = (0.0, 0.0),
        bounds_mode: str = "mask",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Evaluate dispersed 0-based SCA trace coordinates from ICRS sky coordinates.

        Parameters
        ----------
        pointing : RomanPointing
            Exposure pointing and velocity-aberration metadata.
        sca : int or str
            Reference SCA number or detector name.
        ra : float or array_like of float
            ICRS Right Ascension in degrees.
        dec : float or array_like of float
            ICRS Declination in degrees.
        wavelengths : array_like of float
            1D observed-frame wavelength grid in Angstroms.
        order : int or str, optional
            Spectral order to evaluate, by default ``"1"``.
        output_sca : int or str or None, optional
            Target SCA on which trace coordinates are projected. Defaults to
            ``sca``.
        trace_offset : tuple of float, optional
            Additive detector registration offset ``(dx, dy)`` in pixels,
            by default ``(0.0, 0.0)``.
        bounds_mode : {'mask', 'raise'}, optional
            Out-of-bandpass wavelength handling, by default ``"mask"``.

        Returns
        -------
        trace_x : ndarray of float, shape ``(*pos_shape, n_wavs)``
            Dispersed detector X coordinates in 0-based SCA pixels.
        trace_y : ndarray of float, shape ``(*pos_shape, n_wavs)``
            Dispersed detector Y coordinates in 0-based SCA pixels.
        """
        fx, fy = pointing.sky_to_field(ra, dec)
        tx, ty = self.trace_from_field(
            sca,
            fx,
            fy,
            wavelengths,
            order=order,
            output_sca=output_sca,
            bounds_mode=bounds_mode,
        )
        dx, dy = float(trace_offset[0]), float(trace_offset[1])
        if dx != 0.0:
            tx = tx + dx
        if dy != 0.0:
            ty = ty + dy
        return tx, ty

    def trace_from_sca(
        self,
        sca: int | str,
        x_sca: ArrayLike,
        y_sca: ArrayLike,
        wavelengths: ArrayLike,
        *,
        order: int | str = "1",
        output_sca: int | str | None = None,
        trace_offset: tuple[float, float] = (0.0, 0.0),
        bounds_mode: str = "mask",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Evaluate dispersed trace coordinates from undispersed 0-based SCA pixels.

        Parameters
        ----------
        sca : int or str
            Reference SCA number or detector name.
        x_sca : array_like of float
            Undispersed 0-based SCA X coordinates in pixels.
        y_sca : array_like of float
            Undispersed 0-based SCA Y coordinates in pixels.
        wavelengths : array_like of float
            1D observed-frame wavelength grid in Angstroms.
        order : int or str, optional
            Spectral order to evaluate, by default ``"1"``.
        output_sca : int or str or None, optional
            Target SCA on which trace coordinates are projected. Defaults to
            ``sca``.
        trace_offset : tuple of float, optional
            Additive detector registration offset ``(dx, dy)`` in pixels,
            by default ``(0.0, 0.0)``.
        bounds_mode : {'mask', 'raise'}, optional
            Out-of-bandpass wavelength handling, by default ``"mask"``.

        Returns
        -------
        trace_x : ndarray of float, shape ``(*pos_shape, n_wavs)``
            Dispersed detector X coordinates in 0-based SCA pixels.
        trace_y : ndarray of float, shape ``(*pos_shape, n_wavs)``
            Dispersed detector Y coordinates in 0-based SCA pixels.
        """
        fx, fy = self.sca_to_field(sca, x_sca, y_sca, remove_distortion=True)
        tx, ty = self.trace_from_field(
            sca,
            fx,
            fy,
            wavelengths,
            order=order,
            output_sca=output_sca,
            bounds_mode=bounds_mode,
        )
        dx, dy = float(trace_offset[0]), float(trace_offset[1])
        if dx != 0.0:
            tx = tx + dx
        if dy != 0.0:
            ty = ty + dy
        return tx, ty

    def sky_to_detector_jacobian(
        self,
        pointing: RomanPointing,
        sca: int | str,
        ra: float,
        dec: float,
        wavelength: float,
        *,
        order: int | str = "1",
        step_arcsec: float = 0.5,
    ) -> NDArray[np.float64]:
        """
        Compute the local 2x2 sky-to-detector Jacobian at a given wavelength.

        Evaluates central finite differences along East and North in the
        sky tangent plane, returning detector pixels per arcsecond.

        Parameters
        ----------
        pointing : RomanPointing
            Exposure pointing and velocity-aberration metadata.
        sca : int or str
            Reference SCA number or detector name.
        ra : float
            Reference ICRS Right Ascension in degrees.
        dec : float
            Reference ICRS Declination in degrees.
        wavelength : float
            Observed-frame wavelength in Angstroms.
        order : int or str, optional
            Spectral order to evaluate, by default ``"1"``.
        step_arcsec : float, optional
            Half-step offset in arcseconds used for central differences, by
            default ``0.5`` (total span ``1.0`` arcsec).

        Returns
        -------
        ndarray of float, shape (2, 2)
            Jacobian matrix ``[[dx/dEast, dx/dNorth], [dy/dEast, dy/dNorth]]``
            in detector pixels per arcsecond.
        """
        import astropy.units as u

        center = SkyCoord(float(ra), float(dec), unit="deg")
        pas = np.array([90.0, 270.0, 0.0, 180.0], dtype=np.float64)
        coords = center.directional_offset_by(
            pas * u.deg, float(step_arcsec) * u.arcsec
        )
        tx, ty = self.trace_from_sky(
            pointing,
            sca,
            coords.ra.deg,
            coords.dec.deg,
            np.array([float(wavelength)], dtype=np.float64),
            order=order,
            bounds_mode="raise",
        )
        span = 2.0 * float(step_arcsec)
        dx_east = (tx[0, 0] - tx[1, 0]) / span
        dy_east = (ty[0, 0] - ty[1, 0]) / span
        dx_north = (tx[2, 0] - tx[3, 0]) / span
        dy_north = (ty[2, 0] - ty[3, 0]) / span
        return np.array(
            [[dx_east, dx_north], [dy_east, dy_north]],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise the raw optical-model configuration dictionary.

        Returns
        -------
        dict[str, Any]
            Deep copy of the optical-model dictionary.
        """
        return deepcopy(self._raw_config)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        distortion_margin: float = 1000.0,
    ) -> RomanOpticalModel:
        """
        Construct a `RomanOpticalModel` from a serialised configuration dictionary.

        Parameters
        ----------
        data : Mapping[str, Any]
            Optical-model configuration mapping produced by `to_dict`.
        distortion_margin : float, optional
            Valid distortion margin in pixels, by default ``1000.0``.

        Returns
        -------
        RomanOpticalModel
            Reconstructed optical model instance.
        """
        return cls(data, distortion_margin=distortion_margin)


class RomanSensitivity:
    """
    Per-SCA spectral sensitivity curves in ``(DN/s) / (erg/s/cm^2/A) / A``.

    Parameters
    ----------
    curves : Mapping[int or str, tuple[ArrayLike, ArrayLike]]
        Mapping from SCA identifier to ``(wavelength_angstrom,
        sensitivity_per_angstrom)`` 1D arrays.
    element : str, optional
        Dispersing element name (``"G150"`` or ``"P127"``), by default
        ``"G150"``.
    convention : str, optional
        Calibration convention tag (``"crds"``, ``"gdps"``, or ``"custom"``),
        by default ``"custom"``.
    """

    def __init__(
        self,
        curves: Mapping[int | str, tuple[ArrayLike, ArrayLike]],
        *,
        element: str = "G150",
        convention: str = "custom",
    ) -> None:
        self.element = _normalise_element(element)
        self.convention = str(convention)
        self.curves: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for sca_key, (wav, sens) in curves.items():
            sca_id = _normalise_sca(sca_key)
            wav_arr = np.asarray(wav, dtype=np.float64)
            sens_arr = np.asarray(sens, dtype=np.float64)
            if (
                wav_arr.ndim != 1
                or wav_arr.size < 2
                or wav_arr.shape != sens_arr.shape
                or not np.all(np.isfinite(wav_arr))
                or not np.all(np.diff(wav_arr) > 0.0)
                or not np.all(np.isfinite(sens_arr))
                or np.any(sens_arr < 0.0)
            ):
                raise ValueError(f"Invalid sensitivity curve for SCA {sca_id}.")
            self.curves[sca_id] = (wav_arr, sens_arr)

        if not self.curves:
            raise ValueError("`RomanSensitivity` requires at least one SCA curve.")

    @classmethod
    def from_asdf(
        cls,
        path: PathLike | str,
        *,
        convention: str = "auto",
    ) -> RomanSensitivity:
        """
        Load per-SCA sensitivity curves from a Roman ABSFLUX ASDF reference file.

        Parameters
        ----------
        path : PathLike or str
            Path to the ``*_absflux_*.asdf`` reference file.
        convention : {'auto', 'crds', 'gdps'}, optional
            Whether tabulated values represent sensitivity integrated across
            reference pixels (``"crds"``) or rate density per nm
            (``"gdps"``). ``"auto"`` (default) selects ``"gdps"`` when the
            file metadata or name matches the 2026-12-14 GDPS release and
            ``"crds"`` otherwise.

        Returns
        -------
        RomanSensitivity
            Loaded sensitivity table converted to Angstrom units.
        """
        import asdf

        eff_conv = str(convention).strip().lower()
        if eff_conv not in {"auto", "crds", "gdps"}:
            raise ValueError(
                f"`convention` must be 'auto', 'crds', or 'gdps', got {convention!r}."
            )

        abs_path = Path(path)
        with asdf.open(
            abs_path,
            ignore_unrecognized_tag=True,
            ignore_missing_extensions=True,
        ) as ref:
            roman = ref["roman"]
            meta = roman["meta"]
            if (
                str(meta["reftype"]).lower() != "absflux"
                or str(meta["unit_wl"]) != "nm"
                or str(meta["unit_flux"]) != "m2 DN nm / (W s)"
            ):
                raise ValueError(f"Unrecognised ABSFLUX schema or units in {abs_path}.")
            element = _normalise_element(meta["optical_element"])
            if eff_conv == "auto":
                meta_fn = str(meta.get("filename", ""))
                is_gdps = (
                    "20261214" in meta_fn
                    or "20261214" in abs_path.name
                    or str(meta.get("absflux_convention", "")).lower() == "per_nm"
                )
                eff_conv = "gdps" if is_gdps else "crds"

            curves: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
            for det_key, product in roman["products"].items():
                sca_id = _normalise_sca(det_key)
                wl_nm = np.asarray(product["wavelength"], dtype=np.float64)
                raw_sens = np.asarray(product["sensitivity"], dtype=np.float64)
                if eff_conv == "gdps":
                    per_nm = raw_sens
                else:
                    per_nm = raw_sens / np.gradient(wl_nm, edge_order=2)
                # Convert (m2 DN nm / (W s)) / nm -> (DN/s) / (erg/s/cm2/A) / A
                curves[sca_id] = (wl_nm * 10.0, per_nm * 0.001)

        return cls(curves, element=element, convention=eff_conv)

    @classmethod
    def from_table(
        cls,
        wavelength: ArrayLike,
        sensitivity_per_angstrom: ArrayLike,
        *,
        scas: Sequence[int | str] = tuple(range(1, 19)),
        element: str = "G150",
    ) -> RomanSensitivity:
        """
        Build a uniform `RomanSensitivity` from 1D wavelength and sensitivity arrays.

        Parameters
        ----------
        wavelength : array_like of float
            Monotonically increasing wavelength array in Angstroms.
        sensitivity_per_angstrom : array_like of float
            Sensitivity density in ``(DN/s) / (erg/s/cm^2/A) / A``.
        scas : sequence of int or str, optional
            SCAs populated with this curve, by default ``1..18``.
        element : str, optional
            Dispersing element name, by default ``"G150"``.

        Returns
        -------
        RomanSensitivity
            Initialised sensitivity instance.
        """
        wav = np.asarray(wavelength, dtype=np.float64)
        sens = np.asarray(sensitivity_per_angstrom, dtype=np.float64)
        curves = {_normalise_sca(s): (wav.copy(), sens.copy()) for s in scas}
        return cls(curves, element=element, convention="custom")

    def response(
        self,
        sca: int | str,
        wavelength: ArrayLike,
        bin_width: float | ArrayLike = 1.0,
    ) -> NDArray[np.float64]:
        """
        Evaluate integrated sensitivity ``(DN/s) / (erg/s/cm^2/A)`` for a bin width.

        Parameters
        ----------
        sca : int or str
            Roman WFI SCA identifier.
        wavelength : array_like of float
            Wavelengths in Angstroms.
        bin_width : float or array_like of float, optional
            Wavelength bin width(s) in Angstroms, by default ``1.0``.

        Returns
        -------
        ndarray of float
            Integrated sensitivity response at ``wavelength``.
        """
        sca_id = _normalise_sca(sca)
        if sca_id not in self.curves:
            raise ValueError(f"No sensitivity curve for SCA {sca_id}.")
        ref_wav, sens_per_a = self.curves[sca_id]
        wav_arr = np.asarray(wavelength, dtype=np.float64)
        bw_arr = np.asarray(bin_width, dtype=np.float64)
        if not np.all(np.isfinite(bw_arr)) or np.any(bw_arr <= 0.0):
            raise ValueError("`bin_width` must be finite and strictly positive.")
        interp_sens = np.interp(wav_arr, ref_wav, sens_per_a, left=0.0, right=0.0)
        return interp_sens * bw_arr

    def wavelength_range(self, sca: int | str) -> tuple[float, float] | None:
        """
        Return the ``(lam_min, lam_max)`` Angstrom range with positive sensitivity.

        Parameters
        ----------
        sca : int or str
            Roman WFI SCA identifier.

        Returns
        -------
        tuple of float or None
            Minimum and maximum active wavelengths in Angstroms, or ``None`` if
            all values are zero.
        """
        sca_id = _normalise_sca(sca)
        if sca_id not in self.curves:
            return None
        wav, sens = self.curves[sca_id]
        active = sens > 0.0
        if not np.any(active):
            return None
        return float(np.min(wav[active])), float(np.max(wav[active]))

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise sensitivity curves to a JSON-compatible dictionary.

        Returns
        -------
        dict[str, Any]
            Serialised sensitivity dictionary.
        """
        return {
            "element": self.element,
            "convention": self.convention,
            "curves": {
                str(sca): {
                    "wavelength": wav,
                    "sensitivity": sens,
                }
                for sca, (wav, sens) in self.curves.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RomanSensitivity:
        """
        Reconstruct `RomanSensitivity` from a serialised dictionary.

        Parameters
        ----------
        data : Mapping[str, Any]
            Dictionary produced by `to_dict`.

        Returns
        -------
        RomanSensitivity
            Reconstructed sensitivity instance.
        """
        curves = {
            int(sca): (entry["wavelength"], entry["sensitivity"])
            for sca, entry in data["curves"].items()
        }
        return cls(
            curves,
            element=data.get("element", "G150"),
            convention=data.get("convention", "custom"),
        )


@dataclass
class RomanRawCutout:
    """
    Detector-native rectangular Roman WFI dispersed SCA cutout.

    Attributes
    ----------
    sci : ndarray of float, shape (ny, nx)
        Dispersed science cutout in detector count-rate units (e.g. ``DN/s``).
    err : ndarray of float, shape (ny, nx)
        One-sigma uncertainty cutout matching ``sci``.
    dq : ndarray of int, shape (ny, nx)
        Integer data-quality bitmask cutout.
    contam : ndarray of float, shape (ny, nx)
        Estimated contamination model cutout in ``sci`` units.
    sca : int
        Roman WFI SCA number (``1..18``).
    element : str
        Dispersing element identifier (``"G150"`` or ``"P127"``).
    window : tuple of int
        Zero-based SCA sub-window ``(y0, x0, ny, nx)`` on the full detector.
    pointing : RomanPointing
        Exposure L2 pointing and velocity-aberration metadata.
    trace_offset : tuple of float
        First-order detector trace registration offset ``(dx, dy)`` in pixels.
    order_offsets : dict[str, tuple[float, float]]
        Per-order trace offset overrides keyed by canonical order name.
    roll_pa : float
        Aperture or exposure position angle in degrees.
    exposure_name : str
        Source exposure filename or identifier.
    support_mask : ndarray of bool or None
        Static boolean mask marking pixels belonging to the cutout
        footprint (e.g. inside a reconstructed strip).
    fit_mask : ndarray of bool or None
        Active-pixel mask used during fitting.
    ivar : ndarray of float or None
        Inverse-variance array matching ``sci``.
    weight : ndarray of float or None
        Contamination-aware pixel weight array.
    background : float
        Fitted additive constant background stored after fitting.
    """

    sci: NDArray[np.floating]
    err: NDArray[np.floating]
    dq: NDArray[np.integer]
    contam: NDArray[np.floating]
    sca: int
    element: str
    window: tuple[int, int, int, int]
    pointing: RomanPointing
    trace_offset: tuple[float, float] = (0.0, 0.0)
    order_offsets: dict[str, tuple[float, float]] = field(default_factory=dict)
    roll_pa: float = 0.0
    exposure_name: str = ""
    support_mask: NDArray[np.bool_] | None = None
    fit_mask: NDArray[np.bool_] | None = None
    ivar: NDArray[np.floating] | None = None
    weight: NDArray[np.floating] | None = None
    background: float = 0.0

    def __post_init__(self) -> None:
        self.sci = np.asarray(self.sci, dtype=float_dtype)
        self.err = np.asarray(self.err, dtype=float_dtype)
        self.dq = np.asarray(self.dq, dtype=np.int64)
        self.contam = np.asarray(self.contam, dtype=float_dtype)
        if self.sci.ndim != 2 or 0 in self.sci.shape:
            raise ValueError(
                f"`sci` must be a non-empty 2D array, got {self.sci.shape}."
            )
        for name, arr in (
            ("err", self.err),
            ("dq", self.dq),
            ("contam", self.contam),
        ):
            if arr.shape != self.sci.shape:
                raise ValueError(
                    f"`{name}` shape {arr.shape} does not match `sci` shape "
                    f"{self.sci.shape}."
                )

        self.sca = _normalise_sca(self.sca)
        self.element = _normalise_element(self.element)
        if len(self.window) != 4:
            raise ValueError(f"`window` must be (y0, x0, ny, nx), got {self.window!r}.")
        y0, x0, ny, nx = (int(v) for v in self.window)
        if (ny, nx) != self.sci.shape:
            raise ValueError(
                f"`window` dimensions {(ny, nx)} do not match `sci` shape "
                f"{self.sci.shape}."
            )
        self.window = (y0, x0, ny, nx)

        if not isinstance(self.pointing, RomanPointing):
            self.pointing = RomanPointing.from_dict(self.pointing)
        self.trace_offset = (
            float(self.trace_offset[0]),
            float(self.trace_offset[1]),
        )
        self.order_offsets = {
            _normalise_order(k): (float(v[0]), float(v[1]))
            for k, v in (self.order_offsets or {}).items()
        }
        self.roll_pa = float(self.roll_pa)
        self.exposure_name = str(self.exposure_name)
        self.background = float(self.background)

        if self.support_mask is not None:
            self.support_mask = np.asarray(self.support_mask, dtype=bool)
            if self.support_mask.shape != self.sci.shape:
                raise ValueError("`support_mask` shape must match `sci`.")

        if self.fit_mask is None or self.ivar is None or self.weight is None:
            self.refresh_weights()
        else:
            self.fit_mask = np.asarray(self.fit_mask, dtype=bool)
            self.ivar = np.asarray(self.ivar, dtype=float_dtype)
            self.weight = np.asarray(self.weight, dtype=float_dtype)

    @property
    def shape(self) -> tuple[int, int]:
        """
        Cutout dimensions ``(ny, nx)`` in pixels.

        Returns
        -------
        tuple of int
            Array shape ``(ny, nx)``.
        """
        return self.sci.shape

    @property
    def detector(self) -> str:
        """
        Canonical Roman detector string (e.g. ``'WFI04'``).

        Returns
        -------
        str
            Detector name formatted as ``WFI##``.
        """
        return f"WFI{self.sca:02d}"

    @property
    def y0(self) -> int:
        """
        Zero-based lower Y origin of the cutout on the full SCA.

        Returns
        -------
        int
            Lower Y pixel index.
        """
        return self.window[0]

    @property
    def x0(self) -> int:
        """
        Zero-based lower X origin of the cutout on the full SCA.

        Returns
        -------
        int
            Lower X pixel index.
        """
        return self.window[1]

    def offset_for_order(self, order: int | str) -> tuple[float, float]:
        """
        Return the ``(dx, dy)`` registration offset in pixels for ``order``.

        Parameters
        ----------
        order : int or str
            Spectral order identifier.

        Returns
        -------
        tuple of float
            Detector-pixel offset ``(dx, dy)``.
        """
        key = _normalise_order(order)
        if key in self.order_offsets:
            return self.order_offsets[key]
        return self.trace_offset

    def refresh_weights(
        self,
        fcontam: float = 0.2,
        bad_bits: int = 0xFFFFFFFF,
    ) -> None:
        """
        Recompute ``fit_mask``, ``ivar``, and ``weight`` from native cutouts.

        Parameters
        ----------
        fcontam : float, optional
            Exponential contamination down-weighting factor, by default ``0.2``.
        bad_bits : int, optional
            Bitmask of ``dq`` flags rejected from ``fit_mask``, by default
            ``0xFFFFFFFF``.
        """
        dq_u64 = np.asarray(self.dq, dtype=np.uint64)
        good = (
            np.isfinite(self.sci)
            & np.isfinite(self.err)
            & (self.err > 0.0)
            & ((dq_u64 & np.uint64(bad_bits)) == 0)
        )
        if self.support_mask is not None:
            good &= self.support_mask

        ivar = np.zeros(self.shape, dtype=float_dtype)
        ivar[good] = 1.0 / (self.err[good] ** 2)

        weight = np.zeros(self.shape, dtype=float_dtype)
        if np.any(good):
            contam_safe = np.where(np.isfinite(self.contam), self.contam, 0.0)
            contam_term = np.abs(contam_safe[good]) * np.sqrt(ivar[good])
            weight[good] = np.exp(-float(fcontam) * contam_term)

        self.fit_mask = good
        self.ivar = ivar
        self.weight = weight


def _open_roman_asdf(path: PathLike | str) -> Any:
    """Open a Roman ASDF file lazily, importing ``roman_datamodels`` if available."""
    import asdf

    try:
        import roman_datamodels  # noqa: F401
    except ImportError:
        pass
    return asdf.open(
        Path(path),
        lazy_load=True,
        ignore_unrecognized_tag=True,
        ignore_missing_extensions=True,
    )


def _extract_l2_pointing(path: PathLike | str) -> RomanPointing:
    """Read `RomanPointing` lazily from an L2 ``_cal.asdf`` or ``_wcs.asdf`` file."""
    with _open_roman_asdf(path) as af:
        roman = af.tree.get("roman", {})
        meta = roman.get("meta", {})
        return RomanPointing.from_l2_meta(meta)


def extract_cutout_from_l2(
    l2_path: PathLike | str,
    ra: float,
    dec: float,
    optical_model: RomanOpticalModel,
    *,
    orders: Sequence[int | str] = ("1",),
    pad_x: int = 40,
    pad_y: int = 40,
    trace_offset: tuple[float, float] = (0.0, 0.0),
    order_offsets: Mapping[int | str, tuple[float, float]] | None = None,
    contamination: NDArray[np.floating] | None = None,
    bad_bits: int = 0xFFFFFFFF,
    fcontam: float = 0.2,
    element: str | None = None,
) -> RomanRawCutout:
    """
    Slice a raw rectangular SCA cutout around a target trace from an L2 ASDF file.

    Parameters
    ----------
    l2_path : PathLike or str
        Path to a Roman WFI Level-2 ``_cal.asdf`` rate image.
    ra : float
        Target ICRS Right Ascension in degrees.
    dec : float
        Target ICRS Declination in degrees.
    optical_model : RomanOpticalModel
        Optical model used to predict the bounding box over ``orders``.
    orders : sequence of int or str, optional
        Spectral orders spanned by the cutout bounding box, by default
        ``("1",)``.
    pad_x : int, optional
        Cross-dispersion padding in pixels on either side of the trace box,
        by default ``40``.
    pad_y : int, optional
        Dispersion-axis padding in pixels on either end of the trace box,
        by default ``40``.
    trace_offset : tuple of float, optional
        Additive detector registration offset ``(dx, dy)`` in pixels, by
        default ``(0.0, 0.0)``.
    order_offsets : Mapping or None, optional
        Optional per-order offset overrides, by default ``None``.
    contamination : ndarray of float or None, optional
        Optional full-SCA contamination model array in ``DN/s`` matching the
        L2 image dimensions, by default ``None``.
    bad_bits : int, optional
        Data-quality bitmask rejected from ``fit_mask``, by default
        ``0xFFFFFFFF``.
    fcontam : float, optional
        Exponential contamination down-weighting factor, by default ``0.2``.
    element : str or None, optional
        Optional element override when simulated files carry imaging metadata,
        by default ``None``.

    Returns
    -------
    RomanRawCutout
        Extracted raw rectangular detector cutout.
    """
    src_path = Path(l2_path)
    with _open_roman_asdf(src_path) as af:
        roman = af.tree.get("roman", {})
        meta = roman.get("meta", {})
        instrument = meta.get("instrument", {})
        if any(k not in roman for k in ("data", "err", "dq")):
            raise ValueError(
                f"{src_path.name} is missing required 'data', 'err', or 'dq' planes."
            )

        sca = _normalise_sca(instrument["detector"])
        raw_elem = instrument.get("optical_element")
        eff_elem = _normalise_element(element if element is not None else raw_elem)
        pointing = RomanPointing.from_l2_meta(meta)

        wcsinfo = meta.get("wcsinfo", {}) or {}
        roll = meta.get("pointing", {}).get("pa_aperture", wcsinfo.get("roll_ref"))
        roll_pa = float(roll) if roll is not None and np.isfinite(roll) else 0.0

        ny_det, nx_det = (int(v) for v in roman["data"].shape)
        if contamination is not None and contamination.shape != (ny_det, nx_det):
            raise ValueError(
                f"`contamination` shape {contamination.shape} does not match "
                f"detector shape {(ny_det, nx_det)}."
            )

        wav_probe = np.linspace(
            optical_model.wavelength_min, optical_model.wavelength_max, 256
        )
        xs_all: list[NDArray[np.float64]] = []
        ys_all: list[NDArray[np.float64]] = []
        norm_order_offsets = {
            _normalise_order(k): (float(v[0]), float(v[1]))
            for k, v in (order_offsets or {}).items()
        }
        for ord_name in orders:
            ord_key = _normalise_order(ord_name)
            off = norm_order_offsets.get(ord_key, trace_offset)
            tx, ty = optical_model.trace_from_sky(
                pointing,
                sca,
                ra,
                dec,
                wav_probe,
                order=ord_key,
                trace_offset=off,
                bounds_mode="mask",
            )
            xs_all.append(tx.ravel())
            ys_all.append(ty.ravel())

        xs_cat = np.concatenate(xs_all)
        ys_cat = np.concatenate(ys_all)
        finite = np.isfinite(xs_cat) & np.isfinite(ys_cat)
        if not np.any(finite):
            raise ValueError(
                f"No finite dispersed trace coordinates found in {src_path.name}."
            )

        x0 = max(0, int(np.floor(np.min(xs_cat[finite]))) - int(pad_x))
        x1 = min(nx_det, int(np.ceil(np.max(xs_cat[finite]))) + int(pad_x) + 1)
        y0 = max(0, int(np.floor(np.min(ys_cat[finite]))) - int(pad_y))
        y1 = min(ny_det, int(np.ceil(np.max(ys_cat[finite]))) + int(pad_y) + 1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                "Dispersed trace falls completely outside detector bounds in "
                f"{src_path.name}."
            )

        sl_y = slice(y0, y1)
        sl_x = slice(x0, x1)
        sci = np.asarray(roman["data"][sl_y, sl_x], dtype=float_dtype)
        err = np.asarray(roman["err"][sl_y, sl_x], dtype=float_dtype)
        dq = np.asarray(roman["dq"][sl_y, sl_x], dtype=np.int64)
        contam = (
            np.asarray(contamination[sl_y, sl_x], dtype=float_dtype)
            if contamination is not None
            else np.zeros_like(sci, dtype=float_dtype)
        )

    cutout = RomanRawCutout(
        sci=sci,
        err=err,
        dq=dq,
        contam=contam,
        sca=sca,
        element=eff_elem,
        window=(y0, x0, y1 - y0, x1 - x0),
        pointing=pointing,
        trace_offset=trace_offset,
        order_offsets=norm_order_offsets,
        roll_pa=roll_pa,
        exposure_name=src_path.name,
    )
    cutout.refresh_weights(fcontam=fcontam, bad_bits=bad_bits)
    return cutout


def _extract_catalogue_column(catalogue: Any, col_name: str | None) -> NDArray | None:
    """Extract a named 1D column from a Table, mapping, or structured array."""
    if col_name is None or not str(col_name).strip():
        return None
    if isinstance(catalogue, Mapping):
        if col_name not in catalogue:
            return None
        return np.asarray(catalogue[col_name])
    colnames = getattr(catalogue, "colnames", None)
    if colnames is not None:
        if col_name not in colnames:
            return None
        return np.asarray(catalogue[col_name])
    if isinstance(catalogue, np.ndarray) and catalogue.dtype.names is not None:
        if col_name not in catalogue.dtype.names:
            return None
        return np.asarray(catalogue[col_name])
    if col_name in catalogue:
        return np.asarray(catalogue[col_name])
    return None


def _deposit_trace_bilinear_2d(
    tx: NDArray[np.float64],
    ty: NDArray[np.float64],
    vals: NDArray[np.float64],
    x0: int,
    y0: int,
    ny: int,
    nx: int,
) -> NDArray[np.float64]:
    """Bilinearly deposit 1D trace samples onto a 2D cutout array."""
    buf = np.zeros((ny, nx), dtype=np.float64)
    lx = tx - float(x0)
    ly = ty - float(y0)
    ok = (
        np.isfinite(lx)
        & np.isfinite(ly)
        & np.isfinite(vals)
        & (lx > -1.0)
        & (lx < float(nx))
        & (ly > -1.0)
        & (ly < float(ny))
    )
    if not np.any(ok):
        return buf

    lx = lx[ok]
    ly = ly[ok]
    v = vals[ok]
    ix = np.floor(lx).astype(np.int64)
    iy = np.floor(ly).astype(np.int64)
    fx = lx - ix
    fy = ly - iy

    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        px = ix + dx
        in_x = (px >= 0) & (px < nx)
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            py = iy + dy
            in_b = in_x & (py >= 0) & (py < ny)
            if np.any(in_b):
                np.add.at(buf, (py[in_b], px[in_b]), v[in_b] * wx[in_b] * wy[in_b])
    return buf


def _refine_bright_strips(
    cutout: RomanRawCutout,
    bright_strips: list[tuple[int, NDArray[np.float64], float, str]],
    optical_model: RomanOpticalModel,
    orders: Sequence[int | str],
    wav_sub: NDArray[np.float64],
    target_ra: float | None,
    target_dec: float | None,
    target_mask_half_width_px: float,
    refine_poly_order: int,
) -> tuple[dict[int, NDArray[np.float64]], int]:
    """Fit off-target continuum scale polynomials for bright overlapping neighbours."""
    ny, nx = cutout.shape
    mask = (
        cutout.fit_mask
        if cutout.fit_mask is not None
        else np.ones(cutout.shape, dtype=bool)
    )
    ivar = (
        cutout.ivar
        if cutout.ivar is not None
        else np.where(cutout.err > 0.0, 1.0 / (cutout.err**2), 0.0)
    )
    unmasked = mask & np.isfinite(cutout.sci) & (ivar > 0.0)

    if target_ra is not None and target_dec is not None:
        tgt_order = "1"
        if _normalise_order(tgt_order) not in optical_model.order_coeffs:
            tgt_order = _normalise_order(orders[0])
        tx_t, ty_t = optical_model.trace_from_sky(
            cutout.pointing,
            cutout.sca,
            float(target_ra),
            float(target_dec),
            wav_sub,
            order=tgt_order,
            trace_offset=cutout.offset_for_order(tgt_order),
            bounds_mode="mask",
        )
        tx_t = tx_t.ravel()
        ty_t = ty_t.ravel()
        fin_t = np.isfinite(tx_t) & np.isfinite(ty_t)
        if np.any(fin_t):
            ty_s = ty_t[fin_t]
            tx_s = tx_t[fin_t]
            y_idx = np.argsort(ty_s)
            ty_s = ty_s[y_idx]
            tx_s = tx_s[y_idx]
            y_rows = np.arange(ny, dtype=np.float64) + float(cutout.y0)
            in_y = (y_rows >= ty_s[0] - 2.0) & (y_rows <= ty_s[-1] + 2.0)
            x_center_row = np.interp(y_rows, ty_s, tx_s) - float(cutout.x0)
            xx_grid = np.broadcast_to(
                np.arange(nx, dtype=np.float64)[np.newaxis, :], (ny, nx)
            )
            dx_tgt = np.abs(xx_grid - x_center_row[:, np.newaxis])
            near_tgt = in_y[:, np.newaxis] & (dx_tgt <= target_mask_half_width_px)
            unmasked &= ~near_tgt

    n_poly = max(0, int(refine_poly_order)) + 1
    eligible: list[tuple[int, NDArray[np.float64]]] = []
    for idx, strip_2d, _, _ in bright_strips:
        peak = float(np.max(strip_2d))
        if peak <= 0.0:
            continue
        support = np.count_nonzero(strip_2d[unmasked] > 0.05 * peak)
        if support >= max(10, 2 * n_poly):
            eligible.append((idx, strip_2d))

    if not eligible:
        return {}, 0

    n_pix = int(np.count_nonzero(unmasked))
    n_cols = 1 + len(eligible) * n_poly
    if n_pix < max(20, 3 * n_cols):
        return {}, 0

    y_norm = (
        np.linspace(-1.0, 1.0, ny, dtype=np.float64)[:, np.newaxis]
        if ny > 1
        else np.zeros((ny, 1), dtype=np.float64)
    )
    y_norm_u = np.broadcast_to(y_norm, (ny, nx))[unmasked]
    y_obs = np.asarray(cutout.sci[unmasked], dtype=np.float64)
    w_obs = np.asarray(ivar[unmasked], dtype=np.float64)

    cols: list[NDArray[np.float64]] = [np.ones(n_pix, dtype=np.float64)]
    for _, strip_2d in eligible:
        s_u = strip_2d[unmasked]
        for p in range(n_poly):
            cols.append(s_u * (y_norm_u**p))

    A = np.column_stack(cols)
    sqrt_w = np.sqrt(w_obs)
    A_w = A * sqrt_w[:, np.newaxis]
    b_w = y_obs * sqrt_w
    col_norms = np.linalg.norm(A_w, axis=0)
    safe_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    A_norm = A_w / safe_norms[np.newaxis, :]
    gram = A_norm.T @ A_norm + 1e-10 * np.eye(n_cols, dtype=np.float64)
    rhs = A_norm.T @ b_w
    try:
        theta_norm = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        theta_norm, _, _, _ = np.linalg.lstsq(A_norm, b_w, rcond=None)
    theta = theta_norm / safe_norms

    refined: dict[int, NDArray[np.float64]] = {}
    for k, (idx, strip_2d) in enumerate(eligible):
        coeffs_k = theta[1 + k * n_poly : 1 + (k + 1) * n_poly]
        poly_2d = np.zeros((ny, 1), dtype=np.float64)
        for p, c_val in enumerate(coeffs_k):
            poly_2d += float(c_val) * (y_norm**p)
        scale_2d = np.clip(poly_2d, 0.0, 10.0)
        refined[idx] = np.clip(strip_2d * scale_2d, 0.0, None)
    return refined, len(refined)


def build_roman_contamination(
    cutout: RomanRawCutout,
    catalogue: Any,
    optical_model: RomanOpticalModel,
    sensitivity: RomanSensitivity | None = None,
    *,
    orders: Sequence[int | str] = ("1", "0"),
    order_scales: Mapping[int | str, float] | None = None,
    mag_limit: float = 24.5,
    ref_wave_angstrom: float = 15400.0,
    target_ra: float | None = None,
    target_dec: float | None = None,
    target_id: int | str | None = None,
    target_exclude_arcsec: float = 0.75,
    ra_col: str = "ra",
    dec_col: str = "dec",
    mag_col: str = "mag",
    flux_ujy_col: str | None = None,
    id_col: str | None = "object_id",
    fwhm_col: str | None = "fwhm",
    default_fwhm_arcsec: float = 0.25,
    n_wavelengths: int = 256,
    flux_unit: float = 1.0,
    refine_bright_mag: float | None = None,
    target_mask_half_width_px: float = 5.0,
    refine_poly_order: int = 1,
    in_place: bool = False,
    fcontam: float = 0.2,
    bad_bits: int = 0xFFFFFFFF,
) -> tuple[NDArray[np.floating], dict[str, Any]]:
    """
    Build a 2D flat-$f_\\lambda$ contamination model for one Roman cutout.

    Screens sources from ``catalogue`` brighter than ``mag_limit`` whose
    dispersed traces across ``orders`` intersect ``cutout.window``, disperses
    a flat-$f_\\lambda$ continuum into detector ``DN/s`` via ``optical_model``
    and ``sensitivity``, and optionally refines bright order-1 neighbours
    against off-target pixels.

    Parameters
    ----------
    cutout : RomanRawCutout
        Target detector cutout whose pointing, SCA, and window define the
        dispersed geometry.
    catalogue : ~astropy.table.Table or Mapping or ndarray
        Source catalogue containing sky positions and AB magnitudes or uJy
        fluxes.
    optical_model : RomanOpticalModel
        Optical model used to project neighbour traces onto the SCA.
    sensitivity : RomanSensitivity or None, optional
        Sensitivity curve converting ``erg/s/cm^2/A`` fluxes into ``DN/s``.
        If ``None`` (default), fluxes are scaled directly by ``dlam``.
    orders : sequence of int or str, optional
        Spectral orders included in the contamination sum, by default
        ``("1", "0")``.
    order_scales : Mapping or None, optional
        Relative throughput multipliers per spectral order. Defaults to
        ``{"1": 1.0, "0": 0.03, "2": 0.05}`` with user keys overriding.
    mag_limit : float, optional
        Faintest AB magnitude retained from ``catalogue``, by default ``24.5``.
    ref_wave_angstrom : float, optional
        Reference wavelength in Angstroms used to convert AB magnitudes into
        flat $f_\\lambda$, by default ``15400.0``.
    target_ra : float or None, optional
        Target ICRS Right Ascension in degrees for self-exclusion and off-target
        refinement masking, by default ``None``.
    target_dec : float or None, optional
        Target ICRS Declination in degrees, by default ``None``.
    target_id : int or str or None, optional
        Optional target identifier excluded via ``id_col``, by default ``None``.
    target_exclude_arcsec : float, optional
        Angular radius in arcseconds around ``(target_ra, target_dec)``
        excluded as self-contamination, by default ``0.75``.
    ra_col : str, optional
        Column name for Right Ascension in degrees, by default ``"ra"``.
    dec_col : str, optional
        Column name for Declination in degrees, by default ``"dec"``.
    mag_col : str, optional
        Column name for AB magnitudes, by default ``"mag"``.
    flux_ujy_col : str or None, optional
        Optional uJy flux column used to derive AB magnitudes when
        ``mag_col`` is unavailable or overridden, by default ``None``.
    id_col : str or None, optional
        Optional source ID column name for ``target_id`` matching, by default
        ``"object_id"``.
    fwhm_col : str or None, optional
        Optional FWHM column in arcseconds for 2D Gaussian profile smoothing,
        by default ``"fwhm"``.
    default_fwhm_arcsec : float, optional
        Fallback FWHM in arcseconds when ``fwhm_col`` is missing or invalid,
        by default ``0.25``.
    n_wavelengths : int, optional
        Number of wavelength samples across ``[wavelength_min, wavelength_max]``,
        by default ``256``.
    flux_unit : float, optional
        Additional scalar flux conversion factor matching the backend, by
        default ``1.0``.
    refine_bright_mag : float or None, optional
        Optional AB magnitude threshold brighter than which overlapping
        order-1 strips are rescaled with a 1D dispersion polynomial against
        off-target pixels, by default ``None``.
    target_mask_half_width_px : float, optional
        Cross-dispersion half-width in pixels masked around the target trace
        during bright-neighbour refinement, by default ``5.0``.
    refine_poly_order : int, optional
        Polynomial degree along detector Y used in bright-neighbour refinement,
        by default ``1``.
    in_place : bool, optional
        If ``True``, assign the computed model to ``cutout.contam`` and call
        ``cutout.refresh_weights``, by default ``False``.
    fcontam : float, optional
        Contamination weight factor passed to ``cutout.refresh_weights`` when
        ``in_place=True``, by default ``0.2``.
    bad_bits : int, optional
        DQ bitmask passed to ``cutout.refresh_weights`` when
        ``in_place=True``, by default ``0xFFFFFFFF``.

    Returns
    -------
    tuple[ndarray, dict[str, Any]]
        ``(contam_2d, info)`` where ``contam_2d`` matches ``cutout.shape`` in
        native ``DN/s`` and ``info`` records source counts and metadata.
    """
    ra_raw = _extract_catalogue_column(catalogue, ra_col)
    dec_raw = _extract_catalogue_column(catalogue, dec_col)
    if ra_raw is None or dec_raw is None:
        raise ValueError(f"Catalogue must contain `{ra_col}` and `{dec_col}` columns.")
    ra_arr = np.asarray(ra_raw, dtype=np.float64).ravel()
    dec_arr = np.asarray(dec_raw, dtype=np.float64).ravel()

    if flux_ujy_col is not None:
        flux_raw = _extract_catalogue_column(catalogue, flux_ujy_col)
        if flux_raw is None:
            raise ValueError(f"Catalogue is missing `{flux_ujy_col}` column.")
        f_vals = np.asarray(flux_raw, dtype=np.float64).ravel()
        mag_arr = np.where(
            np.isfinite(f_vals) & (f_vals > 0.0),
            23.9 - 2.5 * np.log10(np.maximum(f_vals, 1e-30)),
            np.nan,
        )
    else:
        mag_raw = _extract_catalogue_column(catalogue, mag_col)
        if mag_raw is not None:
            mag_arr = np.asarray(mag_raw, dtype=np.float64).ravel()
        else:
            fallback_raw = _extract_catalogue_column(catalogue, "flux_ujy")
            if fallback_raw is None:
                raise ValueError(
                    f"Catalogue must contain `{mag_col}` or `flux_ujy_col`."
                )
            f_vals = np.asarray(fallback_raw, dtype=np.float64).ravel()
            mag_arr = np.where(
                np.isfinite(f_vals) & (f_vals > 0.0),
                23.9 - 2.5 * np.log10(np.maximum(f_vals, 1e-30)),
                np.nan,
            )

    if not (len(ra_arr) == len(dec_arr) == len(mag_arr)):
        raise ValueError(
            "Catalogue RA, Dec, and magnitude arrays must match in length."
        )

    n_total = len(ra_arr)
    keep = (
        np.isfinite(ra_arr)
        & np.isfinite(dec_arr)
        & np.isfinite(mag_arr)
        & (mag_arr <= float(mag_limit))
    )

    id_raw = _extract_catalogue_column(catalogue, id_col)
    if target_id is not None and id_raw is not None:
        tgt_str = str(target_id).strip()
        keep &= np.array([str(val).strip() != tgt_str for val in id_raw.ravel()])

    if (
        target_ra is not None
        and target_dec is not None
        and float(target_exclude_arcsec) > 0.0
        and np.any(keep)
    ):
        tgt_coord = SkyCoord(float(target_ra), float(target_dec), unit="deg")
        src_coords = SkyCoord(ra_arr[keep], dec_arr[keep], unit="deg")
        sep_arcsec = src_coords.separation(tgt_coord).arcsec
        keep_idx = np.flatnonzero(keep)
        keep[keep_idx[sep_arcsec <= float(target_exclude_arcsec)]] = False

    ny, nx = cutout.shape
    if not np.any(keep):
        empty = np.zeros((ny, nx), dtype=float_dtype)
        if in_place:
            cutout.contam = empty
            cutout.refresh_weights(fcontam=fcontam, bad_bits=bad_bits)
        return empty, {
            "n_total": n_total,
            "n_candidates": 0,
            "n_overlapping": 0,
            "n_refined": 0,
            "sources": [],
        }

    cand_indices = np.flatnonzero(keep)
    ra_c = ra_arr[cand_indices]
    dec_c = dec_arr[cand_indices]
    mag_c = mag_arr[cand_indices]

    fwhm_raw = _extract_catalogue_column(catalogue, fwhm_col)
    if fwhm_raw is not None:
        fwhm_all = np.asarray(fwhm_raw, dtype=np.float64).ravel()[cand_indices]
        fwhm_c = np.where(
            np.isfinite(fwhm_all) & (fwhm_all > 0.0),
            np.clip(fwhm_all, 0.15, 2.5),
            float(default_fwhm_arcsec),
        )
    else:
        fwhm_c = np.full(
            len(cand_indices), float(default_fwhm_arcsec), dtype=np.float64
        )

    eff_scales: dict[str, float] = {"1": 1.0, "0": 0.03, "2": 0.05}
    if order_scales is not None:
        for k, v in order_scales.items():
            eff_scales[_normalise_order(k)] = float(v)

    norm_orders = [
        _normalise_order(o)
        for o in orders
        if _normalise_order(o) in optical_model.order_coeffs
    ]
    if not norm_orders:
        raise ValueError("None of the requested contamination `orders` exist in model.")

    # Convert AB mag at ref_wave_angstrom to flat f_lambda in erg/s/cm^2/A
    c_ang_s = 2.99792458e18
    f_nu_c = 10.0 ** (-0.4 * (mag_c + 48.60))
    f_lam_c = f_nu_c * c_ang_s / (float(ref_wave_angstrom) ** 2)

    n_wavs = max(int(n_wavelengths), 64)
    edges = np.linspace(
        optical_model.wavelength_min, optical_model.wavelength_max, n_wavs + 1
    )
    wav_sub = 0.5 * (edges[:-1] + edges[1:])
    dlam_sub = edges[1:] - edges[:-1]
    wav_coarse = np.linspace(
        optical_model.wavelength_min, optical_model.wavelength_max, 16
    )

    if sensitivity is not None:
        sens_sub = sensitivity.response(
            cutout.sca, wav_sub, bin_width=dlam_sub
        ) * float(flux_unit)
    else:
        sens_sub = dlam_sub * float(flux_unit)

    margin = 15.0
    x_lo, x_hi = float(cutout.x0) - margin, float(cutout.x0 + nx) + margin
    y_lo, y_hi = float(cutout.y0) - margin, float(cutout.y0 + ny) + margin

    all_strips: list[NDArray[np.float64]] = []
    bright_strips: list[tuple[int, NDArray[np.float64], float, str]] = []
    source_records: list[dict[str, Any]] = []

    for ord_key in norm_orders:
        ord_scale = eff_scales.get(ord_key, 1.0)
        if ord_scale == 0.0:
            continue
        off = cutout.offset_for_order(ord_key)
        tx_k, ty_k = optical_model.trace_from_sky(
            cutout.pointing,
            cutout.sca,
            ra_c,
            dec_c,
            wav_coarse,
            order=ord_key,
            trace_offset=off,
            bounds_mode="mask",
        )
        in_box = (
            np.isfinite(tx_k)
            & np.isfinite(ty_k)
            & (tx_k >= x_lo)
            & (tx_k <= x_hi)
            & (ty_k >= y_lo)
            & (ty_k <= y_hi)
        )
        hit_local = np.flatnonzero(np.any(in_box, axis=1))
        if len(hit_local) == 0:
            continue

        tx_full, ty_full = optical_model.trace_from_sky(
            cutout.pointing,
            cutout.sca,
            ra_c[hit_local],
            dec_c[hit_local],
            wav_sub,
            order=ord_key,
            trace_offset=off,
            bounds_mode="mask",
        )

        for j_pos, loc_i in enumerate(hit_local):
            vals = f_lam_c[loc_i] * ord_scale * sens_sub
            raw_strip = _deposit_trace_bilinear_2d(
                tx_full[j_pos], ty_full[j_pos], vals, cutout.x0, cutout.y0, ny, nx
            )
            sigma_px = max(
                float(fwhm_c[loc_i]) / (2.35482 * optical_model.pixel_scale), 0.65
            )
            strip_2d = gaussian_filter(
                raw_strip, sigma=sigma_px, mode="constant", truncate=3.5
            )
            if not np.any(strip_2d > 0.0):
                continue

            strip_idx = len(all_strips)
            all_strips.append(strip_2d)
            cat_i = int(cand_indices[loc_i])
            src_id = (
                id_raw.ravel()[cat_i].item()
                if (id_raw is not None and hasattr(id_raw.ravel()[cat_i], "item"))
                else (id_raw.ravel()[cat_i] if id_raw is not None else cat_i)
            )
            source_records.append(
                {
                    "source_id": src_id,
                    "ra": float(ra_c[loc_i]),
                    "dec": float(dec_c[loc_i]),
                    "mag": float(mag_c[loc_i]),
                    "order": ord_key,
                    "fwhm_arcsec": float(fwhm_c[loc_i]),
                    "peak_dn_s": float(np.max(strip_2d)),
                }
            )
            if (
                refine_bright_mag is not None
                and ord_key == "1"
                and float(mag_c[loc_i]) <= float(refine_bright_mag)
            ):
                bright_strips.append(
                    (strip_idx, strip_2d, float(mag_c[loc_i]), ord_key)
                )

    n_refined = 0
    if refine_bright_mag is not None and bright_strips:
        refined_map, n_refined = _refine_bright_strips(
            cutout=cutout,
            bright_strips=bright_strips,
            optical_model=optical_model,
            orders=norm_orders,
            wav_sub=wav_sub,
            target_ra=target_ra,
            target_dec=target_dec,
            target_mask_half_width_px=float(target_mask_half_width_px),
            refine_poly_order=int(refine_poly_order),
        )
        for idx, new_strip in refined_map.items():
            all_strips[idx] = new_strip

    contam_acc = np.zeros((ny, nx), dtype=np.float64)
    for strip_2d in all_strips:
        contam_acc += strip_2d
    contam_2d = contam_acc.astype(float_dtype)

    if in_place:
        cutout.contam = contam_2d
        cutout.refresh_weights(fcontam=fcontam, bad_bits=bad_bits)

    info: dict[str, Any] = {
        "n_total": n_total,
        "n_candidates": len(cand_indices),
        "n_overlapping": len(source_records),
        "n_refined": n_refined,
        "sources": source_records,
    }
    return contam_2d, info


def _resolve_cutout_pointing(
    exp_name: str,
    index: int,
    pointing_map: Mapping[str, RomanPointing | Mapping[str, Any]] | None,
    l2_dir: Path | None,
) -> RomanPointing:
    """Resolve `RomanPointing` from an explicit map or L2/WCS ASDF files."""
    if pointing_map is not None:
        for key in (exp_name, Path(exp_name).name, Path(exp_name).stem, str(index)):
            if key in pointing_map:
                entry = pointing_map[key]
                return (
                    entry
                    if isinstance(entry, RomanPointing)
                    else RomanPointing.from_dict(entry)
                )

    if l2_dir is not None:
        base = Path(exp_name).name
        candidates = [
            l2_dir / base.replace("_cal.asdf", "_wcs.asdf"),
            l2_dir / base,
        ]
        for cand in candidates:
            if cand.is_file():
                return _extract_l2_pointing(cand)

    raise ValueError(
        f"Cannot resolve L2 pointing metadata for exposure {exp_name!r}. "
        "Supply `pointing_map` or `l2_dir` containing the L2 `_cal.asdf` / "
        "`_wcs.asdf` file."
    )


def cutouts_from_roman_wfi_grizli(
    fits_path: PathLike | str,
    *,
    pointing_map: Mapping[str, RomanPointing | Mapping[str, Any]] | None = None,
    l2_dir: PathLike | str | None = None,
    bad_bits: int = 0xFFFFFFFF,
    fcontam: float = 0.2,
    use_valid_mask: bool = False,
    use_contamination: bool = False,
) -> tuple[list[RomanRawCutout], float, float]:
    """
    Reconstruct raw rectangular SCA cutouts from a ``roman-wfi-grizli`` FITS file.

    Parameters
    ----------
    fits_path : PathLike or str
        Path to a FITS product written by ``roman-wfi-grizli`` containing
        ``SPECTRUM``, ``SCIENCE``, ``ERROR``, ``DETECTOR_X``, and
        ``DETECTOR_Y`` extensions.
    pointing_map : Mapping or None, optional
        Optional mapping from exposure name (or 0-based index string) to a
        `RomanPointing` or dictionary of L2 pointing metadata, by default
        ``None``.
    l2_dir : PathLike or str or None, optional
        Optional directory holding the original L2 ``_cal.asdf`` or
        ``_wcs.asdf`` files used to read pointing metadata lazily, by default
        ``None``.
    bad_bits : int, optional
        DQ bitmask passed to `RomanRawCutout.refresh_weights`, by default
        ``0xFFFFFFFF``.
    fcontam : float, optional
        Exponential contamination down-weighting factor, by default ``0.2``.
    use_valid_mask : bool, optional
        If ``True``, restrict ``support_mask`` to pixels marked non-zero in the
        ``VALID`` HDU (which in ``roman-wfi-grizli`` also drops columns that
        failed 1D sideband/profile cuts). By default ``False``.
    use_contamination : bool, optional
        If ``True``, import finite values from the ``CONTAMINATION`` HDU into
        ``cutout.contam`` (with non-finite entries zero-filled). By default
        ``False``.

    Returns
    -------
    cutouts : list of RomanRawCutout
        Reconstructed detector-native rectangular cutouts, one per exposure.
    ra : float
        Target Right Ascension from the primary FITS header (or ``0.0`` if
        absent).
    dec : float
        Target Declination from the primary FITS header (or ``0.0`` if
        absent).
    """
    from astropy.io import fits

    l2_root = Path(l2_dir) if l2_dir is not None else None
    cutouts: list[RomanRawCutout] = []

    with fits.open(Path(fits_path), lazy_load_hdus=False) as hdul:
        phdr = hdul[0].header
        ra = float(phdr.get("RA", 0.0))
        dec = float(phdr.get("DEC", 0.0))
        default_elem = phdr.get("DISPERSE", "G150")

        extvers = sorted(
            {int(hdu.header.get("EXTVER", 1)) for hdu in hdul if hdu.name == "SPECTRUM"}
        )
        if not extvers:
            raise ValueError(f"{fits_path} contains no 'SPECTRUM' extensions.")

        for idx, ver in enumerate(extvers):
            spec_hdu = hdul[("SPECTRUM", ver)]
            shdr = spec_hdu.header
            det_x = np.asarray(hdul[("DETECTOR_X", ver)].data, dtype=np.int64)
            det_y = np.asarray(hdul[("DETECTOR_Y", ver)].data, dtype=np.int64)
            sci_strip = np.asarray(hdul[("SCIENCE", ver)].data, dtype=float_dtype)
            err_strip = np.asarray(hdul[("ERROR", ver)].data, dtype=float_dtype)

            inside = (det_x >= 0) & (det_y >= 0)
            if not np.any(inside):
                raise ValueError(
                    f"Exposure EXTVER={ver} in {fits_path} has no non-negative "
                    "detector coordinates."
                )

            x0 = int(np.min(det_x[inside]))
            x1 = int(np.max(det_x[inside])) + 1
            y0 = int(np.min(det_y[inside]))
            y1 = int(np.max(det_y[inside])) + 1
            ny, nx = y1 - y0, x1 - x0

            sci = np.full((ny, nx), np.nan, dtype=float_dtype)
            err = np.full((ny, nx), np.nan, dtype=float_dtype)
            dq = np.zeros((ny, nx), dtype=np.int64)
            contam = np.zeros((ny, nx), dtype=float_dtype)
            support = np.zeros((ny, nx), dtype=bool)

            iy = det_y[inside] - y0
            ix = det_x[inside] - x0
            sci[iy, ix] = sci_strip[inside]
            err[iy, ix] = err_strip[inside]

            if use_valid_mask and ("VALID", ver) in hdul:
                val_strip = np.asarray(hdul[("VALID", ver)].data, dtype=bool)
                support[iy, ix] = val_strip[inside]
            else:
                support[iy, ix] = True

            if use_contamination and ("CONTAMINATION", ver) in hdul:
                con_strip = np.asarray(
                    hdul[("CONTAMINATION", ver)].data, dtype=float_dtype
                )
                con_vals = con_strip[inside]
                contam[iy, ix] = np.where(np.isfinite(con_vals), con_vals, 0.0)

            exp_name = str(shdr.get("EXPOSURE", f"exposure_{ver:03d}"))
            pointing = _resolve_cutout_pointing(exp_name, idx, pointing_map, l2_root)
            sca = _normalise_sca(shdr.get("DETECTOR", 1))
            element = _normalise_element(shdr.get("DISPERSE", default_elem))
            trace_offset = (
                float(shdr.get("TRACE_DX", 0.0)),
                float(shdr.get("TRACE_DY", 0.0)),
            )
            roll_pa = float(shdr.get("PA_APER", 0.0))

            cutout = RomanRawCutout(
                sci=sci,
                err=err,
                dq=dq,
                contam=contam,
                sca=sca,
                element=element,
                window=(y0, x0, ny, nx),
                pointing=pointing,
                trace_offset=trace_offset,
                roll_pa=roll_pa,
                exposure_name=exp_name,
                support_mask=support,
            )
            cutout.refresh_weights(fcontam=fcontam, bad_bits=bad_bits)
            cutouts.append(cutout)

    return cutouts, ra, dec


def write_roman_cutout_group(group: h5py.Group, cutout: RomanRawCutout) -> None:
    """
    Serialise a `RomanRawCutout` into an HDF5 group.

    Parameters
    ----------
    group : h5py.Group
        Target HDF5 group populated with cutout datasets and attributes.
    cutout : RomanRawCutout
        Cutout instance to serialise.
    """
    group.attrs["sca"] = int(cutout.sca)
    group.attrs["element"] = cutout.element
    group.attrs["window"] = np.asarray(cutout.window, dtype=np.int64)
    group.attrs["trace_offset"] = np.asarray(cutout.trace_offset, dtype=np.float64)
    group.attrs["order_offsets_json"] = dumps_numpy_json(cutout.order_offsets)
    group.attrs["roll_pa"] = float(cutout.roll_pa)
    group.attrs["exposure_name"] = cutout.exposure_name
    group.attrs["background"] = float(cutout.background)
    group.attrs["pointing_json"] = dumps_numpy_json(cutout.pointing.to_dict())

    group.create_dataset("sci", data=cutout.sci, compression="gzip")
    group.create_dataset("err", data=cutout.err, compression="gzip")
    group.create_dataset("dq", data=cutout.dq, compression="gzip")
    group.create_dataset("contam", data=cutout.contam, compression="gzip")
    if cutout.support_mask is not None:
        group.create_dataset(
            "support_mask",
            data=cutout.support_mask.astype(np.uint8),
            compression="gzip",
        )


def read_roman_cutout_group(
    group: h5py.Group,
    *,
    fcontam: float = 0.2,
    bad_bits: int = 0xFFFFFFFF,
) -> RomanRawCutout:
    """
    Reconstruct a `RomanRawCutout` from an HDF5 group.

    Parameters
    ----------
    group : h5py.Group
        HDF5 group written by `write_roman_cutout_group`.
    fcontam : float, optional
        Contamination down-weighting factor, by default ``0.2``.
    bad_bits : int, optional
        Data-quality bitmask rejected from ``fit_mask``, by default
        ``0xFFFFFFFF``.

    Returns
    -------
    RomanRawCutout
        Reconstructed cutout instance.
    """
    pointing = RomanPointing.from_dict(loads_numpy_json(group.attrs["pointing_json"]))
    order_offsets = loads_numpy_json(group.attrs.get("order_offsets_json", "{}"))
    window = tuple(int(v) for v in group.attrs["window"])
    trace_offset = tuple(float(v) for v in group.attrs["trace_offset"])
    support_mask = (
        group["support_mask"][:].astype(bool) if "support_mask" in group else None
    )

    cutout = RomanRawCutout(
        sci=group["sci"][:],
        err=group["err"][:],
        dq=group["dq"][:],
        contam=group["contam"][:],
        sca=int(group.attrs["sca"]),
        element=str(group.attrs["element"]),
        window=window,  # type: ignore[arg-type]
        pointing=pointing,
        trace_offset=(trace_offset[0], trace_offset[1]),
        order_offsets=order_offsets,
        roll_pa=float(group.attrs.get("roll_pa", 0.0)),
        exposure_name=str(group.attrs.get("exposure_name", "")),
        support_mask=support_mask,
        background=float(group.attrs.get("background", 0.0)),
    )
    cutout.refresh_weights(fcontam=fcontam, bad_bits=bad_bits)
    return cutout


def save_roman_cutouts(
    path: PathLike | str,
    cutouts: Sequence[RomanRawCutout],
    ra: float,
    dec: float,
    *,
    direct_sci: NDArray[np.floating] | None = None,
    direct_wcs: WCS | None = None,
    direct_seg: NDArray[np.integer] | None = None,
    optical_model: RomanOpticalModel | None = None,
    sensitivity: RomanSensitivity | None = None,
    overwrite: bool = True,
) -> Path:
    """
    Save a bundle of Roman raw cutouts and optional references to HDF5.

    Parameters
    ----------
    path : PathLike or str
        Destination HDF5 archive path.
    cutouts : sequence of RomanRawCutout
        Cutouts to store in the archive.
    ra : float
        Target ICRS Right Ascension in degrees.
    dec : float
        Target ICRS Declination in degrees.
    direct_sci : ndarray of float or None, optional
        Optional reference direct-image stamp, by default ``None``.
    direct_wcs : WCS or None, optional
        Optional celestial WCS matching ``direct_sci``, by default ``None``.
    direct_seg : ndarray of int or None, optional
        Optional reference segmentation map matching ``direct_wcs``, by
        default ``None``.
    optical_model : RomanOpticalModel or None, optional
        Optional optical model embedded in the archive, by default ``None``.
    sensitivity : RomanSensitivity or None, optional
        Optional sensitivity table embedded in the archive, by default ``None``.
    overwrite : bool, optional
        If ``False`` and ``path`` exists, raise `FileExistsError`. By default
        ``True``.

    Returns
    -------
    Path
        Written HDF5 archive path.
    """
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Roman cutout archive already exists: {out_path}")

    with atomic_write_path(out_path) as tmp_out:
        with h5py.File(tmp_out, "w") as f:
            f.attrs["ra"] = float(ra)
            f.attrs["dec"] = float(dec)
            f.attrs["n_cutouts"] = len(cutouts)

            grp_cut = f.create_group("cutouts")
            for idx, cutout in enumerate(cutouts):
                write_roman_cutout_group(grp_cut.create_group(f"{idx:04d}"), cutout)

            if direct_sci is not None:
                f.create_dataset(
                    "direct_sci",
                    data=np.asarray(direct_sci, dtype=float_dtype),
                    compression="gzip",
                )
            if direct_wcs is not None:
                f.attrs["direct_wcs_header"] = direct_wcs.to_header().tostring()
            if direct_seg is not None:
                seg_arr = np.asarray(direct_seg)
                if not np.issubdtype(seg_arr.dtype, np.integer):
                    seg_arr = seg_arr.astype(np.int64)
                f.create_dataset(
                    "direct_seg",
                    data=seg_arr,
                    compression="gzip",
                )
            if optical_model is not None:
                f.attrs["optical_model_json"] = dumps_numpy_json(
                    optical_model.to_dict()
                )
            if sensitivity is not None:
                f.attrs["sensitivity_json"] = dumps_numpy_json(sensitivity.to_dict())

    return out_path


def load_roman_cutouts(
    path: PathLike | str,
    *,
    fcontam: float = 0.2,
    bad_bits: int = 0xFFFFFFFF,
) -> dict[str, Any]:
    """
    Load a Roman raw cutout archive written by `save_roman_cutouts`.

    Parameters
    ----------
    path : PathLike or str
        Path to the HDF5 archive.
    fcontam : float, optional
        Contamination down-weighting factor, by default ``0.2``.
    bad_bits : int, optional
        Data-quality bitmask rejected from ``fit_mask``, by default
        ``0xFFFFFFFF``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``cutouts``, ``ra``, ``dec``, and optional
        ``direct_sci``, ``direct_wcs``, ``direct_seg``, ``optical_model``, and
        ``sensitivity`` entries.
    """
    from astropy.io import fits

    with h5py.File(Path(path), "r") as f:
        ra = float(f.attrs["ra"])
        dec = float(f.attrs["dec"])
        grp_cut = f["cutouts"]
        cutouts = [
            read_roman_cutout_group(grp_cut[k], fcontam=fcontam, bad_bits=bad_bits)
            for k in sorted(grp_cut.keys())
        ]

        direct_sci = f["direct_sci"][:] if "direct_sci" in f else None
        direct_seg = f["direct_seg"][:] if "direct_seg" in f else None
        direct_wcs = (
            WCS(fits.Header.fromstring(f.attrs["direct_wcs_header"]))
            if "direct_wcs_header" in f.attrs
            else None
        )
        optical_model = (
            RomanOpticalModel.from_dict(loads_numpy_json(f.attrs["optical_model_json"]))
            if "optical_model_json" in f.attrs
            else None
        )
        sensitivity = (
            RomanSensitivity.from_dict(loads_numpy_json(f.attrs["sensitivity_json"]))
            if "sensitivity_json" in f.attrs
            else None
        )

    return {
        "cutouts": cutouts,
        "ra": ra,
        "dec": dec,
        "direct_sci": direct_sci,
        "direct_wcs": direct_wcs,
        "direct_seg": direct_seg,
        "optical_model": optical_model,
        "sensitivity": sensitivity,
    }
