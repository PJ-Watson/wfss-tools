"""
Backend-agnostic Stage 3 AGN composite template sampler.

Wraps any `~wfss_tools.samplers.base.TemplateSampler` (such as
`~wfss_tools.samplers.bagpipes.BagpipesTemplateSampler`,
`~wfss_tools.samplers.grizli.GrizliTemplateSampler`, or a future
CIGALE-based sampler) and appends broad-line emission and power-law
continuum templates on designated nuclear spatial regions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import h5py
import numpy as np
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf

from wfss_tools.config import (
    ConfigSection,
    validate_bool,
    validate_int,
    validate_number,
    validate_str,
)
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.lines import (
    CANONICAL_LINES,
    LineSpec,
    _strip_broad_qualifier,
    resolve_line,
)
from wfss_tools.utils import float_dtype

__all__ = [
    "AGN_BROAD_LINE_WAVES",
    "AGNSamplerConfig",
    "AGNTemplateSampler",
    "select_nuclear_regions",
]

# Speed of light in km/s and rest-frame Lyman-limit wavelength in Angstroms.
_C_KMS: float = 299792.458
_LYMAN_LIMIT_A: float = 911.75

# Default canonical line keys included in AGN_BROAD_LINE_WAVES.
_DEFAULT_AGN_BROAD_KEYS: tuple[str, ...] = (
    "Lya",
    "CIV-1549",
    "CIII",
    "MgII",
    "Hd",
    "Hg",
    "Hb",
    "Ha",
    "HeI-10830",
    "PaD",
    "PaG",
    "PaB",
    "PaA",
)

# Vacuum rest-frame wavelengths (Angstroms) for common broad AGN lines,
# derived from `~wfss_tools.samplers.lines.CANONICAL_LINES`.
AGN_BROAD_LINE_WAVES: dict[str, float] = {
    key: CANONICAL_LINES[key].wave for key in _DEFAULT_AGN_BROAD_KEYS
}


# -------------------------------------------------------------------------
# Template synthesis and validation helpers
# -------------------------------------------------------------------------


def _validate_sequence(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = True,
) -> Sequence[Any]:
    """
    Validate that a configuration value is a non-string sequence.

    Parameters
    ----------
    value : Any
        Candidate value to validate.
    field_name : str
        Dotted configuration key name included in error messages.
    allow_empty : bool, optional
        If ``False``, raise `ValueError` when the sequence is empty.
        By default ``True``.

    Returns
    -------
    Sequence of Any
        The validated sequence unchanged.

    Raises
    ------
    ValueError
        If ``value`` is a ``str``/``bytes`` or not a `Sequence`, or if it
        is empty when ``allow_empty=False``.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"`{field_name}` must be a sequence.")
    if not allow_empty and len(value) == 0:
        raise ValueError(f"`{field_name}` cannot be empty when specified.")
    return value


def _resolve_broad_line_spec(
    spec: str | Mapping[str, Any],
    field_name: str,
) -> tuple[str, float]:
    """
    Resolve a broad-line specification into ``(canonical_name, rest_wave_A)``.

    String entries are validated via
    `~wfss_tools.samplers.lines.resolve_line` (with any trailing
    ``"_broad"`` qualifier stripped so template tags stay uniform). Mapping
    entries must supply positive ``"wave"`` and non-empty ``"name"`` keys.

    Parameters
    ----------
    spec : str or Mapping of str to Any
        Canonical emission-line name (or supported alias), or a custom
        mapping containing ``"name"`` and ``"wave"`` (rest-frame vacuum
        Angstroms).
    field_name : str
        Dotted configuration or argument name used in error messages.

    Returns
    -------
    name : str
        Canonical or custom emission-line label without broad qualifiers.
    rest_wave : float
        Rest-frame vacuum wavelength in Angstroms.

    Raises
    ------
    ValueError
        If a string entry is unrecognised, if a mapping lacks required keys
        or contains invalid values, or if ``spec`` is neither a ``str`` nor
        a `Mapping`.
    """
    if isinstance(spec, str):
        try:
            parsed = resolve_line(spec)
        except ValueError as exc:
            known = ", ".join(sorted(AGN_BROAD_LINE_WAVES))
            raise ValueError(
                f"Unknown broad line {spec!r} in `{field_name}`. "
                f"Use a canonical line name (e.g. {known}) or pass a "
                "mapping with 'name' and 'wave'."
            ) from exc
        # Strip any accidental "_broad" suffix so template tags stay clean
        canon_name = parsed.name[:-6] if parsed.is_broad else parsed.name
        return canon_name, float(parsed.wave)

    if isinstance(spec, Mapping):
        if "name" not in spec or "wave" not in spec:
            raise ValueError(
                f"Mapping entry in `{field_name}` must contain 'name' and 'wave' keys."
            )
        name = validate_str(spec["name"], f"{field_name}.name", allow_empty=False)
        wave = validate_number(
            spec["wave"],
            f"{field_name}.wave",
            strictly_positive=True,
            as_float=True,
        )
        return name, float(wave)

    raise ValueError(
        f"Each entry in `{field_name}` must be a string or mapping, "
        f"got {type(spec).__name__}."
    )


def _wavelength_bin_edges(
    wavs: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute left and right bin edges for a 1D wavelength grid.

    Interior edges are placed at midpoints between adjacent samples, and
    outer edges are mirrored symmetrically from the nearest interior
    midpoint.

    Parameters
    ----------
    wavs : ndarray of float64, shape (n_wavs,)
        Strictly increasing, finite 1D wavelength centres in Angstroms.

    Returns
    -------
    w_lo : ndarray of float64, shape (n_wavs,)
        Lower bin edges in Angstroms.
    w_hi : ndarray of float64, shape (n_wavs,)
        Upper bin edges in Angstroms.

    Raises
    ------
    ValueError
        If ``wavs`` is not 1D, has fewer than two points, contains
        non-finite values, or is not strictly increasing.
    """
    if wavs.ndim != 1 or wavs.size < 2:
        raise ValueError("`spec_wavs` must be a 1D array with at least 2 points.")
    if not np.all(np.isfinite(wavs)) or not np.all(np.diff(wavs) > 0.0):
        raise ValueError("`spec_wavs` must be finite and strictly increasing.")
    mids = 0.5 * (wavs[:-1] + wavs[1:])
    lo = np.empty_like(wavs)
    hi = np.empty_like(wavs)
    lo[0] = wavs[0] - (mids[0] - wavs[0])
    lo[1:] = mids
    hi[:-1] = mids
    hi[-1] = wavs[-1] + (wavs[-1] - mids[-1])
    return lo, hi


def _broad_gaussian_template(
    spec_wavs: NDArray[np.float64],
    w_lo: NDArray[np.float64],
    w_hi: NDArray[np.float64],
    rest_wave: float,
    redshift: float,
    sigma_kms: float,
) -> NDArray[np.float64]:
    """
    Synthesise a Gaussian emission-line template normalised to unit flux.

    Integrates the Gaussian profile analytically across each wavelength bin
    using `scipy.special.erf` so total integrated flux is preserved even on
    coarse grids. Bins beyond :math:`\\pm 6\\sigma` from the observed line
    centre are zeroed.

    Parameters
    ----------
    spec_wavs : ndarray of float64, shape (n_wavs,)
        Observed-frame wavelength bin centres in Angstroms.
    w_lo : ndarray of float64, shape (n_wavs,)
        Lower bin edges in Angstroms.
    w_hi : ndarray of float64, shape (n_wavs,)
        Upper bin edges in Angstroms.
    rest_wave : float
        Rest-frame vacuum wavelength of the line in Angstroms.
    redshift : float
        Systemic redshift shifting the line to the observed frame.
    sigma_kms : float
        Gaussian velocity dispersion in km/s.

    Returns
    -------
    ndarray of float64, shape (n_wavs,)
        Flux-density template normalised so
        ``sum(template * (w_hi - w_lo))`` equals ``1.0`` when the line lies
        within the wavelength grid (or all zeros if ``sigma_kms <= 0`` or
        the support falls outside the grid).
    """
    obs_wave = float(rest_wave) * (1.0 + float(redshift))
    sigma_aa = obs_wave * (float(sigma_kms) / _C_KMS)
    if sigma_aa <= 0.0:
        return np.zeros_like(spec_wavs)
    if obs_wave + 6.0 * sigma_aa < w_lo[0] or obs_wave - 6.0 * sigma_aa > w_hi[-1]:
        return np.zeros_like(spec_wavs)

    inv_s = 1.0 / (np.sqrt(2.0) * sigma_aa)
    flux_bin = 0.5 * (erf((w_hi - obs_wave) * inv_s) - erf((w_lo - obs_wave) * inv_s))
    in_support = np.abs(spec_wavs - obs_wave) <= 6.0 * sigma_aa
    flux_bin = np.where(in_support & (flux_bin > 0.0), flux_bin, 0.0)
    dlam = w_hi - w_lo
    return flux_bin / dlam


def _broken_powerlaw_template(
    spec_wavs: NDArray[np.float64],
    alpha_lam: float,
    beta_lam: float,
    redshift: float,
    break_wave_rest: float = 5000.0,
    apply_lyman_cutoff: bool = True,
) -> NDArray[np.float64]:
    """
    Synthesise a continuous, median-normalised (broken) power-law continuum.

    Evaluates
    :math:`f_\\lambda \\propto (\\lambda / \\lambda_\\mathrm{b})^\\alpha`
    blueward of
    :math:`\\lambda_\\mathrm{b} = \\text{break\\_wave\\_rest}(1+z)`
    and :math:`(\\lambda / \\lambda_\\mathrm{b})^\\beta` redward of it.
    When ``alpha_lam == beta_lam``, this reduces to a single power law,
    with a pivot point at ``break_wave_rest``.

    Parameters
    ----------
    spec_wavs : ndarray of float64, shape (n_wavs,)
        Observed-frame wavelength grid in Angstroms.
    alpha_lam : float
        Power-law slope blueward of ``break_wave_rest`` (or the single
        slope when ``alpha_lam == beta_lam``).
    beta_lam : float
        Power-law slope redward of ``break_wave_rest``.
    redshift : float
        Systemic redshift shifting ``break_wave_rest`` and the Lyman limit
        to the observed frame.
    break_wave_rest : float, optional
        Rest-frame break (or pivot) wavelength in Angstroms, by default
        ``5000.0``.
    apply_lyman_cutoff : bool, optional
        If ``True`` (default), zero template flux shortward of rest-frame
        ``911.75`` Angstroms.

    Returns
    -------
    ndarray of float64, shape (n_wavs,)
        Continuum template divided by the median of its strictly positive
        samples (or all zeros if no positive finite samples remain).
    """
    wav_break = float(break_wave_rest) * (1.0 + float(redshift))
    ratio = spec_wavs / wav_break
    alpha_f = float(alpha_lam)
    beta_f = float(beta_lam)
    if alpha_f == beta_f:
        pl = ratio**beta_f
    else:
        pl = np.where(spec_wavs < wav_break, ratio**alpha_f, ratio**beta_f)
    if apply_lyman_cutoff:
        lyman_obs = _LYMAN_LIMIT_A * (1.0 + float(redshift))
        pl = np.where(spec_wavs >= lyman_obs, pl, 0.0)
    pos = pl > 0.0
    if not np.any(pos):
        return np.zeros_like(spec_wavs)
    norm = float(np.median(pl[pos]))
    if not np.isfinite(norm) or norm <= 0.0:
        return np.zeros_like(spec_wavs)
    return pl / norm


# -------------------------------------------------------------------------
# Configuration and nuclear region selection
# -------------------------------------------------------------------------


@dataclass
class AGNSamplerConfig(ConfigSection):
    """
    Plugin-specific configuration schema for ``[sampler.agn]``.

    Attributes
    ----------
    enabled : bool
        If ``True``, wrap the active Stage 3 `TemplateSampler` with
        `AGNTemplateSampler` inside
        `~wfss_tools.workflow.MultiRegionManager`.
    nuclear_radius_arcsec : float
        Aperture radius in arcseconds around ``(ra, dec)`` used to select
        nuclear ``SEG_MAP`` bins when ``region_ids`` is ``None``.
    region_ids : list of int or None
        Optional explicit ``SEG_MAP`` bin IDs receiving AGN templates,
        overriding ``nuclear_radius_arcsec``.
    broad_lines : list of str or dict
        Rest-frame broad emission lines to include. Entries may be keys in
        `AGN_BROAD_LINE_WAVES` or mappings with ``"name"`` and ``"wave"``
        (rest-frame vacuum Angstroms).
    broad_sigmas_kms : list of float
        Gaussian velocity-dispersion ladder (in km/s) evaluated for each
        broad line.
    powerlaw_slopes : list of float
        Power-law continuum slopes ``beta``
        (:math:`f_\\lambda \\propto \\lambda^\\beta`).
    broken_powerlaw_pairs : list of list of float
        Optional ``[alpha_lam, beta_lam]`` broken power-law slope pairs
        breaking continuously at ``break_wave_rest``.
    break_wave_rest : float
        Rest-frame break wavelength in Angstroms for
        ``broken_powerlaw_pairs``, by default ``5000.0``.
    apply_lyman_cutoff : bool
        If ``True`` (default), zero AGN continuum flux below rest-frame
        ``911.75`` Angstroms.
    include_in_emline : bool
        If ``False`` (default), narrow line requests in
        ``gen_emline_spectra`` exclude broad AGN slots so 2D line maps
        isolate host narrow emission.
    include_in_all_nebular : bool
        If ``True`` (default), ``gen_emline_spectra(emline=None)`` includes
        broad AGN line slots in the total nebular stack (while keeping AGN
        power-law continuum in the continuum component).
    """

    enabled: bool = False
    nuclear_radius_arcsec: float = 0.25
    region_ids: list[int] | None = None
    broad_lines: list[str | dict[str, Any]] = field(
        default_factory=lambda: ["Ha", "Hb"]
    )
    broad_sigmas_kms: list[float] = field(
        default_factory=lambda: [500.0, 1000.0, 2000.0, 3500.0]
    )
    powerlaw_slopes: list[float] = field(default_factory=lambda: [-2.0, -1.0, 0.0])
    broken_powerlaw_pairs: list[list[float]] = field(default_factory=list)
    break_wave_rest: float = 5000.0
    apply_lyman_cutoff: bool = True
    include_in_emline: bool = False
    include_in_all_nebular: bool = True

    def __post_init__(self) -> None:
        self.enabled = validate_bool(self.enabled, "sampler.agn.enabled")
        self.nuclear_radius_arcsec = validate_number(
            self.nuclear_radius_arcsec,
            "sampler.agn.nuclear_radius_arcsec",
            min_value=0.0,
            as_float=True,
        )
        if self.region_ids is not None:
            raw_ids = _validate_sequence(
                self.region_ids, "sampler.agn.region_ids", allow_empty=False
            )
            self.region_ids = [
                validate_int(rid, "sampler.agn.region_ids[]", min_value=1)
                for rid in raw_ids
            ]

        raw_lines = _validate_sequence(self.broad_lines, "sampler.agn.broad_lines")
        validated_lines: list[str | dict[str, Any]] = []
        for entry in raw_lines:
            name, wave = _resolve_broad_line_spec(entry, "sampler.agn.broad_lines")
            validated_lines.append(
                name if isinstance(entry, str) else {"name": name, "wave": wave}
            )
        self.broad_lines = validated_lines

        raw_sigmas = _validate_sequence(
            self.broad_sigmas_kms, "sampler.agn.broad_sigmas_kms"
        )
        self.broad_sigmas_kms = [
            validate_number(
                val,
                "sampler.agn.broad_sigmas_kms[]",
                strictly_positive=True,
                as_float=True,
            )
            for val in raw_sigmas
        ]

        raw_slopes = _validate_sequence(
            self.powerlaw_slopes, "sampler.agn.powerlaw_slopes"
        )
        self.powerlaw_slopes = [
            validate_number(val, "sampler.agn.powerlaw_slopes[]", as_float=True)
            for val in raw_slopes
        ]

        raw_pairs = _validate_sequence(
            self.broken_powerlaw_pairs, "sampler.agn.broken_powerlaw_pairs"
        )
        validated_pairs: list[list[float]] = []
        for pair in raw_pairs:
            seq = _validate_sequence(pair, "sampler.agn.broken_powerlaw_pairs[]")
            if len(seq) != 2:
                raise ValueError(
                    "Each entry in `sampler.agn.broken_powerlaw_pairs` must have "
                    f"length 2, got {len(seq)}."
                )
            alpha_v = validate_number(
                seq[0], "sampler.agn.broken_powerlaw_pairs[][0]", as_float=True
            )
            beta_v = validate_number(
                seq[1], "sampler.agn.broken_powerlaw_pairs[][1]", as_float=True
            )
            validated_pairs.append([alpha_v, beta_v])
        self.broken_powerlaw_pairs = validated_pairs

        self.break_wave_rest = validate_number(
            self.break_wave_rest,
            "sampler.agn.break_wave_rest",
            strictly_positive=True,
            as_float=True,
        )
        self.apply_lyman_cutoff = validate_bool(
            self.apply_lyman_cutoff, "sampler.agn.apply_lyman_cutoff"
        )
        self.include_in_emline = validate_bool(
            self.include_in_emline, "sampler.agn.include_in_emline"
        )
        self.include_in_all_nebular = validate_bool(
            self.include_in_all_nebular,
            "sampler.agn.include_in_all_nebular",
        )

        n_templates = (
            len(self.powerlaw_slopes)
            + len(self.broken_powerlaw_pairs)
            + len(self.broad_lines) * len(self.broad_sigmas_kms)
        )
        if self.enabled and n_templates == 0:
            raise ValueError(
                "`sampler.agn` is enabled but produces zero AGN templates. "
                "Specify at least one continuum slope or broad-line + sigma pair."
            )


def select_nuclear_regions(
    seg_map: NDArray[np.integer],
    seg_wcs: WCS,
    region_ids: Sequence[int] | NDArray[np.integer],
    ra: float,
    dec: float,
    *,
    radius_arcsec: float = 0.25,
    explicit_region_ids: Sequence[int] | None = None,
) -> NDArray[np.intp]:
    """
    Identify 0-based region indices corresponding to the galaxy nucleus.

    Parameters
    ----------
    seg_map : ndarray of int, shape (ny, nx)
        2D binned segmentation map (``SEG_MAP`` from Stage 1).
    seg_wcs : ~astropy.wcs.WCS
        Celestial WCS aligned with ``seg_map``.
    region_ids : sequence of int
        Ordered spatial bin IDs matching axis 0 of the template sampler.
    ra : float
        Target nuclear Right Ascension in degrees.
    dec : float
        Target nuclear Declination in degrees.
    radius_arcsec : float, optional
        Aperture radius in arcseconds around ``(ra, dec)`` within which all
        overlapping positive ``seg_map`` bins are selected. Ignored when
        ``explicit_region_ids`` is provided. By default ``0.25``.
    explicit_region_ids : sequence of int or None, optional
        Optional explicit bin IDs (values present in ``region_ids``) to
        assign as nuclear regions, by default ``None``.

    Returns
    -------
    ndarray of intp
        Sorted, unique 0-based indices into ``region_ids``.

    Raises
    ------
    ValueError
        If an explicit region ID is not found in ``region_ids``, if no
        positive regions exist in ``seg_map``, or if ``(ra, dec)`` projects
        to non-finite coordinates.
    """
    reg_id_arr = np.asarray(region_ids, dtype=np.int64).ravel()
    if reg_id_arr.size == 0:
        raise ValueError("`region_ids` must be non-empty.")
    id_to_idx = {int(rid): idx for idx, rid in enumerate(reg_id_arr)}

    if explicit_region_ids is not None:
        idxs: list[int] = []
        for rid in explicit_region_ids:
            rid_i = int(rid)
            if rid_i not in id_to_idx:
                raise ValueError(
                    f"Explicit nuclear region ID {rid_i} not found in `region_ids`."
                )
            idxs.append(id_to_idx[rid_i])
        if not idxs:
            raise ValueError("`explicit_region_ids` must be non-empty when given.")
        return np.asarray(sorted(set(idxs)), dtype=np.intp)

    seg_arr = np.asarray(seg_map)
    if seg_arr.ndim != 2:
        raise ValueError(f"`seg_map` must be 2D, got shape {seg_arr.shape}.")

    cx_raw, cy_raw = seg_wcs.world_to_pixel_values(float(ra), float(dec))
    cx = float(cx_raw)
    cy = float(cy_raw)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        raise ValueError(
            f"Target coordinates ({ra}, {dec}) did not project onto `seg_wcs`."
        )

    pixscale = float(np.mean(proj_plane_pixel_scales(seg_wcs))) * 3600.0
    yy, xx = np.indices(seg_arr.shape, dtype=np.float64)
    dist_arcsec = np.hypot(xx - cx, yy - cy) * pixscale

    valid_mask = np.isin(seg_arr, reg_id_arr)
    if not np.any(valid_mask):
        raise ValueError("No pixels in `seg_map` match any entry in `region_ids`.")

    in_ap = valid_mask & (dist_arcsec <= max(float(radius_arcsec), 0.0))
    if np.any(in_ap):
        matched_ids = np.unique(seg_arr[in_ap])
    else:
        valid_y, valid_x = np.nonzero(valid_mask)
        nearest = int(np.argmin(dist_arcsec[valid_y, valid_x]))
        matched_ids = np.array(
            [int(seg_arr[valid_y[nearest], valid_x[nearest]])], dtype=np.int64
        )

    matched_idxs = sorted({id_to_idx[int(rid)] for rid in matched_ids})
    return np.asarray(matched_idxs, dtype=np.intp)


# -------------------------------------------------------------------------
# Composite AGN template sampler
# -------------------------------------------------------------------------


class AGNTemplateSampler(TemplateSampler):
    """
    Composable `TemplateSampler` wrapper adding nuclear AGN templates.

    Wraps any underlying `TemplateSampler` (`BagpipesTemplateSampler`,
    `GrizliTemplateSampler`, or a custom/CIGALE sampler) and appends a
    fixed linear basis of power-law continuua and broad Gaussian emission
    lines onto the designated nuclear region(s). Non-nuclear regions
    receive zeros in the AGN slots so
    `~wfss_tools.fitting.multiregion.deduplicate_region_spectra`
    automatically excludes them from NNLS fitting without any extra
    computation.

    Parameters
    ----------
    base_sampler : TemplateSampler
        Underlying host-galaxy template sampler to wrap.
    redshift : float
        Systemic galaxy redshift used to place redshifted AGN broad lines
        and continuum breaks on ``spec_wavs``.
    agn_region_idxs : sequence of int
        0-based indices into axis 0 (``0 .. base_sampler.n_regions - 1``)
        identifying the nuclear spatial bin(s) that receive AGN templates.
    spec_wavs : ndarray of float or None, optional
        Observed-frame wavelength grid in Angstroms. Defaults to
        ``base_sampler.spec_wavs``.
    broad_lines : sequence of str or Mapping, optional
        Broad emission lines to include (keys in `AGN_BROAD_LINE_WAVES` or
        ``{"name": ..., "wave": ...}`` mappings), by default
        ``("Ha", "Hb")``.
    broad_sigmas_kms : sequence of float, optional
        Gaussian velocity-dispersion ladder in km/s for each broad line, by
        default ``(500.0, 1000.0, 2000.0, 3500.0)``.
    powerlaw_slopes : sequence of float, optional
        Power-law continuum slopes ``beta``
        (:math:`f_\\lambda \\propto \\lambda^\\beta`), by default
        ``(-2.0, -1.0, 0.0)``.
    broken_powerlaw_pairs : sequence of tuple of float, optional
        Optional ``(alpha_lam, beta_lam)`` broken power-law pairs breaking
        at ``break_wave_rest``, by default ``()``.
    break_wave_rest : float, optional
        Rest-frame break wavelength in Angstroms for
        ``broken_powerlaw_pairs``, by default ``5000.0``.
    pivot_wave_rest : float, optional
        Rest-frame pivot wavelength in Angstroms for simple power laws, by
        default ``5100.0``.
    apply_lyman_cutoff : bool, optional
        Zero continuum templates shortward of rest-frame ``911.75``
        Angstroms, by default ``True``.
    include_in_emline : bool, optional
        If ``False`` (default), narrow line requests in
        `gen_emline_spectra` exclude broad AGN slots so 2D line maps
        isolate narrow host emission.
    include_in_all_nebular : bool, optional
        If ``True`` (default), ``gen_emline_spectra(emline=None)`` includes
        broad AGN lines in the nebular stack while keeping AGN power-law
        continuua in the continuum stack.
    """

    sampler_type: str = "agn"
    config_cls: type[ConfigSection] = AGNSamplerConfig

    # ---------------------------------------------------------------------
    # Construction and properties
    # ---------------------------------------------------------------------

    def __init__(
        self,
        base_sampler: TemplateSampler,
        redshift: float,
        agn_region_idxs: Sequence[int] | NDArray[np.integer],
        *,
        spec_wavs: NDArray[np.floating] | None = None,
        broad_lines: Sequence[str | Mapping[str, Any]] = ("Ha", "Hb"),
        broad_sigmas_kms: Sequence[float] = (500.0, 1000.0, 2000.0, 3500.0),
        powerlaw_slopes: Sequence[float] = (-2.0, -1.0, 0.0),
        broken_powerlaw_pairs: Sequence[Sequence[float]] = (),
        break_wave_rest: float = 5000.0,
        pivot_wave_rest: float = 5100.0,
        apply_lyman_cutoff: bool = True,
        include_in_emline: bool = False,
        include_in_all_nebular: bool = True,
    ) -> None:
        """Initialise the composite AGN template sampler."""
        if not isinstance(base_sampler, TemplateSampler):
            raise TypeError(
                "`base_sampler` must be a `TemplateSampler` instance, "
                f"got {type(base_sampler).__name__}."
            )
        super().__init__(
            n_regions=int(base_sampler.n_regions),
            seed=int(getattr(base_sampler, "seed", 2744)),
        )
        self.base_sampler: TemplateSampler = base_sampler
        self.redshift: float = float(redshift)
        if not np.isfinite(self.redshift) or self.redshift < 0.0:
            raise ValueError(f"`redshift` must be finite and >= 0, got {redshift!r}.")

        base_wavs = getattr(base_sampler, "spec_wavs", None)
        if spec_wavs is None:
            if base_wavs is None:
                raise ValueError(
                    "`spec_wavs` must be provided when `base_sampler.spec_wavs` "
                    "is not set."
                )
            wavs_arr = np.asarray(base_wavs, dtype=np.float64)
        else:
            wavs_arr = np.asarray(spec_wavs, dtype=np.float64)
            if base_wavs is not None:
                base_wavs_arr = np.asarray(base_wavs, dtype=np.float64)
                if wavs_arr.shape != base_wavs_arr.shape or not np.allclose(
                    wavs_arr, base_wavs_arr, rtol=1e-6, atol=1e-6
                ):
                    raise ValueError("`spec_wavs` must match `base_sampler.spec_wavs`.")

        w_lo, w_hi = _wavelength_bin_edges(wavs_arr)
        self.spec_wavs: NDArray[np.float64] = wavs_arr
        self.veldisp: float = float(getattr(base_sampler, "veldisp", 50.0))

        raw_idxs = np.asarray(agn_region_idxs, dtype=np.intp).ravel()
        if raw_idxs.size == 0:
            raise ValueError("`agn_region_idxs` must contain at least one index.")
        if np.any((raw_idxs < 0) | (raw_idxs >= self.n_regions)):
            raise ValueError(
                f"`agn_region_idxs` entries must lie in [0, {self.n_regions - 1}], "
                f"got {raw_idxs.tolist()}."
            )
        self.agn_region_idxs: NDArray[np.intp] = np.unique(raw_idxs)

        self.include_in_emline: bool = bool(include_in_emline)
        self.include_in_all_nebular: bool = bool(include_in_all_nebular)

        templates: list[NDArray[np.float64]] = []
        names: list[str] = []
        kinds: list[str] = []
        line_tags: list[str] = []
        sigmas: list[float] = []
        waves_rest: list[float] = []

        def _append_template(
            spec: NDArray[np.float64],
            name: str,
            kind: str,
            *,
            line_tag: str = "",
            sigma: float = 0.0,
            wave_rest: float = 0.0,
        ) -> None:
            templates.append(spec)
            names.append(name)
            kinds.append(kind)
            line_tags.append(line_tag)
            sigmas.append(sigma)
            waves_rest.append(wave_rest)

        for beta in powerlaw_slopes:
            beta_f = float(beta)
            _append_template(
                _broken_powerlaw_template(
                    self.spec_wavs,
                    beta_f,
                    beta_f,
                    self.redshift,
                    break_wave_rest=float(pivot_wave_rest),
                    apply_lyman_cutoff=bool(apply_lyman_cutoff),
                ),
                f"agn_pl_beta{beta_f:+.2f}",
                "continuum",
            )

        for pair in broken_powerlaw_pairs:
            if len(pair) != 2:
                raise ValueError(
                    "Each entry in `broken_powerlaw_pairs` must have length 2."
                )
            a_f, b_f = float(pair[0]), float(pair[1])
            _append_template(
                _broken_powerlaw_template(
                    self.spec_wavs,
                    a_f,
                    b_f,
                    self.redshift,
                    break_wave_rest=float(break_wave_rest),
                    apply_lyman_cutoff=bool(apply_lyman_cutoff),
                ),
                f"agn_bpl_a{a_f:+.2f}_b{b_f:+.2f}",
                "continuum",
            )

        resolved_lines = [
            _resolve_broad_line_spec(entry, "broad_lines") for entry in broad_lines
        ]
        sigma_vals = [float(s) for s in broad_sigmas_kms]
        for s_val in sigma_vals:
            if not np.isfinite(s_val) or s_val <= 0.0:
                raise ValueError(
                    f"All `broad_sigmas_kms` values must be positive, got {s_val!r}."
                )

        for line_name, rest_wave in resolved_lines:
            for s_val in sigma_vals:
                _append_template(
                    _broad_gaussian_template(
                        self.spec_wavs,
                        w_lo,
                        w_hi,
                        rest_wave,
                        self.redshift,
                        s_val,
                    ),
                    f"agn_broad_{line_name}_sig{s_val:g}",
                    "broad_line",
                    line_tag=line_name,
                    sigma=s_val,
                    wave_rest=rest_wave,
                )

        if not templates:
            raise ValueError(
                "`AGNTemplateSampler` requires at least one continuum slope or "
                "broad-line + sigma pair."
            )

        self.agn_templates: NDArray[np.float64] = np.asarray(
            templates, dtype=np.float64
        )
        self.agn_template_names: tuple[str, ...] = tuple(names)
        self.agn_template_kind: tuple[str, ...] = tuple(kinds)
        self.agn_template_line: tuple[str, ...] = tuple(line_tags)
        self.agn_template_sigma_kms: NDArray[np.float64] = np.asarray(
            sigmas, dtype=np.float64
        )
        self.agn_template_wave_rest: NDArray[np.float64] = np.asarray(
            waves_rest, dtype=np.float64
        )

        self._last_n_base: int = 0
        self.model_spectra: NDArray[np.floating] | None = None
        self.model_emline_spectra: NDArray[np.floating] | None = None
        self.last_model_ids: NDArray[np.int64] | None = None

    @classmethod
    def from_config(
        cls,
        base_sampler: TemplateSampler,
        config: AGNSamplerConfig | Mapping[str, Any],
        *,
        redshift: float,
        agn_region_idxs: Sequence[int] | NDArray[np.integer],
        spec_wavs: NDArray[np.floating] | None = None,
    ) -> Self:
        """
        Construct `AGNTemplateSampler` from an `AGNSamplerConfig` instance.

        Parameters
        ----------
        base_sampler : TemplateSampler
            Underlying host template sampler to wrap.
        config : AGNSamplerConfig or Mapping
            Validated AGN sampler configuration or raw mapping.
        redshift : float
            Systemic redshift of the target galaxy.
        agn_region_idxs : sequence of int
            0-based indices of nuclear spatial regions.
        spec_wavs : ndarray of float or None, optional
            Observed-frame wavelength grid override, by default ``None``.

        Returns
        -------
        Self
            Initialised `AGNTemplateSampler`.
        """
        cfg = (
            config
            if isinstance(config, AGNSamplerConfig)
            else AGNSamplerConfig.from_dict(config)
        )
        return cls(
            base_sampler=base_sampler,
            redshift=redshift,
            agn_region_idxs=agn_region_idxs,
            spec_wavs=spec_wavs,
            broad_lines=cfg.broad_lines,
            broad_sigmas_kms=cfg.broad_sigmas_kms,
            powerlaw_slopes=cfg.powerlaw_slopes,
            broken_powerlaw_pairs=cfg.broken_powerlaw_pairs,
            break_wave_rest=cfg.break_wave_rest,
            apply_lyman_cutoff=cfg.apply_lyman_cutoff,
            include_in_emline=cfg.include_in_emline,
            include_in_all_nebular=cfg.include_in_all_nebular,
        )

    @property
    def n_agn_templates(self) -> int:
        """Number of AGN template slots appended per nuclear region."""
        return int(self.agn_templates.shape[0])

    @property
    def posterior_ids(self) -> Any:
        """Delegate region ID list to ``self.base_sampler`` when available."""
        return getattr(self.base_sampler, "posterior_ids", None)

    def n_templates_per_region(
        self,
        n_samples: int,
        n_shifted: int = 0,
        n_shifted_samples: int = 0,
    ) -> int:
        """
        Return host plus AGN template slots per spatial region.

        Parameters
        ----------
        n_samples : int
            Primary host draws per region.
        n_shifted : int, optional
            Cross-region offset draws per region, by default ``0``.
        n_shifted_samples : int, optional
            Host draws per shifted region, by default ``0``.

        Returns
        -------
        int
            Combined template slots per region.
        """
        base_n = self.base_sampler.n_templates_per_region(
            n_samples, n_shifted, n_shifted_samples
        )
        return int(base_n) + self.n_agn_templates

    # ---------------------------------------------------------------------
    # Process pool and resource lifecycle
    # ---------------------------------------------------------------------

    def initialise_process_pool(
        self,
        cpu_count: int = 1,
        *,
        start_method: str | None = None,
        initializer: Callable[..., Any] | None = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        """
        Delegate worker-pool initialisation to ``self.base_sampler``.

        Parameters
        ----------
        cpu_count : int, optional
            Number of worker processes, by default ``1``.
        start_method : {'forkserver', 'spawn', 'fork'} or None, optional
            Multiprocessing start method passed to
            `~wfss_tools.utils.get_mp_context`. By default ``None``.
        initializer : callable or None, optional
            Optional worker initialiser forwarded to ``base_sampler``.
        initargs : tuple, optional
            Arguments forwarded to ``initializer``.
        """
        if initializer is None and not initargs:
            if start_method is None:
                self.base_sampler.initialise_process_pool(cpu_count)
            else:
                self.base_sampler.initialise_process_pool(
                    cpu_count, start_method=start_method
                )
        else:
            self.base_sampler.initialise_process_pool(
                cpu_count,
                start_method=start_method,
                initializer=initializer,
                initargs=initargs,
            )

    def close(self) -> None:
        """Close both this wrapper and ``self.base_sampler`` worker pools."""
        base = getattr(self, "base_sampler", None)
        if base is not None:
            base.close()
        super().close()

    # ---------------------------------------------------------------------
    # Template sampling and emission-line isolation
    # ---------------------------------------------------------------------

    def gen_model_seeds_from_iter(
        self,
        iter_seed: int,
        n_samples: int,
        n_extra_regions: int = 0,
        **kwargs: Any,
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """
        Delegate seed generation for each iteration to ``base_sampler``.

        Parameters
        ----------
        iter_seed : int
            Iteration index or seed.
        n_samples : int
            Primary host template draws per region.
        n_extra_regions : int, optional
            Number of cross-region shift draws, by default ``0``.
        **kwargs : Any
            Additional keyword arguments forwarded to ``base_sampler``.

        Returns
        -------
        model_seeds : ndarray of int
            1D array of host model seeds.
        extra_region_idxs : ndarray of int
            1D array of cross-region index offsets.
        """
        return self.base_sampler.gen_model_seeds_from_iter(
            iter_seed, n_samples, n_extra_regions=n_extra_regions, **kwargs
        )

    def _combine_base_and_agn(
        self,
        base_spec: NDArray[np.floating],
        agn_mask: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.floating]:
        """
        Concatenate host region spectra with nuclear AGN template slots.

        Non-nuclear regions receive all-zero rows in the AGN slots so
        `~wfss_tools.fitting.multiregion.deduplicate_region_spectra` drops
        them from the NNLS design matrix.

        Parameters
        ----------
        base_spec : ndarray of float, shape (n_regions, n_base, n_wavs)
            Host-galaxy template spectra per spatial region.
        agn_mask : ndarray of bool, shape (n_agn,), optional
            Optional boolean mask selecting a subset of AGN templates to
            populate on ``self.agn_region_idxs``. If ``None`` (default),
            all AGN templates are populated on nuclear regions.

        Returns
        -------
        ndarray of float, shape (n_regions * (n_base + n_agn), n_wavs)
            Flattened combined template array matching ``base_spec.dtype``.
        """
        n_base = int(base_spec.shape[1])
        n_wavs = int(base_spec.shape[2])
        n_agn = self.n_agn_templates
        agn_block = np.zeros((self.n_regions, n_agn, n_wavs), dtype=base_spec.dtype)
        if agn_mask is None:
            agn_block[self.agn_region_idxs] = self.agn_templates.astype(
                base_spec.dtype, copy=False
            )
        elif np.any(agn_mask):
            agn_block[np.ix_(self.agn_region_idxs, agn_mask)] = self.agn_templates[
                agn_mask
            ].astype(base_spec.dtype, copy=False)
        combined = np.concatenate((base_spec, agn_block), axis=1)
        return combined.reshape(self.n_regions * (n_base + n_agn), n_wavs)

    def gen_all_spectra_from_seeds(
        self,
        model_seeds: NDArray[np.int_],
        extra_region_idxs: NDArray[np.int_] | None = None,
        n_extra_samples: int = 0,
        **kwargs: Any,
    ) -> None:
        """
        Generate host templates via ``base_sampler`` and append AGN slots.

        Parameters
        ----------
        model_seeds : ndarray of int
            Host model seed indices.
        extra_region_idxs : ndarray of int or None, optional
            Cross-region shift offsets, by default ``None``.
        n_extra_samples : int, optional
            Number of host templates drawn per shifted region, by default ``0``.
        **kwargs : Any
            Additional keyword arguments forwarded to ``base_sampler``.
        """
        self.base_sampler.gen_all_spectra_from_seeds(
            model_seeds=model_seeds,
            extra_region_idxs=extra_region_idxs,
            n_extra_samples=n_extra_samples,
            **kwargs,
        )
        n_wavs = len(self.spec_wavs)
        base_spec = np.asarray(self.base_sampler.model_spectra).reshape(
            self.n_regions, -1, n_wavs
        )
        n_base = int(base_spec.shape[1])
        self._last_n_base = n_base
        self.model_spectra = self._combine_base_and_agn(base_spec)

        base_ids = getattr(self.base_sampler, "last_model_ids", None)
        if base_ids is not None:
            base_ids_arr = np.asarray(base_ids, dtype=np.int64).reshape(
                self.n_regions, n_base
            )
            min_id = min(int(np.min(base_ids_arr)), -1) if base_ids_arr.size else -1
            agn_row_ids = min_id - 1 - np.arange(self.n_agn_templates, dtype=np.int64)
            agn_ids = np.broadcast_to(
                agn_row_ids[np.newaxis, :], (self.n_regions, self.n_agn_templates)
            )
            self.last_model_ids = np.concatenate((base_ids_arr, agn_ids), axis=1)
        else:
            self.last_model_ids = None

    def _parse_emline_item(self, item: str | LineSpec) -> LineSpec:
        """
        Resolve one emission-line request, including custom broad AGN tags.

        Delegates standard resolution to
        `~wfss_tools.samplers.lines.resolve_line`, falling back to matching
        custom (non-canonical) line names registered in
        ``self.agn_template_line``.

        Parameters
        ----------
        item : str or LineSpec
            Emission-line identifier or pre-resolved `LineSpec`.

        Returns
        -------
        LineSpec
            Resolved specification with ``is_broad`` and ``components``
            set.

        Raises
        ------
        ValueError
            If ``item`` is neither recognised by `resolve_line` nor present
            in ``self.agn_template_line``.
        """
        if isinstance(item, LineSpec):
            return item
        try:
            return resolve_line(item)
        except ValueError:
            is_broad, inner = _strip_broad_qualifier(str(item))
            if inner in self.agn_template_line:
                return LineSpec(
                    name=f"{inner}_broad" if is_broad else inner,
                    wave=0.0,
                    components=(inner,),
                    is_broad=is_broad,
                )
            raise

    def _agn_broad_match_mask(
        self, requested_components: set[str]
    ) -> NDArray[np.bool_]:
        """
        Build a mask of broad AGN slots matching requested components.

        Matches a broad-line slot when its line tag appears directly in
        ``requested_components`` or when any of its canonical atomic
        components overlaps ``requested_components``.

        Parameters
        ----------
        requested_components : set of str
            Canonical or custom emission-line component identifiers to
            select.

        Returns
        -------
        ndarray of bool, shape (n_agn,)
            Boolean mask over ``self.agn_templates``.
        """
        mask = np.zeros(self.n_agn_templates, dtype=bool)
        if not requested_components:
            return mask
        for idx, (kind, line_tag) in enumerate(
            zip(self.agn_template_kind, self.agn_template_line)
        ):
            if kind != "broad_line" or not line_tag:
                continue
            if line_tag in requested_components:
                mask[idx] = True
                continue
            if line_tag in CANONICAL_LINES and bool(
                set(CANONICAL_LINES[line_tag].components) & requested_components
            ):
                mask[idx] = True
        return mask

    def gen_emline_spectra(
        self,
        emline: str | LineSpec | ArrayLike | None,
        cpu_count: int | None = None,
    ) -> None:
        """
        Generate isolated emission-line spectra for host and AGN templates.

        When ``emline`` contains only explicit broad-line specifiers (e.g.
        ``"Ha_broad"`` or ``"broad Ha"``), host slots are zeroed and only
        matching AGN broad-line templates are returned. For standard narrow
        line names (canonical, blended, `grizli`, or CIGALE), host emission
        lines are generated via ``base_sampler`` while AGN broad lines are
        included only if ``self.include_in_emline`` is ``True``. For
        ``emline=None``, AGN broad lines are included if
        ``self.include_in_all_nebular`` is ``True`` (AGN continuum templates
        are always zeroed).

        Parameters
        ----------
        emline : str, LineSpec, array_like thereof, or None
            Emission-line name(s) to isolate, or ``None`` for all emission
            lines.
        cpu_count : int or None, optional
            Worker process count forwarded to ``base_sampler``, by default
            ``None``.
        """
        n_wavs = len(self.spec_wavs)

        if emline is None:
            self.base_sampler.gen_emline_spectra(emline=None, cpu_count=cpu_count)
            base_em = np.asarray(self.base_sampler.model_emline_spectra).reshape(
                self.n_regions, -1, n_wavs
            )
            self._last_n_base = int(base_em.shape[1])
            broad_mask = (
                np.array(
                    [k == "broad_line" for k in self.agn_template_kind], dtype=bool
                )
                if self.include_in_all_nebular
                else np.zeros(self.n_agn_templates, dtype=bool)
            )
            self.model_emline_spectra = self._combine_base_and_agn(base_em, broad_mask)
            return

        raw_entries = (
            [emline]
            if isinstance(emline, (str, LineSpec))
            else list(np.atleast_1d(emline))
        )
        parsed_specs = [self._parse_emline_item(item) for item in raw_entries]
        narrow_entries = [
            raw for raw, spec in zip(raw_entries, parsed_specs) if not spec.is_broad
        ]
        broad_only_comps: set[str] = set()
        for spec in parsed_specs:
            if spec.is_broad:
                broad_only_comps.update(spec.components)

        if parsed_specs and not narrow_entries:
            n_base = self._last_n_base
            if n_base <= 0:
                if getattr(self.base_sampler, "model_spectra", None) is not None:
                    n_base = int(
                        np.asarray(self.base_sampler.model_spectra)
                        .reshape(self.n_regions, -1, n_wavs)
                        .shape[1]
                    )
                else:
                    n_base = 1
            base_dtype = (
                np.asarray(self.model_spectra).dtype
                if self.model_spectra is not None
                else float_dtype
            )
            base_em = np.zeros((self.n_regions, n_base, n_wavs), dtype=base_dtype)
            match_mask = self._agn_broad_match_mask(broad_only_comps)
            self.model_emline_spectra = self._combine_base_and_agn(base_em, match_mask)
            return

        base_emline_arg: Any = (
            narrow_entries if len(narrow_entries) < len(raw_entries) else emline
        )
        self.base_sampler.gen_emline_spectra(
            emline=base_emline_arg, cpu_count=cpu_count
        )
        base_em = np.asarray(self.base_sampler.model_emline_spectra).reshape(
            self.n_regions, -1, n_wavs
        )
        self._last_n_base = int(base_em.shape[1])

        requested_comps = set(broad_only_comps)
        if self.include_in_emline:
            for spec in parsed_specs:
                if not spec.is_broad:
                    requested_comps.update(spec.components)
        match_mask = self._agn_broad_match_mask(requested_comps)
        self.model_emline_spectra = self._combine_base_and_agn(base_em, match_mask)

    # ---------------------------------------------------------------------
    # Post-fit AGN summary
    # ---------------------------------------------------------------------

    def extract_agn_summary(
        self,
        out_coeffs: NDArray[np.floating],
        coeffs_errs: NDArray[np.floating] | None = None,
        *,
        temp_offset: int = 0,
        n_samples: int,
        n_shifted: int = 0,
        n_shifted_samples: int = 0,
        region_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """
        Summarise fitted AGN broad-line fluxes and continuum coefficients.

        Parameters
        ----------
        out_coeffs : ndarray of float
            Full NNLS coefficient vector from `MultiRegionFit.out_coeffs`.
        coeffs_errs : ndarray of float or None, optional
            Optional 1-sigma coefficient uncertainties from
            `MultiRegionFit.coeffs_errs`, by default ``None``.
        temp_offset : int, optional
            Leading nuisance coefficient count, by default ``0``.
        n_samples : int
            Primary host template draws per region used in the fit.
        n_shifted : int, optional
            Cross-region shift draws per region, by default ``0``.
        n_shifted_samples : int, optional
            Host draws per shifted region, by default ``0``.
        region_ids : sequence of int or None, optional
            Optional region labels corresponding to axis 0. Defaults to
            ``self.posterior_ids`` or 0-based indices.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``agn_region_idxs``, ``agn_region_ids``,
            ``template_names``, ``coeffs``, ``broad_lines``, and
            ``continuum``.
        """
        n_base = int(
            self.base_sampler.n_templates_per_region(
                n_samples, n_shifted, n_shifted_samples
            )
        )
        n_tot = n_base + self.n_agn_templates
        tmpl_coeffs = np.asarray(out_coeffs[int(temp_offset) :], dtype=np.float64)
        coeffs_2d = tmpl_coeffs.reshape(self.n_regions, n_tot)
        agn_c = coeffs_2d[:, n_base:]

        agn_e: NDArray[np.float64] | None = None
        if coeffs_errs is not None:
            err_2d = np.asarray(
                coeffs_errs[int(temp_offset) :], dtype=np.float64
            ).reshape(self.n_regions, n_tot)
            agn_e = err_2d[:, n_base:]

        if region_ids is not None:
            reg_labels: list[int | str] = [int(r) for r in region_ids]
        elif self.posterior_ids is not None:
            reg_labels = [
                int(r) if str(r).lstrip("-").isdigit() else str(r)
                for r in self.posterior_ids
            ]
        else:
            reg_labels = list(range(self.n_regions))

        broad_summary: dict[str, dict[str, Any]] = {}
        unique_lines = dict.fromkeys(
            ln
            for k, ln in zip(self.agn_template_kind, self.agn_template_line)
            if k == "broad_line" and ln
        )
        for line_name in unique_lines:
            slots = [
                idx
                for idx, (k, ln) in enumerate(
                    zip(self.agn_template_kind, self.agn_template_line)
                )
                if k == "broad_line" and ln == line_name
            ]
            slot_fluxes = agn_c[:, slots]
            total_flux = float(np.sum(slot_fluxes))
            per_region_flux = {
                reg_labels[r_idx]: float(np.sum(slot_fluxes[r_idx]))
                for r_idx in self.agn_region_idxs
            }
            if total_flux > 0.0:
                sig_weights = np.sum(slot_fluxes, axis=0)
                eff_sigma: float | None = float(
                    np.sum(sig_weights * self.agn_template_sigma_kms[slots])
                    / total_flux
                )
            else:
                eff_sigma = None
            total_err: float | None = (
                float(np.sqrt(np.sum(agn_e[:, slots] ** 2)))
                if agn_e is not None
                else None
            )
            broad_summary[line_name] = {
                "total_flux": total_flux,
                "total_err": total_err,
                "effective_sigma_kms": eff_sigma,
                "per_region_flux": per_region_flux,
            }

        cont_summary: dict[str, dict[str, Any]] = {}
        for idx, (name, kind) in enumerate(
            zip(self.agn_template_names, self.agn_template_kind)
        ):
            if kind != "continuum":
                continue
            cont_summary[name] = {
                "total_coeff": float(np.sum(agn_c[:, idx])),
                "per_region_coeff": {
                    reg_labels[r_idx]: float(agn_c[r_idx, idx])
                    for r_idx in self.agn_region_idxs
                },
            }

        return {
            "agn_region_idxs": [int(i) for i in self.agn_region_idxs],
            "agn_region_ids": [reg_labels[int(i)] for i in self.agn_region_idxs],
            "template_names": list(self.agn_template_names),
            "coeffs": agn_c,
            "broad_lines": broad_summary,
            "continuum": cont_summary,
        }

    # ---------------------------------------------------------------------
    # HDF5 serialisation
    # ---------------------------------------------------------------------

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise AGN templates, metadata and the ``base_sampler`` to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group created by `MultiRegionFit.save_fit`.
        """
        group.attrs["sampler_type"] = self.sampler_type
        group.attrs["redshift"] = float(self.redshift)
        group.attrs["seed"] = int(self.seed)
        group.attrs["veldisp"] = float(self.veldisp)
        group.attrs["include_in_emline"] = bool(self.include_in_emline)
        group.attrs["include_in_all_nebular"] = bool(self.include_in_all_nebular)
        group.attrs["last_n_base"] = int(self._last_n_base)

        str_dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset("spec_wavs", data=self.spec_wavs)
        group.create_dataset(
            "agn_region_idxs", data=np.asarray(self.agn_region_idxs, dtype=np.int64)
        )
        group.create_dataset(
            "agn_templates", data=self.agn_templates, compression="gzip"
        )
        for ds_name, values in (
            ("agn_template_names", self.agn_template_names),
            ("agn_template_kind", self.agn_template_kind),
            ("agn_template_line", self.agn_template_line),
        ):
            group.create_dataset(
                ds_name,
                data=np.asarray(values, dtype=object),
                dtype=str_dtype,
            )
        group.create_dataset("agn_template_sigma_kms", data=self.agn_template_sigma_kms)
        group.create_dataset("agn_template_wave_rest", data=self.agn_template_wave_rest)
        if self.last_model_ids is not None:
            group.create_dataset(
                "last_model_ids", data=np.asarray(self.last_model_ids, dtype=np.int64)
            )
        if self.model_spectra is not None:
            group.create_dataset(
                "model_spectra", data=self.model_spectra, compression="gzip"
            )

        self.base_sampler.to_hdf5(group.create_group("base_sampler"))

    @classmethod
    def from_hdf5(cls, group: h5py.Group, **kwargs: Any) -> Self:
        """
        Reconstruct an `AGNTemplateSampler` and its wrapped sampler.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group written by `to_hdf5`.
        **kwargs : Any
            Optional keyword arguments forwarded to the nested
            ``base_sampler`` loader.

        Returns
        -------
        Self
            Standalone restored `AGNTemplateSampler`.
        """
        base_sampler = TemplateSampler.load_from_hdf5(group["base_sampler"], **kwargs)
        obj = cls.__new__(cls)
        TemplateSampler.__init__(
            obj,
            n_regions=int(base_sampler.n_regions),
            seed=int(group.attrs.get("seed", getattr(base_sampler, "seed", 2744))),
        )
        obj.base_sampler = base_sampler
        obj.redshift = float(group.attrs["redshift"])
        obj.veldisp = float(
            group.attrs.get("veldisp", getattr(base_sampler, "veldisp", 50.0))
        )
        obj.include_in_emline = bool(group.attrs.get("include_in_emline", False))
        obj.include_in_all_nebular = bool(
            group.attrs.get("include_in_all_nebular", True)
        )
        obj._last_n_base = int(group.attrs.get("last_n_base", 0))

        obj.spec_wavs = np.asarray(group["spec_wavs"][:], dtype=np.float64)
        obj.agn_region_idxs = np.asarray(group["agn_region_idxs"][:], dtype=np.intp)
        obj.agn_templates = np.asarray(group["agn_templates"][:], dtype=np.float64)
        obj.agn_template_names = tuple(group["agn_template_names"].asstr()[:])
        obj.agn_template_kind = tuple(group["agn_template_kind"].asstr()[:])
        obj.agn_template_line = tuple(group["agn_template_line"].asstr()[:])
        obj.agn_template_sigma_kms = np.asarray(
            group["agn_template_sigma_kms"][:], dtype=np.float64
        )
        obj.agn_template_wave_rest = np.asarray(
            group["agn_template_wave_rest"][:], dtype=np.float64
        )
        obj.last_model_ids = (
            np.asarray(group["last_model_ids"][:], dtype=np.int64)
            if "last_model_ids" in group
            else None
        )
        obj.model_spectra = (
            group["model_spectra"][:] if "model_spectra" in group else None
        )
        obj.model_emline_spectra = None
        return obj
