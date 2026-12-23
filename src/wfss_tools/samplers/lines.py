"""
Canonical emission-line registry and aliases for ``wfss-tools``.

This defines the backend-agnostic nomenclature we use for emission lines,
largely based on the grizli/msaexp names. These names are based on the
ionisation state, combined with the rest-frame air wavelength, e.g.
``OIII-5007``. Internally, all modules should use the rest-frame vacuum
wavelength (``0III-5007`` -> 5008.240 Angstroms). Individual
`~wfss_tools.samplers.base.TemplateSampler` subclasses translate these
canonical identifiers into their native formats (Cloudy labels for
`BagpipesTemplateSampler`, template names for `GrizliTemplateSampler`,
``line.*`` names for a future CIGALE sampler, etc.).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "LineSpec",
    "CANONICAL_ATOMIC_LINES",
    "CANONICAL_BLENDS",
    "CANONICAL_LINES",
    "DEFAULT_USE_LINES",
    "CLOUDY_LINE_MAP",
    "normalise_line_token",
    "resolve_line",
    "parse_line_request",
]


@dataclass(frozen=True)
class LineSpec:
    """
    The canonical representation of an atomic or blended emission line.

    This dataclass is used as the definition of an emission line internally
    for ``wfss-tools``, and supports backend-specific keys if required.

    Attributes
    ----------
    name : str
        Canonical FITS-safe ``wfss-tools`` line identifier (e.g. ``"Ha"``,
        ``"OIII-5007"``, ``"Ha+NII"``, or ``"Ha_broad"``).
    wave : float
        Rest-frame **vacuum** wavelength in Angstroms (for blends, the
        primary or flux-weighted reference wavelength).
    components : tuple[str, ...]
        Ordered tuple of canonical atomic component names comprising this
        line (e.g. ``("Ha", "NII-6548", "NII-6584")`` for ``"Ha+NII"``).
    is_broad : bool
        If ``True``, marks an explicit broad kinematic component request
        (e.g. ``"Ha_broad"``).
    backend_overrides : dict[str, Any]
        Optional explicit backend-specific keys (e.g. ``"cloudy"``,
        ``"grizli"``, ``"cigale"``) preserved when a user supplies a custom
        or legacy dictionary entry.
    """

    name: str
    wave: float
    components: tuple[str, ...] = ()
    is_broad: bool = False
    backend_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.components:
            object.__setattr__(self, "components", (self.name,))


def _atomic(name: str, wave_vac: float) -> LineSpec:
    """Create a canonical atomic `LineSpec`."""
    return LineSpec(name=name, wave=float(wave_vac), components=(name,))


# Atomic emission lines with rest-frame vacuum wavelengths (Angstroms).
# Labels follow the compact ASCII WFSS convention (Hydrogen series
# shorthand plus ``<Ion>-<Wave_A>`` using conventional astronomical rounded
# wavelengths for optical/NIR forbidden lines), while ``wave`` is always in
# rest-frame **vacuum** Angstroms.
CANONICAL_ATOMIC_LINES: dict[str, LineSpec] = {
    # UV / high-ionisation lines
    "Lya": _atomic("Lya", 1215.670),
    "NV-1240": _atomic("NV-1240", 1240.81),
    "NIV-1487": _atomic("NIV-1487", 1487.0),
    "CIV-1549": _atomic("CIV-1549", 1549.062),
    "HeII-1640": _atomic("HeII-1640", 1640.42),
    "OIII-1661": _atomic("OIII-1661", 1660.81),
    "OIII-1666": _atomic("OIII-1666", 1666.15),
    "NIII-1750": _atomic("NIII-1750", 1750.0),
    "CIII-1907": _atomic("CIII-1907", 1906.683),
    "CIII-1909": _atomic("CIII-1909", 1908.734),
    "MgII-2796": _atomic("MgII-2796", 2796.352),
    "MgII-2803": _atomic("MgII-2803", 2803.531),
    # Optical lines
    "NeV-3346": _atomic("NeV-3346", 3346.79),
    "NeV-3426": _atomic("NeV-3426", 3426.85),
    "OII-3726": _atomic("OII-3726", 3727.092),
    "OII-3729": _atomic("OII-3729", 3729.875),
    "H10": _atomic("H10", 3798.976),
    "H9": _atomic("H9", 3836.472),
    "NeIII-3869": _atomic("NeIII-3869", 3869.86),
    "HeI-3889": _atomic("HeI-3889", 3889.75),
    "H8": _atomic("H8", 3890.151),
    "NeIII-3967": _atomic("NeIII-3967", 3968.59),
    "H7": _atomic("H7", 3971.195),
    "Hd": _atomic("Hd", 4102.892),
    "Hg": _atomic("Hg", 4341.692),
    "OIII-4363": _atomic("OIII-4363", 4364.436),
    "HeI-4471": _atomic("HeI-4471", 4472.73),
    "HeII-4686": _atomic("HeII-4686", 4687.02),
    "Hb": _atomic("Hb", 4862.683),
    "OIII-4959": _atomic("OIII-4959", 4960.295),
    "OIII-5007": _atomic("OIII-5007", 5008.240),
    "OI-5577": _atomic("OI-5577", 5578.89),
    "HeI-5876": _atomic("HeI-5876", 5877.249),
    "OI-6300": _atomic("OI-6300", 6302.046),
    "SIII-6312": _atomic("SIII-6312", 6313.81),
    "OI-6364": _atomic("OI-6364", 6365.535),
    "NII-6548": _atomic("NII-6548", 6549.86),
    "Ha": _atomic("Ha", 6564.614),
    "NII-6584": _atomic("NII-6584", 6585.27),
    "HeI-6678": _atomic("HeI-6678", 6679.995),
    "SII-6716": _atomic("SII-6716", 6718.29),
    "SII-6731": _atomic("SII-6731", 6732.67),
    "HeI-7065": _atomic("HeI-7065", 7067.14),
    "ArIII-7136": _atomic("ArIII-7136", 7137.77),
    "OII-7320": _atomic("OII-7320", 7321.94),
    "OII-7330": _atomic("OII-7330", 7332.21),
    "ArIII-7751": _atomic("ArIII-7751", 7753.19),
    # Near-IR lines (Sulphur, Paschen, Helium, Iron, Brackett)
    "Pa10": _atomic("Pa10", 9017.44),
    "SIII-9069": _atomic("SIII-9069", 9071.11),
    "Pa9": _atomic("Pa9", 9231.60),
    "SIII-9531": _atomic("SIII-9531", 9533.21),
    "Pa8": _atomic("Pa8", 9548.65),
    "PaD": _atomic("PaD", 10052.128),
    "HeI-10830": _atomic("HeI-10830", 10833.306),
    "PaG": _atomic("PaG", 10941.090),
    "FeII-12570": _atomic("FeII-12570", 12570.2),
    "PaB": _atomic("PaB", 12821.590),
    "FeII-16440": _atomic("FeII-16440", 16440.0),
    "BrF": _atomic("BrF", 17366.9),
    "BrE": _atomic("BrE", 18179.2),
    "PaA": _atomic("PaA", 18756.130),
    "BrD": _atomic("BrD", 19451.0),
    "BrG": _atomic("BrG", 21661.20),
    "BrB": _atomic("BrB", 26258.67),
    "BrA": _atomic("BrA", 40522.62),
}


# Standard unresolved doublets and WFSS blends composed of atomic lines.
CANONICAL_BLENDS: dict[str, LineSpec] = {
    "OIII-1663": LineSpec(
        name="OIII-1663",
        wave=1665.85,
        components=("OIII-1661", "OIII-1666"),
    ),
    "CIII": LineSpec(
        name="CIII",
        wave=1908.734,
        components=("CIII-1907", "CIII-1909"),
    ),
    "MgII": LineSpec(
        name="MgII",
        wave=2798.750,
        components=("MgII-2796", "MgII-2803"),
    ),
    "OII": LineSpec(
        name="OII",
        wave=3728.48,
        components=("OII-3726", "OII-3729"),
    ),
    "OIII": LineSpec(
        name="OIII",
        wave=5008.240,
        components=("OIII-4959", "OIII-5007"),
    ),
    "OI": LineSpec(
        name="OI",
        wave=6302.046,
        components=("OI-6300", "OI-6364"),
    ),
    "NII": LineSpec(
        name="NII",
        wave=6585.27,
        components=("NII-6548", "NII-6584"),
    ),
    "Ha+NII": LineSpec(
        name="Ha+NII",
        wave=6564.614,
        components=("Ha", "NII-6548", "NII-6584"),
    ),
    "SII": LineSpec(
        name="SII",
        wave=6725.48,
        components=("SII-6716", "SII-6731"),
    ),
    "OII-7325": LineSpec(
        name="OII-7325",
        wave=7327.0,
        components=("OII-7320", "OII-7330"),
    ),
    "SIII": LineSpec(
        name="SIII",
        wave=9533.21,
        components=("SIII-9069", "SIII-9531"),
    ),
}


# Combined canonical lookup table (all atomic lines and standard blends).
CANONICAL_LINES: dict[str, LineSpec] = {
    **CANONICAL_ATOMIC_LINES,
    **CANONICAL_BLENDS,
}


# Default emission-line list used by `MultiRegionFit.gen_line_maps`.
# Uses ``"Ha+NII"`` explicitly (reflecting low/medium-resolution WFSS
# blending of H-alpha with [NII] 6548, 6584). May need to be revisited
# after further exploration with Roman.
DEFAULT_USE_LINES: tuple[str, ...] = (
    "PaA",
    "PaB",
    "PaG",
    "PaD",
    "Ha+NII",
    "Hb",
    "OIII-5007",
    "OIII-4959",
    "OIII-4363",
    "OII",
    "SIII-9531",
    "SIII-9069",
    "SII",
    "SIII-6312",
    "HeI-10830",
    "HeI-5876",
    "HeI-3889",
    "NeIII-3869",
)


def normalise_line_token(name: str) -> str:
    """
    Normalise an emission-line identifier for case/punctuation-free lookup.

    This also strips ``"line"`` or ``"line "`` prefixes (as used in
    CIGALE), and replaces unicode greek letters with their latin
    transcription (e.g. ``"α"`` -> ``"alpha"``).

    Parameters
    ----------
    name : str
        Raw emission-line identifier (canonical, Cloudy, `grizli`, CIGALE,
        or human-readable).

    Returns
    -------
    str
        Lowercase alphanumeric token stripped of brackets, spaces, hyphens,
        and punctuation.
    """
    text = str(name).strip()
    low = text.lower()
    if low.startswith("line."):
        text = text[5:].strip()
    elif low.startswith("line "):
        text = text[5:].strip()
    cleaned = (
        text.lower()
        .replace("α", "alpha")
        .replace("β", "beta")
        .replace("γ", "gamma")
        .replace("δ", "delta")
    )
    return re.sub(r"[^a-z0-9]", "", cleaned)


# Normalised alias -> canonical key in CANONICAL_LINES.
# Includes human, grizli, Cloudy (bagpipes), and CIGALE variants.
# This _should_ cover all combinations I can think of, but I'm sure I'll
# be pleasantly surprised by user input
_ALIAS_TO_CANONICAL: dict[str, str] = {
    # Hydrogen Lyman / Balmer / Paschen / Brackett
    "lya": "Lya",
    "lyalpha": "Lya",
    "h1121567a": "Lya",
    "ha": "Ha",
    "halpha": "Ha",
    "h1656280a": "Ha",
    "h1656281a": "Ha",
    "halpha6563": "Ha",
    "hb": "Hb",
    "hbeta": "Hb",
    "h1486132a": "Hb",
    "h1486133a": "Hb",
    "hg": "Hg",
    "hgamma": "Hg",
    "h1434046a": "Hg",
    "hd": "Hd",
    "hdelta": "Hd",
    "h1410173a": "Hd",
    "h7": "H7",
    "hepsilon": "H7",
    "h1397007a": "H7",
    "h8": "H8",
    "h1388905a": "H8",
    "h9": "H9",
    "h1383538a": "H9",
    "h10": "H10",
    "h1379790a": "H10",
    "paa": "PaA",
    "paalpha": "PaA",
    "h1187510m": "PaA",
    "pab": "PaB",
    "pabeta": "PaB",
    "h1128181m": "PaB",
    "pag": "PaG",
    "pagamma": "PaG",
    "h1109381m": "PaG",
    "pad": "PaD",
    "padelta": "PaD",
    "h1100494m": "PaD",
    "pa8": "Pa8",
    "h1954597a": "Pa8",
    "pa9": "Pa9",
    "h1922902a": "Pa9",
    "pa10": "Pa10",
    "h1901491a": "Pa10",
    "bra": "BrA",
    "bralpha": "BrA",
    "brb": "BrB",
    "brbeta": "BrB",
    "brg": "BrG",
    "brgamma": "BrG",
    "h1216553m": "BrG",
    "brd": "BrD",
    "h1194456m": "BrD",
    "bre": "BrE",
    "h1181741m": "BrE",
    "brf": "BrF",
    "h1173621m": "BrF",
    # UV / AGN lines
    "nv1240": "NV-1240",
    "nv": "NV-1240",
    "niv1487": "NIV-1487",
    "civ": "CIV-1549",
    "civ1549": "CIV-1549",
    "civ1548": "CIV-1549",
    "civ1551": "CIV-1549",
    "c4154900a": "CIV-1549",
    "c4154819a": "CIV-1549",
    "c4155077a": "CIV-1549",
    "heii1640": "HeII-1640",
    "he2164041a": "HeII-1640",
    "oiii1661": "OIII-1661",
    "o3166081a": "OIII-1661",
    "oiii1666": "OIII-1666",
    "o3166615a": "OIII-1666",
    "oiii1663": "OIII-1663",
    "niii1750": "NIII-1750",
    "ciii": "CIII",
    "ciii1906x": "CIII",
    "ciii1906": "CIII-1907",
    "ciii1907": "CIII-1907",
    "c3190668a": "CIII-1907",
    "ciii1908": "CIII-1909",
    "ciii1909": "CIII-1909",
    "c3190873a": "CIII-1909",
    "mgii": "MgII",
    "mgii2799": "MgII",
    "mgii2798": "MgII",
    "mg2279800a": "MgII",
    "mgii2796": "MgII-2796",
    "mg2279553a": "MgII-2796",
    "mgii2803": "MgII-2803",
    "mg2280271a": "MgII-2803",
    "mg2280270a": "MgII-2803",
    # Neon
    "nev3346": "NeV-3346",
    "nev3426": "NeV-3426",
    "nevi3426": "NeV-3426",  # grizli legacy typo for [NeV] 3426
    "neiii3869": "NeIII-3869",
    "neiii3867": "NeIII-3869",  # grizli label
    "neiii3868": "NeIII-3869",
    "ne3386876a": "NeIII-3869",
    "neiii3967": "NeIII-3967",
    "neiii3968": "NeIII-3967",  # grizli label
    "ne3396747a": "NeIII-3967",
    # Oxygen
    "oii": "OII",
    "oii3727": "OII",
    "oii3726": "OII-3726",
    "o2372603a": "OII-3726",
    "oii3729": "OII-3729",
    "o2372881a": "OII-3729",
    "oiii": "OIII",
    "oiii4363": "OIII-4363",
    "o3436321a": "OIII-4363",
    "oiii4959": "OIII-4959",
    "oiii4959a": "OIII-4959",
    "oiii4960": "OIII-4959",
    "o3495891a": "OIII-4959",
    "oiii5007": "OIII-5007",
    "oiii5008": "OIII-5007",
    "o3500684a": "OIII-5007",
    "oi5577": "OI-5577",
    "oi5578": "OI-5577",  # grizli label
    "o1557734a": "OI-5577",
    "oi": "OI",
    "oi6300": "OI-6300",
    "oi6302": "OI-6300",  # grizli label
    "o1630030a": "OI-6300",
    "oi6364": "OI-6364",
    "oi6365": "OI-6364",
    "o1636378a": "OI-6364",
    "oii7325": "OII-7325",
    "oii7320": "OII-7320",
    "oii7323": "OII-7320",  # grizli label
    "blnd732300a": "OII-7320",
    "oii7330": "OII-7330",
    "oii7332": "OII-7330",  # grizli label
    "blnd733200a": "OII-7330",
    # Helium
    "hei3889": "HeI-3889",
    "he1388864a": "HeI-3889",
    "hei4471": "HeI-4471",
    "hei4472": "HeI-4471",  # grizli label
    "blnd447150a": "HeI-4471",
    "heii4686": "HeII-4686",
    "heii4687": "HeII-4686",  # grizli label
    "he2468568a": "HeII-4686",
    "hei5876": "HeI-5876",
    "hei5877": "HeI-5876",  # grizli label
    "blnd587566a": "HeI-5876",
    "hei6678": "HeI-6678",
    "hei6680": "HeI-6678",  # grizli label
    "he1667815a": "HeI-6678",
    "hei7065": "HeI-7065",
    "he1706522a": "HeI-7065",
    "hei10830": "HeI-10830",
    "hei1083": "HeI-10830",  # grizli truncated label
    "he110830m": "HeI-10830",
    "blnd108302m": "HeI-10830",
    # Nitrogen
    "nii": "NII",
    "nii6548": "NII-6548",
    "nii6549": "NII-6548",  # grizli label
    "n2654805a": "NII-6548",
    "nii6584": "NII-6584",
    "nii6583": "NII-6584",
    "nii6585": "NII-6584",
    "n2658345a": "NII-6584",
    # Sulphur & Argon & Iron
    "sii": "SII",
    "sii6716": "SII-6716",
    "sii6717": "SII-6716",  # grizli label
    "sii6718": "SII-6716",
    "s2671644a": "SII-6716",
    "sii6731": "SII-6731",
    "sii6732": "SII-6731",
    "s2673082a": "SII-6731",
    "siii": "SIII",
    "siii6312": "SIII-6312",
    "siii6314": "SIII-6312",  # grizli label
    "s3631206a": "SIII-6312",
    "siii9069": "SIII-9069",
    "siii9068": "SIII-9069",  # grizli label
    "siii9071": "SIII-9069",
    "s3906862a": "SIII-9069",
    "siii9531": "SIII-9531",
    "siii9530": "SIII-9531",  # Cloudy/legacy label
    "siii9533": "SIII-9531",
    "s3953062a": "SIII-9531",
    "ariii7136": "ArIII-7136",
    "ariii7138": "ArIII-7136",  # grizli label
    "ar3713579a": "ArIII-7136",
    "ariii7751": "ArIII-7751",
    "ariii7753": "ArIII-7751",  # grizli label
    "ar3775111a": "ArIII-7751",
    "feii12570": "FeII-12570",
    "fe2125668m": "FeII-12570",
    "feii16440": "FeII-16440",
}

# Register canonical keys themselves and CIGALE-style nanometre aliases
# (e.g. "OIII-500.7" -> "oiii5007", already matched by punctuation
# stripping!).
for _canon_key in CANONICAL_LINES:
    _ALIAS_TO_CANONICAL.setdefault(normalise_line_token(_canon_key), _canon_key)


def _strip_broad_qualifier(raw_name: str) -> tuple[bool, str]:
    """
    Detect and strip broad kinematic qualifiers from a line name.

    Recognises ``"<line>_broad"``, ``"<line> broad"``, ``"broad <line>"``,
    ``"broad_<line>"``, ``"agn_broad_<line>"``, and ``"line broad <line>"``
    (case-insensitive).
    """
    text = str(raw_name).strip()
    low = text.lower()
    if low.startswith("line broad "):
        return True, text[11:].strip()
    if low.startswith("agn_broad_"):
        return True, text[10:].strip()
    if low.startswith("broad ") or low.startswith("broad_"):
        return True, text[6:].strip()
    if low.endswith("_broad") or low.endswith(" broad"):
        return True, text[:-6].strip()
    return False, text


def _lookup_single_canonical(token_str: str) -> LineSpec | None:
    """
    Resolve one non-blend, non-broad string against `CANONICAL_LINES`.
    """
    stripped = str(token_str).strip()
    if stripped in CANONICAL_LINES:
        return CANONICAL_LINES[stripped]
    norm = normalise_line_token(stripped)
    canon = _ALIAS_TO_CANONICAL.get(norm)
    if canon is not None:
        return CANONICAL_LINES[canon]
    return None


def resolve_line(
    entry: str | LineSpec | Mapping[str, Any],
    *,
    strict: bool = True,
) -> LineSpec:
    """
    Resolve a canonical name, alias, blend, or custom dict to a `LineSpec`.

    This currently supports:
    - Canonical names and known Cloudy / `grizli` / CIGALE / human aliases
      (e.g. ``"Ha"``, ``"OIII-5007"``, ``"[OIII] 5007"``, ``"HeI-1083"``,
      ``"H  1  6562.80A"``, ``"line.Halpha"``).
    - Explicit blends separated by ``"+"`` (e.g. ``"Ha+NII"``,
      ``"Hb+OIII"``, ``"OIII-4959+OIII-5007"``).
    - Broad kinematic qualifiers (e.g. ``"Ha_broad"``, ``"broad Ha"``,
      ``"agn_broad_Hb"``).
    - Legacy or custom dictionaries containing ``"wave"`` and at least one
      of ``"name"``, ``"grizli"``, or ``"cloudy"`` (preserving any explicit
      backend keys in ``backend_overrides``).

    Parameters
    ----------
    entry : str, LineSpec, or Mapping[str, Any]
        Line specification to normalise.
    strict : bool, optional
        If ``True`` (default), raise `ValueError` for unknown string line
        identifiers. If ``False``, return a fallback `LineSpec` with
        ``wave=0.0`` and ``components=(stripped,)``.

    Returns
    -------
    LineSpec
        Normalised canonical line specification.

    Raises
    ------
    ValueError
        If ``strict=True`` and a string line name is unrecognised, or if a
        mapping entry lacks required ``"wave"`` or identifier keys.
    TypeError
        If ``entry`` is not a ``str``, `LineSpec`, or ``Mapping``.
    """
    if isinstance(entry, LineSpec):
        return entry

    if isinstance(entry, Mapping):
        if "wave" not in entry:
            raise ValueError("Line mapping entry is missing required key 'wave'.")
        wave = float(entry["wave"])
        if wave <= 0.0:
            raise ValueError(f"Line 'wave' must be strictly positive, got {wave!r}.")

        raw_name = entry.get("name", entry.get("grizli"))
        if raw_name is None:
            cloudy_val = entry.get("cloudy")
            if isinstance(cloudy_val, str):
                raw_name = cloudy_val
            elif cloudy_val:
                raw_name = str(list(cloudy_val)[0])
        if raw_name is None or not str(raw_name).strip():
            raise ValueError(
                "Line mapping must define at least one of 'name', 'grizli', "
                "or 'cloudy'."
            )
        name_str = str(raw_name).strip()
        is_broad, inner = _strip_broad_qualifier(name_str)

        overrides: dict[str, Any] = {}
        for key, val in entry.items():
            if key not in {"name", "wave"}:
                overrides[str(key)] = val

        matched = _resolve_string(inner, strict=False)
        if matched is not None:
            components = matched.components
            canon_name = f"{matched.name}_broad" if is_broad else name_str
        else:
            components = (inner,)
            canon_name = f"{inner}_broad" if is_broad else name_str

        return LineSpec(
            name=canon_name,
            wave=wave,
            components=components,
            is_broad=is_broad,
            backend_overrides=overrides,
        )

    if isinstance(entry, str):
        spec = _resolve_string(entry, strict=strict)
        if spec is None:
            stripped = entry.strip()
            is_broad, inner = _strip_broad_qualifier(stripped)
            return LineSpec(
                name=stripped,
                wave=0.0,
                components=(inner,),
                is_broad=is_broad,
            )
        return spec

    raise TypeError(
        f"Unsupported emission-line entry of type {type(entry).__name__!r}; "
        "expected str, LineSpec, or mapping."
    )


def _resolve_string(raw: str, *, strict: bool) -> LineSpec | None:
    """
    Resolve a string line identifier (including blends and broad lines).
    """
    stripped = str(raw).strip()
    if not stripped:
        if strict:
            raise ValueError("Emission-line name cannot be empty.")
        return None

    is_broad, inner = _strip_broad_qualifier(stripped)

    # Check direct canonical or single-alias match first (covers standard
    # blends such as "Ha+NII", "OIII", "OII", "SII", "CIII", "MgII").
    direct = _lookup_single_canonical(inner)
    if direct is not None:
        if is_broad:
            return LineSpec(
                name=f"{direct.name}_broad",
                wave=direct.wave,
                components=direct.components,
                is_broad=True,
            )
        return direct

    # Support arbitrary user blends separated by "+"
    # (e.g. "Hb+OIII", "Ha+NII+SII").
    if "+" in inner:
        parts = [p.strip() for p in inner.split("+")]
        if any(not p for p in parts):
            if strict:
                raise ValueError(f"Malformed blended line specification: {raw!r}.")
            return None
        resolved_parts: list[LineSpec] = []
        for part in parts:
            sub = _lookup_single_canonical(part)
            if sub is None:
                if strict:
                    known = ", ".join(sorted(CANONICAL_LINES))
                    raise ValueError(
                        f"Unknown emission-line component {part!r} in {raw!r}. "
                        f"Known canonical lines: {known}."
                    )
                return None
            resolved_parts.append(sub)

        ordered_comps: list[str] = []
        for sub in resolved_parts:
            for comp in sub.components:
                if comp not in ordered_comps:
                    ordered_comps.append(comp)
        canon_blend = "+".join(sub.name for sub in resolved_parts)
        return LineSpec(
            name=f"{canon_blend}_broad" if is_broad else canon_blend,
            wave=resolved_parts[0].wave,
            components=tuple(ordered_comps),
            is_broad=is_broad,
        )

    # Should we just enforce this all the time? Might make it more
    # difficult for users switching from other packages though
    if strict:
        known = ", ".join(sorted(CANONICAL_LINES))
        raise ValueError(
            f"Unknown emission line {raw!r}. Use a canonical name (e.g. "
            f"'Ha+NII', 'OIII-5007', 'Hb', 'PaB') or a custom dict with "
            f"'name' and 'wave'. Known canonical lines: {known}."
        )
    return None


def parse_line_request(
    emline: str | LineSpec | Mapping[str, Any] | list[Any] | tuple[Any, ...],
) -> list[LineSpec]:
    """
    Parse one or more emission-line specifications into `LineSpec` objects.

    Unlike ``resolve_line(..., strict=True)``, unrecognised raw strings
    (such as custom Cloudy or backend-native template names) are preserved
    as fallback `LineSpec` objects rather than raising, allowing individual
    samplers to attempt native pass-through matching.

    Parameters
    ----------
    emline : str, LineSpec, Mapping, or sequence thereof
        Single line identifier or sequence of line identifiers.

    Returns
    -------
    list[LineSpec]
        Normalised list of `LineSpec` entries.
    """
    if isinstance(emline, (str, LineSpec, Mapping)):
        items: list[Any] = [emline]
    else:
        items = list(emline)
    return [resolve_line(item, strict=False) for item in items]


# Backwards-compatible JWST/NIRISS emission-line table mapping canonical
# names to legacy Cloudy and `grizli` keys with rest-frame vacuum
# wavelengths. Should swap to `DEFAULT_USE_LINES` and `resolve_line` in
# any new code.
CLOUDY_LINE_MAP: list[dict[str, Any]] = [
    # Paschen series
    {
        "cloudy": ["H  1  1.87510m"],
        "grizli": "PaA",
        "name": "PaA",
        "wave": CANONICAL_ATOMIC_LINES["PaA"].wave,
    },
    {
        "cloudy": ["H  1  1.28181m"],
        "grizli": "PaB",
        "name": "PaB",
        "wave": CANONICAL_ATOMIC_LINES["PaB"].wave,
    },
    {
        "cloudy": ["H  1  1.09381m"],
        "grizli": "PaG",
        "name": "PaG",
        "wave": CANONICAL_ATOMIC_LINES["PaG"].wave,
    },
    {
        "cloudy": ["H  1  1.00494m"],
        "grizli": "PaD",
        "name": "PaD",
        "wave": CANONICAL_ATOMIC_LINES["PaD"].wave,
    },
    # Balmer Series
    {
        "cloudy": [
            "H  1  6562.80A",
            "N  2  6583.45A",
            "N  2  6548.05A",
        ],
        "grizli": "Ha+NII",
        "name": "Ha",
        "wave": CANONICAL_ATOMIC_LINES["Ha"].wave,
    },
    {
        "cloudy": ["H  1  4861.32A"],
        "grizli": "Hb",
        "name": "Hb",
        "wave": CANONICAL_ATOMIC_LINES["Hb"].wave,
    },
    # Oxygen
    {
        "cloudy": ["O  3  5006.84A"],
        "grizli": "OIII-5007",
        "name": "OIII-5007",
        "wave": CANONICAL_ATOMIC_LINES["OIII-5007"].wave,
    },
    {
        "cloudy": ["O  3  4958.91A"],
        "grizli": "OIII-4959",
        "name": "OIII-4959",
        "wave": CANONICAL_ATOMIC_LINES["OIII-4959"].wave,
    },
    {
        "cloudy": ["O  3  4363.21A"],
        "grizli": "OIII-4363",
        "name": "OIII-4363",
        "wave": CANONICAL_ATOMIC_LINES["OIII-4363"].wave,
    },
    {
        "cloudy": [
            "O  2  3726.03A",
            "O  2  3728.81A",
        ],
        "grizli": "OII",
        "name": "OII",
        "wave": CANONICAL_BLENDS["OII"].wave,
    },
    # Sulphur
    {
        "cloudy": ["S  3  9530.62A"],
        "grizli": "SIII-9531",
        "name": "SIII-9531",
        "wave": CANONICAL_ATOMIC_LINES["SIII-9531"].wave,
    },
    {
        "cloudy": ["S  3  9068.62A"],
        "grizli": "SIII-9068",
        "name": "SIII-9069",
        "wave": CANONICAL_ATOMIC_LINES["SIII-9069"].wave,
    },
    {
        "cloudy": [
            "S  2  6730.82A",
            "S  2  6716.44A",
        ],
        "grizli": "SII",
        "name": "SII",
        "wave": CANONICAL_BLENDS["SII"].wave,
    },
    {
        "cloudy": ["S  3  6312.06A"],
        "grizli": "SIII-6314",
        "name": "SIII-6312",
        "wave": CANONICAL_ATOMIC_LINES["SIII-6312"].wave,
    },
    # Helium
    {
        "cloudy": ["Blnd  1.08302m"],
        "grizli": "HeI-1083",
        "name": "HeI-10830",
        "wave": CANONICAL_ATOMIC_LINES["HeI-10830"].wave,
    },
    {
        "cloudy": ["Blnd  5875.66A"],
        "grizli": "HeI-5877",
        "name": "HeI-5876",
        "wave": CANONICAL_ATOMIC_LINES["HeI-5876"].wave,
    },
    {
        "cloudy": ["He 1  3888.64A"],
        "grizli": "HeI-3889",
        "name": "HeI-3889",
        "wave": CANONICAL_ATOMIC_LINES["HeI-3889"].wave,
    },
    {
        "cloudy": ["Ne 3  3868.76A"],
        "grizli": "NeIII-3867",
        "name": "NeIII-3869",
        "wave": CANONICAL_ATOMIC_LINES["NeIII-3869"].wave,
    },
]
