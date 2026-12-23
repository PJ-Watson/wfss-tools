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
from dataclasses import dataclass

__all__ = [
    "LineSpec",
    "CANONICAL_ATOMIC_LINES",
    "CANONICAL_BLENDS",
    "CANONICAL_LINES",
    "DEFAULT_USE_LINES",
    "normalise_line_token",
    "resolve_line",
]


@dataclass(frozen=True)
class LineSpec:
    """
    The canonical representation of an atomic or blended emission line.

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
    """

    name: str
    wave: float
    components: tuple[str, ...] = ()
    is_broad: bool = False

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
        Raw emission-line identifier.

    Returns
    -------
    str
        Lowercase alphanumeric lookup token.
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
# Includes standard and grizli variants, CIGALE names are automatically
# registered after normalisation.
# This _should_ cover all combinations I can think of, but I'm sure I'll
# be pleasantly surprised by user input
_ALIAS_TO_CANONICAL: dict[str, str] = {
    # Hydrogen transcribed greek letters
    "lyalpha": "Lya",
    "halpha": "Ha",
    "hbeta": "Hb",
    "hgamma": "Hg",
    "hdelta": "Hd",
    "hepsilon": "H7",
    "paalpha": "PaA",
    "pabeta": "PaB",
    "pagamma": "PaG",
    "padelta": "PaD",
    "bralpha": "BrA",
    "brbeta": "BrB",
    "brgamma": "BrG",
    # Common shorthand / grizli / air-vs-vac rounded variants
    "nv": "NV-1240",
    "civ": "CIV-1549",
    "ciii1906x": "CIII",
    "ciii1906": "CIII-1907",
    "ciii1908": "CIII-1909",
    "mgii2799": "MgII",
    "nevi3426": "NeV-3426",  # grizli legacy typo for [NeV] 3426
    "oii3727": "OII",
    "neiii3867": "NeIII-3869",
    "neiii3968": "NeIII-3967",
    "hei4472": "HeI-4471",
    "heii4687": "HeII-4686",
    "oiii4960": "OIII-4959",
    "oiii5008": "OIII-5007",
    "oi5578": "OI-5577",
    "hei5877": "HeI-5876",
    "oi6302": "OI-6300",
    "siii6314": "SIII-6312",
    "nii6549": "NII-6548",
    "nii6583": "NII-6584",
    "nii6585": "NII-6584",
    "hei6680": "HeI-6678",
    "sii6717": "SII-6716",
    "sii6718": "SII-6716",
    "ariii7138": "ArIII-7136",
    "oii7323": "OII-7320",
    "oii7332": "OII-7330",
    "ariii7753": "ArIII-7751",
    "siii9068": "SIII-9069",
    "siii9530": "SIII-9531",
    "hei1083": "HeI-10830",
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
    canon = _ALIAS_TO_CANONICAL.get(normalise_line_token(stripped))
    return CANONICAL_LINES[canon] if canon is not None else None


def resolve_line(entry: str | LineSpec) -> LineSpec:
    """
    Resolve a canonical name, alias, blend, or `LineSpec`.

    This currently supports:

    * Canonical names and common `grizli` / CIGALE / human aliases
      (e.g. ``"Ha"``, ``"OIII-5007"``, ``"[OIII] 5007"``, ``"HeI-1083"``,
      ``"line.Halpha"``, ``"line.OIII-500.7"``).
    * Explicit blends separated by ``"+"`` (e.g. ``"Ha+NII"``,
      ``"Hb+OIII"``, ``"OIII-4959+OIII-5007"``).
    * Broad kinematic qualifiers (e.g. ``"Ha_broad"``, ``"broad Ha"``,
      ``"agn_broad_Hb"``).
    * Already-constructed `LineSpec` instances (returned unchanged).

    Parameters
    ----------
    entry : str or LineSpec
        Line identifier or pre-constructed `LineSpec` to normalise.

    Returns
    -------
    LineSpec
        Normalised canonical line specification.

    Raises
    ------
    ValueError
        If a string line identifier is empty, malformed, or not recognised.
    TypeError
        If ``entry`` is neither a ``str`` nor a `LineSpec`.
    """
    if isinstance(entry, LineSpec):
        return entry

    if not isinstance(entry, str):
        raise TypeError(
            f"Unsupported emission-line entry of type {type(entry).__name__!r}; "
            "expected str or LineSpec."
        )

    stripped = entry.strip()
    if not stripped:
        raise ValueError("Emission-line name cannot be empty.")

    is_broad, inner = _strip_broad_qualifier(stripped)

    if "+" in inner:
        if inner in CANONICAL_LINES:
            direct = CANONICAL_LINES[inner]
            if is_broad:
                return LineSpec(
                    name=f"{direct.name}_broad",
                    wave=direct.wave,
                    components=direct.components,
                    is_broad=True,
                )
            return direct
        parts = [p.strip() for p in inner.split("+")]
        if any(not p for p in parts):
            raise ValueError(f"Malformed blended line specification: {entry!r}.")
        resolved_parts: list[LineSpec] = []
        for part in parts:
            sub = _lookup_single_canonical(part)
            if sub is None:
                known = ", ".join(sorted(CANONICAL_LINES))
                raise ValueError(
                    f"Unknown emission-line component {part!r} in {entry!r}. "
                    f"Known canonical lines: {known}."
                )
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

    known = ", ".join(sorted(CANONICAL_LINES))
    raise ValueError(
        f"Unknown emission line {entry!r}. Use a canonical name (e.g. "
        f"'Ha+NII', 'OIII-5007', 'Hb', 'PaB') or a LineSpec. "
        f"Known canonical lines: {known}."
    )
