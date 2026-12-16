"""Centralised TOML configuration loading, dataclasses, and path/core resolution."""

from __future__ import annotations

import copy
import math
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from os import PathLike
from pathlib import Path
from typing import Any, Self, TypeVar

__all__ = [
    "ConfigSection",
    "PluginSection",
    "WorkflowConfig",
    "PathsConfig",
    "ResourcesConfig",
    "ImagingConfig",
    "BackendConfig",
    "SEDConfig",
    "SamplerConfig",
    "NNLSConfig",
    "FittingConfig",
    "WFSSConfig",
    "load_config",
    "normalise_config",
    "resolve_n_cores",
    "resolve_paths",
    "validate_bool",
    "validate_str",
    "validate_int",
    "validate_number",
    "validate_core_spec",
    "validate_mapping",
    "validate_path_str",
]

_TConfig = TypeVar("_TConfig", bound="ConfigSection")


def _to_plain_dict(obj: Any) -> Any:
    """Recursively convert ``Mapping`` objects to plain ``dict`` instances."""
    if isinstance(obj, Mapping):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain_dict(v) for v in obj]
    return copy.deepcopy(obj)


def _strip_none(obj: Any) -> Any:
    """
    Recursively drop ``None`` values from mappings for TOML serialisation.
    """
    if isinstance(obj, Mapping):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


def validate_bool(value: Any, name: str) -> bool:
    """
    Validate that ``value`` is a boolean.

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.

    Returns
    -------
    bool
        Validated boolean value.
    """
    if not isinstance(value, bool):
        raise ValueError(f"`{name}` must be a bool, got {type(value).__name__}.")
    return value


def validate_str(value: Any, name: str, *, allow_empty: bool = True) -> str:
    """
    Validate that ``value`` is a string.

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.
    allow_empty : bool, optional
        If ``False``, reject empty or whitespace-only strings. Default is
        ``True``.

    Returns
    -------
    str
        Validated string value.
    """
    if not isinstance(value, str):
        raise ValueError(f"`{name}` must be a str, got {type(value).__name__}.")
    if not allow_empty and not value.strip():
        raise ValueError(f"`{name}` must be a non-empty string.")
    return value


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    allow_whole_float: bool = False,
) -> int:
    """
    Validate an integer scalar, explicitly rejecting booleans.

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.
    min_value : int | None, optional
        Inclusive lower bound, if enforced. Default is ``None``.
    allow_whole_float : bool, optional
        If ``True``, accept whole-number floats such as ``5e4``. Default
        is ``False``.

    Returns
    -------
    int
        Validated integer value.
    """
    if isinstance(value, bool):
        raise ValueError(f"`{name}` must be an integer, got bool ({value}).")
    if isinstance(value, int):
        out = int(value)
    elif allow_whole_float and isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"`{name}` must be a whole integer, got {value}.")
        out = int(value)
    else:
        raise ValueError(f"`{name}` must be an integer, got {type(value).__name__}.")

    if min_value is not None and out < min_value:
        raise ValueError(f"`{name}` must be >= {min_value}, got {out}.")
    return out


def validate_number(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
    as_float: bool = False,
) -> int | float:
    """
    Validate a finite numeric scalar, explicitly rejecting booleans.

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.
    min_value : float | None, optional
        Inclusive lower bound, if enforced. Default is ``None``.
    strictly_positive : bool, optional
        If ``True``, require ``value > 0``. Default is ``False``.
    as_float : bool, optional
        If ``True``, always return ``float``. Default is ``False``.

    Returns
    -------
    int | float
        Validated finite numeric value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"`{name}` must be a number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"`{name}` must be finite, got {value}.")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"`{name}` must be > 0, got {value}.")
    if min_value is not None and fval < min_value:
        raise ValueError(f"`{name}` must be >= {min_value}, got {value}.")
    if as_float:
        return fval
    return int(value) if isinstance(value, int) else fval


def validate_core_spec(value: Any, name: str) -> int:
    """
    Validate a CPU core specification (``-1`` or an integer ``>= 1``).

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.

    Returns
    -------
    int
        Validated CPU core specification.
    """
    out = validate_int(value, name)
    if out != -1 and out < 1:
        raise ValueError(f"`{name}` must be -1 or an integer >= 1, got {out}.")
    return out


def validate_mapping(value: Any, name: str) -> dict[str, Any]:
    """
    Validate a mapping and copy it into a plain dictionary.

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.

    Returns
    -------
    dict[str, Any]
        Plain dictionary copy of ``value``.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"`{name}` must be a mapping, got {type(value).__name__}.")
    return _to_plain_dict(value)


def validate_path_str(value: Any, name: str) -> str:
    """
    Validate a string or ``PathLike`` value and return it as a string.

    Parameters
    ----------
    value : Any
        Value to validate.
    name : str
        Dotted configuration key name for error messages.

    Returns
    -------
    str
        String representation of the path.
    """
    if not isinstance(value, (str, PathLike)):
        raise ValueError(
            f"`{name}` must be a string or PathLike, got {type(value).__name__}."
        )
    return str(value)


def _is_sequence_like(value: Any) -> bool:
    """
    ``True`` for sequences or array-likes, excluding strings/mappings.
    """
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    return isinstance(value, Sequence) or hasattr(value, "__iter__")


def _validate_spec_wavs(value: Any) -> list[float] | None:
    """Validate ``sampler.spec_wavs``."""
    if value is None:
        return None
    if not _is_sequence_like(value):
        raise ValueError(
            "`sampler.spec_wavs` must be a 1D sequence of numbers, "
            f"got {type(value).__name__}."
        )
    items = list(value)
    if not items:
        raise ValueError("`sampler.spec_wavs` must not be empty.")
    return [
        float(validate_number(v, "sampler.spec_wavs[]", strictly_positive=True))
        for v in items
    ]


def _validate_use_lines(value: Any) -> list[dict[str, Any]] | None:
    """Validate ``fitting.use_lines``."""
    if value is None:
        return None
    if not _is_sequence_like(value):
        raise ValueError("`fitting.use_lines` must be a list of line dictionaries.")
    items = list(value)
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"`fitting.use_lines[{idx}]` must be a mapping, "
                f"got {type(entry).__name__}."
            )
        line = _to_plain_dict(entry)
        if "wave" not in line:
            raise ValueError(
                f"`fitting.use_lines[{idx}]` is missing required key 'wave'."
            )
        line["wave"] = float(
            validate_number(
                line["wave"], f"fitting.use_lines[{idx}].wave", strictly_positive=True
            )
        )
        if not any(k in line for k in ("name", "grizli", "cloudy")):
            raise ValueError(
                f"`fitting.use_lines[{idx}]` must define at least one of "
                "'name', 'grizli', or 'cloudy'."
            )
        out.append(line)
    return out


def _validate_nnls_pair_or_scalar(
    value: Any,
    name: str,
    *,
    is_int: bool,
) -> int | float | list[int] | list[float]:
    """Validate ``fitting.nnls.iters`` or ``fitting.nnls.tol``."""
    if _is_sequence_like(value):
        seq = list(value)
        if len(seq) not in (1, 2):
            raise ValueError(
                f"`{name}` sequence must have 1 or 2 elements, got {len(seq)}."
            )
        if is_int:
            return [
                validate_int(v, f"{name}[]", min_value=1, allow_whole_float=True)
                for v in seq
            ]
        return [
            float(validate_number(v, f"{name}[]", strictly_positive=True)) for v in seq
        ]

    if is_int:
        return validate_int(value, name, min_value=1, allow_whole_float=True)
    return float(validate_number(value, name, strictly_positive=True))


@dataclass
class ConfigSection:
    """
    Base dataclass providing unknown-key rejection and dict round-trips.
    """

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | ConfigSection | None = None) -> Self:
        """
        Construct and validate a configuration section from a mapping.

        Parameters
        ----------
        data : Mapping[str, Any] | ConfigSection | None, optional
            Raw mapping of section fields, an existing instance of ``cls``,
            or ``None`` for defaults.

        Returns
        -------
        Self
            A validated section instance.
        """
        if data is None:
            return cls()
        if isinstance(data, cls):
            return copy.deepcopy(data)
        if not isinstance(data, Mapping):
            raise ValueError(
                f"`{cls.__name__}` expects a mapping, got {type(data).__name__}."
            )

        valid = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid)
        if unknown:
            raise ValueError(
                f"Unknown key(s) for {cls.__name__}: {unknown}. "
                f"Valid keys: {sorted(valid)}."
            )
        kwargs = {k: _to_plain_dict(v) for k, v in data.items()}
        return cls(**kwargs)

    def to_dict(self, *, drop_none: bool = False) -> dict[str, Any]:
        """
        Serialise the section to a plain dictionary.

        Parameters
        ----------
        drop_none : bool, optional
            If ``True``, omit keys whose value is ``None`` (recursively in
            nested mappings) so the output can be dumped directly to TOML.
            Default is ``False``.

        Returns
        -------
        dict[str, Any]
            Plain dictionary representation of this section.
        """
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, ConfigSection):
                val_out: Any = val.to_dict(drop_none=drop_none)
            elif drop_none:
                val_out = _strip_none(copy.deepcopy(val))
            else:
                val_out = copy.deepcopy(val)

            if drop_none and val_out is None:
                continue
            out[f.name] = val_out
        return out


@dataclass
class PluginSection(ConfigSection):
    """
    Configuration section holding shared core fields and plugin subtables.

    Why is this necessary? We might want to validate some of the core
    fields quickly in the main manager, but not import all the plugin
    dependencies. The subtables can be validated by the individual plugin.
    This also separates the responsibilities - any new plugin (e.g. a
    CIGALE 2D SED fitter) should also come with its own `ConfigSection`
    dataclass, and any custom validation required. Obviously this makes
    adding a new module less prone to errors, since only one file needs to
    be updated and maintained, rather than hardcoding a bunch of parameters
    and their defaults within this script.

    Attributes
    ----------
    plugins : dict[str, dict[str, Any]]
        Raw mapping of plugin subtable names to their configuration dicts.
    """

    plugins: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.plugins, Mapping):
            raise ValueError(
                f"`{type(self).__name__}.plugins` must be a mapping, "
                f"got {type(self.plugins).__name__}."
            )
        normalised_plugins: dict[str, dict[str, Any]] = {}
        for pname, pcfg in self.plugins.items():
            if not isinstance(pname, str) or not pname.strip():
                raise ValueError(
                    f"Plugin subtable name in `{type(self).__name__}` must be "
                    f"a non-empty string, got {pname!r}."
                )
            if not isinstance(pcfg, Mapping):
                raise ValueError(
                    f"Plugin subtable `[{pname}]` in `{type(self).__name__}` must "
                    f"be a mapping, got {type(pcfg).__name__}."
                )
            normalised_plugins[pname] = _to_plain_dict(pcfg)
        self.plugins = normalised_plugins

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | PluginSection | None = None) -> Self:
        """
        Construct a plugin section from a TOML-like mapping.

        Core scalar fields are validated strictly against the dataclass
        fields, while nested mapping keys (or an explicit ``"plugins"``
        dictionary) are preserved under ``self.plugins``.

        Parameters
        ----------
        data : Mapping[str, Any] | PluginSection | None, optional
            Raw mapping of core fields and plugin subtables, an existing
            instance of ``cls``, or ``None`` for defaults.

        Returns
        -------
        Self
            A validated plugin section instance.
        """
        if data is None:
            return cls()
        if isinstance(data, cls):
            return copy.deepcopy(data)
        if not isinstance(data, Mapping):
            raise ValueError(
                f"`{cls.__name__}` expects a mapping, got {type(data).__name__}."
            )

        core_fields = {f.name for f in fields(cls)} - {"plugins"}
        core_kwargs: dict[str, Any] = {}
        plugins: dict[str, dict[str, Any]] = {}
        unknown_scalars: list[str] = []

        if "plugins" in data:
            raw_plugins = data["plugins"]
            if not isinstance(raw_plugins, Mapping):
                raise ValueError(
                    f"`{cls.__name__}.plugins` must be a mapping, "
                    f"got {type(raw_plugins).__name__}."
                )
            for pname, pcfg in raw_plugins.items():
                if not isinstance(pcfg, Mapping):
                    raise ValueError(
                        f"Plugin subtable `{pname}` in `{cls.__name__}` must be "
                        f"a mapping, got {type(pcfg).__name__}."
                    )
                plugins[str(pname)] = _to_plain_dict(pcfg)

        for key, val in data.items():
            if key == "plugins":
                continue
            if key in core_fields:
                core_kwargs[key] = _to_plain_dict(val)
            elif isinstance(val, Mapping):
                plugins[str(key)] = _to_plain_dict(val)
            else:
                unknown_scalars.append(str(key))

        if unknown_scalars:
            raise ValueError(
                f"Unknown key(s) for {cls.__name__}: {sorted(unknown_scalars)}. "
                f"Valid core keys: {sorted(core_fields)}; plugin-specific options "
                "belong under a nested `[<section>.<plugin_name>]` table."
            )

        return cls(**core_kwargs, plugins=plugins)

    def to_dict(self, *, drop_none: bool = False) -> dict[str, Any]:
        """
        Serialise core fields and unpack plugin subtables into one mapping.

        Parameters
        ----------
        drop_none : bool, optional
            If ``True``, omit ``None`` values so the output is TOML-safe.
            Default is ``False``.

        Returns
        -------
        dict[str, Any]
            Plain dictionary with core keys and unpacked plugin subtables.
        """
        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "plugins":
                continue
            val = getattr(self, f.name)
            val_out = (
                _strip_none(copy.deepcopy(val)) if drop_none else copy.deepcopy(val)
            )
            if drop_none and val_out is None:
                continue
            out[f.name] = val_out

        for pname, pcfg in self.plugins.items():
            out[pname] = (
                _strip_none(copy.deepcopy(pcfg)) if drop_none else copy.deepcopy(pcfg)
            )
        return out

    def plugin_dict(self, name: str) -> dict[str, Any]:
        """
        Return a deep copy of the raw dictionary for plugin ``name``.

        Parameters
        ----------
        name : str
            Registered plugin subtable name.

        Returns
        -------
        dict[str, Any]
            Plugin dictionary, or an empty dictionary if omitted.
        """
        return copy.deepcopy(self.plugins.get(name, {}))

    def plugin_config(self, name: str, config_cls: type[_TConfig]) -> _TConfig:
        """
        Parse and validate plugin ``name`` using ``config_cls``.

        Parameters
        ----------
        name : str
            Registered plugin subtable name.
        config_cls : type[ConfigSection]
            Plugin dataclass schema used to validate the subtable.

        Returns
        -------
        ConfigSection
            The validated plugin configuration dataclass instance.
        """
        return config_cls.from_dict(self.plugins.get(name))


@dataclass
class WorkflowConfig(ConfigSection):
    """
    Top-level workflow metadata and shared random seed.

    Attributes
    ----------
    title : str
        A descriptive label for the specific configuration, e.g.
        ``"GLASS/NIRISS reduction v4 (bagpipes continuity SFH)"``.
    field_name : str
        The survey or field identifier used in filenames and beam metadata.
    seed : int
        The base pseudorandom number generator (PRNG) seed, inherited by
        both Stage 2 and Stage 3 unless overridden. Useful for both testing
        and reproducing previous results.
    """

    title: str = ""
    field_name: str = ""
    seed: int = 2744

    def __post_init__(self) -> None:
        self.title = validate_str(self.title, "workflow.title")
        self.field_name = validate_str(self.field_name, "workflow.field_name")
        self.seed = validate_int(self.seed, "workflow.seed")


@dataclass
class PathsConfig(ConfigSection):
    """
    The input and output directory configuration.

    Attributes
    ----------
    root_dir : str
        The base directory from which all other paths will be resolved.
    out_dir : str
        The output directory.
    extractions_dir : str
        The directory in which the raw extractions data are expected to
        reside, e.g. ``grizli_home/Extractions``.
    info_dict : str
        The path to the YAML file mapping filter names to
        science/variance maps and (optionally) PSFs.
    binned_data_dir : str
        Optional custom Stage 1 output directory relative to ``root_dir``.
    multiregion_dir : str
        Optional custom Stage 3 output directory relative to ``root_dir``.
    temp_dir : str
        Optional scratch directory relative to ``root_dir``, only used for
        memory-mapping large arrays if requested.
    """

    root_dir: str = "."
    out_dir: str = "."
    extractions_dir: str = "."
    info_dict: str = ""
    binned_data_dir: str = ""
    multiregion_dir: str = ""
    temp_dir: str = ""

    def __post_init__(self) -> None:
        for f in fields(self):
            setattr(
                self,
                f.name,
                validate_path_str(getattr(self, f.name), f"paths.{f.name}"),
            )


@dataclass
class ResourcesConfig(ConfigSection):
    """
    The global computing budget inherited by workflow stages.

    Attributes
    ----------
    n_cores : int
        The shared CPU core budget (``-1`` uses the process
        CPU affinity count).
    max_workers : int
        Maximum galaxy worker processes in batch execution (``0`` = auto).
    """

    n_cores: int = -1
    max_workers: int = 0

    def __post_init__(self) -> None:
        self.n_cores = validate_core_spec(self.n_cores, "resources.n_cores")
        self.max_workers = validate_int(
            self.max_workers, "resources.max_workers", min_value=0
        )


@dataclass
class ImagingConfig(ConfigSection):
    """
    Stage 1 image alignment and spatial binning configuration.

    Attributes
    ----------
    reproject_method : str
        Direct-image reprojection method (``"exact"`` or ``"subpixel"``).
    subpixel_sampling : int
        Subpixel oversampling factor used when
        ``reproject_method == "subpixel"``.
    bin_scheme : str
        The spatial binning scheme (``"colour"``, ``"hexbin"``, or
        ``"powerbin"``).
    target_sn : int | float
        The target S/N per spatial bin.
    sn_filter : str
        The name of the filter in ``info_dict`` used to estimate S/N.
    bin_diameter : int | float
        The minimum pixel bin diameter for ``"hexbin"`` and ``"powerbin"``.
    bin_kwargs : dict[str, Any]
        Any dditional keyword arguments forwarded to the binning routines.
    bounding_cutout_kwargs : dict[str, Any]
        Any additional keyword arguments forwarded to cutout bounding
        calculation.
    overwrite_beams : bool
        If ``True``, regenerate and overwrite existing aligned/stacked
        beams.
    overwrite_images : bool
        If ``True``, regenerate and overwrite existing aligned image
        cutouts.
    overwrite_bins : bool
        If ``True``, regenerate and overwrite existing binned photometry
        FITS files.
    n_cores : int | None
        Stage 1 CPU core override (inherits ``resources.n_cores`` if
        ``None``).
    n_workers : int | None
        Optional Stage 1 batch worker cap.
    """

    reproject_method: str = "exact"
    subpixel_sampling: int = 5
    bin_scheme: str = "colour"
    target_sn: int | float = 10
    sn_filter: str = ""
    bin_diameter: int | float = 3
    bin_kwargs: dict[str, Any] = field(default_factory=dict)
    bounding_cutout_kwargs: dict[str, Any] = field(default_factory=dict)
    overwrite_beams: bool = False
    overwrite_images: bool = False
    overwrite_bins: bool = False
    n_cores: int | None = None
    n_workers: int | None = None

    def __post_init__(self) -> None:
        self.reproject_method = validate_str(
            self.reproject_method, "imaging.reproject_method", allow_empty=False
        )
        if self.reproject_method not in {"exact", "subpixel"}:
            raise ValueError(
                "`imaging.reproject_method` must be 'exact' or 'subpixel', "
                f"got '{self.reproject_method}'."
            )
        self.subpixel_sampling = validate_int(
            self.subpixel_sampling, "imaging.subpixel_sampling", min_value=1
        )
        self.bin_scheme = validate_str(
            self.bin_scheme, "imaging.bin_scheme", allow_empty=False
        )
        if self.bin_scheme not in {"colour", "hexbin", "powerbin"}:
            raise ValueError(
                "`imaging.bin_scheme` must be 'colour', 'hexbin', or 'powerbin', "
                f"got '{self.bin_scheme}'."
            )
        self.target_sn = validate_number(
            self.target_sn, "imaging.target_sn", strictly_positive=True
        )
        self.sn_filter = validate_str(self.sn_filter, "imaging.sn_filter")
        self.bin_diameter = validate_number(
            self.bin_diameter, "imaging.bin_diameter", strictly_positive=True
        )
        self.bin_kwargs = validate_mapping(self.bin_kwargs, "imaging.bin_kwargs")
        self.bounding_cutout_kwargs = validate_mapping(
            self.bounding_cutout_kwargs, "imaging.bounding_cutout_kwargs"
        )
        self.overwrite_beams = validate_bool(
            self.overwrite_beams, "imaging.overwrite_beams"
        )
        self.overwrite_images = validate_bool(
            self.overwrite_images, "imaging.overwrite_images"
        )
        self.overwrite_bins = validate_bool(
            self.overwrite_bins, "imaging.overwrite_bins"
        )
        if self.n_cores is not None:
            self.n_cores = validate_core_spec(self.n_cores, "imaging.n_cores")
        if self.n_workers is not None:
            self.n_workers = validate_int(
                self.n_workers, "imaging.n_workers", min_value=1
            )


@dataclass
class BackendConfig(PluginSection):
    """
    Observational data backend selection and plugin subtables.

    Attributes
    ----------
    type : str
        The registered `~wfss_tools.backends.base.SpectralDataModel`
        identifier.
    plugins : dict[str, dict[str, Any]]
        Plugin-specific subtables keyed by backend identifier.
    """

    type: str = "grizli_multibeam"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.type = validate_str(self.type, "backend.type", allow_empty=False)


@dataclass
class SEDConfig(PluginSection):
    """
    Stage 2 SED fitting envelope and plugin subtables.

    Attributes
    ----------
    method : str
        The registered `~wfss_tools.sed.base.SEDFitter2D` identifier.
    z_range : float
        Half-width of uniform redshift prior window around ``obj_z``.
    overwrite_fit : bool
        If ``True``, overwrite existing Stage 2 fit outputs.
    seed : int | None
        Stage 2 PRNG seed override (inherits ``workflow.seed`` if
        ``None``).
    n_cores : int | None
        Stage 2 CPU core budget (inherits ``resources.n_cores`` if
        ``None``).
    n_workers : int | None
        Optional Stage 2 batch worker cap.
    plugins : dict[str, dict[str, Any]]
        Plugin-specific subtables keyed by SED fitter name.
    """

    method: str = "bagpipes"
    z_range: float = 0.005
    overwrite_fit: bool = False
    seed: int | None = None
    n_cores: int | None = None
    n_workers: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.method = (
            validate_str(self.method, "sed.method", allow_empty=False).strip().lower()
        )
        self.z_range = validate_number(
            self.z_range, "sed.z_range", min_value=0.0, as_float=True
        )
        self.overwrite_fit = validate_bool(self.overwrite_fit, "sed.overwrite_fit")
        if self.seed is not None:
            self.seed = validate_int(self.seed, "sed.seed")
        if self.n_cores is not None:
            self.n_cores = validate_core_spec(self.n_cores, "sed.n_cores")
        if self.n_workers is not None:
            self.n_workers = validate_int(self.n_workers, "sed.n_workers", min_value=1)


@dataclass
class SamplerConfig(PluginSection):
    """
    Shared spectral template sampler settings and plugin subtables.

    Attributes
    ----------
    veldisp : float
        Assumed velocity dispersion in km/s when synthesising templates.
    spec_wavs : list[float] | None
        Optional explicit observed-frame wavelength grid in Angstroms.
    cache_all_spectra : bool
        If ``True``, pre-generate all unique posterior spectra upfront.
    plugins : dict[str, dict[str, Any]]
        Plugin-specific subtables keyed by sampler name.
    """

    veldisp: float = 50.0
    spec_wavs: list[float] | None = None
    cache_all_spectra: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.veldisp = validate_number(
            self.veldisp, "sampler.veldisp", strictly_positive=True, as_float=True
        )
        self.spec_wavs = _validate_spec_wavs(self.spec_wavs)
        self.cache_all_spectra = validate_bool(
            self.cache_all_spectra, "sampler.cache_all_spectra"
        )


@dataclass
class NNLSConfig(ConfigSection):
    """
    Stage 3 non-negative least-squares solver configuration.

    Attributes
    ----------
    method : str
        NNLS solver backend (``"adelie"`` or ``"scipy"``).
    iters : int | list[int]
        The maximum number of iterations to use for the solver, or a pair
        of limits as ``[coarse, final_refit]``.
    tol : float | list[float]
        The convergence tolerance or a ``[coarse, final_refit]`` pair.
    gram_polish : bool
        If ``True``, refine the sparse solution via Gram-matrix coordinate
        descent.
    threads : int | None
        Explicit OpenMP thread override for ``adelie``.
    """

    method: str = "adelie"
    iters: int | list[int] = 100
    tol: float | list[float] = 1e-4
    gram_polish: bool = True
    threads: int | None = None

    def __post_init__(self) -> None:
        self.method = (
            validate_str(self.method, "fitting.nnls.method", allow_empty=False)
            .strip()
            .lower()
        )
        if self.method not in {"adelie", "scipy"}:
            raise ValueError(
                "`fitting.nnls.method` must be 'adelie' or 'scipy', "
                f"got '{self.method}'."
            )
        self.iters = _validate_nnls_pair_or_scalar(
            self.iters, "fitting.nnls.iters", is_int=True
        )
        self.tol = _validate_nnls_pair_or_scalar(
            self.tol, "fitting.nnls.tol", is_int=False
        )
        self.gram_polish = validate_bool(self.gram_polish, "fitting.nnls.gram_polish")
        if self.threads is not None:
            self.threads = validate_core_spec(self.threads, "fitting.nnls.threads")


@dataclass
class FittingConfig(ConfigSection):
    """
    Stage 3 forward-modelled multi-region spectral fitting configuration.

    Attributes
    ----------
    fit_background : bool
        Include additive per-beam background nuisance vectors.
    poly_order : int
        Continuum polynomial nuisance order.
    n_region_samples : int
        Posterior template draws per spatial region per iteration.
    n_iters : int
        Number of Monte Carlo sampling iterations.
    n_shifted : int
        Number of cross-region offset draws per region.
    n_shifted_samples : int
        Number of templates drawn per shifted region.
    seed : int | None
        Stage 3 PRNG seed override (inherits ``workflow.seed`` if
        ``None``).
    memmap : bool
        If the fit falls back to a dense design matrix, use a disk memmap
        file as the buffer rather than storing this array in memory.
    overwrite : bool
        Overwrite existing fit checkpoints instead of resuming.
    checkpoint_interval : int
        Write iteration progress table every N iterations.
    save_stacks : bool
        Export stacked 2D science and model FITS files.
    save_lines : bool
        Export drizzled 2D emission-line FITS and PNG maps.
    use_lines : list[dict[str, Any]] | None
        Optional custom emission-line list overriding ``CLOUDY_LINE_MAP``.
    n_cores : int | None
        Stage 3 CPU core override (inherits ``resources.n_cores`` if
        ``None``).
    n_workers : int | None
        Optional Stage 3 batch worker cap.
    nnls : NNLSConfig
        Nested NNLS solver configuration.
    """

    fit_background: bool = True
    poly_order: int = 0
    n_region_samples: int = 3
    n_iters: int = 10
    n_shifted: int = 2
    n_shifted_samples: int = 1
    seed: int | None = None
    memmap: bool = False
    overwrite: bool = False
    checkpoint_interval: int = 1
    save_stacks: bool = True
    save_lines: bool = True
    use_lines: list[dict[str, Any]] | None = None
    n_cores: int | None = None
    n_workers: int | None = None
    nnls: NNLSConfig = field(default_factory=NNLSConfig)

    def __post_init__(self) -> None:
        self.fit_background = validate_bool(
            self.fit_background, "fitting.fit_background"
        )
        self.poly_order = validate_int(
            self.poly_order, "fitting.poly_order", min_value=0
        )
        self.n_region_samples = validate_int(
            self.n_region_samples, "fitting.n_region_samples", min_value=1
        )
        self.n_iters = validate_int(self.n_iters, "fitting.n_iters", min_value=1)
        self.n_shifted = validate_int(self.n_shifted, "fitting.n_shifted", min_value=0)
        self.n_shifted_samples = validate_int(
            self.n_shifted_samples, "fitting.n_shifted_samples", min_value=0
        )
        if self.seed is not None:
            self.seed = validate_int(self.seed, "fitting.seed")
        self.memmap = validate_bool(self.memmap, "fitting.memmap")
        self.overwrite = validate_bool(self.overwrite, "fitting.overwrite")
        self.checkpoint_interval = validate_int(
            self.checkpoint_interval, "fitting.checkpoint_interval", min_value=1
        )
        self.save_stacks = validate_bool(self.save_stacks, "fitting.save_stacks")
        self.save_lines = validate_bool(self.save_lines, "fitting.save_lines")
        self.use_lines = _validate_use_lines(self.use_lines)
        if self.n_cores is not None:
            self.n_cores = validate_core_spec(self.n_cores, "fitting.n_cores")
        if self.n_workers is not None:
            self.n_workers = validate_int(
                self.n_workers, "fitting.n_workers", min_value=1
            )
        if isinstance(self.nnls, Mapping):
            self.nnls = NNLSConfig.from_dict(self.nnls)
        elif not isinstance(self.nnls, NNLSConfig):
            raise ValueError(
                "`fitting.nnls` must be a mapping or NNLSConfig, "
                f"got {type(self.nnls).__name__}."
            )


@dataclass
class WFSSConfig(ConfigSection):
    """
    The top-level configuration container across all workflow stages.

    Attributes
    ----------
    workflow : WorkflowConfig
        Shared metadata and base PRNG seed.
    paths : PathsConfig
        Cross-stage directory and photometry metadata paths.
    resources : ResourcesConfig
        Global CPU and batch-worker budget.
    imaging : ImagingConfig
        Stage 1 direct-image alignment and spatial binning configuration.
    backend : BackendConfig
        Observational data backend selection and plugin subtables.
    sed : SEDConfig
        Stage 2 SED fitting configuration and plugin subtables.
    sampler : SamplerConfig
        Template sampler settings and plugin subtables.
    fitting : FittingConfig
        Stage 3 multi-region fitting and NNLS solver configuration.
    """

    workflow: WorkflowConfig = field(default_factory=WorkflowConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    resources: ResourcesConfig = field(default_factory=ResourcesConfig)
    imaging: ImagingConfig = field(default_factory=ImagingConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    sed: SEDConfig = field(default_factory=SEDConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    fitting: FittingConfig = field(default_factory=FittingConfig)

    def __post_init__(self) -> None:
        section_types: dict[str, type[ConfigSection]] = {
            "workflow": WorkflowConfig,
            "paths": PathsConfig,
            "resources": ResourcesConfig,
            "imaging": ImagingConfig,
            "backend": BackendConfig,
            "sed": SEDConfig,
            "sampler": SamplerConfig,
            "fitting": FittingConfig,
        }
        for name, sec_cls in section_types.items():
            val = getattr(self, name)
            if isinstance(val, Mapping):
                setattr(self, name, sec_cls.from_dict(val))
            elif not isinstance(val, sec_cls):
                raise ValueError(
                    f"Top-level section `[{name}]` must be a mapping or "
                    f"{sec_cls.__name__}, got {type(val).__name__}."
                )

        # Propagate global resource & seed defaults into stage sections.
        # If in future, any other parameters need to be propogated to
        # multiple stages, this is the part to modify
        if self.imaging.n_cores is None:
            self.imaging.n_cores = self.resources.n_cores
        if self.sed.n_cores is None:
            self.sed.n_cores = self.resources.n_cores
        if self.fitting.n_cores is None:
            self.fitting.n_cores = self.resources.n_cores

        if self.sed.seed is None:
            self.sed.seed = self.workflow.seed
        if self.fitting.seed is None:
            self.fitting.seed = self.workflow.seed


def normalise_config(
    config: WFSSConfig | Mapping[str, Any] | None,
) -> WFSSConfig:
    """
    Validate and normalise a configuration mapping against the core schema.

    Applies defaults across all `WFSSConfig` sections, propagates shared
    values from ``[resources]`` and ``[workflow]`` into stage sections when
    omitted, and rejects unknown top-level tables or core keys. Neither
    input mappings nor existing `WFSSConfig` instances are mutated.

    Parameters
    ----------
    config : WFSSConfig | Mapping[str, Any] | None
        Raw parsed configuration dictionary, an existing `WFSSConfig`, or
        ``None`` for defaults.

    Returns
    -------
    WFSSConfig
        A validated and normalised configuration dataclass.

    Raises
    ------
    TypeError
        If ``config`` is not a `WFSSConfig`, mapping, or ``None``.
    ValueError
        If unknown tables/keys are supplied or any field value fails
        validation.
    """
    if config is None:
        return WFSSConfig()
    if isinstance(config, WFSSConfig):
        return WFSSConfig.from_dict(config.to_dict())
    if isinstance(config, Mapping):
        return WFSSConfig.from_dict(config)
    raise TypeError(
        f"Expected `config` to be a WFSSConfig, mapping, or None, "
        f"got {type(config).__name__}."
    )


def load_config(
    config: WFSSConfig | Mapping[str, Any] | PathLike | str | None = None,
    *,
    validate_plugins: bool = False,
) -> WFSSConfig:
    """
    Load and normalise a configuration dictionary, dataclass, or TOML file.

    Parameters
    ----------
    config : WFSSConfig | Mapping[str, Any] | PathLike | str | None, optional
        An instance of `WFSSConfig`, a mapping, a path to a TOML
        configuration file, or ``None`` (returning default `WFSSConfig`).
    validate_plugins : bool, optional
        If ``True``, also resolve and validate the active ``backend.type``
        and ``sed.method`` plugin subtables (importing only the active
        plugins). Default is ``False``.

    Returns
    -------
    WFSSConfig
        The validated and normalised configuration dataclass.

    Raises
    ------
    TypeError
        If ``config`` is not a `WFSSConfig`, mapping, path, or ``None``.
    """
    if config is None or isinstance(config, (WFSSConfig, Mapping)):
        cfg = normalise_config(config)
    elif isinstance(config, (PathLike, str)):
        with open(config, "rb") as f:
            raw = tomllib.load(f)
        cfg = normalise_config(raw)
    else:
        raise TypeError(
            f"Cannot import config of type {type(config).__name__}; "
            "expected a WFSSConfig, mapping, PathLike, str, or None."
        )

    if validate_plugins:
        from wfss_tools.backends.base import SpectralDataModel
        from wfss_tools.sed.base import SEDFitter2D

        backend_cls = SpectralDataModel._resolve_backend_cls(cfg.backend.type)
        backend_cls.validate_plugin_config(cfg)
        fitter_cls = SEDFitter2D._resolve_fitter_cls(cfg.sed.method)
        fitter_cls.validate_plugin_config(cfg)

    return cfg


def resolve_n_cores(n_cores: int | None) -> int:
    """
    Resolve a CPU core count specification to a positive integer.

    Respects OS process CPU affinity (e.g. Slurm cgroups) when available.

    Parameters
    ----------
    n_cores : int | None
        Requested core count. Values ``< 0`` or ``None`` resolve to the
        available CPU count on the current process affinity mask.

    Returns
    -------
    int
        A positive integer CPU count (at least ``1``).

    Raises
    ------
    ValueError
        If ``n_cores`` is a boolean.
    """
    if isinstance(n_cores, bool):
        raise ValueError(f"`n_cores` must be an int or None, got bool ({n_cores}).")
    if n_cores is None or n_cores < 0:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
        return max(1, os.cpu_count() or 1)
    return max(1, int(n_cores))


def resolve_paths(
    config: WFSSConfig | PathsConfig | Mapping[str, Any],
    *,
    root_dir: PathLike | str | None = None,
    out_dir: PathLike | str | None = None,
    extractions_dir: PathLike | str | None = None,
    binned_data_dir: PathLike | str | None = None,
    multiregion_dir: PathLike | str | None = None,
    temp_dir: PathLike | str | None = None,
    info_dict: PathLike | str | None = None,
) -> dict[str, Path | None]:
    """
    Resolve all core workflow directory and metadata file paths.

    Parameters
    ----------
    config : WFSSConfig | PathsConfig | Mapping[str, Any]
        A `WFSSConfig`, `PathsConfig`, full configuration dictionary, or
        ``[paths]`` sub-dictionary.
    root_dir : PathLike | str | None, optional
        Override ``paths.root_dir``.
    out_dir : PathLike | str | None, optional
        Override ``paths.out_dir``.
    extractions_dir : PathLike | str | None, optional
        Override ``paths.extractions_dir``.
    binned_data_dir : PathLike | str | None, optional
        Override ``paths.binned_data_dir``.
    multiregion_dir : PathLike | str | None, optional
        Override ``paths.multiregion_dir``.
    temp_dir : PathLike | str | None, optional
        Override ``paths.temp_dir``.
    info_dict : PathLike | str | None, optional
        Override ``paths.info_dict``.

    Returns
    -------
    dict[str, Path | None]
        Resolved `~pathlib.Path` instances for ``"root_dir"``,
        ``"out_dir"``, ``"extractions_dir"``, ``"binned_data_dir"``,
        ``"multiregion_dir"``, ``"temp_dir"``, and ``"info_dict"``.
    """
    if isinstance(config, WFSSConfig):
        paths_cfg: Mapping[str, Any] = config.paths.to_dict()
    elif isinstance(config, PathsConfig):
        paths_cfg = config.to_dict()
    elif "paths" in config:
        paths_cfg = config["paths"]
    else:
        paths_cfg = config

    eff_root = Path(
        root_dir if root_dir is not None else paths_cfg.get("root_dir", ".")
    )
    eff_out = eff_root / Path(
        out_dir if out_dir is not None else paths_cfg.get("out_dir", ".")
    )
    eff_extractions = eff_root / Path(
        extractions_dir
        if extractions_dir is not None
        else paths_cfg.get("extractions_dir", ".")
    )

    _binned = (
        binned_data_dir
        if binned_data_dir is not None
        else paths_cfg.get("binned_data_dir", "")
    )
    eff_binned = eff_out / "binned_data" if not _binned else eff_root / Path(_binned)

    _multireg = (
        multiregion_dir
        if multiregion_dir is not None
        else paths_cfg.get("multiregion_dir", "")
    )
    eff_multireg = (
        eff_out / "multiregion" if not _multireg else eff_root / Path(_multireg)
    )

    _temp = temp_dir if temp_dir is not None else paths_cfg.get("temp_dir", "")
    eff_temp = None if not _temp else eff_root / Path(_temp)

    _info = info_dict if info_dict is not None else paths_cfg.get("info_dict", "")
    if not _info:
        eff_info = None
    else:
        info_path = Path(_info)
        eff_info = info_path if info_path.is_absolute() else eff_root / info_path

    return {
        "root_dir": eff_root,
        "out_dir": eff_out,
        "extractions_dir": eff_extractions,
        "binned_data_dir": eff_binned,
        "multiregion_dir": eff_multireg,
        "temp_dir": eff_temp,
        "info_dict": eff_info,
    }
