"""Base classes and result dataclass for Stage 2 2D SED fitting."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from numpy.typing import ArrayLike

from wfss_tools.config import ConfigSection, WFSSConfig, load_config
from wfss_tools.samplers.base import TemplateSampler

if TYPE_CHECKING:
    from wfss_tools.samplers.grizli import GrizliTemplateSampler

__all__ = ["SEDFitResult", "SEDFitter2D", "NullSEDFitter"]


@dataclass
class SEDFitResult:
    """
    Standardised output dataclass produced by a 2D SED fitting backend.

    Attributes
    ----------
    fitter_name : str
        Identifier for the SED fitting backend (e.g. ``"bagpipes"`` or
        ``"grizli_empirical"``).
    run_name : str
        Unique name identifying the SED fitting run.
    binned_data_path : Path
        Location of the Stage 1 binned photometry and segmentation map
        FITS file used as input.
    catalogue_path : Path | None, optional
        Location of the output best-fit parameter catalogue, if generated.
    posterior_dir : Path | None, optional
        Directory containing per-region posterior samples, if generated.
    metadata : dict[str, Any], optional
        Additional key-value provenance metadata to propagate into Stage 3
        FITS headers.
    """

    fitter_name: str
    run_name: str
    binned_data_path: Path
    catalogue_path: Path | None = None
    posterior_dir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SEDFitter2D:
    """
    Base class for 2D spatially-resolved SED fitting backends.

    Parameters
    ----------
    obj_z : float | ArrayLike
        The redshift of the object to fit.
    config : WFSSConfig | Mapping[str, Any] | PathLike | None, optional
        A `~wfss_tools.config.WFSSConfig`, a dictionary, or a
        TOML-formatted configuration file containing parameters for the
        SED fit.
    **kwargs : dict
        Additional backend-specific keyword arguments.
    """

    fitter_name: str = "base"
    aliases: tuple[str, ...] = ()
    config_cls: type[ConfigSection] = ConfigSection
    _registry: dict[str, type[SEDFitter2D]] = {}
    _builtin_fitters: dict[str, tuple[str, str | None]] = {
        "bagpipes": ("wfss_tools.sed.bagpipes", "bagpipes"),
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        name = getattr(cls, "fitter_name", "base")
        if name != "base":
            SEDFitter2D._registry[str(name).strip().lower()] = cls
            for alias in getattr(cls, "aliases", ()):
                SEDFitter2D._registry[str(alias).strip().lower()] = cls

    def __init__(
        self,
        obj_z: float | ArrayLike,
        config: WFSSConfig | Mapping[str, Any] | PathLike | None = None,
        **kwargs,
    ):
        self.obj_z = obj_z

    def import_config(self, config: WFSSConfig | Mapping | PathLike) -> WFSSConfig:
        """
        Load and normalise a configuration file, mapping, or dataclass.

        Parameters
        ----------
        config : WFSSConfig, Mapping, or PathLike
            A `~wfss_tools.config.WFSSConfig`, mapping, or TOML-formatted
            configuration file containing the parameters to use for the
            fit.

        Returns
        -------
        WFSSConfig
            The normalised configuration dataclass.
        """
        return load_config(config)

    @classmethod
    def _resolve_fitter_cls(cls, method: str) -> type[SEDFitter2D]:
        """
        Look up a registered SED fitter class, lazily importing built-ins.

        Parameters
        ----------
        method : str
            Registered fitter identifier or alias (e.g. ``"bagpipes"``).

        Returns
        -------
        type of SEDFitter2D
            The resolved SED fitter class.

        Raises
        ------
        ImportError
            If a built-in fitter's optional dependencies are missing.
        ValueError
            If ``method`` is not registered in `SEDFitter2D._registry`.
        """
        key = str(method).strip().lower()
        if key not in cls._registry and key in cls._builtin_fitters:
            module_path, extra_name = cls._builtin_fitters[key]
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
                    f"Cannot load `sed.method` '{method}': failed to import "
                    f"'{module_path}'.{extra_hint}"
                ) from exc
        if key not in cls._registry:
            raise ValueError(
                f"Unsupported SED fitting method '{method}'. "
                f"Registered fitters: {sorted(cls._registry.keys())}"
            )
        return cls._registry[key]

    @classmethod
    def _plugin_subtable(cls, config: WFSSConfig) -> dict[str, Any]:
        """
        Return the ``[sed.<method>]`` subtable for this fitter or an alias.
        """
        method = config.sed.method
        if method in config.sed.plugins:
            return config.sed.plugin_dict(method)
        if cls.fitter_name in config.sed.plugins:
            return config.sed.plugin_dict(cls.fitter_name)
        for alias in getattr(cls, "aliases", ()):
            if alias in config.sed.plugins:
                return config.sed.plugin_dict(alias)
        return {}

    @classmethod
    def validate_plugin_config(cls, config: WFSSConfig) -> ConfigSection:
        """
        Validate the plugin-specific ``[sed.<method>]`` config subtable.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        ConfigSection
            The validated plugin configuration dataclass.
        """
        return cls.config_cls.from_dict(cls._plugin_subtable(config))

    @classmethod
    def _from_config(
        cls,
        config: WFSSConfig,
        obj_z: float | ArrayLike,
        **kwargs: Any,
    ) -> Self:
        """
        Construct an instance of this fitter subclass from a config.

        Parameters
        ----------
        config : WFSSConfig
            Normalised configuration dataclass.
        obj_z : float or ArrayLike
            Target object redshift.
        **kwargs : dict, optional
            Additional fitter-specific constructor overrides.

        Returns
        -------
        Self
            An initialised `SEDFitter2D` subclass instance.
        """
        return cls(obj_z=obj_z, config=config, **kwargs)

    @classmethod
    def from_config(
        cls,
        config: WFSSConfig | Mapping[str, Any] | PathLike | str,
        obj_z: float | ArrayLike,
        method: str | None = None,
        **kwargs: Any,
    ) -> SEDFitter2D:
        """
        Construct a registered SED fitter subclass from a configuration.

        Parameters
        ----------
        config : WFSSConfig, Mapping, PathLike, or str
            Configuration dataclass, mapping, or path to a TOML file.
        obj_z : float or ArrayLike
            Target object redshift.
        method : str, optional
            Explicit fitter identifier overriding ``config.sed.method``.
        **kwargs : dict, optional
            Additional keyword arguments forwarded to ``_from_config``.

        Returns
        -------
        SEDFitter2D
            An initialised `SEDFitter2D` subclass instance.
        """
        cfg = load_config(config)
        eff_method = method if method is not None else cfg.sed.method
        fitter_cls = cls._resolve_fitter_cls(eff_method)
        return fitter_cls._from_config(cfg, obj_z=obj_z, **kwargs)

    def sampler_kwargs_from_config(self, config: WFSSConfig) -> dict[str, Any]:
        """
        Extract plugin-specific `get_sampler` arguments from ``config``.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        dict[str, Any]
            Plugin-specific keyword arguments to forward to `get_sampler`.
        """
        return {}

    def fit(self, binned_data_path: PathLike, **kwargs) -> SEDFitResult:
        """
        Perform a 2D SED fit to the binned photometric data.

        Parameters
        ----------
        binned_data_path : PathLike
            The location of the binned photometric catalogue and
            segmentation map FITS file produced by Stage 1.
        **kwargs : dict
            Additional backend-specific fitting arguments.

        Returns
        -------
        SEDFitResult
            The standardised Stage 2 output object.
        """
        raise NotImplementedError("Subclasses should implement this method.")

    def get_sampler(
        self,
        fit_result: SEDFitResult,
        region_ids: ArrayLike,
        spec_wavs: ArrayLike | None = None,
        veldisp: float = 50.0,
        seed: int = 2744,
        cpu_count: int = -1,
        cache_all_spectra: bool = False,
        **kwargs,
    ) -> TemplateSampler:
        """
        Instantiate a `~wfss_tools.samplers.base.TemplateSampler`.

        This can be passed directly to the resolved grism modelling
        (i.e. Stage 3 in the current workflow).

        Parameters
        ----------
        fit_result : SEDFitResult
            The output returned by `fit`.
        region_ids : ArrayLike
            The ordered array of spatial bin IDs to sample.
        spec_wavs : ArrayLike, optional
            The wavelength grid (in Angstroms) on which templates will be
            evaluated.
        veldisp : float, optional
            The velocity dispersion of the template spectra in km/s, by
            default ``50.0``.
        seed : int, optional
            Random seed for template sampling, by default ``2744``.
        cpu_count : int, optional
            Number of worker processes for template generation, by default
            ``-1``.
        cache_all_spectra : bool, optional
            Whether to pre-generate and cache spectra in memory, by default
            ``False``.
        **kwargs : dict
            Additional sampler-specific keyword arguments.

        Returns
        -------
        TemplateSampler
            An initialised template sampler ready for
            `~wfss_tools.fitting.multiregion.MultiRegionFit`.
        """
        raise NotImplementedError("Subclasses should implement this method.")


class NullSEDFitter(SEDFitter2D):
    """
    A pass-through SED fitter for prior-free grism fitting.

    Currently this is designed to work with `grizli` templates.

    This bypasses photometric SED fitting while preserving the Stage 2 ->
    Stage 3 dataclass, allowing `~wfss_tools.fitting.multiregion.MultiRegionFit`
    to fit spatially-resolved empirical `grizli` templates across the
    Stage 1 segmentation regions.
    """

    fitter_name: str = "grizli_empirical"
    aliases: tuple[str, ...] = ("none", "empirical", "grizli")
    config_cls: type[ConfigSection] = ConfigSection

    @classmethod
    def validate_plugin_config(cls, config: WFSSConfig) -> ConfigSection:
        """
        Validate ``[sed.<method>]`` and ``[sampler.grizli]`` subtables.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        ConfigSection
            The validated plugin configuration dataclass.
        """
        from wfss_tools.samplers.grizli import GrizliSamplerConfig

        GrizliSamplerConfig.from_dict(config.sampler.plugin_dict("grizli"))
        return super().validate_plugin_config(config)

    def sampler_kwargs_from_config(self, config: WFSSConfig) -> dict[str, Any]:
        """
        Extract `GrizliTemplateSampler` keyword overrides.

        These keyword arguments are taken from ``[sampler.grizli]`` in the
        config.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``apply_IGM`` from `GrizliSamplerConfig`.
        """
        from wfss_tools.samplers.grizli import GrizliSamplerConfig

        sampler_cfg = GrizliSamplerConfig.from_dict(
            config.sampler.plugin_dict("grizli")
        )
        return {"apply_IGM": sampler_cfg.apply_igm}

    def fit(self, binned_data_path: PathLike, **kwargs) -> SEDFitResult:
        """
        Return a pass-through `SEDFitResult` without running an SED fit.

        Parameters
        ----------
        binned_data_path : PathLike
            The location of the binned photometric catalogue and
            segmentation map FITS file produced by Stage 1.
        **kwargs : dict
            Ignored.

        Returns
        -------
        SEDFitResult
            A metadata-only dataclass pointing to ``binned_data_path``.
        """
        binned_path = Path(binned_data_path)
        return SEDFitResult(
            fitter_name=self.fitter_name,
            run_name=f"{binned_path.stem.removesuffix('_data')}_empirical",
            binned_data_path=binned_path,
            metadata={"MRSEDFIT": (self.fitter_name, "2D SED fitting backend")},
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
        **kwargs,
    ) -> GrizliTemplateSampler:
        """
        Instantiate a `~wfss_tools.samplers.grizli.GrizliTemplateSampler`.

        Parameters
        ----------
        fit_result : SEDFitResult
            The output returned by `fit`.
        region_ids : ArrayLike
            The ordered array of spatial bin IDs to sample.
        spec_wavs : ArrayLike, optional
            The wavelength grid (in Angstroms) on which templates will be
            evaluated. If ``None`` (default), uses the sampler default.
        veldisp : float, optional
            The velocity dispersion of the template spectra in km/s, by
            default ``50.0``.
        seed : int, optional
            Random seed for template sampling, by default ``2744``.
        cpu_count : int, optional
            Number of worker processes for template generation, by default
            ``-1``.
        cache_all_spectra : bool, optional
            Whether to pre-generate and cache spectra in memory, by default
            ``False``.
        **kwargs : dict
            Additional keyword arguments forwarded to `GrizliTemplateSampler`.

        Returns
        -------
        GrizliTemplateSampler
            An initialised `grizli` template sampler.
        """
        from wfss_tools.samplers.grizli import GrizliTemplateSampler

        scalar_z = float(np.median(self.obj_z))
        return GrizliTemplateSampler(
            posterior_dir=fit_result.binned_data_path.parent,
            seed=seed,
            cpu_count=cpu_count,
            cache_all_spectra=cache_all_spectra,
            veldisp=veldisp,
            spec_wavs=np.asarray(spec_wavs) if spec_wavs is not None else None,
            redshift=scalar_z,
            **kwargs,
        )
