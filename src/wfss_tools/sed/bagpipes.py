"""Stage 2 spatially-resolved 2D SED fitting using `bagpipes`."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Any, Callable, Self

import numpy as np
from astropy.table import Table
from bagpipes_extended.pipeline import generate_fit_params, load_photom_bagpipes
from bagpipes_extended.sed.atlas_fitter import AtlasFitter
from bagpipes_extended.sed.atlas_generator import AtlasGenerator
from numpy.typing import ArrayLike

import wfss_tools
from wfss_tools.config import (
    ConfigSection,
    WFSSConfig,
    load_config,
    resolve_n_cores,
    resolve_paths,
    validate_bool,
    validate_core_spec,
    validate_int,
    validate_mapping,
    validate_number,
    validate_path_str,
    validate_str,
)
from wfss_tools.samplers.bagpipes import BagpipesSamplerConfig, BagpipesTemplateSampler
from wfss_tools.sed.base import (
    SEDBatchPlan,
    SEDBatchPreparation,
    SEDFitResult,
    SEDFitter2D,
)
from wfss_tools.utils import (
    atomic_copy,
    atomic_write_path,
)
from wfss_tools.utils import available_ram_bytes as get_available_ram_bytes
from wfss_tools.utils import (
    dumps_numpy_json,
    file_lock,
    limit_threadpools,
    redirect_object_logs,
)

__all__ = ["BagpipesConfig", "Bagpipes2D"]


@dataclass
class BagpipesConfig(ConfigSection):
    """
    The configuration schema and parameter defaults for ``[sed.bagpipes]``.

    Attributes
    ----------
    sfh_type : str
        The star-formation history parameterisation for
        ``generate_fit_params``.
    min_age_bin : int | float
        Minimum age bin width in Myr for the continuity SFH.
    num_age_bins : int
        Number of age bins for the continuity SFH.
    fit_params_kwargs : dict[str, Any]
        Additional keyword arguments forwarded to ``generate_fit_params``.
    fit_instructions : dict[str, Any] | None
        An optional complete override for the ``fit_instructions`` passed
        to Bagpipes. If this is not ``None``, then the parameters
        `sfh_type`, `min_age_bin`, `num_age_bins`, and `fit_params_kwargs`
        will be ignored.
    n_atlas_samples : int
        The number of models drawn to construct the Bagpipes SED atlas.
    n_posterior : int
        The number of posterior samples drawn per spatial bin.
    remake_atlas : bool
        If ``True``, regenerate and overwrite an existing matching atlas.
    atlas_dir : str
        Optional directory relative to ``paths.root_dir`` for SED atlases.
    n_cores_atlas : int | None
        Worker count for atlas generation (inherits ``sed.n_cores`` if
        ``None``).
    n_cores_fit : int | None
        Worker count for per-bin SED fitting (inherits ``sed.n_cores`` if
        ``None``).
    """

    sfh_type: str = "continuity"
    min_age_bin: int | float = 10
    num_age_bins: int = 7
    fit_params_kwargs: dict[str, Any] = field(default_factory=dict)
    fit_instructions: dict[str, Any] | None = None
    n_atlas_samples: int = 50_000
    n_posterior: int = 500
    remake_atlas: bool = False
    atlas_dir: str = ""
    n_cores_atlas: int | None = None
    n_cores_fit: int | None = None

    def __post_init__(self) -> None:
        self.sfh_type = validate_str(
            self.sfh_type, "sed.bagpipes.sfh_type", allow_empty=False
        )
        self.min_age_bin = validate_number(
            self.min_age_bin, "sed.bagpipes.min_age_bin", strictly_positive=True
        )
        self.num_age_bins = validate_int(
            self.num_age_bins, "sed.bagpipes.num_age_bins", min_value=1
        )
        self.fit_params_kwargs = validate_mapping(
            self.fit_params_kwargs, "sed.bagpipes.fit_params_kwargs"
        )
        if self.fit_instructions is not None:
            self.fit_instructions = validate_mapping(
                self.fit_instructions, "sed.bagpipes.fit_instructions"
            )
        self.n_atlas_samples = validate_int(
            self.n_atlas_samples,
            "sed.bagpipes.n_atlas_samples",
            min_value=1,
            allow_whole_float=True,
        )
        self.n_posterior = validate_int(
            self.n_posterior, "sed.bagpipes.n_posterior", min_value=1
        )
        self.remake_atlas = validate_bool(
            self.remake_atlas, "sed.bagpipes.remake_atlas"
        )
        self.atlas_dir = validate_path_str(self.atlas_dir, "sed.bagpipes.atlas_dir")
        if self.n_cores_atlas is not None:
            self.n_cores_atlas = validate_core_spec(
                self.n_cores_atlas, "sed.bagpipes.n_cores_atlas"
            )
        if self.n_cores_fit is not None:
            self.n_cores_fit = validate_core_spec(
                self.n_cores_fit, "sed.bagpipes.n_cores_fit"
            )

    def resolve_inherited(self, default_n_cores: int) -> Self:
        """
        Populate unset core counts from the parent ``[sed]`` core budget.

        Parameters
        ----------
        default_n_cores : int
            Inherited CPU core specification from ``sed.n_cores``.

        Returns
        -------
        Self
            The updated `BagpipesConfig` instance.
        """
        if self.n_cores_atlas is None:
            self.n_cores_atlas = default_n_cores
        if self.n_cores_fit is None:
            self.n_cores_fit = default_n_cores
        return self


class Bagpipes2D(SEDFitter2D):
    """
    A class for performing 2D SED fits with Bagpipes.

    Parameters
    ----------
    obj_z : float | ArrayLike
        The redshift of the object to fit. If a scalar value is
        passed, and ``z_range==0.0``, the object will be fit to a
        single redshift value. If ``z_range!=0.0``, this will be the
        centre of the redshift window. If an array is passed, this
        explicitly sets the redshift range to use for fitting.
    config : dict | PathLike | None, optional
        Either a dictionary, or the TOML-formatted configuration file
        containing the parameters to use for the fit. Any other
        parameters passed on initialisation will override those set in the
        configuration file.
    z_range : float | None, optional
        The maximum redshift range to search over. If ``None`` (default),
        uses the value from ``config`` or defaults to ``0.005``.
    fit_instructions : dict | None, optional
        A dictionary containing instructions on the kind of model
        which should be fitted to the data. If ``None`` (default),
        instructions are loaded from ``config`` or generated using
        ``fit_params_kwargs``.
    fit_params_kwargs : dict | None, optional
        Keyword arguments passed to generate fit parameters if
        ``fit_instructions`` is not provided.
    n_samples : int | None, optional
        The number of samples to generate for the model grid. If
        ``None`` (default), uses the value from ``config`` or defaults
        to ``50_000``.
    remake_atlas : bool | None, optional
        If ``True``, any existing model atlas with the same name will
        be recreated and overwritten. If ``None`` (default), uses the
        value from ``config`` or defaults to ``False``.
    n_cores : int | None, optional
        Fallback process count used for both atlas generation and fitting
        when ``n_cores_atlas`` or ``n_cores_fit`` is not provided.
    n_cores_atlas : int | None, optional
        Number of processes for atlas generation. If ``None`` (default),
        uses ``n_cores`` or
        ``config.sed.plugins["bagpipes"]["n_cores_atlas"]``.
    n_cores_fit : int | None, optional
        Number of processes for per-bin SED fitting. If ``None``
        (default), uses ``n_cores`` or
        ``config.sed.plugins["bagpipes"]["n_cores_fit"]``.
    n_posterior : int | None, optional
        Number of posterior samples to draw per spatial bin. If ``None``
        (default), uses ``BagpipesConfig.n_posterior`` (default ``500``).
    overwrite_fit : bool | None, optional
        If ``True``, then any existing posterior distributions and
        output catalogues will be overwritten. If ``None`` (default),
        uses the value from ``config`` or defaults to ``False``.
    root_dir : PathLike | None, optional
        The root directory for all input and output files. If ``None``
        (default), uses the value from ``config`` or defaults to
        ``"."``.
    out_dir : PathLike | None, optional
        The output directory relative to ``root_dir`` where output
        files will be saved. If ``None`` (default), uses the value from
        ``config`` or defaults to ``"."``.
    atlas_dir : PathLike | None, optional
        The directory where model atlases are stored. If ``None``
        (default), uses the value from ``config`` or defaults to
        ``<out_dir>/sed_fitting/pipes/atlases``.
    seed : int | None, optional
        Random seed for sample generation. If ``None`` (default), uses
        ``config.sed.seed`` (default ``2744``).
    """

    fitter_name: str = "bagpipes"
    config_cls: type[ConfigSection] = BagpipesConfig

    @classmethod
    def validate_plugin_config(cls, config: WFSSConfig) -> BagpipesConfig:
        """
        Validate ``[sed.bagpipes]`` and ``[sampler.bagpipes]`` subtables.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        BagpipesConfig
            Validated Bagpipes plugin configuration with inherited cores.
        """
        config.sampler.plugin_config("bagpipes", BagpipesSamplerConfig)
        return BagpipesConfig.from_dict(cls._plugin_subtable(config)).resolve_inherited(
            config.sed.n_cores
        )

    @classmethod
    def plan_batch_resources(
        cls,
        config: WFSSConfig,
        *,
        phase: str = "fit",
        n_items: int = 1,
        worker_cap: int | None = None,
        available_ram_bytes: int | None = None,
    ) -> SEDBatchPlan:
        """
        Plan worker-process and per-worker thread allocation for Stage 2.

        This determines the optimal resource allocation for either the
        construction of a model atlas (CPU-bound), or fitting objects in
        parallel (RAM-bound).

        Parameters
        ----------
        config : WFSSConfig
            Normalised workflow configuration dataclass.
        phase : {'prepare', 'fit'}, optional
            The phase of stage 2 being planned (``"prepare"`` for shared
            atlas generation, ``"fit"`` for per-galaxy catalogue fitting),
            by default ``"fit"``.
        n_items : int, optional
            The number of objects queued, by default ``1``.
        worker_cap : int | None, optional
            Optional explicit worker cap from config, by default ``None``.
        available_ram_bytes : int | None, optional
            Available RAM in bytes (overriding system detection), by
            default ``None``.

        Returns
        -------
        SEDBatchPlan
            Planned worker and per-worker core counts, plus an estimate of
            the peak memory usage.

        Raises
        ------
        ValueError
            If ``phase`` is not ``"prepare"`` or ``"fit"``.
        """
        bp_cfg = BagpipesConfig.from_dict(cls._plugin_subtable(config))
        sed_spec = (
            config.sed.n_cores
            if config.sed.n_cores is not None
            else config.resources.n_cores
        )

        if phase == "prepare":
            atlas_spec = (
                bp_cfg.n_cores_atlas if bp_cfg.n_cores_atlas is not None else sed_spec
            )
            total_cores = resolve_n_cores(atlas_spec)
            return SEDBatchPlan(
                total_cores=total_cores,
                n_workers=0 if n_items <= 0 else 1,
                threads_per_worker=total_cores,
            )

        if phase == "fit":
            fit_spec = (
                bp_cfg.n_cores_fit if bp_cfg.n_cores_fit is not None else sed_spec
            )
            total_cores = resolve_n_cores(fit_spec)
            est_worker_bytes = int(350_000_000 + int(bp_cfg.n_atlas_samples) * 600)
            if n_items <= 0:
                return SEDBatchPlan(
                    total_cores=total_cores,
                    n_workers=0,
                    threads_per_worker=total_cores,
                    estimated_worker_bytes=est_worker_bytes,
                )
            if n_items == 1:
                return SEDBatchPlan(
                    total_cores=total_cores,
                    n_workers=1,
                    threads_per_worker=total_cores,
                    estimated_worker_bytes=est_worker_bytes,
                )
            avail_ram = (
                get_available_ram_bytes()
                if available_ram_bytes is None
                else int(available_ram_bytes)
            )
            ram_cap = max(1, int(0.8 * avail_ram) // max(1, est_worker_bytes))
            limits = [total_cores, n_items, ram_cap]
            if worker_cap is not None:
                limits.append(int(worker_cap))
            n_workers = max(1, min(limits))
            threads_per_worker = max(1, total_cores // n_workers)
            return SEDBatchPlan(
                total_cores=total_cores,
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
                estimated_worker_bytes=est_worker_bytes,
            )

        raise ValueError(
            f"Unknown Stage 2 phase {phase!r}. Expected 'prepare' or 'fit'."
        )

    @classmethod
    def apply_worker_core_budget(
        cls,
        cfg_dict: dict[str, Any],
        n_cores: int,
        **overrides: Any,
    ) -> dict[str, Any]:
        """
        Apply Stage 2 core limits and plugin overrides to a config dict.

        In this case, the per-worker cores and optional ``remake_atlas``
        are propagated into ``[sed.bagpipes]``.

        Parameters
        ----------
        cfg_dict : dict[str, Any]
            A mutable deep-copied serialised `WFSSConfig` dictionary.
        n_cores : int
            The CPU core count assigned to this worker.
        **overrides : Any, optional
            Supports ``remake_atlas`` boolean overrides.

        Returns
        -------
        dict[str, Any]
            The updated configuration dictionary.
        """
        super().apply_worker_core_budget(cfg_dict, n_cores)
        bp_dict = cfg_dict["sed"].setdefault("bagpipes", {})
        if isinstance(bp_dict, dict):
            bp_dict["n_cores_fit"] = int(n_cores)
            bp_dict["n_cores_atlas"] = int(n_cores)
            if overrides.get("remake_atlas") is not None:
                bp_dict["remake_atlas"] = bool(overrides["remake_atlas"])
        return cfg_dict

    @classmethod
    def prepare_batch(
        cls,
        config: WFSSConfig,
        targets: Sequence[tuple[int, float, Path, Path | None]],
        *,
        n_cores: int,
        log_to_file: bool = False,
        fail_fast: bool = False,
    ) -> SEDBatchPreparation:
        """
        Execute optional Stage 2 preparation before per-galaxy fitting.

        This builds all unique shared Bagpipes model atlases across a
        batch of objects.

        Parameters
        ----------
        config : WFSSConfig
            The normalised configuration dataclass.
        targets : Sequence[tuple[int, float, Path, Path | None]]
            Active targets, written as
            ``(obj_id, obj_z, binned_data_path, log_path)``.
        n_cores : int
            The CPU core budget allocated to the preparation phase.
        log_to_file : bool, optional
            Whether per-galaxy logs are routed to ``log_path``, by default
            ``False``.
        fail_fast : bool, optional
            If ``True``, raise errors immediately on the first atlas
            preparation failure, by default ``False``.

        Returns
        -------
        SEDBatchPreparation
            Built atlas paths, ``{"remake_atlas": False}`` worker override,
            and any captured per-galaxy errors.
        """
        built_atlases: list[Path] = []
        seen_keys: set[tuple[Any, ...]] = set()
        errors: dict[int, Exception] = {}

        for obj_id, obj_z, binned_data_path, log_path in targets:
            try:
                phot_cat = Table.read(binned_data_path, hdu="PHOT_CAT")
                filt_names = tuple(
                    col.removesuffix("_var")
                    for col in phot_cat.colnames
                    if col.endswith("_var")
                )
                fitter = cls(obj_z=obj_z, config=config)
                fitter.load_filters_from_names(filter_names=list(filt_names))
                key = fitter._atlas_fingerprint(fitter.n_samples)
                if key not in seen_keys:
                    ctx = (
                        redirect_object_logs(log_path)
                        if log_to_file and log_path is not None
                        else nullcontext()
                    )
                    with ctx:
                        atlas_path = fitter.gen_atlas(n_cores_atlas=n_cores)
                    seen_keys.add(key)
                    built_atlases.append(atlas_path)
            except Exception as exc:
                errors[obj_id] = exc
                if fail_fast:
                    raise

        return SEDBatchPreparation(
            artefacts=built_atlases,
            worker_overrides={"remake_atlas": False},
            errors=errors,
        )

    def sampler_kwargs_from_config(self, config: WFSSConfig) -> dict[str, Any]:
        """
        Extract `BagpipesTemplateSampler` keyword overrides.

        These keywords are taken from ``[sampler.bagpipes]``.

        Parameters
        ----------
        config : WFSSConfig
            Normalised top-level configuration dataclass.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``r_curve`` when configured.
        """
        sampler_cfg = config.sampler.plugin_config("bagpipes", BagpipesSamplerConfig)
        if sampler_cfg.r_curve is None:
            return {}
        r_val = sampler_cfg.r_curve
        return {
            "r_curve": r_val if isinstance(r_val, bool) else np.asarray(r_val),
        }

    def __init__(
        self,
        obj_z: float | ArrayLike,
        config: WFSSConfig | Mapping[str, Any] | PathLike | None = None,
        z_range: float | None = None,
        fit_instructions: dict | None = None,
        fit_params_kwargs: dict | None = None,
        n_samples: int | None = None,
        remake_atlas: bool | None = None,
        n_cores: int | None = None,
        n_cores_atlas: int | None = None,
        n_cores_fit: int | None = None,
        n_posterior: int | None = None,
        overwrite_fit: bool | None = None,
        root_dir: PathLike | None = None,
        out_dir: PathLike | None = None,
        atlas_dir: PathLike | None = None,
        seed: int | None = None,
    ):
        super().__init__(obj_z=obj_z, config=config)

        self.obj_z = obj_z

        cfg = load_config(config)
        sed_cfg = cfg.sed
        bp_cfg = sed_cfg.plugin_config("bagpipes", BagpipesConfig).resolve_inherited(
            sed_cfg.n_cores
        )

        self.z_range = z_range if z_range is not None else sed_cfg.z_range
        self.fit_instructions = (
            fit_instructions
            if fit_instructions is not None
            else bp_cfg.fit_instructions
        )

        if self.fit_instructions is None:
            merged_fit_params = {
                **bp_cfg.fit_params_kwargs,
                "obj_z": self.obj_z,
                "z_range": self.z_range,
                "sfh_type": bp_cfg.sfh_type,
                "num_age_bins": bp_cfg.num_age_bins,
                "min_age_bin": bp_cfg.min_age_bin,
            }
            if fit_params_kwargs is not None:
                merged_fit_params.update(fit_params_kwargs)

            merged_fit_params["obj_z"] = self.obj_z
            if z_range is not None:
                merged_fit_params["z_range"] = z_range

            self.fit_instructions = generate_fit_params(**merged_fit_params)

        self.n_samples = n_samples if n_samples is not None else bp_cfg.n_atlas_samples
        self.n_posterior = (
            n_posterior if n_posterior is not None else bp_cfg.n_posterior
        )
        self.remake_atlas = (
            remake_atlas if remake_atlas is not None else bp_cfg.remake_atlas
        )

        if n_cores is not None:
            self.n_cores = n_cores_atlas if n_cores_atlas is not None else n_cores
            self.n_cores_fit = n_cores_fit if n_cores_fit is not None else n_cores
        else:
            self.n_cores = (
                n_cores_atlas if n_cores_atlas is not None else bp_cfg.n_cores_atlas
            )
            self.n_cores_fit = (
                n_cores_fit if n_cores_fit is not None else bp_cfg.n_cores_fit
            )

        self.overwrite_fit = (
            overwrite_fit if overwrite_fit is not None else sed_cfg.overwrite_fit
        )
        self.seed = seed if seed is not None else sed_cfg.seed

        paths = resolve_paths(cfg, root_dir=root_dir, out_dir=out_dir)
        self.root_dir = paths["root_dir"]
        self.out_dir = paths["out_dir"]
        self.out_dir.mkdir(exist_ok=True, parents=True)

        self.pipes_dir = (self.out_dir / "sed_fitting" / "pipes").resolve()
        self.pipes_dir.mkdir(exist_ok=True, parents=True)

        eff_atlas = atlas_dir if atlas_dir is not None else bp_cfg.atlas_dir
        self.atlas_dir = (
            self.pipes_dir / "atlases"
            if not eff_atlas
            else self.root_dir / Path(eff_atlas)
        ).resolve()
        self.atlas_dir.mkdir(exist_ok=True, parents=True)

        # Blank parameters until first run
        self.atlas_name = None
        self.atlas_path = None
        self.filter_list = None
        self.run_name = None
        self.sed_fit_cat_path = None
        self.posterior_dir = None

        return

    def load_filters_from_names(self, filter_names: ArrayLike) -> list[str]:
        """
        Load filter transmission curves given a set of filter names.

        Parameters
        ----------
        filter_names : ArrayLike
            A set of filter curve names, matching the internal
            nomenclature.

        Returns
        -------
        list[str]
            A list of filepaths for each of the filter curves.

        Notes
        -----
        In future the internal naming convention will be updated to match
        that used by `cigale` (Boquien+19).
        """

        default_filter_dir = (
            Path(wfss_tools.__file__).parent / "data" / "filter_throughputs"
        )

        # Create the filter directory; populate as needed
        # Better to copy filter curves so it's explicit which files were
        # used in the fit
        filter_dir = self.pipes_dir / "filter_throughputs"
        filter_dir.mkdir(exist_ok=True, parents=True)

        # Create a list of the filters used in our data
        self.filter_list = []
        for name in filter_names:
            new_loc = atomic_copy(
                default_filter_dir / f"{name}.txt",
                filter_dir / f"{name}.txt",
            )
            self.filter_list.append(str(new_loc))

        return self.filter_list

    def _atlas_fingerprint(self, n_samples: int | float) -> str:
        """
        Return a short deterministic hash of model, filters, size, and seed.
        """
        payload = {
            "fit_instructions": self.fit_instructions,
            "filters": [Path(f).stem for f in self.filter_list or ()],
            "n_samples": int(n_samples),
            "seed": int(self.seed) if self.seed is not None else None,
        }
        canonical = dumps_numpy_json(payload, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def gen_atlas(
        self,
        atlas_name: str | None = None,
        obj_z: float | ArrayLike | None = None,
        n_samples: int | float | None = None,
        remake_atlas: bool | None = None,
        n_cores_atlas: int | None = None,
    ) -> Path:
        """
        Generate the fit parameters and model grid.

        This method generates a dictionary of fit parameters for Bagpipes,
        as well as a large model grid to speed up the SED fitting.

        Parameters
        ----------
        atlas_name : str | None, optional
            If not ``None``, override the default naming convention for
            the model atlas.
        obj_z : float | ArrayLike | None, optional
            The redshift of the object to fit. If a scalar value is
            passed, and ``z_range==0.0``, the object will be fit to a
            single redshift value. If ``z_range!=0.0``, this will be the
            centre of the redshift window. If an array is passed, this
            explicitly sets the redshift range to use for fitting. If
            ``None`` (default), this will be set to ``self.obj_z``.
        n_samples : int | float | None, optional
            The number of samples to generate. If ``None`` (default), uses
            ``self.n_samples``. A useful number will typically be ``>10^5``.
        remake_atlas : bool | None, optional
            If ``True``, any existing model atlas with the same name will
            be recreated and overwritten. If ``None`` (default), uses
            ``self.remake_atlas``.
        n_cores_atlas : int | None, optional
            The number of processes to use when generating the model grid.
            If set to ``0`` or ``1``, the code will run on a single
            process. If set to an integer less than 0, this resolves via
            `~wfss_tools.config.resolve_n_cores` to the process CPU
            affinity count. If ``None`` (default), uses ``self.n_cores``.

        Returns
        -------
        Path
            The location of the model atlas.
        """

        if self.filter_list is None:
            raise RuntimeError(
                "Filter curves have not been loaded. Call "
                "`Bagpipes2D.load_filters_from_names()` before `gen_atlas()`."
            )

        # Allow for method override of existing attributes
        eff_n_samples = self.n_samples if n_samples is None else n_samples
        eff_remake = self.remake_atlas if remake_atlas is None else remake_atlas
        eff_n_cores = resolve_n_cores(
            self.n_cores if n_cores_atlas is None else n_cores_atlas
        )

        if obj_z is not None:
            self.obj_z = obj_z

        if atlas_name is None:
            redshift_spec = self.fit_instructions["redshift"]
            if np.ndim(redshift_spec) == 0:
                z_lo = z_hi = float(redshift_spec)
            else:
                z_lo = redshift_spec[0]
                z_hi = redshift_spec[-1]
            fingerprint = self._atlas_fingerprint(eff_n_samples)
            self.atlas_name = f"z_{z_lo}_{z_hi}_{eff_n_samples:.2E}_{fingerprint}"
        else:
            self.atlas_name = atlas_name
        self.atlas_path = self.atlas_dir / f"{self.atlas_name}.hdf5"

        if not self.atlas_path.is_file() or eff_remake:
            lock_path = self.atlas_path.with_name(f".{self.atlas_path.name}.lock")
            with file_lock(lock_path):
                if not self.atlas_path.is_file() or eff_remake:
                    with (
                        limit_threadpools(eff_n_cores),
                        AtlasGenerator(
                            fit_instructions=self.fit_instructions,
                            filt_list=self.filter_list,
                            phot_units="ergscma",
                        ) as atlas_gen,
                    ):
                        atlas_gen.gen_samples(
                            n_samples=eff_n_samples,
                            seed=self.seed,
                            parallel=eff_n_cores,
                        )

                        with atomic_write_path(self.atlas_path) as tmp_atlas_path:
                            atlas_gen.write_samples(filepath=tmp_atlas_path)

        return self.atlas_path

    def fit_atlas(
        self,
        binned_data_path: PathLike,
        binned_data_hdu: str | int | None = "PHOT_CAT",
        bagpipes_atlas_params: dict | None = None,
        load_fn: Callable | None = None,
        overwrite_fit: bool | None = None,
        id_colname: str = "bin_id",
        n_cores: int | None = None,
        obj_z: float | ArrayLike | None = None,
        z_range: float | None = None,
        run_name: str | None = None,
    ) -> SEDFitResult:
        """
        Perform a 2D SED fit to the binned photometric data.

        Parameters
        ----------
        binned_data_path : PathLike
            The location of the binned photometric catalogue and
            segmentation map used as input for Bagpipes.
        binned_data_hdu : str | int | None, optional
            The identifier of the HDU within ``binned_data_path``
            containing the photometric catalogue, by default
            ``"PHOT_CAT"``.
        bagpipes_atlas_params : dict | None, optional
            A dictionary containing instructions on the kind of model
            which should be fitted to the data. This should match the
            previously generated model grid. If ``None`` (default),
            ``self.fit_instructions`` will be used.
        load_fn : Callable | None, optional
            A function which takes the ID as an argument and returns the
            model photometry. This should be in the form of an array with
            a column of fluxes in microjanskys and a column of flux errors
            in the same units. If ``None`` (default),
            `~bagpipes_extended.pipeline.load_photom_bagpipes` will be
            used.
        overwrite_fit : bool | None, optional
            If ``True``, then any existing posterior distributions and
            output catalogues will be overwritten. If ``None`` (default),
            uses ``self.overwrite_fit``.
        id_colname : str, optional
            The name of the column in the photometric catalogue containing
            the bin ID, by default ``"bin_id"``.
        n_cores : int | None, optional
            The number of processes to use when fitting the catalogue.
            If set to ``0`` or ``1``, the code will run on a single
            process. If set to an integer less than 0, this resolves via
            `~wfss_tools.config.resolve_n_cores` to the process CPU
            affinity count. If ``None`` (default), uses
            ``self.n_cores_fit``.
        obj_z : float | ArrayLike | None, optional
            This can be used to override the redshift used for fitting, in
            case of a mismatch between the model atlas and the object of
            interest. See `~wfss_tools.sed.bagpipes.Bagpipes2D.gen_atlas`
            for more details.
        z_range : float | None, optional
            As above. If ``None`` (default), uses ``self.z_range``.
        run_name : str | None, optional
            Override the output run name. If ``None`` (default), defaults
            to ``"<binned_data_stem>_SED_fit"``.

        Returns
        -------
        SEDFitResult
            The standardised Stage 2 output dataclass containing paths to
            the output catalogue and posterior directory.
        """

        binned_path = Path(binned_data_path).resolve()
        self.run_name = (
            run_name if run_name is not None else f"{binned_path.stem}_SED_fit"
        )
        catalogue_out_path = self.pipes_dir.parent / f"{self.run_name}.fits"
        posterior_out_dir = self.pipes_dir / "posterior" / self.run_name

        # Method-level overrides, as in `gen_atlas`. We should always allow
        # this as an option (not least because I use it a lot for testing)
        eff_overwrite = self.overwrite_fit if overwrite_fit is None else overwrite_fit
        eff_n_cores = resolve_n_cores(self.n_cores_fit if n_cores is None else n_cores)
        eff_z_range = self.z_range if z_range is None else z_range
        eff_instructions = (
            self.fit_instructions
            if bagpipes_atlas_params is None
            else bagpipes_atlas_params
        )

        if (not catalogue_out_path.is_file()) or eff_overwrite:

            if load_fn is None:

                load_fn = partial(
                    load_photom_bagpipes,
                    phot_cat=binned_path,
                    cat_hdu_index=binned_data_hdu,
                )

            obs_table = Table.read(binned_path, hdu=binned_data_hdu)
            cat_IDs = np.array(obs_table[id_colname])

            assert (self.atlas_path is not None) and (self.atlas_path.is_file()), (
                "The model atlas has not been generated. Please run "
                "`Bagpipes2D.gen_atlas()` before attempting to fit observations."
            )

            with (
                limit_threadpools(eff_n_cores),
                AtlasFitter(
                    fit_instructions=eff_instructions,
                    atlas_path=self.atlas_path,
                    out_path=self.pipes_dir.parent,
                    overwrite=eff_overwrite,
                ) as atlas_fitter,
            ):

                atlas_fitter.fit_catalogue(
                    IDs=cat_IDs,
                    load_data=load_fn,
                    spectrum_exists=False,
                    make_plots=False,
                    cat_filt_list=self.filter_list,
                    run=self.run_name,
                    parallel=eff_n_cores,
                    redshifts=self.obj_z if obj_z is None else obj_z,
                    redshift_range=eff_z_range,
                    n_posterior=self.n_posterior,
                )

        self.sed_fit_cat_path = catalogue_out_path
        self.posterior_dir = posterior_out_dir

        return SEDFitResult(
            fitter_name=self.fitter_name,
            run_name=self.run_name,
            binned_data_path=binned_path,
            catalogue_path=self.sed_fit_cat_path,
            posterior_dir=self.posterior_dir,
            metadata={
                "MRSEDFIT": (self.fitter_name, "2D SED fitting backend"),
                "MRBPRUN": (
                    str(self.run_name),
                    "The name of the bagpipes run used to generate "
                    "the prior templates.",
                ),
                "MRBPFCAT": (
                    str(self.sed_fit_cat_path),
                    "The bagpipes output fit catalogue.",
                ),
            },
        )

    def fit(
        self,
        binned_data_path: PathLike,
        binned_data_hdu: str | int | None = "PHOT_CAT",
        **kwargs,
    ) -> SEDFitResult:
        """
        Execute the full Stage 2 Bagpipes workflow (filters, atlas, and fit).

        Parameters
        ----------
        binned_data_path : PathLike
            The location of the binned photometric catalogue and
            segmentation map FITS file produced by Stage 1.
        binned_data_hdu : str | int | None, optional
            The identifier of the HDU within ``binned_data_path``
            containing the photometric catalogue, by default
            ``"PHOT_CAT"``.
        **kwargs : dict
            Additional keyword arguments forwarded to `fit_atlas`.

        Returns
        -------
        SEDFitResult
            The standardised Stage 2 output dataclass.
        """
        if self.filter_list is None:
            phot_cat = Table.read(binned_data_path, hdu=binned_data_hdu)
            filt_names = [
                c.removesuffix("_var") for c in phot_cat.colnames if c.endswith("_var")
            ]
            self.load_filters_from_names(filter_names=filt_names)

        self.gen_atlas()
        return self.fit_atlas(
            binned_data_path=binned_data_path,
            binned_data_hdu=binned_data_hdu,
            **kwargs,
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
    ) -> BagpipesTemplateSampler:
        """
        Instantiate a `BagpipesTemplateSampler` from Stage 2 outputs.

        Parameters
        ----------
        fit_result : SEDFitResult
            The output dataclass returned by `fit` or `fit_atlas`.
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
            Additional keyword arguments forwarded to
            `BagpipesTemplateSampler`.

        Returns
        -------
        BagpipesTemplateSampler
            An initialised Bagpipes template sampler for Stage 3.
        """
        if fit_result.posterior_dir is None:
            raise ValueError(
                "`fit_result.posterior_dir` is None; cannot initialise "
                "`BagpipesTemplateSampler`."
            )

        return BagpipesTemplateSampler(
            posterior_ids=region_ids,
            posterior_dir=fit_result.posterior_dir,
            seed=seed,
            cpu_count=cpu_count,
            cache_all_spectra=cache_all_spectra,
            veldisp=veldisp,
            spec_wavs=np.asarray(spec_wavs) if spec_wavs is not None else None,
            **kwargs,
        )
