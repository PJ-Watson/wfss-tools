"""Top-level workflow manager coordinating Stages 1, 2, and 3."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table
from tqdm import tqdm

from wfss_tools.backends.base import SpectralDataModel
from wfss_tools.config import WFSSConfig, load_config, resolve_n_cores, resolve_paths
from wfss_tools.fitting.multiregion import MultiRegionFit
from wfss_tools.imaging.aligner import BeamAligner
from wfss_tools.samplers.agn import (
    AGNSamplerConfig,
    AGNTemplateSampler,
    select_nuclear_regions,
)
from wfss_tools.sed.base import SEDFitResult, SEDFitter2D
from wfss_tools.utils import (
    configure_worker_environment,
    get_mp_context,
    limit_threadpools,
    object_log_path,
    redirect_object_logs,
    tqdm_disabled,
    warmup_numba_cache,
)

__all__ = [
    "GalaxyTarget",
    "StageAllocation",
    "GalaxyRunResult",
    "MultiRegionManager",
    "BatchMultiRegionManager",
]


@dataclass(frozen=True)
class GalaxyTarget:
    """
    A dataclass handling one target galaxy in a batch workflow run.

    Attributes
    ----------
    obj_id : int
        Unique object identifier.
    obj_z : float
        Redshift of the target object.
    meta : dict[str, Any]
        Optional free-form metadata carried with the target.
    """

    obj_id: int
    obj_z: float
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.obj_id, bool):
            raise TypeError("`obj_id` must be an integer, not bool.")
        object.__setattr__(self, "obj_id", int(self.obj_id))
        object.__setattr__(self, "obj_z", float(self.obj_z))
        object.__setattr__(self, "meta", dict(self.meta or {}))


@dataclass(frozen=True)
class StageAllocation:
    """
    Planned worker-process and per-worker thread allocation for one stage.

    Attributes
    ----------
    stage : str
        Stage name (``"imaging"``, ``"sed_prepare"``, ``"sed_fit"``, or
        ``"fitting"``).
    total_cores : int
        Resolved total CPU core budget for this stage.
    n_workers : int
        Number of parallel worker processes to launch.
    threads_per_worker : int
        CPU thread/core budget allocated to each worker process.
    nnls_threads : int
        OpenMP thread count passed to the Stage 3 NNLS solver per worker.
    estimated_worker_bytes : int
        Estimated peak memory footprint per worker in bytes.
    """

    stage: str
    total_cores: int
    n_workers: int
    threads_per_worker: int
    nnls_threads: int = 1
    estimated_worker_bytes: int = 0


@dataclass
class GalaxyRunResult:
    """
    Per-galaxy outputs and execution state across batch workflow stages.

    Attributes
    ----------
    obj_id : int
        Unique object identifier.
    obj_z : float
        Target redshift used for the run.
    beam_path : Path | None
        Stage 1 aligned/stacked ``*beams.fits`` file path, if produced.
    binned_data_path : Path | None
        Stage 1 binned photometry and segmentation FITS path, if produced.
    sed_fit_result : SEDFitResult | None
        Stage 2 SED fitting output dataclass, if produced.
    grism_fit_path : Path | None
        Stage 3 HDF5 multi-region fit archive path, if produced.
    n_regions : int
        Number of spatial bins/regions in ``PHOT_CAT`` (``0`` until known).
    log_path : Path | None
        Per-galaxy log file path when ``log_to_file=True``.
    status : str
        Current lifecycle status (``"pending"``, ``"done"``, or
        ``"failed"``).
    failed_stage : str | None
        Stage name where an exception occurred, or ``None``.
    error : str | None
        Error summary string when ``status == "failed"``.
    """

    obj_id: int
    obj_z: float
    beam_path: Path | None = None
    binned_data_path: Path | None = None
    sed_fit_result: SEDFitResult | None = None
    grism_fit_path: Path | None = None
    n_regions: int = 0
    log_path: Path | None = None
    status: str = "pending"
    failed_stage: str | None = None
    error: str | None = None


def _read_phot_cat_metadata(binned_data_path: PathLike) -> tuple[int, tuple[str, ...]]:
    """
    Read spatial region count and filter names from ``PHOT_CAT``.

    Parameters
    ----------
    binned_data_path : PathLike
        Stage 1 binned photometry FITS file.

    Returns
    -------
    n_regions : int
        Number of spatial bins in ``PHOT_CAT``.
    filter_names : tuple[str, ...]
        Filter names inferred from ``*_var`` column names.
    """
    phot_cat = Table.read(binned_data_path, hdu="PHOT_CAT")
    filt_names = tuple(
        col.removesuffix("_var") for col in phot_cat.colnames if col.endswith("_var")
    )
    return len(phot_cat), filt_names


def _normalise_targets(
    targets: (
        Iterable[int | tuple[int, float] | Mapping[str, Any] | GalaxyTarget]
        | Mapping[int, float]
        | Table
    ),
    redshifts: Sequence[float] | None = None,
) -> list[GalaxyTarget]:
    """
    Normalise flexible target specifications into a list of `GalaxyTarget`.

    This should allow for a wide range of inputs from the user whilst
    having a consistent internal interface.

    Parameters
    ----------
    targets : Iterable | Mapping | ~astropy.table.Table
        Galaxy targets given as: a mapping ``{obj_id: obj_z}``, an
        `~astropy.table.Table` with ``id``/``obj_id``/``ID`` and
        ``z``/``obj_z``/``redshift`` columns, a sequence of
        `GalaxyTarget`, ``(obj_id, obj_z)`` pairs, or dicts, or a sequence
        of ``obj_id`` values paired with ``redshifts``.
    redshifts : Sequence[float] | None, optional
        Redshifts matching ``targets`` when ``targets`` supplies bare IDs.

    Returns
    -------
    list[GalaxyTarget]
        Validated list of unique `GalaxyTarget` objects in input order.
    """
    normalised: list[GalaxyTarget] = []

    if isinstance(targets, Table):
        if redshifts is not None:
            raise ValueError(
                "`redshifts` cannot be passed alongside an astropy `Table`."
            )
        id_col = next(
            (c for c in ("obj_id", "id", "ID") if c in targets.colnames),
            None,
        )
        z_col = next(
            (c for c in ("obj_z", "z", "redshift") if c in targets.colnames),
            None,
        )
        if id_col is None or z_col is None:
            raise ValueError(
                "Target table must contain an ID column ('obj_id', 'id', or "
                "'ID') and a redshift column ('obj_z', 'z', or 'redshift')."
            )
        extra_cols = [c for c in targets.colnames if c not in {id_col, z_col}]
        for row in targets:
            meta = {c: row[c] for c in extra_cols}
            normalised.append(
                GalaxyTarget(
                    obj_id=int(row[id_col]), obj_z=float(row[z_col]), meta=meta
                )
            )
    elif isinstance(targets, Mapping):
        if redshifts is not None:
            raise ValueError(
                "`redshifts` cannot be passed when `targets` is a mapping."
            )
        for obj_id, obj_z in targets.items():
            normalised.append(GalaxyTarget(obj_id=int(obj_id), obj_z=float(obj_z)))
    else:
        items = list(targets)
        if redshifts is not None:
            z_list = list(redshifts)
            if len(items) != len(z_list):
                raise ValueError(
                    "`targets` and `redshifts` must have matching lengths "
                    f"({len(items)} != {len(z_list)})."
                )
            for item, z_val in zip(items, z_list, strict=True):
                if isinstance(item, GalaxyTarget):
                    normalised.append(
                        GalaxyTarget(
                            obj_id=item.obj_id, obj_z=float(z_val), meta=item.meta
                        )
                    )
                elif isinstance(item, Mapping):
                    id_key = next(
                        (k for k in ("obj_id", "id", "ID") if k in item),
                        None,
                    )
                    if id_key is None:
                        raise ValueError(
                            f"Target mapping {item!r} must include 'obj_id' or 'id'."
                        )
                    meta = {k: v for k, v in item.items() if k != id_key}
                    normalised.append(
                        GalaxyTarget(
                            obj_id=int(item[id_key]), obj_z=float(z_val), meta=meta
                        )
                    )
                else:
                    normalised.append(
                        GalaxyTarget(obj_id=int(item), obj_z=float(z_val))
                    )
        else:
            for item in items:
                if isinstance(item, GalaxyTarget):
                    normalised.append(item)
                elif isinstance(item, Mapping):
                    id_key = next(
                        (k for k in ("obj_id", "id", "ID") if k in item),
                        None,
                    )
                    z_key = next(
                        (k for k in ("obj_z", "z", "redshift") if k in item),
                        None,
                    )
                    if id_key is None or z_key is None:
                        raise ValueError(
                            f"Target mapping {item!r} must include ID and redshift keys."
                        )
                    meta = {k: v for k, v in item.items() if k not in {id_key, z_key}}
                    normalised.append(
                        GalaxyTarget(
                            obj_id=int(item[id_key]),
                            obj_z=float(item[z_key]),
                            meta=meta,
                        )
                    )
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    normalised.append(
                        GalaxyTarget(obj_id=int(item[0]), obj_z=float(item[1]))
                    )
                else:
                    raise ValueError(
                        "Bare integer `targets` require passing a matching `redshifts` "
                        f"sequence; got {item!r}."
                    )

    seen_ids: set[int] = set()
    for target in normalised:
        if target.obj_id in seen_ids:
            raise ValueError(f"Duplicate `obj_id` {target.obj_id} in batch targets.")
        seen_ids.add(target.obj_id)
    return normalised


def _stage_config_dict(
    base_cfg_dict: Mapping[str, Any],
    stage: str,
    threads_per_worker: int,
    nnls_threads: int = 1,
    *,
    sed_fitter_cls: type[SEDFitter2D] | None = None,
    backend_cls: type[SpectralDataModel] | None = None,
    worker_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Return a deep-copied config dict with plugin-derived core overrides.

    Parameters
    ----------
    base_cfg_dict : Mapping[str, Any]
        Serialised base `WFSSConfig` dictionary.
    stage : str
        Target stage (``"imaging"``, ``"sed"``, or ``"fitting"``).
    threads_per_worker : int
        CPU core/thread count allocated per worker.
    nnls_threads : int, optional
        Stage 3 ``fitting.nnls.threads`` override, by default ``1``.
    sed_fitter_cls : type of SEDFitter2D | None, optional
        Explicit SED fitter class providing ``apply_worker_core_budget``
        for ``stage == "sed"``. Resolved from ``cfg_dict["sed"]["method"]``
        when ``None``.
    backend_cls : type of SpectralDataModel | None, optional
        Explicit backend class providing ``apply_worker_core_budget`` for
        ``stage == "fitting"``. Resolved from
        ``cfg_dict["backend"]["type"]`` when ``None``.
    worker_overrides : Mapping[str, Any] | None, optional
        Plugin-specific worker configuration overrides forwarded to the
        active plugin's ``apply_worker_core_budget`` hook.

    Returns
    -------
    dict[str, Any]
        Updated configuration dictionary ready for worker construction.
    """
    cfg_dict = copy.deepcopy(dict(base_cfg_dict))
    overrides = dict(worker_overrides or {})

    if stage == "imaging":
        cfg_dict.setdefault("resources", {})["n_cores"] = int(threads_per_worker)
        cfg_dict.setdefault("imaging", {})["n_cores"] = int(threads_per_worker)
        return cfg_dict

    if stage == "sed":
        eff_sed_cls = sed_fitter_cls or SEDFitter2D._resolve_fitter_cls(
            str(cfg_dict.get("sed", {}).get("method", "bagpipes"))
        )
        return eff_sed_cls.apply_worker_core_budget(
            cfg_dict, threads_per_worker, **overrides
        )

    if stage == "fitting":
        eff_backend_cls = backend_cls or SpectralDataModel._resolve_backend_cls(
            str(cfg_dict.get("backend", {}).get("type", "grizli_multibeam"))
        )
        return eff_backend_cls.apply_worker_core_budget(
            cfg_dict,
            threads_per_worker,
            nnls_threads=nnls_threads,
            **overrides,
        )

    raise ValueError(f"Unknown stage {stage!r} for worker config preparation.")


def _stage1_worker(
    obj_id: int,
    obj_z: float,
    cfg_dict: dict[str, Any],
    threads_per_worker: int,
    log_to_file: bool,
    log_path: Path | None,
    stage_kwargs: dict[str, Any],
    configure_env: bool = True,
) -> tuple[int, Path | None, Path, int]:
    """
    Run Stage 1 alignment and binning for one galaxy in a worker process.
    """
    if configure_env:
        configure_worker_environment(
            n_threads=threads_per_worker, headless_matplotlib=True
        )
    manager = MultiRegionManager(
        config_path=cfg_dict,
        obj_id=obj_id,
        obj_z=obj_z,
        log_to_file=log_to_file,
        log_path=log_path,
    )
    beam_path, binned_data_path = manager.run_alignment(**stage_kwargs)
    n_regions, _ = _read_phot_cat_metadata(binned_data_path)
    return obj_id, beam_path, binned_data_path, n_regions


def _stage2_worker(
    obj_id: int,
    obj_z: float,
    cfg_dict: dict[str, Any],
    binned_data_path: Path,
    threads_per_worker: int,
    log_to_file: bool,
    log_path: Path | None,
    stage_kwargs: dict[str, Any],
    configure_env: bool = True,
) -> tuple[int, SEDFitResult]:
    """Run Stage 2 SED fitting for one galaxy inside a worker process."""
    if configure_env:
        configure_worker_environment(
            n_threads=threads_per_worker, headless_matplotlib=True
        )
    manager = MultiRegionManager(
        config_path=cfg_dict,
        obj_id=obj_id,
        obj_z=obj_z,
        log_to_file=log_to_file,
        log_path=log_path,
    )
    fit_result = manager.run_sed_fit(binned_data_path=binned_data_path, **stage_kwargs)
    return obj_id, fit_result


def _stage3_worker(
    obj_id: int,
    obj_z: float,
    cfg_dict: dict[str, Any],
    beam_path: Path | None,
    binned_data_path: Path,
    sed_fit_result: SEDFitResult,
    threads_per_worker: int,
    log_to_file: bool,
    log_path: Path | None,
    stage_kwargs: dict[str, Any],
    configure_env: bool = True,
) -> tuple[int, Path]:
    """
    Run Stage 3 multi-region fitting for one galaxy in a worker process.
    """
    if configure_env:
        configure_worker_environment(
            n_threads=threads_per_worker, headless_matplotlib=True
        )
    manager = MultiRegionManager(
        config_path=cfg_dict,
        obj_id=obj_id,
        obj_z=obj_z,
        log_to_file=log_to_file,
        log_path=log_path,
    )
    fit_path = manager.run_grism_fit(
        beam_path=beam_path,
        binned_data_path=binned_data_path,
        sed_fit_result=sed_fit_result,
        **stage_kwargs,
    )
    return obj_id, fit_path


class MultiRegionManager:
    """
    Coordinate the three independent stages of multi-region grism fitting.

    The workflow consists of:

    1. Stack and/or align imaging (`BeamAligner`).
    2. Run a 2D SED fit (`SEDFitter2D`).
    3. Run the multi-region grism fit (`MultiRegionFit`).

    Parameters
    ----------
    config_path : PathLike | Mapping[str, Any] | WFSSConfig
        Path to a TOML-formatted configuration file, an in-memory
        configuration mapping, or a `~wfss_tools.config.WFSSConfig`
        containing parameters for the workflow stages.
    obj_id : int
        The object ID number to fit.
    obj_z : float
        The redshift of the object to fit.
    sed_fitter : SEDFitter2D | None, optional
        An explicit `~wfss_tools.sed.base.SEDFitter2D` instance. If
        ``None`` (default), the backend is selected via
        `~wfss_tools.sed.base.SEDFitter2D.from_config` using
        ``config.sed.method`` (defaulting to
        `~wfss_tools.sed.bagpipes.Bagpipes2D`).
    data_model : SpectralDataModel | None, optional
        An explicit `~wfss_tools.backends.base.SpectralDataModel`
        observational backend passed through to Stage 1 alignment and
        Stage 3 fitting, by default ``None``.
    log_to_file : bool, optional
        If ``True``, route console output for all stages into a per-object
        log file at ``log_path`` (defaulting to
        ``<out_dir>/logs/<obj_id>.log``) and suppress ANSI cursor escapes
        and inner progress bars. By default ``False``.
    log_path : PathLike | None, optional
        Optional explicit log file path overriding
        ``<out_dir>/logs/<obj_id>.log`` when ``log_to_file=True``. By
        default ``None``.
    """

    def __init__(
        self,
        config_path: PathLike | Mapping[str, Any] | WFSSConfig,
        obj_id: int,
        obj_z: float,
        sed_fitter: SEDFitter2D | None = None,
        data_model: SpectralDataModel | None = None,
        log_to_file: bool = False,
        log_path: PathLike | None = None,
    ):
        self.config_path = (
            Path(config_path) if isinstance(config_path, (PathLike, str)) else None
        )
        self.obj_id = obj_id
        self.obj_z = obj_z
        self.data_model = data_model

        self.config = load_config(config_path)
        self.out_dir = resolve_paths(self.config)["out_dir"]
        self.log_to_file = bool(log_to_file)
        self.log_path = (
            Path(log_path)
            if log_path is not None
            else object_log_path(self.out_dir, self.obj_id)
        )
        self._log_redirect_active = False

        if sed_fitter is not None:
            self.sed_fitter = sed_fitter
        else:
            self.sed_fitter = SEDFitter2D.from_config(self.config, obj_z=self.obj_z)

    @contextmanager
    def _stage_log_context(self) -> Iterator[None]:
        """
        Redirect output to ``self.log_path`` once across all stage calls.
        """
        if not self.log_to_file or self._log_redirect_active:
            with nullcontext():
                yield
            return

        self._log_redirect_active = True
        try:
            with redirect_object_logs(self.log_path):
                yield
        finally:
            self._log_redirect_active = False

    def run_alignment(self, **kwargs) -> tuple[Path | None, Path]:
        """
        Run Stage 1: beam stacking, image alignment, and spatial binning.

        Parameters
        ----------
        **kwargs : dict, optional
            Additional keyword arguments forwarded to
            `~wfss_tools.imaging.aligner.BeamAligner`.

        Returns
        -------
        beam_path : Path or None
            The location of the aligned/stacked ``*beams.fits`` file, or
            ``None`` when aligning against a non-beam backend.
        binned_data_path : Path
            The location of the binned photometry and segmentation map
            FITS file.
        """
        with self._stage_log_context():
            if self.data_model is not None and "data_model" not in kwargs:
                kwargs["data_model"] = self.data_model
            aligner = BeamAligner(
                obj_id=self.obj_id,
                config=self.config,
                **kwargs,
            )
            return aligner.run_all()

    def run_sed_fit(self, binned_data_path: PathLike, **kwargs) -> SEDFitResult:
        """
        Run Stage 2: 2D spatially-resolved SED fitting.

        Parameters
        ----------
        binned_data_path : PathLike
            The location of the binned photometric catalogue and
            segmentation map FITS file produced by Stage 1.
        **kwargs : dict, optional
            Additional keyword arguments forwarded to
            ``self.sed_fitter.fit()``.

        Returns
        -------
        SEDFitResult
            The standardised Stage 2 SED fitting output dataclass.
        """
        with self._stage_log_context():
            return self.sed_fitter.fit(binned_data_path=binned_data_path, **kwargs)

    def run_grism_fit(
        self,
        beam_path: PathLike | None,
        binned_data_path: PathLike,
        sed_fit_result: SEDFitResult,
        data_model: SpectralDataModel | None = None,
        **kwargs,
    ) -> Path:
        """
        Run Stage 3: forward-modelled multi-region grism spectral fitting.

        Parameters
        ----------
        beam_path : PathLike or None
            The location of the aligned/stacked ``*beams.fits`` file
            produced by Stage 1, or ``None`` when supplying an explicit
            ``data_model``.
        binned_data_path : PathLike
            The location of the binned photometry and segmentation map
            FITS file produced by Stage 1.
        sed_fit_result : SEDFitResult
            The Stage 2 output dataclass from `run_sed_fit`.
        data_model : SpectralDataModel | None, optional
            An explicit observational backend overriding
            ``self.data_model``, by default ``None``.
        **kwargs : dict, optional
            Additional keyword arguments overriding
            ``grism_fit_kwargs`` in `~wfss_tools.fitting.multiregion.MultiRegionFit.fit_at_z`.

        Returns
        -------
        Path
            The path to the self-contained HDF5 fit archive.
        """
        with self._stage_log_context():
            eff_data_model = data_model if data_model is not None else self.data_model
            with MultiRegionFit(
                config=self.config,
                obj_id=self.obj_id,
                obj_z=self.obj_z,
                beam_path=beam_path,
                binned_data_path=binned_data_path,
                sed_fit_result=sed_fit_result,
                data_model=eff_data_model,
                run_all=False,
            ) as grism_fitter:

                fit_kwargs = {**grism_fitter.grism_fit_kwargs, **kwargs}

                sampler_kwargs = {
                    "veldisp": fit_kwargs["veldisp"],
                    "seed": fit_kwargs["seed"],
                    "cpu_count": fit_kwargs["cpu_count"],
                    "cache_all_spectra": fit_kwargs["cache_spec"],
                }
                if fit_kwargs.get("spec_wavs") is not None:
                    sampler_kwargs["spec_wavs"] = np.asarray(fit_kwargs["spec_wavs"])
                elif (
                    grism_fitter.data_model is not None
                    and grism_fitter.data_model.default_spec_wavs is not None
                ):
                    sampler_kwargs["spec_wavs"] = (
                        grism_fitter.data_model.default_spec_wavs
                    )

                sampler_kwargs.update(
                    self.sed_fitter.sampler_kwargs_from_config(self.config)
                )

                sampler = self.sed_fitter.get_sampler(
                    fit_result=sed_fit_result,
                    region_ids=grism_fitter.regions_seg_ids,
                    **sampler_kwargs,
                )

                if "agn" in self.config.sampler.plugins:
                    agn_cfg = self.config.sampler.plugin_config("agn", AGNSamplerConfig)
                    if agn_cfg.enabled:
                        agn_region_idxs = select_nuclear_regions(
                            seg_map=grism_fitter.regions_seg_map,
                            seg_wcs=grism_fitter.regions_seg_wcs,
                            region_ids=grism_fitter.regions_seg_ids,
                            ra=grism_fitter.ra,
                            dec=grism_fitter.dec,
                            radius_arcsec=agn_cfg.nuclear_radius_arcsec,
                            explicit_region_ids=agn_cfg.region_ids,
                        )
                        sampler = AGNTemplateSampler.from_config(
                            base_sampler=sampler,
                            config=agn_cfg,
                            redshift=self.obj_z,
                            agn_region_idxs=agn_region_idxs,
                            spec_wavs=sampler_kwargs.get("spec_wavs"),
                        )

                return grism_fitter.fit_at_z(
                    self.obj_z,
                    template_sampler=sampler,
                    **fit_kwargs,
                )

    def run_all(self) -> Path:
        """
        Execute Stages 1, 2, and 3 sequentially.

        Returns
        -------
        Path
            The path to the self-contained HDF5 fit archive produced by
            Stage 3.
        """
        with self._stage_log_context():
            beam_path, binned_data_path = self.run_alignment()
            sed_fit_result = self.run_sed_fit(binned_data_path=binned_data_path)
            return self.run_grism_fit(
                beam_path=beam_path,
                binned_data_path=binned_data_path,
                sed_fit_result=sed_fit_result,
            )


class BatchMultiRegionManager:
    """
    Orchestrate the multi-region fitting over many galaxies in parallel.

    Executes Stages 1, 2, and 3 across a batch of galaxies as barriered
    stages:

    - **Stage 1 (``imaging``)**: Direct image alignment and spatial binning
      in a worker pool.
    - **Stage 2a (``sed_prepare``)**: Optional plugin-defined sequential
      preparation (e.g. building unique shared model atlases) via
      `SEDFitter2D.prepare_batch`.
    - **Stage 2b (``sed_fit``)**: Plugin-planned SED fitting. This can be
      either parallel per-galaxy workers ordered by descending
      ``n_regions`` (longest-processing-time first, or LPT) or a plugin's
      joint `SEDFitter2D.fit_batch` implementation.
    - **Stage 3 (``fitting``)**: LPT-scheduled parallel multi-region grism
      fits, delegated through `SpectralDataModel` resource planning and
      cache warmup hooks.

    Parameters
    ----------
    config_path : PathLike | Mapping[str, Any] | WFSSConfig
        Path to a TOML configuration file, in-memory mapping, or
        `~wfss_tools.config.WFSSConfig`.
    targets : Iterable | Mapping | ~astropy.table.Table
        Galaxy targets given as ``{obj_id: obj_z}``, an
        `~astropy.table.Table`, a sequence of `GalaxyTarget` / dicts /
        ``(obj_id, obj_z)`` pairs, or a sequence of bare IDs paired with
        ``redshifts``.
    redshifts : Sequence[float] | None, optional
        Redshifts paired with bare-ID ``targets``, by default ``None``.
    fail_fast : bool, optional
        If ``True``, cancel pending operations and raise an exception
        immediately on the first galaxy failure. If ``False`` (default),
        isolate failed galaxies with ``status="failed"`` and continue
        running for the remaining targets.
    log_to_file : bool, optional
        Route per-galaxy stage output to ``<out_dir>/logs/<obj_id>.log``
        and suppress ANSI escape sequences, by default ``True``.
    mp_start_method : str | None, optional
        Optional multiprocessing start method (``"forkserver"`` or
        ``"spawn"``) validated via `~wfss_tools.utils.get_mp_context`.
    io_worker_cap : int, optional
        Maximum worker processes used automatically for I/O-bound Stage 1
        when no explicit cap is configured, by default ``8``.
    progress : bool, optional
        Display an outer stage-level ``tqdm`` progress bar over galaxies,
        by default ``True``.
    """

    def __init__(
        self,
        config_path: PathLike | Mapping[str, Any] | WFSSConfig,
        targets: (
            Iterable[int | tuple[int, float] | Mapping[str, Any] | GalaxyTarget]
            | Mapping[int, float]
            | Table
        ),
        redshifts: Sequence[float] | None = None,
        *,
        fail_fast: bool = False,
        log_to_file: bool = True,
        mp_start_method: str | None = None,
        io_worker_cap: int = 8,
        progress: bool = True,
    ) -> None:
        self.config_path = (
            Path(config_path) if isinstance(config_path, (PathLike, str)) else None
        )
        self.config = load_config(config_path)
        self._config_dict = self.config.to_dict()
        self.out_dir = resolve_paths(self.config)["out_dir"]
        self.targets = _normalise_targets(targets, redshifts=redshifts)
        self.fail_fast = bool(fail_fast)
        self.log_to_file = bool(log_to_file)
        self.mp_start_method = mp_start_method
        self.io_worker_cap = max(1, int(io_worker_cap))
        self.progress = bool(progress)
        self._prepared_sed_inputs = False
        self._sed_worker_overrides: dict[str, Any] = {}

        self._sed_fitter_cls = SEDFitter2D._resolve_fitter_cls(self.config.sed.method)
        self._sed_fitter_cls.validate_plugin_config(self.config)
        self._backend_cls = SpectralDataModel._resolve_backend_cls(
            self.config.backend.type
        )
        self._backend_cls.validate_plugin_config(self.config)

        self.results: dict[int, GalaxyRunResult] = {
            t.obj_id: GalaxyRunResult(
                obj_id=t.obj_id,
                obj_z=t.obj_z,
                log_path=(
                    object_log_path(self.out_dir, t.obj_id)
                    if self.log_to_file
                    else None
                ),
            )
            for t in self.targets
        }

    def _effective_worker_cap(self, stage_worker_cap: int | None) -> int | None:
        """Combine ``resources.max_workers`` with an optional stage cap."""
        caps: list[int] = []
        if self.config.resources.max_workers > 0:
            caps.append(int(self.config.resources.max_workers))
        if stage_worker_cap is not None:
            caps.append(int(stage_worker_cap))
        return min(caps) if caps else None

    def plan_resources(
        self,
        stage: str,
        n_items: int | None = None,
        available_ram_bytes: int | None = None,
    ) -> StageAllocation:
        """
        Plan worker-process and per-worker thread allocations for a stage.

        Parameters
        ----------
        stage : str
            Stage name: ``"imaging"``, ``"sed_prepare"``, ``"sed_fit"``,
            or ``"fitting"``.
        n_items : int | None, optional
            Number of galaxy work items queued for this stage. Defaults to
            ``len(self.targets)``.
        available_ram_bytes : int | None, optional
            Available system RAM in bytes forwarded to plugin resource
            planning hooks (e.g. ``"sed_fit"``). Defaults to querying
            available memory at runtime.

        Returns
        -------
        StageAllocation
            Planned core budget, worker count, threads per worker, and NNLS
            thread limit.
        """
        n_gal = len(self.targets) if n_items is None else max(0, int(n_items))
        default_cores = self.config.resources.n_cores

        if stage == "imaging":
            core_spec = (
                self.config.imaging.n_cores
                if self.config.imaging.n_cores is not None
                else default_cores
            )
            total_cores = resolve_n_cores(core_spec)
            cap = self._effective_worker_cap(self.config.imaging.n_workers)
            if n_gal == 0:
                return StageAllocation(
                    stage=stage,
                    total_cores=total_cores,
                    n_workers=0,
                    threads_per_worker=total_cores,
                )
            if n_gal == 1:
                return StageAllocation(
                    stage=stage,
                    total_cores=total_cores,
                    n_workers=1,
                    threads_per_worker=total_cores,
                )
            if cap is not None:
                n_workers = max(1, min(total_cores, n_gal, cap))
            else:
                n_workers = max(1, min(total_cores, n_gal, self.io_worker_cap))
            threads_per_worker = 1 if n_workers > 1 else total_cores
            return StageAllocation(
                stage=stage,
                total_cores=total_cores,
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
            )

        if stage == "sed_prepare":
            cap = self._effective_worker_cap(self.config.sed.n_workers)
            plan = self._sed_fitter_cls.plan_batch_resources(
                self.config,
                phase="prepare",
                n_items=n_gal,
                worker_cap=cap,
                available_ram_bytes=available_ram_bytes,
            )
            return StageAllocation(
                stage=stage,
                total_cores=plan.total_cores,
                n_workers=plan.n_workers,
                threads_per_worker=plan.threads_per_worker,
                estimated_worker_bytes=plan.estimated_worker_bytes,
            )

        if stage == "sed_fit":
            cap = self._effective_worker_cap(self.config.sed.n_workers)
            plan = self._sed_fitter_cls.plan_batch_resources(
                self.config,
                phase="fit",
                n_items=n_gal,
                worker_cap=cap,
                available_ram_bytes=available_ram_bytes,
            )
            return StageAllocation(
                stage=stage,
                total_cores=plan.total_cores,
                n_workers=plan.n_workers,
                threads_per_worker=plan.threads_per_worker,
                estimated_worker_bytes=plan.estimated_worker_bytes,
            )

        if stage == "fitting":
            cap = self._effective_worker_cap(self.config.fitting.n_workers)
            total_cores, n_workers, threads_per_worker, nnls_threads = (
                self._backend_cls.plan_fitting_resources(
                    self.config,
                    n_items=n_gal,
                    worker_cap=cap,
                )
            )
            return StageAllocation(
                stage=stage,
                total_cores=total_cores,
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
                nnls_threads=nnls_threads,
            )

        raise ValueError(
            f"Unknown workflow stage {stage!r}. Expected 'imaging', "
            "'sed_prepare', 'sed_fit', or 'fitting'."
        )

    def _ordered_targets_by_regions(
        self, targets: Sequence[GalaxyTarget]
    ) -> list[GalaxyTarget]:
        """
        Sort active targets by descending ``n_regions`` (LPT scheduling).
        """
        return sorted(
            targets,
            key=lambda t: (-self.results[t.obj_id].n_regions, t.obj_id),
        )

    def _record_failure(
        self, obj_id: int, stage_label: str, exc: BaseException
    ) -> None:
        """Mark one galaxy target as failed with its error message."""
        res = self.results[obj_id]
        res.status = "failed"
        res.failed_stage = stage_label
        res.error = f"{type(exc).__name__}: {exc}"

    def _dispatch_stage(
        self,
        stage_label: str,
        items: Sequence[GalaxyTarget],
        alloc: StageAllocation,
        worker_fn: Callable[..., Any],
        args_builder: Callable[[GalaxyTarget], tuple[Any, ...]],
        on_success: Callable[[GalaxyTarget, Any], None],
        desc: str,
    ) -> dict[int, GalaxyRunResult]:
        """
        Execute one barriered stage sequentially, or in a worker pool.

        Each stage must complete before the following stage is executed.

        Parameters
        ----------
        stage_label : str
            Stage name recorded on failure.
        items : Sequence[GalaxyTarget]
            Ordered list of targets to execute.
        alloc : StageAllocation
            Planned worker/thread allocation for this stage.
        worker_fn : Callable
            Top-level picklable worker function.
        args_builder : Callable
            Function returning positional arguments for ``worker_fn(target)``.
        on_success : Callable
            Callback updating ``self.results[target.obj_id]`` with worker
            output.
        desc : str
            Description shown on the outer ``tqdm`` progress bar.

        Returns
        -------
        dict[int, GalaxyRunResult]
            Updated per-galaxy results dictionary.
        """
        if not items:
            return self.results

        disable_pbar = tqdm_disabled() or not self.progress

        if alloc.n_workers <= 1:
            with (
                limit_threadpools(alloc.threads_per_worker),
                tqdm(total=len(items), desc=desc, disable=disable_pbar) as pbar,
            ):
                for target in items:
                    try:
                        output = worker_fn(*args_builder(target))
                        on_success(target, output)
                    except Exception as exc:
                        self._record_failure(target.obj_id, stage_label, exc)
                        if self.fail_fast:
                            raise
                    finally:
                        pbar.update(1)
            return self.results

        mp_ctx = get_mp_context(self.mp_start_method)
        executor = ProcessPoolExecutor(
            max_workers=alloc.n_workers,
            mp_context=mp_ctx,
            initializer=configure_worker_environment,
            initargs=(alloc.threads_per_worker,),
        )
        try:
            future_to_target = {
                executor.submit(worker_fn, *args_builder(target)): target
                for target in items
            }
            with tqdm(total=len(items), desc=desc, disable=disable_pbar) as pbar:
                for fut in as_completed(future_to_target):
                    target = future_to_target[fut]
                    try:
                        output = fut.result()
                        on_success(target, output)
                    except Exception as exc:
                        self._record_failure(target.obj_id, stage_label, exc)
                        if self.fail_fast:
                            raise
                    finally:
                        pbar.update(1)
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

        return self.results

    def run_alignment(self, **kwargs: Any) -> dict[int, GalaxyRunResult]:
        """
        Run Stage 1 alignment and photometric binning across all galaxies.

        Parameters
        ----------
        **kwargs : Any, optional
            Additional keyword arguments forwarded to
            `MultiRegionManager.run_alignment`.

        Returns
        -------
        dict[int, GalaxyRunResult]
            Updated per-galaxy results keyed by ``obj_id``.
        """
        eligible = [
            t for t in self.targets if self.results[t.obj_id].status != "failed"
        ]
        alloc = self.plan_resources("imaging", n_items=len(eligible))
        if alloc.n_workers > 1:
            warmup_numba_cache(include_optional=False)

        stage_cfg = _stage_config_dict(
            self._config_dict,
            stage="imaging",
            threads_per_worker=alloc.threads_per_worker,
        )

        def _args(target: GalaxyTarget) -> tuple[Any, ...]:
            return (
                target.obj_id,
                target.obj_z,
                stage_cfg,
                alloc.threads_per_worker,
                self.log_to_file,
                self.results[target.obj_id].log_path,
                dict(kwargs),
                alloc.n_workers > 1,
            )

        def _handle_success(
            target: GalaxyTarget, output: tuple[int, Path | None, Path, int]
        ) -> None:
            _, beam_path, binned_data_path, n_regions = output
            res = self.results[target.obj_id]
            res.beam_path = beam_path
            res.binned_data_path = binned_data_path
            res.n_regions = n_regions

        self._prepared_sed_inputs = False
        self._sed_worker_overrides = {}
        return self._dispatch_stage(
            stage_label="imaging",
            items=eligible,
            alloc=alloc,
            worker_fn=_stage1_worker,
            args_builder=_args,
            on_success=_handle_success,
            desc="Stage 1 (imaging)",
        )

    def prepare_sed_inputs(self, obj_ids: Sequence[int] | None = None) -> list[Path]:
        """
        Run Stage 2a sequential preparation before SED fitting.

        Inspects each galaxy's Stage 1 ``PHOT_CAT`` HDU to populate
        ``n_regions`` and then delegates any pre-build step (e.g. shared
        model atlases) to ``SEDFitter2D.prepare_batch``.

        Parameters
        ----------
        obj_ids : Sequence[int] | None, optional
            Subset of ``obj_id`` values to prepare. Defaults to all
            eligible targets with ``binned_data_path`` populated.

        Returns
        -------
        list[Path]
            Shared artefact paths generated or verified during Stage 2a.
        """
        allowed = set(obj_ids) if obj_ids is not None else None
        eligible = [
            t
            for t in self.targets
            if (allowed is None or t.obj_id in allowed)
            and self.results[t.obj_id].status != "failed"
            and self.results[t.obj_id].binned_data_path is not None
        ]
        if not eligible:
            self._sed_worker_overrides = {}
            self._prepared_sed_inputs = True
            return []

        prep_targets: list[tuple[int, float, Path, Path | None]] = []
        for target in eligible:
            res = self.results[target.obj_id]
            assert res.binned_data_path is not None
            try:
                n_regions, _ = _read_phot_cat_metadata(res.binned_data_path)
                res.n_regions = n_regions
                prep_targets.append(
                    (target.obj_id, target.obj_z, res.binned_data_path, res.log_path)
                )
            except Exception as exc:
                self._record_failure(target.obj_id, "sed_prepare", exc)
                if self.fail_fast:
                    raise

        if not prep_targets:
            self._sed_worker_overrides = {}
            self._prepared_sed_inputs = True
            return []

        alloc = self.plan_resources("sed_prepare", n_items=len(prep_targets))
        stage_cfg = load_config(
            _stage_config_dict(
                self._config_dict,
                stage="sed",
                threads_per_worker=alloc.threads_per_worker,
                sed_fitter_cls=self._sed_fitter_cls,
            )
        )
        prep = self._sed_fitter_cls.prepare_batch(
            stage_cfg,
            prep_targets,
            n_cores=alloc.threads_per_worker,
            log_to_file=self.log_to_file,
            fail_fast=self.fail_fast,
        )
        for err_id, exc in prep.errors.items():
            if err_id in self.results:
                self._record_failure(err_id, "sed_prepare", exc)

        self._sed_worker_overrides = dict(prep.worker_overrides)
        self._prepared_sed_inputs = True
        return prep.artefacts

    def run_sed_fits(
        self,
        prepare: bool = True,
        **kwargs: Any,
    ) -> dict[int, GalaxyRunResult]:
        """
        Run Stage 2b SED catalogue fitting across eligible galaxies.

        Parameters
        ----------
        prepare : bool, optional
            When ``True`` (default), ensure `prepare_sed_inputs` runs
            upfront and applies any returned plugin worker overrides.
        **kwargs : Any, optional
            Additional keyword arguments forwarded to
            `MultiRegionManager.run_sed_fit` or `SEDFitter2D.fit_batch`.

        Returns
        -------
        dict[int, GalaxyRunResult]
            Updated per-galaxy results keyed by ``obj_id``.
        """
        if prepare and not self._prepared_sed_inputs:
            self.prepare_sed_inputs()

        eligible = [
            t
            for t in self.targets
            if self.results[t.obj_id].status != "failed"
            and self.results[t.obj_id].binned_data_path is not None
        ]
        ordered = self._ordered_targets_by_regions(eligible)
        alloc = self.plan_resources("sed_fit", n_items=len(ordered))
        stage_cfg = _stage_config_dict(
            self._config_dict,
            stage="sed",
            threads_per_worker=alloc.threads_per_worker,
            sed_fitter_cls=self._sed_fitter_cls,
            worker_overrides=self._sed_worker_overrides if prepare else None,
        )

        if ordered:
            batch_targets = [
                (
                    t.obj_id,
                    t.obj_z,
                    Path(self.results[t.obj_id].binned_data_path),
                    self.results[t.obj_id].log_path,
                )
                for t in ordered
            ]
            try:
                joint_results = self._sed_fitter_cls.fit_batch(
                    load_config(stage_cfg),
                    batch_targets,
                    n_cores=alloc.total_cores,
                    log_to_file=self.log_to_file,
                    fail_fast=self.fail_fast,
                    **kwargs,
                )
            except Exception as exc:
                for t in ordered:
                    if self.results[t.obj_id].status != "failed":
                        self._record_failure(t.obj_id, "sed_fit", exc)
                if self.fail_fast:
                    raise
                return self.results

            if joint_results is not None:
                for obj_id, fit_res in joint_results.items():
                    if obj_id in self.results:
                        self.results[obj_id].sed_fit_result = fit_res
                return self.results

        def _args(target: GalaxyTarget) -> tuple[Any, ...]:
            res = self.results[target.obj_id]
            return (
                target.obj_id,
                target.obj_z,
                stage_cfg,
                res.binned_data_path,
                alloc.threads_per_worker,
                self.log_to_file,
                res.log_path,
                dict(kwargs),
                alloc.n_workers > 1,
            )

        def _handle_success(
            target: GalaxyTarget, output: tuple[int, SEDFitResult]
        ) -> None:
            _, fit_result = output
            self.results[target.obj_id].sed_fit_result = fit_result

        return self._dispatch_stage(
            stage_label="sed_fit",
            items=ordered,
            alloc=alloc,
            worker_fn=_stage2_worker,
            args_builder=_args,
            on_success=_handle_success,
            desc="Stage 2 (SED fit)",
        )

    def run_grism_fits(self, **kwargs: Any) -> dict[int, GalaxyRunResult]:
        """
        Run Stage 3 multi-region grism fitting across eligible galaxies.

        Parameters
        ----------
        **kwargs : Any, optional
            Additional keyword arguments forwarded to
            `MultiRegionManager.run_grism_fit`.

        Returns
        -------
        dict[int, GalaxyRunResult]
            Updated per-galaxy results keyed by ``obj_id``.
        """
        eligible = [
            t
            for t in self.targets
            if self.results[t.obj_id].status != "failed"
            and self.results[t.obj_id].binned_data_path is not None
            and self.results[t.obj_id].sed_fit_result is not None
        ]
        ordered = self._ordered_targets_by_regions(eligible)
        alloc = self.plan_resources("fitting", n_items=len(ordered))
        if alloc.n_workers > 1:
            warmup_numba_cache(
                include_optional=False,
                backend_type=self.config.backend.type,
            )

        stage_cfg = _stage_config_dict(
            self._config_dict,
            stage="fitting",
            threads_per_worker=alloc.threads_per_worker,
            nnls_threads=alloc.nnls_threads,
            backend_cls=self._backend_cls,
        )

        def _args(target: GalaxyTarget) -> tuple[Any, ...]:
            res = self.results[target.obj_id]
            return (
                target.obj_id,
                target.obj_z,
                stage_cfg,
                res.beam_path,
                res.binned_data_path,
                res.sed_fit_result,
                alloc.threads_per_worker,
                self.log_to_file,
                res.log_path,
                dict(kwargs),
                alloc.n_workers > 1,
            )

        def _handle_success(target: GalaxyTarget, output: tuple[int, Path]) -> None:
            _, fit_path = output
            res = self.results[target.obj_id]
            res.grism_fit_path = fit_path
            res.status = "done"

        return self._dispatch_stage(
            stage_label="fitting",
            items=ordered,
            alloc=alloc,
            worker_fn=_stage3_worker,
            args_builder=_args,
            on_success=_handle_success,
            desc="Stage 3 (grism fit)",
        )

    def run_all(
        self,
        imaging_kwargs: dict[str, Any] | None = None,
        sed_kwargs: dict[str, Any] | None = None,
        fitting_kwargs: dict[str, Any] | None = None,
    ) -> list[GalaxyRunResult]:
        """
        Execute all stages across the batch and return ordered results.

        Parameters
        ----------
        imaging_kwargs : dict[str, Any] | None, optional
            Optional keyword arguments forwarded to `run_alignment`.
        sed_kwargs : dict[str, Any] | None, optional
            Optional keyword arguments forwarded to `run_sed_fits`.
        fitting_kwargs : dict[str, Any] | None, optional
            Optional keyword arguments forwarded to `run_grism_fits`.

        Returns
        -------
        list[GalaxyRunResult]
            Results for all targets in their input order.
        """
        self.run_alignment(**(imaging_kwargs or {}))
        self.prepare_sed_inputs()
        self.run_sed_fits(**(sed_kwargs or {}))
        self.run_grism_fits(**(fitting_kwargs or {}))
        return [self.results[t.obj_id] for t in self.targets]

    def summary_table(self) -> Table:
        """
        Summarise batch execution outcomes as an Astropy table.

        Returns
        -------
        ~astropy.table.Table
            Table containing per-galaxy status, region counts, output
            paths, log file location, and any captured errors.
        """
        rows = []
        for target in self.targets:
            res = self.results[target.obj_id]
            cat_path = (
                str(res.sed_fit_result.catalogue_path)
                if res.sed_fit_result is not None
                and res.sed_fit_result.catalogue_path is not None
                else ""
            )
            rows.append(
                {
                    "obj_id": res.obj_id,
                    "obj_z": res.obj_z,
                    "status": res.status,
                    "failed_stage": res.failed_stage or "",
                    "n_regions": res.n_regions,
                    "beam_path": str(res.beam_path) if res.beam_path else "",
                    "binned_data_path": (
                        str(res.binned_data_path) if res.binned_data_path else ""
                    ),
                    "catalogue_path": cat_path,
                    "grism_fit_path": (
                        str(res.grism_fit_path) if res.grism_fit_path else ""
                    ),
                    "log_path": str(res.log_path) if res.log_path else "",
                    "error": res.error or "",
                }
            )
        if not rows:
            return Table(
                names=[
                    "obj_id",
                    "obj_z",
                    "status",
                    "failed_stage",
                    "n_regions",
                    "beam_path",
                    "binned_data_path",
                    "catalogue_path",
                    "grism_fit_path",
                    "log_path",
                    "error",
                ],
                dtype=[int, float, str, str, int, str, str, str, str, str, str],
            )
        return Table(rows=rows)
