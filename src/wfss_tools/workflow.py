"""Top-level workflow manager coordinating Stages 1, 2, and 3."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wfss_tools.config import WFSSConfig, load_config, resolve_paths
from wfss_tools.fitting.multiregion import MultiRegionFit
from wfss_tools.imaging.aligner import BeamAligner
from wfss_tools.sed.base import SEDFitResult, SEDFitter2D
from wfss_tools.utils import object_log_path, redirect_object_logs

if TYPE_CHECKING:
    from wfss_tools.backends.base import SpectralDataModel

__all__ = ["MultiRegionManager"]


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
        """Redirect output to ``self.log_path`` once across nested stage calls."""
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


if __name__ == "__main__":

    from time import time

    t_ref = time()

    manager = MultiRegionManager(
        # config_path="/media/sharedData/python/py3.13_PIE/code/testing_dir/config_v9-TEST_v3.toml",
        # obj_id=2074,
        # obj_z=1.36801,
        config_path="/media/sharedData/python/py3.13_PIE/code/testing_dir/test_v3_reference.toml",
        # obj_id=1853,
        # obj_z=1.3378,
        obj_id=2938,
        obj_z=1.8873,
        # obj_id=3064,
        # obj_z=1.34744
        # obj_id=11689,
        # obj_z=1.34484,
        # obj_id=3070,
        # obj_z=1.34606,
    )
    manager.run_all()

    print(f"Total time taken: {time()-t_ref=}")

    # t_redux = time()

    # with MultiRegionFit.load_fit(
    #     "/media/sharedData/data/2025_12_06_glass-a2744/glass_niriss_bcgs/"
    #     "reduction_v9-TEST_v2/reference/multiregion/"
    #     "regions_03070_z_1.34606_fit.hdf5"
    # ) as fit:
    #     fit.gen_line_maps(
    #         # pline={"pixscale": 0.04, "pixfrac": 0.8, "size": 3, "kernel": "lanczos3"},
    #         pline={"pixscale": 0.04, "pixfrac": 1.0, "size": 3, "kernel": "lanczos3"},
    #     )

    # print(f"Total time taken for remake: {time()-t_redux=}")
