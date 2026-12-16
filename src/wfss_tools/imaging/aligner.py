"""Stage 1 workflow class for stacking beams, aligning images, and binning."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from astropy.io import fits
from numpy.typing import ArrayLike

from wfss_tools.config import WFSSConfig, load_config, resolve_n_cores, resolve_paths
from wfss_tools.imaging.binning import bin_and_save
from wfss_tools.imaging.reproject import align_direct_images
from wfss_tools.utils import atomic_write_path, recursive_merge

if TYPE_CHECKING:
    from astropy.wcs import WCS
    from grizli.multifit import MultiBeam

    from wfss_tools.backends.base import SpectralDataModel

__all__ = ["BeamAligner"]


class BeamAligner:
    """
    A class for stacking grism beams, aligning imaging, and binning.

    In general, this class is best initialised via a configuration file
    (i.e. ``config``), rather than manually setting all of the parameters
    listed below. However, these can be used to override any of the values
    in the configuration, either for more manual control, or quick
    iteration for testing purposes.

    Parameters
    ----------
    obj_id : int
        The object ID number to align and bin.
    config : dict | PathLike | None, optional
        Either a dictionary, or the TOML-formatted configuration file
        containing the parameters to use for alignment and binning. Any
        other parameters passed on initialisation will override those set
        in the configuration file.
    info_dict : dict | PathLike | None, optional
        Either a nested dictionary, or the path to a YAML file, where
        each top-level key corresponds to a filter name and maps to a
        dictionary containing ``"sci"`` and ``"var"`` image paths. If
        ``None`` (default), this is loaded from ``config``.
    field_name : str | None, optional
        The name of the field, used for naming output beam files and as
        the default ``group_name`` in `grizli.multifit.MultiBeam`. If
        ``None`` (default), uses the value from ``config``.
    use_stacks : bool | None, optional
        Whether to fit to individual beams, or beams stacked by filter
        and grism. If ``None`` (default), uses the value from ``config``
        or defaults to ``True``.
    stack_beam_kwargs : dict | None, optional
        Additional parameters to pass through to
        `~wfss_tools.backends.grizli_utils.gen_stacked_beams`.
    multibeam_kwargs : dict | None, optional
        Additional parameters to pass through to
        `grizli.multifit.MultiBeam`, if used.
    binning_kwargs : dict | None, optional
        Additional parameters to pass through to
        `~wfss_tools.imaging.binning.bin_and_save`.
    reproject_method : str | None, optional
        The method used to reproject direct images to the beam WCS. Must
        be one of ``"exact"`` (`reproject.reproject_exact`) or
        ``"subpixel"``
        (`~wfss_tools.imaging.reproject.reproject_subpixel`). If ``None``
        (default), uses the value from ``config`` or defaults to
        ``"exact"``.
    subpixel_sampling : int | None, optional
        The subpixel sampling factor to use when
        ``reproject_method="subpixel"``. If ``None`` (default), uses the
        value from ``config`` or defaults to ``5``.
    n_cores : int | None, optional
        CPU core budget for Stage 1 direct-image reprojection. If ``None``
        (default), uses ``config.imaging.n_cores`` (which inherits
        ``config.resources.n_cores``).
    root_dir : PathLike | None, optional
        The root directory for all input and output files. If ``None``
        (default), uses the value from ``config`` or defaults to
        ``"."``.
    out_dir : PathLike | None, optional
        The output directory relative to ``root_dir`` where output
        files will be saved. If ``None`` (default), uses the value from
        ``config`` or defaults to ``"."``.
    extractions_dir : PathLike | None, optional
        The directory relative to ``root_dir`` containing the original
        ``*beams.fits`` extractions. If ``None`` (default), uses the
        value from ``config`` or defaults to ``"."``.
    binned_data_dir : PathLike | None, optional
        The directory where aligned beams, cutout images, and binned
        photometry will be written. If ``None`` (default), uses the value
        from ``config`` or defaults to ``<out_dir>/binned_data``.
    data_model : ~wfss_tools.backends.base.SpectralDataModel | None, optional
        An optional observational backend providing reference geometry
        and segmentation maps when aligning without ``*beams.fits``
        files, by default ``None``.
    ref_wcs : ~astropy.wcs.WCS | None, optional
        An explicit target astrometric WCS for direct-image alignment
        (must be supplied together with ``ref_shape``), by default
        ``None``.
    ref_shape : tuple[int, int] | None, optional
        The explicit target ``(ny, nx)`` image shape matching
        ``ref_wcs``, by default ``None``.
    seg_map : ArrayLike | PathLike | None, optional
        An explicit segmentation map array or FITS filepath used during
        photometric binning, overriding ``data_model.reference_seg_map``
        and ``beam_path``, by default ``None``.
    run_all : bool, optional
        If ``True``, the full alignment and binning workflow will run
        automatically on initialisation. By default ``False``.
    """

    def __init__(
        self,
        obj_id: int,
        config: dict | PathLike | None = None,
        info_dict: dict | PathLike | None = None,
        field_name: str | None = None,
        use_stacks: bool | None = None,
        stack_beam_kwargs: dict | None = None,
        multibeam_kwargs: dict | None = None,
        binning_kwargs: dict | None = None,
        reproject_method: str | None = None,
        subpixel_sampling: int | None = None,
        n_cores: int | None = None,
        root_dir: PathLike | None = None,
        out_dir: PathLike | None = None,
        extractions_dir: PathLike | None = None,
        binned_data_dir: PathLike | None = None,
        data_model: SpectralDataModel | None = None,
        ref_wcs: WCS | None = None,
        ref_shape: tuple[int, int] | None = None,
        seg_map: ArrayLike | PathLike | None = None,
        run_all: bool = False,
    ):
        self.data_model = data_model
        self.ref_wcs = ref_wcs
        self.ref_shape = (
            tuple(int(s) for s in ref_shape) if ref_shape is not None else None
        )
        self.seg_map = seg_map
        self.obj_id = obj_id

        cfg = load_config(config)
        imaging_cfg = cfg.imaging

        paths = resolve_paths(
            cfg,
            root_dir=root_dir,
            out_dir=out_dir,
            extractions_dir=extractions_dir,
            binned_data_dir=binned_data_dir,
        )
        self.root_dir = paths["root_dir"]
        self.out_dir = paths["out_dir"]
        self.out_dir.mkdir(exist_ok=True, parents=True)

        self.extractions_dir = paths["extractions_dir"]
        self.binned_data_dir = paths["binned_data_dir"]
        self.binned_data_dir.mkdir(exist_ok=True, parents=True)

        if isinstance(info_dict, Mapping):
            self.info_dict = self.import_info_dict(dict(info_dict))
        elif isinstance(info_dict, (str, PathLike)):
            self.info_dict = self.import_info_dict(info_dict)
        elif cfg.paths.info_dict:
            self.info_dict = self.import_info_dict(cfg.paths.info_dict)
        else:
            raise ValueError("`info_dict` is not present in the supplied config file.")

        self.field_name = (
            field_name if field_name is not None else cfg.workflow.field_name
        )
        if not self.field_name and self.data_model is None and self.ref_wcs is None:
            raise ValueError(
                "`field_name` must be supplied either directly or in `config`."
            )

        grizli_cfg = None
        if cfg.backend.type == "grizli_multibeam":
            try:
                from wfss_tools.backends.grizli import GrizliBackendConfig
            except ImportError:
                grizli_cfg = None
            else:
                grizli_cfg = cfg.backend.plugin_config(
                    "grizli_multibeam", GrizliBackendConfig
                )

        self.use_stacks = (
            use_stacks
            if use_stacks is not None
            else (grizli_cfg.use_stacks if grizli_cfg is not None else True)
        )

        self.stack_beam_kwargs = recursive_merge(
            grizli_cfg.stack_beam_kwargs if grizli_cfg is not None else {},
            stack_beam_kwargs or {},
        )

        default_multib_kwargs = {
            "min_mask": 0.0,
            "min_sens": 0.0,
            "mask_resid": False,
            "verbose": False,
            "fcontam": 0.2,
            "group_name": self.field_name,
        }
        self.multibeam_kwargs = recursive_merge(
            default_multib_kwargs,
            recursive_merge(
                grizli_cfg.multibeam_kwargs if grizli_cfg is not None else {},
                multibeam_kwargs or {},
            ),
        )

        default_binning_kwargs = {
            "bin_scheme": imaging_cfg.bin_scheme,
            "target_sn": imaging_cfg.target_sn,
            "bin_diameter": imaging_cfg.bin_diameter,
            "sn_filter": imaging_cfg.sn_filter or None,
            **imaging_cfg.bin_kwargs,
        }
        self.binning_kwargs = recursive_merge(
            default_binning_kwargs, binning_kwargs or {}
        )
        if not self.binning_kwargs.get("sn_filter"):
            raise ValueError(
                "`sn_filter` must be specified in `binning_kwargs` or `config`."
            )

        self.reproject_method = (
            reproject_method
            if reproject_method is not None
            else imaging_cfg.reproject_method
        )
        self.subpixel_sampling = (
            subpixel_sampling
            if subpixel_sampling is not None
            else imaging_cfg.subpixel_sampling
        )
        self.n_cores = n_cores if n_cores is not None else imaging_cfg.n_cores
        self.bounding_cutout_kwargs = dict(imaging_cfg.bounding_cutout_kwargs)
        self.overwrite_beams = bool(imaging_cfg.overwrite_beams)
        self.overwrite_images = bool(imaging_cfg.overwrite_images)
        self.overwrite_bins = bool(imaging_cfg.overwrite_bins)

        # Blank parameters until first run
        self.beam_path = None
        self.aligned_info_dict = None
        self.binned_data_path = None

        if run_all:
            self.run_all()

        return

    def _resolve_info_dict_paths(
        self,
        raw_info: Mapping[str, Any],
        base_dir: Path | None = None,
    ) -> dict[str, Any]:
        """
        Resolve relative ``sci``, ``var``, and ``psf`` paths.
        """
        resolved = deepcopy(dict(raw_info))
        for band_meta in resolved.values():
            if not isinstance(band_meta, Mapping):
                continue
            for key in ("sci", "var", "psf"):
                val = band_meta.get(key)
                if not isinstance(val, (str, PathLike)) or not str(val):
                    continue
                p = Path(val)
                if p.is_absolute():
                    continue
                if base_dir is not None:
                    cand_base = base_dir / p
                    cand_root = self.root_dir / p
                    if cand_base.exists():
                        band_meta[key] = str(cand_base)
                    elif cand_root.exists():
                        band_meta[key] = str(cand_root)
                    else:
                        band_meta[key] = str(cand_base)
                elif not p.exists():
                    cand_root = self.root_dir / p
                    if cand_root.exists():
                        band_meta[key] = str(cand_root)
        return resolved

    def import_info_dict(self, info_dict: dict | PathLike) -> dict:
        """
        Load the imaging file lookup dictionary.

        Parameters
        ----------
        info_dict : dict | PathLike
            Either a dictionary, or the YAML-formatted file mapping filter
            names to ``"sci"`` and ``"var"`` FITS file locations.

        Returns
        -------
        dict
            The parsed imaging dictionary.
        """

        if isinstance(info_dict, Mapping):
            return self._resolve_info_dict_paths(info_dict)
        if isinstance(info_dict, (PathLike, str)):
            import yaml

            info_path = Path(info_dict)
            if not info_path.is_absolute():
                info_path = self.root_dir / info_path

            with open(info_path, "r") as file:
                parsed = yaml.safe_load(file)
            return self._resolve_info_dict_paths(parsed, base_dir=info_path.parent)
        raise TypeError("Cannot import `info_dict`.")

    @property
    def default_beam_path(self) -> Path:
        """The default path for the aligned/stacked beams FITS file (`~pathlib.Path`, read-only)."""
        return self.binned_data_dir / f"{self.field_name}_{self.obj_id:0>5}.beams.fits"

    @property
    def binned_name(self) -> str:
        """The descriptive base filename for the binned photometry (`str`, read-only)."""
        # Give a descriptive name for the binned data
        return (
            f"{self.obj_id}_{self.binning_kwargs["bin_scheme"]}_"
            f"{self.binning_kwargs["bin_diameter"]}_{self.binning_kwargs["target_sn"]}"
            f"_{self.binning_kwargs["sn_filter"]}"
        )

    @property
    def default_binned_data_path(self) -> Path:
        """The default path for the binned photometry FITS file (`~pathlib.Path`, read-only)."""
        return self.binned_data_dir / f"{self.binned_name}_data.fits"

    def prepare_beams(
        self,
        beams_path: PathLike | ArrayLike | None = None,
        use_stacks: bool | None = None,
        stack_beam_kwargs: dict | None = None,
        overwrite: bool = False,
        **multibeam_kwargs,
    ) -> tuple[Path, MultiBeam]:
        """
        Load, optionally stack, and save the aligned grism beams.

        Parameters
        ----------
        beams_path : PathLike | ArrayLike | None, optional
            The location of one or more ``*beams.fits`` files to use. If
            ``None`` (default), this will be selected automatically based
            on ``obj_id`` and ``extractions_dir``.
        use_stacks : bool | None, optional
            Whether to fit to individual beams, or beams stacked by filter
            and grism. If ``None`` (default), uses ``self.use_stacks``.
        stack_beam_kwargs : dict | None, optional
            Any additional parameters to pass through to
            `~wfss_tools.backends.grizli_utils.gen_stacked_beams`.
        overwrite : bool, optional
            If ``True``, regenerate and overwrite any existing aligned or
            stacked ``*beams.fits`` file. By default ``False``.
        **multibeam_kwargs : dict, optional
            Any additional parameters to pass through to
            `grizli.multifit.MultiBeam`.

        Returns
        -------
        new_beam_loc : Path
            The location of the ``*beams.fits`` file used for alignment.
            If ``use_stacks==True``, this will be a stacked version of the
            input file.
        multib : `grizli.multifit.MultiBeam`
            The loaded or stacked `~grizli.multifit.MultiBeam` object.

        Raises
        ------
        IOError
            If no ``*beams.fits`` file can be found, this method will
            raise an error.
        """

        from grizli.multifit import MultiBeam

        from wfss_tools.backends.grizli_utils import gen_stacked_beams

        new_beam_loc = self.default_beam_path

        mb_kwargs = recursive_merge(self.multibeam_kwargs, multibeam_kwargs)
        sb_kwargs = recursive_merge(self.stack_beam_kwargs, stack_beam_kwargs or {})
        do_stack = self.use_stacks if use_stacks is None else use_stacks

        multib = None
        if not overwrite:
            try:
                multib = MultiBeam(
                    str(new_beam_loc),
                    **mb_kwargs,
                )
            except Exception:
                multib = None

        if multib is None:
            if beams_path is None:
                found_beams = [
                    *self.extractions_dir.glob(f"**/*{self.obj_id:0>5}.beams.fits")
                ]
                if len(found_beams) >= 1:
                    beams_path = [str(b) for b in found_beams]
                else:
                    raise IOError(
                        f"Original beams file does not exist in {self.extractions_dir}"
                    )

            if do_stack:
                multib = gen_stacked_beams(
                    beams_path,
                    **sb_kwargs,
                    **mb_kwargs,
                )
            else:
                multib = MultiBeam(
                    beams_path,
                    **mb_kwargs,
                )

            # Write the realigned and (stacked?) beam to a file
            beam_hdul = multib.write_master_fits(get_hdu=True)
            with atomic_write_path(new_beam_loc) as tmp_beam_loc:
                beam_hdul.writeto(tmp_beam_loc, overwrite=True)

        self.beam_path = new_beam_loc

        return new_beam_loc, multib

    def align_images(
        self,
        multib: MultiBeam | None = None,
        bounding_cutout_kwargs: dict | None = None,
        overwrite: bool = False,
        reproject_method: str | None = None,
        subpixel_sampling: int | None = None,
        data_model: SpectralDataModel | None = None,
        ref_wcs: WCS | None = None,
        ref_shape: tuple[int, int] | None = None,
        n_cores: int | None = None,
    ) -> dict:
        """
        Align photometric images to a reference astrometric frame.

        Parameters
        ----------
        multib : `grizli.multifit.MultiBeam` | None, optional
            The `~grizli.multifit.MultiBeam` object whose first beam is
            used as the astrometric reference. If ``None`` (default),
            uses ``ref_wcs``/``ref_shape`` or ``data_model`` if supplied,
            otherwise loads from ``self.beam_path`` (or
            ``self.default_beam_path``).
        bounding_cutout_kwargs : dict | None, optional
            Any additional parameters to pass through to
            `~wfss_tools.imaging.reproject.get_bounding_cutout_slice`.
        overwrite : bool, optional
            If ``True``, overwrite existing realigned filter cutouts. By
            default ``False``.
        reproject_method : str | None, optional
            The reprojection method to use (``"exact"`` or
            ``"subpixel"``). If ``None`` (default), uses
            ``self.reproject_method``.
        subpixel_sampling : int | None, optional
            The subpixel sampling factor when
            ``reproject_method="subpixel"``. If ``None`` (default), uses
            ``self.subpixel_sampling``.
        data_model : ~wfss_tools.backends.base.SpectralDataModel | None, optional
            Backend providing ``reference_wcs`` and ``reference_shape``,
            by default ``None``.
        ref_wcs : ~astropy.wcs.WCS | None, optional
            Explicit target `~astropy.wcs.WCS` (must be paired with
            ``ref_shape``), by default ``None``.
        ref_shape : tuple[int, int] | None, optional
            Explicit target ``(ny, nx)`` shape matching ``ref_wcs``, by
            default ``None``.
        n_cores : int | None, optional
            CPU core budget for direct-image reprojection. If ``None``
            (default), uses ``self.n_cores``.

        Returns
        -------
        dict
            An updated version of ``self.info_dict`` pointing to the
            realigned images.
        """
        eff_wcs = ref_wcs if ref_wcs is not None else self.ref_wcs
        eff_shape = ref_shape if ref_shape is not None else self.ref_shape
        eff_dm = data_model if data_model is not None else self.data_model

        eff_bounding = recursive_merge(
            self.bounding_cutout_kwargs, bounding_cutout_kwargs or {}
        )
        eff_n_cores = resolve_n_cores(self.n_cores if n_cores is None else n_cores)

        align_kwargs = dict(
            info_dict=self.info_dict,
            out_dir=self.binned_data_dir / f"{self.obj_id:0>5}",
            bounding_cutout_kwargs=eff_bounding or None,
            overwrite=overwrite,
            reproject_method=(
                self.reproject_method if reproject_method is None else reproject_method
            ),
            subpixel_sampling=(
                self.subpixel_sampling
                if subpixel_sampling is None
                else subpixel_sampling
            ),
            n_cores=eff_n_cores,
        )

        if eff_wcs is not None and eff_shape is not None:
            self.aligned_info_dict = align_direct_images(
                ref_wcs=eff_wcs,
                ref_shape=eff_shape,
                **align_kwargs,
            )
        elif eff_dm is not None:
            self.aligned_info_dict = align_direct_images(
                eff_dm,
                **align_kwargs,
            )
        else:
            if multib is None:
                from grizli.multifit import MultiBeam

                beam_loc = self.beam_path or self.default_beam_path
                multib = MultiBeam(
                    str(beam_loc),
                    **self.multibeam_kwargs,
                )

            self.aligned_info_dict = align_direct_images(
                multib.beams[0],
                **align_kwargs,
            )

        return self.aligned_info_dict

    def bin_photometry(
        self,
        aligned_info_dict: dict | None = None,
        beam_path: PathLike | None = None,
        binning_kwargs: dict | None = None,
        overwrite: bool = False,
        seg_map: ArrayLike | PathLike | None = None,
        data_model: SpectralDataModel | None = None,
        n_cores: int | None = None,
    ) -> Path:
        """
        Spatially bin the aligned photometry using a segmentation map.

        Parameters
        ----------
        aligned_info_dict : dict | None, optional
            The dictionary pointing to the realigned ``"sci"`` and
            ``"var"`` images. If ``None`` (default), uses
            ``self.aligned_info_dict``.
        beam_path : PathLike | None, optional
            The path to the aligned/stacked ``*beams.fits`` file
            containing the ``"SEG"`` extension. If ``None`` (default),
            uses ``self.beam_path`` or ``self.default_beam_path``.
        binning_kwargs : dict | None, optional
            Any additional parameters to pass through to
            `~wfss_tools.imaging.binning.bin_and_save`.
        overwrite : bool, optional
            If ``True``, regenerate and overwrite any existing binned
            photometry file. By default ``False``.
        seg_map : ArrayLike | PathLike | None, optional
            Explicit segmentation map array or FITS path. Overrides
            ``data_model.reference_seg_map`` and ``beam_path``. By default
            ``None``.
        data_model : ~wfss_tools.backends.base.SpectralDataModel | None, optional
            Backend providing ``reference_seg_map`` when ``seg_map`` is
            not supplied explicitly, by default ``None``.
        n_cores : int | None, optional
            Maximum worker threads for binning operations. If ``None``
            (default), uses ``self.n_cores``.

        Returns
        -------
        Path
            The location of the binned data in FITS format, containing
            both the segmentation map and the binned photometric
            catalogue.
        """

        eff_binning_kwargs = recursive_merge(self.binning_kwargs, binning_kwargs or {})
        binned_name = (
            f"{self.obj_id}_{eff_binning_kwargs["bin_scheme"]}_"
            f"{eff_binning_kwargs["bin_diameter"]}_{eff_binning_kwargs["target_sn"]}"
            f"_{eff_binning_kwargs["sn_filter"]}"
        )
        binned_data_path = self.binned_data_dir / f"{binned_name}_data.fits"

        if not binned_data_path.is_file() or overwrite:
            info = aligned_info_dict or self.aligned_info_dict
            if info is None:
                raise RuntimeError(
                    "Aligned images not found. Run `BeamAligner.align_images()` "
                    "before calling `BeamAligner.bin_photometry()`."
                )

            eff_dm = data_model if data_model is not None else self.data_model
            eff_seg = seg_map if seg_map is not None else self.seg_map
            used_beam_loc: Path | None = None

            if eff_seg is None:
                if eff_dm is not None and eff_dm.reference_seg_map is not None:
                    eff_seg = eff_dm.reference_seg_map
                else:
                    used_beam_loc = Path(
                        beam_path or self.beam_path or self.default_beam_path
                    )
                    eff_seg = fits.getdata(used_beam_loc, "SEG")

            if used_beam_loc is None:
                cand_beam = (
                    beam_path
                    or self.beam_path
                    or (
                        getattr(eff_dm, "beam_path", None)
                        if eff_dm is not None
                        else None
                    )
                )
                if cand_beam is not None:
                    used_beam_loc = Path(cand_beam)

            eff_n_cores = resolve_n_cores(self.n_cores if n_cores is None else n_cores)
            primary_header_items: dict[str, tuple[object, str]] = {
                "OBJID": (self.obj_id, "Target object ID"),
            }
            if used_beam_loc is not None:
                primary_header_items["BEAMFILE"] = (
                    str(used_beam_loc),
                    "Aligned/stacked beams FITS file",
                )

            bin_and_save(
                obj_id=self.obj_id,
                out_dir=self.binned_data_dir,
                seg_map=eff_seg,
                info_dict=info,
                binned_name=binned_name,
                overwrite=overwrite,
                n_cores=eff_n_cores,
                primary_header_items=primary_header_items,
                **eff_binning_kwargs,
            )

        self.binned_data_path = binned_data_path

        return binned_data_path

    def run_all(
        self,
        beams_path: PathLike | ArrayLike | None = None,
        bounding_cutout_kwargs: dict | None = None,
        overwrite_beams: bool | None = None,
        overwrite_images: bool | None = None,
        overwrite_bins: bool | None = None,
    ) -> tuple[Path | None, Path]:
        """
        Run the full beam stacking, image alignment, and spatial binning workflow.

        Parameters
        ----------
        beams_path : PathLike | ArrayLike | None, optional
            The location of one or more ``*beams.fits`` files to use. If
            ``None`` (default), this will be selected automatically based
            on ``obj_id`` and ``extractions_dir``.
        bounding_cutout_kwargs : dict | None, optional
            Any additional parameters to pass through to
            `~wfss_tools.imaging.reproject.get_bounding_cutout_slice`.
        overwrite_beams : bool | None, optional
            If ``True``, overwrite any existing aligned/stacked beams
            file. If ``None`` (default), uses ``self.overwrite_beams``.
        overwrite_images : bool | None, optional
            If ``True``, overwrite any existing realigned filter images.
            If ``None`` (default), uses ``self.overwrite_images``.
        overwrite_bins : bool | None, optional
            If ``True``, overwrite any existing binned photometry FITS
            file. If ``None`` (default), uses ``self.overwrite_bins``.

        Returns
        -------
        new_beam_path : Path | None
            The location of the ``*beams.fits`` used for alignment, or
            ``None`` when aligning directly against a non-beam backend or
            explicit WCS.
        binned_data_path : Path
            The location of the binned data in FITS format. This contains
            both the segmentation map and the binned photometric
            catalogue.
        """
        eff_overwrite_beams = (
            self.overwrite_beams if overwrite_beams is None else overwrite_beams
        )
        eff_overwrite_images = (
            self.overwrite_images if overwrite_images is None else overwrite_images
        )
        eff_overwrite_bins = (
            self.overwrite_bins if overwrite_bins is None else overwrite_bins
        )

        if self.data_model is not None or (
            self.ref_wcs is not None and self.ref_shape is not None
        ):
            aligned_info_dict = self.align_images(
                bounding_cutout_kwargs=bounding_cutout_kwargs,
                overwrite=eff_overwrite_images,
            )
            binned_data_path = self.bin_photometry(
                aligned_info_dict=aligned_info_dict,
                overwrite=eff_overwrite_bins,
            )
            beam_ref = getattr(self.data_model, "beam_path", self.beam_path)
            return Path(beam_ref) if beam_ref is not None else None, binned_data_path

        new_beam_loc, multib = self.prepare_beams(
            beams_path=beams_path,
            overwrite=eff_overwrite_beams,
        )
        aligned_info_dict = self.align_images(
            multib=multib,
            bounding_cutout_kwargs=bounding_cutout_kwargs,
            overwrite=eff_overwrite_images,
        )
        binned_data_path = self.bin_photometry(
            aligned_info_dict=aligned_info_dict,
            beam_path=new_beam_loc,
            overwrite=eff_overwrite_bins,
        )

        return new_beam_loc, binned_data_path
