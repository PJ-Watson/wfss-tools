"""PSF model generation (``stpsf``), PSF matching, and batch convolution."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import astropy
import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.nddata import block_reduce
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import zoom

# Check for photutils deprecation
try:
    from photutils.psf_matching import (
        CosineBellWindow,
        TopHatWindow,
        TukeyWindow,
        create_matching_kernel,
    )
except ImportError:
    from photutils.psf.matching import (
        CosineBellWindow,
        TopHatWindow,
        TukeyWindow,
        create_matching_kernel,
    )

from wfss_tools.config import resolve_n_cores
from wfss_tools.imaging.reproject import (
    gen_new_wcs,
    get_bounding_cutout_slice,
    reproject_image,
    reproject_subpixel,
)
from wfss_tools.utils import (
    atomic_copy,
    atomic_write_path,
    limit_threadpools,
    parse_filter_from_header,
)

__all__ = [
    "match_photutils",
    "match_pypher",
    "reproject_and_convolve",
    "gen_stpsf",
]


def match_photutils(
    source_psf: ArrayLike | PathLike,
    target_psf: ArrayLike | PathLike,
    out_path: PathLike | None = None,
    window: Callable | None = CosineBellWindow(0.5),
    oversample: int = 3,
) -> ArrayLike:
    """
    Create a PSF-matching kernel using `photutils`.

    Parameters
    ----------
    source_psf : ArrayLike | PathLike
        The source point spread function (PSF), passed as either an array
        or a path to a FITS file.
    target_psf : ArrayLike | PathLike
        The target PSF, which should be broader than the source. The shape
        and pixel scale of ``source_psf`` and ``target_psf`` must match.
    out_path : PathLike | None, optional
        The path to which the output kernel should be saved. If ``None``
        (default), the kernel will not be written to a file.
    window : Callable | None, optional
        The window function to filter high-frequency noise, by default
        `~photutils.psf_matching.CosineBellWindow(0.5)`. For further
        details see `~photutils.psf_matching.create_matching_kernel`.
    oversample : int, optional
        The factor by which the source and target PSF should be
        oversampled before computing the matching kernel, using
        `scipy.ndimage.zoom`. By default, ``oversample=3``.

    Returns
    -------
    ArrayLike
        The homogenisation kernel. When convolved with ``source_psf``,
        this should reproduce ``target_psf``.
    """

    if isinstance(source_psf, (PathLike, str)):
        source_psf = fits.getdata(source_psf)
    source_psf = np.asarray(source_psf, dtype=float).copy()
    if oversample != 1:
        source_psf = zoom(source_psf, oversample)
    source_psf /= source_psf.sum()

    if isinstance(target_psf, (PathLike, str)):
        target_psf = fits.getdata(target_psf)
    target_psf = np.asarray(target_psf, dtype=float).copy()
    if oversample != 1:
        target_psf = zoom(target_psf, oversample)
    target_psf /= target_psf.sum()

    phot_kernel = create_matching_kernel(source_psf, target_psf, window=window)

    if oversample != 1:
        phot_kernel = block_reduce(phot_kernel, oversample)

    phot_kernel /= phot_kernel.sum()
    if out_path is not None:
        with atomic_write_path(out_path) as tmp_out:
            fits.writeto(tmp_out, data=phot_kernel, overwrite=True)
    return phot_kernel


def match_pypher(
    source_psf: ArrayLike | PathLike,
    target_psf: ArrayLike | PathLike,
    out_path: PathLike | None = None,
    pypher_r: float = 3e-3,
    oversample: int = 3,
    pixscale: float = 0.04,
    tmp_dir: PathLike | None = None,
) -> ArrayLike:
    """
    Create a PSF-matching kernel using `pypher`.

    Parameters
    ----------
    source_psf : ArrayLike | PathLike
        The source point spread function (PSF), passed as either an array
        or a path to a FITS file.
    target_psf : ArrayLike | PathLike
        The target PSF, which should be broader than the source. The shape
        and pixel scale of ``source_psf`` and ``target_psf`` must match.
    out_path : PathLike | None, optional
        The path to which the output kernel should be saved. If ``None``
        (default), the kernel will not be written to a file.
    pypher_r : float, optional
        The regularisation parameter for the Wiener filter. By default,
        ``pypher_r=3e-3``; for further details see `pypher`.
    oversample : int, optional
        The factor by which the source and target PSF should be
        oversampled before computing the matching kernel, using
        `scipy.ndimage.zoom`. By default, ``oversample=3``.
    pixscale : float, optional
        The pixel scale of the input PSFs, by default 0.04.
    tmp_dir : PathLike | None, optional
        Base directory inside which an isolated temporary subdirectory is
        created for intermediate files. By default ``None``, in which case
        the system temporary directory is used.

    Returns
    -------
    ArrayLike
        The homogenisation kernel. When convolved with ``source_psf``,
        this should reproduce ``target_psf``.
    """

    base_tmp: Path | None
    if tmp_dir is not None:
        base_tmp = Path(tmp_dir)
        base_tmp.mkdir(parents=True, exist_ok=True)
    else:
        base_tmp = None

    with tempfile.TemporaryDirectory(dir=base_tmp) as work_dir:
        work_path = Path(work_dir)

        if isinstance(source_psf, (PathLike, str)) and oversample == 1:
            source_path = Path(source_psf)
        else:
            if isinstance(source_psf, (PathLike, str)):
                source_psf = fits.getdata(source_psf)

            source_path = work_path / "psf_a.fits"
            header = fits.Header()
            header["PIXSCALE"] = pixscale / oversample
            if oversample != 1:
                source_psf = zoom(source_psf, oversample)
            source_psf /= source_psf.sum()
            fits.writeto(source_path, data=source_psf, header=header, overwrite=True)

        if isinstance(target_psf, (PathLike, str)) and oversample == 1:
            target_path = Path(target_psf)
        else:
            if isinstance(target_psf, (PathLike, str)):
                target_psf = fits.getdata(target_psf)

            target_path = work_path / "psf_b.fits"
            header = fits.Header()
            header["PIXSCALE"] = pixscale / oversample
            if oversample != 1:
                target_psf = zoom(target_psf, oversample)
            target_psf /= target_psf.sum()
            fits.writeto(target_path, data=target_psf, header=header, overwrite=True)

        tmp_kernel_path = work_path / "kernel_a_to_b.fits"
        subprocess.run(
            [
                "pypher",
                str(source_path),
                str(target_path),
                str(tmp_kernel_path),
                "-r",
                f"{pypher_r:.3g}",
            ],
            check=True,
        )

        with fits.open(tmp_kernel_path) as kern_hdul:
            kernel_data = np.asarray(kern_hdul[0].data)
            if oversample != 1:
                kernel_data = block_reduce(kernel_data, oversample)
            kernel = np.array(kernel_data / kernel_data.sum(), copy=True)
            kern_hdr = kern_hdul[0].header.copy()

    if out_path is not None:
        out_file = Path(out_path)
        with atomic_write_path(out_file) as tmp_out:
            fits.writeto(tmp_out, data=kernel, header=kern_hdr, overwrite=True)

    return kernel


def reproject_and_convolve(
    ref_path: PathLike,
    orig_images: PathLike | list[PathLike],
    psfs: ArrayLike | PathLike | None | list[ArrayLike | PathLike | None],
    out_dir: PathLike,
    psf_target: ArrayLike | PathLike,
    oversample: int = 3,
    save_unconvolved: bool = True,
    new_wcs_kw: dict | None = None,
    reproject_image_kw: dict | None = None,
    psf_method: str = "pypher",
    psf_match_kw: dict | None = None,
    convolve_method: str = "fft",
    new_names: list[str] | None = None,
) -> list[PathLike]:
    """
    Align, reproject, and PSF match one or more images to a reference.

    Parameters
    ----------
    ref_path : PathLike
        The path of the image to use as a reference. All other images will
        be matched to the North-aligned reprojection of this image, at the
        same pixel scale.
    orig_images : PathLike | list[PathLike]
        The locations of one or more images, to be matched to the
        reference image.
    psfs : ArrayLike | PathLike | None | list[ArrayLike | PathLike | None]
        The corresponding PSF for each image in ``orig_image``. If any PSF
        is ``None``, the convolution step will be skipped for that image.
    out_dir : PathLike
        The directory to which the output (reprojected and convolved)
        images will be written.
    psf_target : ArrayLike | PathLike
        The PSF to which all of the input images will be matched. In most
        circumstances, this will be the PSF of ``ref_path``, but it does
        not need to be (e.g. if matching to the resolution of a ground-based
        IFU).
    oversample : int, optional
        The factor by which the source and target PSF should be
        oversampled before computing the matching kernel,
        using `scipy.ndimage.zoom`. By default, ``oversample=3``.
    save_unconvolved : bool, optional
        Whether the reprojected (but unconvolved) images should also be
        saved, by default True.
    new_wcs_kw : dict | None, optional
        Any additional keyword arguments to pass through to
        `~wfss_tools.imaging.reproject.gen_new_wcs`, by default ``None``.
    reproject_image_kw : dict | None, optional
        Any additional keyword arguments to pass through to
        `~wfss_tools.imaging.reproject.reproject_image`, by default ``None``.
    psf_method : {"pypher" or "photutils"}, optional
        The method used to generate the PSF-matching homogenisation
        kernel, by default ``"pypher"``.
    psf_match_kw : dict | None, optional
        Any additional keyword arguments to pass through to
        `~wfss_tools.imaging.psf.match_photutils` or
        `~wfss_tools.imaging.psf.match_pypher`, depending on
        ``psf_method``. By default None.
    convolve_method : {"fft", "direct"}, optional
        The method used to convolve the reprojected images with the
        homogenisation kernel. By default ``"fft"``.
    new_names : str | list[str] | None, optional
        The new base names for each original image, by default ``None``.

    Returns
    -------
    list[PathLike]
        The paths corresponding to the convolved images.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    if new_wcs_kw is not None:
        new_wcs_kwargs = dict(new_wcs_kw or {})
        new_wcs, new_shape = gen_new_wcs(ref_path=ref_path, **new_wcs_kwargs)
    else:
        from astropy.wcs import WCS

        new_shape = fits.getdata(ref_path).shape
        new_wcs = WCS(fits.getheader(ref_path))

    reproject_image_kwargs = dict(reproject_image_kw or {})

    if "method" not in reproject_image_kwargs:
        reproject_image_kwargs["method"] = "adaptive"

    if convolve_method == "fft":
        from astropy.convolution import convolve_fft as conv_fn
    elif convolve_method == "direct":
        from astropy.convolution import convolve as conv_fn
    else:
        raise ValueError(
            f"Invalid convolve_method '{convolve_method}'. "
            "Must be 'fft' or 'direct'."
        )

    if psf_method not in {"pypher", "photutils"}:
        raise ValueError(
            f"Invalid psf_method '{psf_method}'. Must be 'pypher' or 'photutils'."
        )

    orig_images_list = (
        [orig_images] if isinstance(orig_images, (str, PathLike)) else list(orig_images)
    )
    if psfs is None:
        psfs_list: list[Any] = [None] * len(orig_images_list)
    elif isinstance(psfs, (str, PathLike)) or (
        isinstance(psfs, np.ndarray) and psfs.ndim == 2
    ):
        psfs_list = [psfs]
    else:
        psfs_list = list(psfs)

    if new_names is None:
        new_names_list: list[str | None] = [None] * len(orig_images_list)
    elif isinstance(new_names, str):
        new_names_list = [new_names]
    else:
        new_names_list = list(new_names)

    target_is_path = isinstance(psf_target, (str, PathLike))
    return_paths = []

    for o, p, n in zip(orig_images_list, psfs_list, new_names_list):
        out_path = out_dir
        if n is not None:
            out_path = out_path / n
        repr_path = Path(
            reproject_image(o, out_path, new_wcs, new_shape, **reproject_image_kwargs)
        )

        if p is None:
            return_paths.append(None)
            continue

        p_is_path = isinstance(p, (str, PathLike))
        if p_is_path and target_is_path:
            same_psf = Path(p).stem == Path(psf_target).stem
        elif not p_is_path and not target_is_path:
            same_psf = np.array_equal(p, psf_target)
        else:
            same_psf = False

        if same_psf:
            conv_path = repr_path.with_name(repr_path.name.replace("repr_", "conv_"))
            if conv_path.is_file():
                print(f"'{conv_path.name}' already exists. Skipping.")
            else:
                print(
                    "Target PSF is the same as source PSF. Copying file without convolving."
                )
                atomic_copy(repr_path, conv_path, skip_if_identical=False)

            if (not save_unconvolved) and (repr_path != conv_path):
                repr_path.unlink(missing_ok=True)
            return_paths.append(conv_path)
            continue

        psf_match_kwargs = dict(psf_match_kw or {})
        psf_match_kwargs.setdefault("oversample", oversample)

        if p_is_path and target_is_path:
            kernel_path = (
                out_dir / f"{Path(p).stem}_matched_{Path(psf_target).stem}.fits"
            )
            if kernel_path.is_file():
                kernel = fits.getdata(kernel_path)
            elif psf_method == "pypher":
                kernel = match_pypher(
                    Path(p),
                    Path(psf_target),
                    out_path=kernel_path,
                    **psf_match_kwargs,
                )
            else:
                kernel = match_photutils(
                    Path(p),
                    Path(psf_target),
                    out_path=kernel_path,
                    **psf_match_kwargs,
                )
        else:
            if psf_method == "pypher":
                kernel = match_pypher(p, psf_target, **psf_match_kwargs)
            else:
                kernel = match_photutils(p, psf_target, **psf_match_kwargs)

        kernel = np.asarray(kernel, dtype=float)
        kernel /= kernel.sum()

        conv_path = repr_path.with_name(repr_path.name.replace("repr_", "conv_"))
        if conv_path.is_file():
            print(f"'{conv_path.name}' already exists. Skipping.")
        else:
            with fits.open(repr_path) as repr_hdul:
                conv_data = conv_fn(repr_hdul[0].data, kernel)
                with atomic_write_path(conv_path) as tmp_conv:
                    fits.writeto(
                        tmp_conv,
                        data=conv_data,
                        header=repr_hdul[0].header,
                        overwrite=True,
                    )
        if (not save_unconvolved) and (repr_path != conv_path):
            repr_path.unlink(missing_ok=True)
        return_paths.append(conv_path)

    return return_paths


def _meta_get(meta: Mapping[str, Any] | fits.Header, *keys: str) -> Any:
    """Return the first non-None value matching any candidate key in `meta`."""
    for key in keys:
        for candidate in (key, key.lower(), key.upper()):
            if candidate in meta and meta[candidate] is not None:
                return meta[candidate]
    return None


def gen_stpsf(
    ref_wcs: WCS,
    ref_shape: tuple[int, int],
    instrument: str | None = None,
    filter_name: str | None = None,
    ra: float | None = None,
    dec: float | None = None,
    pa_aper: float | None = None,
    date_obs: str | astropy.time.Time | None = None,
    aperture_name: str | None = None,
    detector: str | None = None,
    detector_position: tuple[float, float] | None = None,
    metadata: Mapping[str, Any] | fits.Header | None = None,
    fov_pixels: int | None = None,
    bounding_cutout_kwargs: dict | None = None,
    reproject_method: str = "exact",
    subpixel_sampling: int = 5,
    calc_psf_kwargs: dict | None = None,
    n_cores: int = 1,
) -> NDArray[np.float32]:
    """
    Generate a PSF model with ``stpsf`` aligned to a reference WCS.

    Supports both JWST instruments (via ``stpsf.instrument``) and Roman WFI
    (via ``stpsf.roman.WFI``). Observing metadata may be passed directly as
    keyword arguments or extracted from a header or mapping passed via
    ``metadata``.

    Parameters
    ----------
    ref_wcs : astropy.wcs.WCS
        The target celestial WCS onto which the generated PSF is
        reprojected.
    ref_shape : tuple[int, int]
        The ``(ny, nx)`` pixel shape of the reference output image.
    instrument : str, optional
        Instrument name (e.g. ``"NIRISS"``, ``"NIRCAM"``, ``"MIRI"``,
        ``"WFI"``). If ``None``, inferred from ``metadata``.
    filter_name : str, optional
        Filter or optical element name passed to ``stpsf``. If ``None``,
        inferred from ``metadata``.
    ra : float, optional
        Right ascension of the PSF centre in degrees. If ``None``, inferred
        from ``metadata`` or ``ref_wcs.wcs.crval[0]``.
    dec : float, optional
        Declination of the PSF centre in degrees. If ``None``, inferred
        from ``metadata`` or ``ref_wcs.wcs.crval[1]``.
    pa_aper : float, optional
        Aperture position angle in degrees East of North. If ``None``,
        inferred from ``metadata`` (``"PA_APER"``), defaulting to ``0.0``.
    date_obs : str or astropy.time.Time, optional
        Observation timestamp used to load time-dependent JWST OPDs. If
        ``None``, inferred from ``metadata`` (``"DATE-BEG"`` or
        ``"DATE-OBS"``).
    aperture_name : str, optional
        JWST aperture name passed to
        ``inst.set_position_from_aperture_name``. Defaults to ``"NIS_CEN"``
        when ``instrument`` is ``"NIRISS"`` and neither ``aperture_name``
        nor ``metadata["APERNAME"]`` is set.
    detector : str, optional
        Detector name (primarily used for Roman ``WFI``, where ``"SCAxx"``
        is mapped to ``"WFIxx"``). If ``None``, inferred from ``metadata``.
    detector_position : tuple[float, float], optional
        ``(x, y)`` detector pixel position for field-dependent PSFs. If
        ``None``, inferred from ``metadata``.
    metadata : Mapping[str, Any] or astropy.io.fits.Header, optional
        FITS header or dictionary supplying fallback instrument and
        observing parameters when explicit keyword arguments are ``None``.
    fov_pixels : int, optional
        Field of view size in detector pixels passed to ``inst.calc_psf``.
        If ``None``, derived from ``ref_wcs`` or ``ref_shape``.
    bounding_cutout_kwargs : dict, optional
        Keyword arguments forwarded to `get_bounding_cutout_slice`.
    reproject_method : str, optional
        Method for reprojecting the PSF onto ``ref_wcs``. Must be
        ``"exact"`` (`reproject.reproject_exact`) or ``"subpixel"``
        (`wfss_tools.imaging.reproject.reproject_subpixel`). Default is
        ``"exact"``.
    subpixel_sampling : int, optional
        Subpixel oversampling factor used when
        ``reproject_method="subpixel"``. Default is ``5``.
    calc_psf_kwargs : dict, optional
        Additional keyword arguments forwarded to ``inst.calc_psf``.
    n_cores : int, optional
        Number of worker cores for exact reprojection and runtime
        thread-pool limits. ``1`` runs serially (``parallel=False``),
        values ``> 1`` pass ``parallel=n_cores`` to
        `reproject.reproject_exact`, and negative values resolve via
        `~wfss_tools.config.resolve_n_cores`. By default ``1``.

    Returns
    -------
    numpy.ndarray
        Reprojected ``float32`` PSF array with shape ``ref_shape``.
    """
    try:
        import stpsf
    except ImportError as exc:
        raise ImportError(
            "`stpsf` is required for `gen_stpsf()`. "
            "Install it with `pip install wfss-tools[psf]`."
        ) from exc

    meta: Mapping[str, Any] | fits.Header = metadata if metadata is not None else {}

    inst_val = (
        instrument
        if instrument is not None
        else _meta_get(meta, "instrument", "INSTRUME")
    )
    if inst_val is None:
        raise ValueError(
            "An `instrument` name must be provided explicitly or via `metadata`."
        )
    inst_key = str(inst_val).strip().upper()
    telescope = _meta_get(meta, "telescope", "TELESCOP")

    if filter_name is not None:
        filt = filter_name
    elif isinstance(meta, fits.Header):
        try:
            filt = parse_filter_from_header(meta, filter_only=True)
        except KeyError:
            filt = None
    else:
        filt = _meta_get(
            meta,
            "filter_name",
            "filter",
            "FILTER",
            "element",
            "ELEMENT",
            "optical_element",
            "OPTICAL_ELEMENT",
        )

    if filt is not None and str(filt).strip().upper().startswith("CLEAR"):
        pupil = _meta_get(meta, "pupil", "PUPIL")
        if pupil is not None and not str(pupil).strip().upper().startswith("CLEAR"):
            filt = str(pupil).strip().upper()

    ra_val = ra if ra is not None else _meta_get(meta, "ra", "RA", "CRVAL1")
    if ra_val is None:
        ra_val = float(ref_wcs.wcs.crval[0])
    dec_val = dec if dec is not None else _meta_get(meta, "dec", "DEC", "CRVAL2")
    if dec_val is None:
        dec_val = float(ref_wcs.wcs.crval[1])

    pa_val = pa_aper if pa_aper is not None else _meta_get(meta, "pa_aper", "PA_APER")
    if pa_val is None:
        pa_val = 0.0

    if bounding_cutout_kwargs is None:
        bounding_cutout_kwargs = {}

    eff_n_cores = resolve_n_cores(n_cores)
    reproject_parallel: bool | int = False if eff_n_cores <= 1 else eff_n_cores

    match reproject_method:
        case "exact":
            from reproject import reproject_exact as reproject_fn

            reproject_kwargs = dict(
                parallel=reproject_parallel,
                block_size="auto",
                return_footprint=False,
            )
        case "subpixel":
            reproject_fn = reproject_subpixel
            reproject_kwargs = dict(subsample=subpixel_sampling)
        case _:
            raise ValueError(
                f"Invalid reproject_method '{reproject_method}'. "
                "Must be one of 'exact' or 'subpixel'."
            )

    is_roman = inst_key in {"WFI", "ROMAN_WFI"} or (
        telescope is not None and str(telescope).strip().upper() == "ROMAN"
    )
    if is_roman:
        inst = stpsf.roman.WFI()
        if filt is not None:
            inst.filter = filt
        det = (
            detector
            if detector is not None
            else _meta_get(meta, "detector", "DETECTOR")
        )
        if det is not None:
            det_str = str(det).strip().upper()
            if det_str.startswith("SCA"):
                det_str = f"WFI{det_str[3:]}"
            inst.detector = det_str
    else:
        inst = stpsf.instrument(inst_key)
        aper = (
            aperture_name
            if aperture_name is not None
            else _meta_get(meta, "aperture_name", "APERNAME")
        )
        if aper is None and inst_key == "NIRISS":
            aper = "NIS_CEN"
        if aper is not None:
            inst.set_position_from_aperture_name(aper)
        if filt is not None:
            inst.filter = filt
        obs_date = (
            date_obs
            if date_obs is not None
            else _meta_get(meta, "date_obs", "DATE-BEG", "DATE-OBS")
        )
        if obs_date is not None:
            if not isinstance(obs_date, astropy.time.Time):
                obs_date = astropy.time.Time(obs_date)
            inst.load_wss_opd_by_date(
                obs_date, verbose=False, plot=False, choice="closest"
            )

    det_pos = (
        detector_position
        if detector_position is not None
        else _meta_get(meta, "detector_position")
    )
    if det_pos is not None:
        inst.detector_position = tuple(det_pos)

    if fov_pixels is None:
        naxis = np.asarray(ref_wcs._naxis, dtype=int)
        if np.all(naxis > 0):
            fov_pixels = int(np.nanmax(naxis) * 2 + 1)
        else:
            fov_pixels = int(max(ref_shape) * 2 + 1)

    with limit_threadpools(eff_n_cores):
        psf_kwargs = dict(calc_psf_kwargs or {})
        psf_kwargs.setdefault("fov_pixels", fov_pixels)
        psf = inst.calc_psf(**psf_kwargs)

        if "DET_DIST" in psf:
            psf_data = psf["DET_DIST"].data
        elif "DET_SAMP" in psf:
            psf_data = psf["DET_SAMP"].data
        else:
            psf_data = psf[0].data

        if psf_data.dtype not in [np.float32, np.dtype(">f4")]:
            psf_data = psf_data.astype(np.float32)

        psf_wcs = WCS(naxis=2)
        psf_wcs.wcs.crpix = (np.asarray(psf_data.shape[::-1]) + 1) / 2
        psf_wcs.wcs.crval = [float(ra_val), float(dec_val)]
        rotation_angle_rad = np.radians(float(pa_val) - 360.0)
        psf_wcs.wcs.cd = (
            np.array(
                [
                    [np.cos(rotation_angle_rad), -np.sin(rotation_angle_rad)],
                    [np.sin(rotation_angle_rad), np.cos(rotation_angle_rad)],
                ]
            )
            * (inst.pixelscale * u.arcsec).to(u.deg).value
        )
        psf_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        psf_wcs.wcs.cunit = ["deg", "deg"]
        psf_wcs.wcs.set()

        sly, slx = get_bounding_cutout_slice(
            out_wcs=ref_wcs,
            out_shape=ref_shape,
            in_wcs=psf_wcs,
            in_shape=psf_data.shape,
            **bounding_cutout_kwargs,
        )

        sub_wcs = psf_wcs.slice([sly, slx])

        blotted = reproject_fn(
            (psf_data[sly, slx], sub_wcs),
            ref_wcs,
            shape_out=ref_shape,
            **reproject_kwargs,
        )

    if reproject_method == "exact":
        ref_area = ref_wcs.proj_plane_pixel_area().value
        blotted *= ref_area / (sub_wcs.proj_plane_pixel_area().value)

    blotted = np.nan_to_num(blotted, nan=0.0)
    return blotted.astype(np.float32)
