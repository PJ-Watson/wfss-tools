"""WCS manipulation, subpixel reprojection, and direct-image alignment."""

from __future__ import annotations

import tempfile
from copy import deepcopy
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs import utils as wcs_utils
from numba import njit
from numpy.typing import ArrayLike, NDArray
from reproject import reproject_adaptive, reproject_exact, reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs
from scipy import ndimage

from wfss_tools.config import resolve_n_cores
from wfss_tools.utils import atomic_write_path, limit_threadpools

if TYPE_CHECKING:
    from grizli.model import BeamCutout

    from wfss_tools.backends.base import SpectralDataModel

__all__ = [
    "gen_new_wcs",
    "pc_to_cd",
    "pad_wcs",
    "calc_full_var",
    "reproject_image",
    "shift_and_accumulate_2d",
    "reproject_subpixel",
    "get_bounding_cutout_slice",
    "align_direct_images",
]


def gen_new_wcs(
    ref_path: PathLike,
    ref_hdu_index: int = 0,
    resolution: float | u.Quantity = 0.04,
    padding: int | tuple[int, int] = 100,
) -> tuple[WCS, tuple[int, int]]:
    """
    Generate a new WCS for a given reference image.

    The new WCS is North-aligned, and can optionally take on a specified
    pixel scale. Padding is applied relative to the minimal extent of the
    reference image (ignoring NaNs).

    Parameters
    ----------
    ref_path : PathLike
        The path of the reference image, to which all other images will be
        cropped.
    ref_hdu_index : int, optional
        The index of the HDU containing the reference image, by default 0.
    resolution : float | `~astropy.units.Quantity`, optional
        The pixel scale used in the new WCS. If a float is supplied, the
        units are assumed to be arcseconds. By default 0.04.
    padding : int | tuple[int, int], optional
        The padding to apply around the reference image in pixels, by
        default 100. If a tuple is supplied, the values are applied in the
        order (axis2, axis1).

    Returns
    -------
    new_wcs : `~astropy.wcs.WCS`
        The new WCS, as calculated from the input parameters.
    new_shape : (int, int)
        The shape of the array required to cover the reproject reference
        image, and the associated padding.
    """

    if isinstance(resolution, u.Quantity):
        resolution = resolution.to(u.arcsec)
    else:
        resolution *= u.arcsec

    with fits.open(ref_path) as ref_hdul:
        ref_hdu = ref_hdul[ref_hdu_index]

        min_wcs, min_shape = find_optimal_celestial_wcs(
            ref_hdu, auto_rotate=True, resolution=resolution
        )

        if len(np.atleast_1d(padding)) == 1:
            padding = (padding, padding)

        padded_wcs = pad_wcs(min_wcs, padding)
        padded_shape = (min_shape[0] + padding[1] * 2, min_shape[1] + padding[0] * 2)

        new_wcs, new_shape = find_optimal_celestial_wcs(
            (padded_shape, padded_wcs), resolution=resolution
        )

        del ref_hdu, ref_hdul

    return new_wcs, new_shape


def pc_to_cd(
    hdr_in: fits.Header,
) -> fits.Header:
    """
    Convert a PC matrix to a CD matrix.

    `astropy.wcs.WCS` recognises CD keywords as input but converts them
    and works internally with the PC matrix.
    `~astropy.wcs.WCS.to_header` returns the PC matrix even if the input
    was a CD matrix. This can cause problems if used to update an existing
    header with a CD matrix, so we convert between the two.

    Adapated from `stwcs.wcsutil.altwcs.pc2cd`.

    Parameters
    ----------
    hdr_in : `~astropy.io.fits.Header`
        The input header, containing a PC matrix.

    Returns
    -------
    `~astropy.io.fits.Header`
        The output header, containing a CD matrix.
    """
    hdr = deepcopy(hdr_in)
    cdelt1 = hdr.pop("CDELT1", 1)
    cdelt2 = hdr.pop("CDELT2", 1)
    hdr["CD1_1"] = (
        cdelt1 * hdr.pop("PC1_1", 1),
        "partial of first axis coordinate w.r.t. x",
    )
    hdr["CD1_2"] = (
        cdelt1 * hdr.pop("PC1_2", 0),
        "partial of first axis coordinate w.r.t. y",
    )
    hdr["CD2_1"] = (
        cdelt2 * hdr.pop("PC2_1", 0),
        "partial of second axis coordinate w.r.t. x",
    )
    hdr["CD2_2"] = (
        cdelt2 * hdr.pop("PC2_2", 1),
        "partial of second axis coordinate w.r.t. y",
    )
    return hdr


def pad_wcs(
    wcs_in: WCS,
    padding: int | tuple[int, int],
) -> WCS:
    """
    Add padding to all relevant WCS keywords.

    Adapted from `grizli.model.ImageData.add_padding_to_wcs`, with
    minor modifications to avoid slicing attributes of
    `~astropy.wcs.Wcsprm`, and allowing for symmetrical padding.

    Parameters
    ----------
    wcs_in : `~astropy.wcs.WCS`
        The input WCS.
    padding : int | tuple[int, int]
        The number of pixels with which to pad the input WCS.

    Returns
    -------
    `~astropy.wcs.WCS`
        The output (padded) WCS.
    """

    wcs_out = wcs_in.deepcopy()

    is_new = True
    for attr in ["naxis1", "_naxis1"]:
        if hasattr(wcs_out, attr):
            is_new = False
            value = wcs_out.__getattribute__(attr)
            if value is not None:
                wcs_out.__setattr__(attr, value + 2 * padding[1])

    for attr in ["naxis2", "_naxis2"]:
        if hasattr(wcs_out, attr):
            is_new = False
            value = wcs_out.__getattribute__(attr)
            if value is not None:
                wcs_out.__setattr__(attr, value + 2 * padding[0])

    # Handle changing astropy.wcs.WCS attributes
    if is_new:
        wcs_out._naxis[0] += 2 * padding[1]
        wcs_out._naxis[1] += 2 * padding[0]

        wcs_out.naxis1, wcs_out.naxis2 = wcs_out._naxis
    else:
        wcs_out.naxis1 = wcs_out._naxis1
        wcs_out.naxis2 = wcs_out._naxis2

    # Mutable attribute of `astropy.wcs.wcsprm`
    wcs_out.wcs.crpix = np.array(
        [wcs_out.wcs.crpix[0] + padding[1], wcs_out.wcs.crpix[1] + padding[0]]
    )

    # Pad CRPIX for SIP
    for wcs_ext in [wcs_out.sip]:
        if wcs_ext is not None:
            wcs_ext.crpix[0] += np.array(
                [wcs_ext.crpix[0] + padding[1], wcs_ext.crpix[1] + padding[0]]
            )

    # Pad CRVAL for Lookup Table, if necessary (e.g., ACS)
    for wcs_ext in [wcs_out.cpdis1, wcs_out.cpdis2, wcs_out.det2im1, wcs_out.det2im2]:
        if wcs_ext is not None:
            wcs_ext.crval = np.array(
                [wcs_ext.crval[0] + padding[1], wcs_ext.crval[1] + padding[0]]
            )

    return wcs_out


def calc_full_var(
    sci_path: PathLike,
    wht_path: PathLike,
    exp_path: PathLike,
    sci_hdu_index: int = 0,
    wht_hdu_index: int = 0,
    exp_hdu_index: int = 0,
    compress: bool = True,
    overwrite: bool = False,
) -> PathLike:
    """
    Calculate the full variance array from "sci", "wht", and "exp" images.

    These images are assumed to have been processed by `grizli`. The "exp"
    image can be reconstructed from a downsampled array if necessary. The
    output array will be saved to the same directory as `exp_path`.

    Parameters
    ----------
    sci_path : PathLike
        The path of the science image, containing the measured fluxes.
    wht_path : PathLike
        The path of the weight image, containing the inverse variance from
        the sky and read noise.
    exp_path : PathLike
        The path of the exposure image, containing the exposure time map.
    sci_hdu_index : int, optional
        The index of the HDU containing the science image, by default 0.
    wht_hdu_index : int, optional
        The index of the HDU containing the weight image, by default 0.
    exp_hdu_index : int, optional
        The index of the HDU containing the exposure time map, by
        default 0.
    compress : bool, optional
        If True (default), the output file will be compressed and saved
        with the extension ".fits.gz".
    overwrite : bool, optional
        Overwrite the file if it exists already, by default False.

    Returns
    -------
    PathLike
        The path of the new variance array.
    """

    sci_path = Path(sci_path)
    exp_path = Path(exp_path)
    wht_path = Path(wht_path)

    output_path = deepcopy(exp_path)
    if output_path.suffix == ".gz":
        output_path = output_path.with_suffix("")

    output_path = output_path.with_name(
        f"{output_path.name}{".gz" if compress else ""}".replace("_exp", "_var")
    )

    if output_path.is_file() and (not overwrite):
        print(
            f"'{output_path.name}' already exists. Set `overwrite=True` "
            "if you wish to overwrite this file."
        )
        return output_path

    else:

        with fits.open(exp_path) as exp_hdul:

            exp_hdr = exp_hdul[exp_hdu_index].header
            sample = int(exp_hdr.get("SAMPLE", 1))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            exp_memmap: np.memmap | None = None
            tmp_ctx = (
                tempfile.TemporaryDirectory(prefix=".tmp_var_", dir=output_path.parent)
                if sample != 1
                else None
            )

            try:
                with fits.open(sci_path) as sci_hdul:
                    if sample == 1:
                        full_exp = exp_hdul[exp_hdu_index].data
                    else:
                        assert tmp_ctx is not None
                        exp_memmap = np.memmap(
                            Path(tmp_ctx.name) / "temp_exp.dat",
                            dtype=float,
                            mode="w+",
                            shape=sci_hdul[sci_hdu_index].data.shape,
                        )
                        # Grow the exposure map to the original frame
                        exp_memmap[
                            int(sample / 2) :: sample,
                            int(sample / 2) :: sample,
                        ] += (
                            exp_hdul[exp_hdu_index].data * 1.0
                        )
                        full_exp = ndimage.maximum_filter(
                            exp_memmap, sample, output=exp_memmap
                        )

                    del exp_hdul[exp_hdu_index].data

                    print("Grown full exp map")

                    # Multiplicative factors that have been applied since
                    # the original count-rate images
                    phot_scale = 1.0

                    for k in ["PHOTMJSR", "PHOTSCAL"]:
                        phot_scale /= exp_hdr.get(k, 1)

                    # Unit and pixel area scale factors
                    if "OPHOTFNU" in exp_hdr:
                        phot_scale *= exp_hdr.get("PHOTFNU", 1) / exp_hdr.get(
                            "OPHOTFNU", 1
                        )

                    # "effective_gain" = electrons per DN of the mosaic
                    full_exp *= phot_scale
                    print("Calculated effective gain")

                    # Poisson variance in mosaic DN
                    full_exp /= np.maximum(sci_hdul[sci_hdu_index].data, 0)
                    full_exp = full_exp ** (-1)
                    del sci_hdul[sci_hdu_index].data

                    print("About to open wht")

                    with fits.open(wht_path) as wht_hdul:
                        # Original variance from the `wht` image = RNOISE + BACKGROUND
                        full_exp += 1 / wht_hdul[wht_hdu_index].data

                        del wht_hdul[wht_hdu_index].data

                        new_hdr = sci_hdul[0].header.copy()

                        print("Making HDUList")
                        var_hdul = fits.HDUList(
                            [fits.PrimaryHDU(data=full_exp, header=new_hdr)]
                        )
                        print("Writing output")

                        with atomic_write_path(output_path) as tmp_out:
                            var_hdul.writeto(tmp_out, overwrite=True)
            finally:
                if exp_memmap is not None:
                    mmap_obj = getattr(exp_memmap, "_mmap", None)
                    del exp_memmap
                    if mmap_obj is not None:
                        mmap_obj.close()
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

        return output_path


def reproject_image(
    input_path: PathLike,
    output_path: PathLike,
    output_wcs: WCS,
    output_shape: tuple[int, int],
    input_hdu_index: int = 0,
    method: str = "adaptive",
    conserve_flux: bool = True,
    compress: bool = True,
    overwrite: bool = False,
    prefix: str = "repr_",
    preliminary_buffer: int | None = 250,
    n_cores: int | None = None,
    **reproject_kwargs,
) -> PathLike:
    """
    Reproject an image to a new WCS.

    A wrapper around `reproject`, for file handling and default
    parameters. If `~reproject.reproject_adaptive` is used as the
    method, the flux is conserved by default (``conserve_flux=True``). For
    other methods, the input is assumed to be in surface brightness units.

    Parameters
    ----------
    input_path : PathLike
        The path of the original image.
    output_path : PathLike
        The path of the output file. If a directory is passed, the output
        filename will be the same as the input, with the addition of
        ``prefix``.
    output_wcs : `~astropy.wcs.WCS`
        The new WCS onto which the image will be reprojected.
    output_shape : tuple[int,int]
        The shape of the reprojected image.
    input_hdu_index : int, optional
        The index of the HDU containing the input image, by default 0.
    method : {"interp", "adaptive", "exact"}
        The reprojection method to use, by default ``"adaptive"``.
    conserve_flux : bool, optional
        If True (default), the input flux will be conserved. This will
        only work if ``method="adaptive"``.
    compress : bool, optional
        If True (default), the output file will be compressed and saved
        with the extension ".fits.gz".
    overwrite : bool, optional
        Overwrite the file if it exists already, by default False.
    prefix : str, optional
        The string to prepend to the output filename, by default
        ``"repr_"``. Only used if ``output_path`` is a directory.
    preliminary_buffer : int | None, optional
        For very large images, perform a rough initial crop, padded by
        ``preliminary_buffer``, before the full reprojection. By default,
        this is set to 250 pixels.
    n_cores : int or None, optional
        Number of worker cores for reprojection and thread-pool caps when
        ``parallel`` is not explicitly given in ``reproject_kwargs``.
        ``1`` disables parallel block processing (``parallel=False``),
        whereas ``None`` or negative values resolve via
        `~wfss_tools.config.resolve_n_cores`. By default ``None``.
    **reproject_kwargs : dict, optional
        Additional keyword arguments to pass to the reproject function.

    Returns
    -------
    PathLike
        The path of the reprojected image.

    Raises
    ------
    ValueError
        An error will be raised if the ``method`` argument is not valid.

    Notes
    -----
    To reproject a segmentation map, call this function with
    ``method=interp`` and ``order="nearest-neighbour"``.
    """

    if output_path.is_dir():
        _path = deepcopy(Path(input_path))
        if _path.suffix == ".gz":
            _path = _path.with_suffix("")

        output_path = (
            Path(output_path) / f"{prefix}{_path.name}{".gz" if compress else ""}"
        )
    # else:
    #     output_path = output_path.parent / output_path.name.with_name

    if output_path.is_file() and (not overwrite):
        print(
            f"'{output_path.name}' already exists. Set `overwrite=True` "
            "if you wish to overwrite this file."
        )
        return output_path

    else:

        match method:
            case "interp":
                reproject_fn = reproject_interp
            case "adaptive":
                reproject_fn = reproject_adaptive
                if "conserve_flux" not in reproject_kwargs.keys():
                    reproject_kwargs["conserve_flux"] = conserve_flux
            case "exact":
                reproject_fn = reproject_exact
            case _:
                raise ValueError(
                    f'"{method}" is not a valid reproject function. '
                    'Please supply one of "interp", "adaptive", or '
                    '"exact".'
                )

        eff_n_cores = resolve_n_cores(n_cores)
        if "parallel" not in reproject_kwargs:
            reproject_kwargs["parallel"] = False if eff_n_cores <= 1 else eff_n_cores
        if "block_size" not in reproject_kwargs.keys():
            reproject_kwargs["block_size"] = "auto"
        if "return_footprint" not in reproject_kwargs.keys():
            reproject_kwargs["return_footprint"] = False
        thread_cap = 1 if reproject_kwargs.get("parallel") is False else eff_n_cores

        with fits.open(input_path) as orig_hdul:

            print("Opened")

            out_hdul = fits.HDUList()
            out_hdr = deepcopy(orig_hdul[input_hdu_index].header)

            hdr_partial = output_wcs.to_header()

            # Necessary if working with cd matrices,
            # else hdr not updated properly
            if WCS(out_hdr).wcs.has_cd:
                hdr_partial = pc_to_cd(hdr_partial)

            out_hdr.update(hdr_partial)
            print("Updated header")

            # print ()
            if preliminary_buffer is not None:
                print("Using buffer")
                corners = np.array(
                    [
                        [-preliminary_buffer, -preliminary_buffer],
                        [-preliminary_buffer, output_shape[1] + preliminary_buffer],
                        [
                            preliminary_buffer + output_shape[0],
                            output_shape[1] + preliminary_buffer,
                        ],
                        [preliminary_buffer + output_shape[0], -preliminary_buffer],
                    ]
                )

                orig_wcs = WCS(orig_hdul[input_hdu_index].header.copy())
                # # orig_data = orig_hdul[input_hdu_index].data
                # print (dir(orig_wcs))
                # print (orig_wcs.array_shape)
                # # print (getattr(orig_wcs, "naxis1",getattr(orig_wcs, "_naxis1")))
                # print (orig_hdul[input_hdu_index].data.shape)

                proj_corners = wcs_utils.pixel_to_pixel(
                    output_wcs, orig_wcs, *corners.T
                )
                crop_slice = (
                    slice(
                        int(np.nanmax([np.nanmin(proj_corners[1]), 0])),
                        int(
                            np.nanmin(
                                [np.nanmax(proj_corners[1]), orig_wcs.array_shape[1]]
                            )
                        ),
                    ),
                    slice(
                        int(np.nanmax([np.nanmin(proj_corners[0]), 0])),
                        int(
                            np.nanmin(
                                [np.nanmax(proj_corners[0]), orig_wcs.array_shape[0]]
                            )
                        ),
                    ),
                )
            print("About to reproject")
            out_dtype = orig_hdul[input_hdu_index].data.dtype

            with limit_threadpools(thread_cap):
                repr_output = reproject_fn(
                    # orig_hdul[input_hdu_index],
                    (
                        (
                            orig_hdul[input_hdu_index].data[crop_slice],
                            orig_wcs[crop_slice],
                        )
                        if preliminary_buffer is not None
                        else orig_hdul[input_hdu_index]
                    ),
                    output_wcs,
                    shape_out=output_shape,
                    **reproject_kwargs,
                )

            # Check if footprint array returned
            if type(repr_output) == tuple:
                out_hdul.append(
                    fits.ImageHDU(
                        data=repr_output[0].astype(out_dtype),
                        header=out_hdr,
                    )
                )
                out_hdul.append(
                    fits.ImageHDU(
                        data=repr_output[1],
                        header=out_hdr,
                        name="FOOTPRINT",
                    )
                )
            else:
                out_hdul.append(
                    fits.ImageHDU(
                        data=repr_output.astype(out_dtype),
                        header=out_hdr,
                    )
                )

            if reproject_kwargs.get("order") in ["nearest-neighbor", 0]:
                out_hdul[0].data[~(out_hdul[0].data >= 0)] = 0

            with atomic_write_path(output_path) as tmp_out:
                out_hdul.writeto(tmp_out, overwrite=True)

        return output_path


@njit(fastmath=False, parallel=False, cache=True, boundscheck=False)
def shift_and_accumulate_2d(
    in_sci: NDArray[np.floating],
    in_wht: NDArray[np.floating],
    dx: float,
    dy: float,
    out_sci: NDArray[np.floating],
    out_wht: NDArray[np.floating],
) -> None:
    """
    Exact 2D box-overlap shift-and-add kernel with flux conservation.

    Parameters
    ----------
    in_sci : ndarray of float, shape (ny, nx)
        2D array of input science values.
    in_wht : ndarray of float, shape (ny, nx)
        2D array of input inverse variance weights.
    dx : float
        Subpixel shift along the x-axis in pixel units.
    dy : float
        Subpixel shift along the y-axis in pixel units.
    out_sci : ndarray of float, shape (out_ny, out_nx)
        The 2D output array, modified in-place with weighted science
        values.
    out_wht : ndarray of float, shape (out_ny, out_nx)
        The 2D output weight array, modified in-place with accumulated
        weights.
    """
    ny, nx = in_sci.shape
    out_ny, out_nx = out_sci.shape

    # Decompose uniform translation into integer offsets and subpixel fractions
    iy0 = int(np.floor(dy))
    fy = dy - iy0
    fy_inv = 1.0 - fy

    ix0 = int(np.floor(dx))
    fx = dx - ix0
    fx_inv = 1.0 - fx

    # Precompute the 4 bilinear overlap area fractions
    w00 = fy_inv * fx_inv
    w01 = fy_inv * fx
    w10 = fy * fx_inv
    w11 = fy * fx

    # Clip input iteration bounds to rows/columns that overlap the output frame
    y_start = max(0, -iy0 - 1)
    y_end = min(ny, out_ny - iy0)
    x_start = max(0, -ix0 - 1)
    x_end = min(nx, out_nx - ix0)

    for y in range(y_start, y_end):
        oy0 = y + iy0
        oy1 = oy0 + 1
        y0_valid = 0 <= oy0 < out_ny
        y1_valid = (fy > 0.0) and (0 <= oy1 < out_ny)

        if not (y0_valid or y1_valid):
            continue

        for x in range(x_start, x_end):
            w_in = in_wht[y, x]
            if w_in <= 0.0 or not np.isfinite(w_in):
                continue

            s_in = in_sci[y, x]
            if not np.isfinite(s_in):
                continue

            sw = s_in * w_in
            ox0 = x + ix0
            ox1 = ox0 + 1
            x0_valid = 0 <= ox0 < out_nx
            x1_valid = (fx > 0.0) and (0 <= ox1 < out_nx)

            if y0_valid:
                if x0_valid:
                    out_sci[oy0, ox0] += sw * w00
                    out_wht[oy0, ox0] += w_in * w00
                if x1_valid:
                    out_sci[oy0, ox1] += sw * w01
                    out_wht[oy0, ox1] += w_in * w01

            if y1_valid:
                if x0_valid:
                    out_sci[oy1, ox0] += sw * w10
                    out_wht[oy1, ox0] += w_in * w10
                if x1_valid:
                    out_sci[oy1, ox1] += sw * w11
                    out_wht[oy1, ox1] += w_in * w11


def _compute_corner_map(
    in_wcs: WCS,
    in_shape: tuple[int, int],
    out_wcs: WCS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Map the input pixel corners to target output pixel coordinates.

    Parameters
    ----------
    in_wcs : WCS
        Input image WCS.
    in_shape : tuple of int
        Input image shape ``(ny, nx)``.
    out_wcs : WCS
        Target output image WCS.

    Returns
    -------
    map_x : ndarray of float, shape (ny + 1, nx + 1)
        Target x-coordinates of the input pixel corners.
    map_y : ndarray of float, shape (ny + 1, nx + 1)
        Target y-coordinates of the input pixel corners.
    """

    ny, nx = in_shape

    # Create grid of integer pixel corners in 0-indexed pixel space:
    # [-0.5, ..., N-0.5]
    grid_y, grid_x = np.meshgrid(
        np.arange(ny + 1, dtype=np.float64) - 0.5,
        np.arange(nx + 1, dtype=np.float64) - 0.5,
        indexing="ij",
    )

    # Evaluate WCS only at pixel corners
    ra_corners, dec_corners = in_wcs.all_pix2world(grid_x.ravel(), grid_y.ravel(), 0)

    map_x_raw, map_y_raw = out_wcs.all_world2pix(ra_corners, dec_corners, 0)

    return (
        map_x_raw.reshape(ny + 1, nx + 1),
        map_y_raw.reshape(ny + 1, nx + 1),
    )


@njit(fastmath=False, parallel=False, cache=True, boundscheck=False)
def _reproject_subpixel_fast_numba(
    in_data: NDArray[np.floating],
    map_x: NDArray[np.float64],
    map_y: NDArray[np.float64],
    out_grid: NDArray[np.floating],
    subsample: int = 4,
    pixfrac: float = 1.0,
) -> None:
    """
    Numba kernel for bilinear subpixel reprojection with optional pixfrac.

    Parameters
    ----------
    in_data : ndarray of float, shape (ny, nx)
        2D input image array to be reprojected.
    map_x : ndarray of float, shape (ny + 1, nx + 1)
        Target x-coordinates at the pixel corners of ``in_data``.
    map_y : ndarray of float, shape (ny + 1, nx + 1)
        Target y-coordinates at the pixel corners of ``in_data``.
    out_grid : ndarray of float, shape (out_ny, out_nx)
        The 2D output grid, modified in place with the accumulated flux.
    subsample : int, optional
        Subpixel sampling factor per side, by default ``4``. Higher values
        will generally give a more accurate result, at the cost of
        increased computation time.
    pixfrac : float, optional
        Linear drop shrink factor in ``(0, 1]``, by default ``1.0``.
    """

    ny, nx = in_data.shape
    out_ny, out_nx = out_grid.shape

    inv_sub = 1.0 / subsample
    sub_flux_scale = inv_sub * inv_sub

    # Precompute 1D subpixel offsets shrunk symmetrically by pixfrac
    weights = np.empty(subsample, dtype=np.float64)
    for i in range(subsample):
        weights[i] = 0.5 + ((i + 0.5) * inv_sub - 0.5) * pixfrac

    u_start = 0.5 - 0.5 * pixfrac
    u_step = pixfrac * inv_sub

    x_hi_bound = out_nx - 0.5
    y_hi_bound = out_ny - 0.5

    for y in range(ny):
        # Load left-edge corner coordinates for column x = 0
        x00 = map_x[y, 0]
        x01 = map_x[y + 1, 0]
        y00 = map_y[y, 0]
        y01 = map_y[y + 1, 0]

        for x in range(nx):
            x10 = map_x[y, x + 1]
            x11 = map_x[y + 1, x + 1]
            y10 = map_y[y, x + 1]
            y11 = map_y[y + 1, x + 1]

            val = in_data[y, x]
            if val != 0.0 and np.isfinite(val):
                # Coarse bounding-box check across the 4 pixel corners
                min_x = min(min(x00, x10), min(x01, x11))
                max_x = max(max(x00, x10), max(x01, x11))
                min_y = min(min(y00, y10), min(y01, y11))
                max_y = max(max(y00, y10), max(y01, y11))

                if (
                    max_x >= -0.5
                    and min_x < x_hi_bound
                    and max_y >= -0.5
                    and min_y < y_hi_bound
                ):
                    sub_val = val * sub_flux_scale
                    inside_all = (
                        min_x >= -0.5
                        and max_x < x_hi_bound
                        and min_y >= -0.5
                        and max_y < y_hi_bound
                    )

                    if inside_all:
                        # Fast path: all subpixels guaranteed within output bounds
                        for sy_i in range(subsample):
                            v = weights[sy_i]
                            v_inv = 1.0 - v

                            x_left = v_inv * x00 + v * x01
                            x_right = v_inv * x10 + v * x11
                            dx_span = x_right - x_left
                            dx_step = dx_span * u_step
                            target_x = x_left + (u_start + 0.5 * u_step) * dx_span

                            y_left = v_inv * y00 + v * y01
                            y_right = v_inv * y10 + v * y11
                            dy_span = y_right - y_left
                            dy_step = dy_span * u_step
                            target_y = y_left + (u_start + 0.5 * u_step) * dy_span

                            for _ in range(subsample):
                                ox = int(np.floor(target_x + 0.5))
                                oy = int(np.floor(target_y + 0.5))
                                out_grid[oy, ox] += sub_val
                                target_x += dx_step
                                target_y += dy_step
                    else:
                        # Boundary path: check bounds per subpixel
                        for sy_i in range(subsample):
                            v = weights[sy_i]
                            v_inv = 1.0 - v

                            x_left = v_inv * x00 + v * x01
                            x_right = v_inv * x10 + v * x11
                            dx_span = x_right - x_left
                            dx_step = dx_span * u_step
                            target_x = x_left + (u_start + 0.5 * u_step) * dx_span

                            y_left = v_inv * y00 + v * y01
                            y_right = v_inv * y10 + v * y11
                            dy_span = y_right - y_left
                            dy_step = dy_span * u_step
                            target_y = y_left + (u_start + 0.5 * u_step) * dy_span

                            for _ in range(subsample):
                                ox = int(np.floor(target_x + 0.5))
                                oy = int(np.floor(target_y + 0.5))
                                if 0 <= ox < out_nx and 0 <= oy < out_ny:
                                    out_grid[oy, ox] += sub_val
                                target_x += dx_step
                                target_y += dy_step

            # Reuse right-edge corners as left-edge corners for next column
            x00 = x10
            x01 = x11
            y00 = y10
            y01 = y11


def reproject_subpixel(
    input_data: tuple[np.ndarray, WCS],
    out_wcs: WCS,
    shape_out: tuple,
    subsample: int = 4,
    pixfrac: float = 1.0,
) -> np.ndarray:
    """
    Flux-conserving reprojection via WCS mapping and subpixel oversampling.

    Parameters
    ----------
    input_data : tuple[numpy.ndarray, astropy.wcs.WCS]
        A tuple containing the 2D input image array and its corresponding
        WCS object ``(in_data, in_wcs)``.
    out_wcs : astropy.wcs.WCS
        Target image WCS frame.
    shape_out : tuple
        Target image output shape ``(ny, nx)``.
    subsample : int, optional
        Subpixel sampling factor per side (e.g. ``4`` gives 16 subpixels
        per pixel). By default ``4``.
    pixfrac : float, optional
        Linear drop shrink factor in ``(0, 1]``, by default ``1.0``.

    Returns
    -------
    numpy.ndarray
        Flux-conserved output image array.
    """

    in_data, in_wcs = input_data

    map_x, map_y = _compute_corner_map(
        in_wcs=in_wcs, in_shape=in_data.shape, out_wcs=out_wcs
    )

    out_grid = np.zeros(shape_out, dtype=np.float32)

    # Run numba function for subpixel evaluation and accumulation
    _reproject_subpixel_fast_numba(
        np.asarray(in_data, dtype=np.float32),
        map_x,
        map_y,
        out_grid,
        subsample=subsample,
        pixfrac=pixfrac,
    )

    return out_grid


def get_bounding_cutout_slice(
    out_wcs: WCS,
    out_shape: tuple,
    in_wcs: WCS,
    in_shape: tuple,
    buffer_frac: float = 0.05,
    n_samples: int = 2,
) -> tuple[slice, slice]:
    """
    Find the minimal slice (sly, slx) covering the target output frame.

    This finds the slice in the input image frame, accounting for
    WCS distortions. For extremely distorted frames, the number of samples
    should be increased, rather than relying on the corner reprojection.

    Parameters
    ----------
    out_wcs : WCS
        The target image WCS.
    out_shape : tuple
        The target image shape, in the order ``(ny_out, nx_out)``.
    in_wcs : WCS
        The original image WCS object.
    in_shape : tuple
        The shape of the original image, ``(ny_in, nx_in)``.
    buffer_frac : float, optional
        The fractional padding to add to the bounding box extent, by
        default ``0.05``.
    n_samples : int, optional
        The number of perimeter sample points per side, by default ``2``
        (i.e. only the corners are considered).

    Returns
    -------
    tuple[slice, slice]
        The ``(sly, slx)`` slices to extract from ``orig_data``.
    """
    ny_out, nx_out = out_shape
    ny_in, nx_in = in_shape

    # Sample the perimeter of the target output frame, in pixel coordinates
    x_edge = np.linspace(-0.5, nx_out - 0.5, n_samples)
    y_edge = np.linspace(-0.5, ny_out - 0.5, n_samples)

    top = np.column_stack([x_edge, np.full(n_samples, -0.5)])
    bottom = np.column_stack([x_edge, np.full(n_samples, ny_out - 0.5)])
    left = np.column_stack([np.full(n_samples, -0.5), y_edge])
    right = np.column_stack([np.full(n_samples, nx_out - 0.5), y_edge])

    perimeter_out = np.vstack([top, bottom, left, right])

    # Map the perimeter from the target pixel space -> world (RA, Dec),
    # and again from world (RA, Dec) -> input pixel space
    ra, dec = out_wcs.all_pix2world(perimeter_out[:, 0], perimeter_out[:, 1], 0)
    x_in, y_in = in_wcs.all_world2pix(ra, dec, 0)

    # Find the minimal bounding box in the input pixel space
    x_min, x_max = np.min(x_in), np.max(x_in)
    y_min, y_max = np.min(y_in), np.max(y_in)

    # Add a fractional buffer (to account for pixelation effects)
    w = x_max - x_min
    h = y_max - y_min
    buf_x = max(2, int(np.ceil(w * buffer_frac)))
    buf_y = max(2, int(np.ceil(h * buffer_frac)))

    x0 = int(np.floor(x_min)) - buf_x
    x1 = int(np.ceil(x_max)) + buf_x
    y0 = int(np.floor(y_min)) - buf_y
    y1 = int(np.ceil(y_max)) + buf_y

    # Clip the slice indices to the extent of the input image
    x0 = max(0, x0)
    x1 = min(nx_in, x1)
    y0 = max(0, y0)
    y1 = min(ny_in, y1)

    if x0 >= x1 or y0 >= y1:
        raise ValueError(
            "No spatial overlap detected between input image and reference beam footprint."
        )

    return slice(y0, y1), slice(x0, x1)


def align_direct_images(
    ref_beam: (
        BeamCutout | SpectralDataModel | tuple[WCS, tuple[int, int]] | None
    ) = None,
    info_dict: dict | None = None,
    out_dir: PathLike | None = None,
    bounding_cutout_kwargs: dict | None = None,
    overwrite: bool = False,
    reproject_method: str = "exact",
    subpixel_sampling: int = 5,
    ref_wcs: WCS | None = None,
    ref_shape: tuple[int, int] | None = None,
    n_cores: int = 1,
) -> dict:
    """
    Align a set of images to a reference astrometric frame.

    Given a nested dictionary containing both ``"sci"`` and ``"var"``
    keys pointing to image locations, this reprojects the images to a
    target WCS and shape specified via a `SpectralDataModel`, a
    `grizli.model.BeamCutout`, a ``(WCS, shape)`` tuple, or explicit
    ``ref_wcs`` and ``ref_shape`` arguments.

    Parameters
    ----------
    ref_beam : BeamCutout, SpectralDataModel, or tuple, optional
        Reference object providing target WCS and shape, either a
        `~wfss_tools.backends.base.SpectralDataModel`, a
        `grizli.model.BeamCutout`, or a ``(wcs, shape)`` tuple. Optional
        when both ``ref_wcs`` and ``ref_shape`` are supplied, by default
        ``None``.
    info_dict : dict, optional
        A nested dictionary, where each value is a dictionary containing
        ``"sci"`` and ``"var"`` keys. The values for these should point
        to the location of the original FITS images to be blotted.
    out_dir : PathLike, optional
        The location in which the realigned images will be saved. This
        will default to the current working directory.
    bounding_cutout_kwargs : dict, optional
        Keyword arguments to pass through to `get_bounding_cutout_slice`,
        by default ``None``.
    overwrite : bool, optional
        Overwrite existing images if they exist already. By default
        ``False``.
    reproject_method : str, optional
        The function to use for reprojecting the images to the target WCS.
        Must be one of ``"exact"`` (`reproject.reproject_exact`) or
        ``"subpixel"`` (`wfss_tools.imaging.reproject.reproject_subpixel`).
        By default, ``"exact"``.
    subpixel_sampling : int, optional
        The subpixel sampling factor to use for reprojection. Only used if
        ``reproject_method="subpixel"``. By default ``5``.
    ref_wcs : WCS, optional
        Explicit target `~astropy.wcs.WCS`. Must be accompanied by
        ``ref_shape``, by default ``None``.
    ref_shape : tuple of int, optional
        Explicit target ``(ny, nx)`` image shape matching ``ref_wcs``, by
        default ``None``.
    n_cores : int, optional
        Number of worker cores for exact reprojection and runtime
        thread-pool limits. ``1`` runs serially (``parallel=False``),
        values ``> 1`` pass ``parallel=n_cores`` to
        `reproject.reproject_exact`, and negative values resolve via
        `~wfss_tools.config.resolve_n_cores`. By default ``1``.

    Returns
    -------
    dict
        An updated version of ``info_dict``, now with the locations of the
        realigned images.

    Raises
    ------
    ValueError
        If ``info_dict`` is ``None``, if only one of ``ref_wcs`` and
        ``ref_shape`` is provided, or if ``reproject_method`` is invalid.
    TypeError
        If ``ref_beam`` is not a supported reference object and explicit
        ``ref_wcs`` and ``ref_shape`` are not supplied.
    """
    if info_dict is None:
        raise ValueError("`info_dict` must be supplied to `align_direct_images()`.")

    if ref_wcs is not None or ref_shape is not None:
        if ref_wcs is None or ref_shape is None:
            raise ValueError(
                "Both `ref_wcs` and `ref_shape` must be supplied together."
            )
        beam_wcs = ref_wcs
        beam_shape = tuple(int(s) for s in ref_shape)
    elif isinstance(ref_beam, tuple) and len(ref_beam) == 2:
        beam_wcs = ref_beam[0]
        beam_shape = tuple(int(s) for s in ref_beam[1])
    elif ref_beam is not None and (
        hasattr(ref_beam, "reference_wcs") and hasattr(ref_beam, "reference_shape")
    ):
        beam_wcs = ref_beam.reference_wcs
        beam_shape = tuple(int(s) for s in ref_beam.reference_shape)
    elif ref_beam is not None and hasattr(ref_beam, "direct"):
        beam_wcs = ref_beam.direct.wcs
        beam_shape = tuple(int(s) for s in ref_beam.direct.sh)
    else:
        raise TypeError(
            "Expected `ref_beam` to be a `SpectralDataModel`, `BeamCutout`, or "
            "`(wcs, shape)` tuple, or explicit `ref_wcs` and `ref_shape`."
        )

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True, parents=True)
    else:
        out_dir = Path.cwd()

    if bounding_cutout_kwargs is None:
        bounding_cutout_kwargs = {}

    new_info_dict = deepcopy(info_dict)

    beam_area = beam_wcs.proj_plane_pixel_area().value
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

    with limit_threadpools(eff_n_cores):
        for k, v in info_dict.items():
            for img_type in ["sci", "var"]:
                out_file = out_dir / Path(v[img_type]).name

                if not out_file.is_file() or overwrite:
                    with fits.open(v[img_type]) as orig_hdul:
                        orig_data = orig_hdul[0].data
                        orig_header = orig_hdul[0].header.copy()

                        if orig_data.dtype not in [np.float32, np.dtype(">f4")]:
                            orig_data = orig_data.astype(np.float32)

                        orig_wcs = WCS(orig_header, relax=True)

                        sly, slx = get_bounding_cutout_slice(
                            out_wcs=beam_wcs,
                            out_shape=beam_shape,
                            in_wcs=orig_wcs,
                            in_shape=orig_data.shape,
                            **bounding_cutout_kwargs,
                        )

                        sub_wcs = orig_wcs.slice([sly, slx])

                        blotted = reproject_fn(
                            (orig_data[sly, slx], sub_wcs),
                            beam_wcs,
                            shape_out=beam_shape,
                            **reproject_kwargs,
                        )

                        if reproject_method == "exact":
                            blotted *= beam_area / (
                                sub_wcs.proj_plane_pixel_area().value
                            )

                        # Replace non-overlapping NaN values with zero
                        blotted = np.nan_to_num(blotted, nan=0.0)

                        out_header = beam_wcs.to_header()
                        out_header["EXTEND"] = True

                        new_hdul = fits.HDUList()
                        new_hdul.append(
                            fits.PrimaryHDU(
                                data=blotted.astype(np.float32),
                                header=out_header,
                            )
                        )
                        with atomic_write_path(out_file) as tmp_out_file:
                            new_hdul.writeto(tmp_out_file, overwrite=True)

                new_info_dict[k][img_type] = str(out_file)

    return new_info_dict
