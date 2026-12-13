"""
General utility functions related to handling grism data.
"""

from __future__ import annotations

import datetime
import importlib
from collections.abc import Sequence
from copy import deepcopy
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import astropy
import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numba import njit
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from grizli.model import BeamCutout
    from grizli.multifit import MultiBeam

    from wfss_tools.grism.backends.base import SpectralDataModel

__all__ = [
    "gen_stacked_beams",
    "align_direct_images",
    "gen_psf",
]

_LAZY_GRIZLI_EXPORTS: dict[str, str] = {
    "cluster_beams_centres": "wfss_tools.grism.backends.grizli_utils",
    "gen_stacked_beams": "wfss_tools.grism.backends.grizli_utils",
}


def __getattr__(name: str) -> Any:
    """Lazily import `grizli`-dependent helper functions on demand."""
    if name in _LAZY_GRIZLI_EXPORTS:
        module = importlib.import_module(_LAZY_GRIZLI_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List public module attributes including lazy `grizli` exports."""
    return sorted(set(globals()) | set(__all__) | set(_LAZY_GRIZLI_EXPORTS))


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
        `~wfss_tools.grism.backends.base.SpectralDataModel`, a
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
        ``"subpixel"`` (`wfss_tools.grism.utils.reproject_subpixel`).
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

    match reproject_method:
        case "exact":
            from reproject import reproject_exact as reproject_fn

            reproject_kwargs = dict(
                parallel=True,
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
                        blotted *= beam_area / (sub_wcs.proj_plane_pixel_area().value)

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
                    new_hdul.writeto(out_file, overwrite=overwrite)

            new_info_dict[k][img_type] = str(out_file)

    return new_info_dict


def gen_psf(
    multibeam: MultiBeam,
    bounding_cutout_kwargs: dict | None = None,
    reproject_method: str = "exact",
    subpixel_sampling: int = 5,
) -> dict:
    """
    Generate a PSF aligned with the direct image in extracted beams.

    The PSF matches the rotation of the direct imaging using the
    ``"PA_APER"`` header keyword, and is reprojected onto the direct image
    WCS of each unique grism and filter combination.

    Parameters
    ----------
    multibeam : MultiBeam
        The grizli-extracted multiple beams object.
    bounding_cutout_kwargs : dict, optional
        Keyword arguments to pass through to `get_bounding_cutout_slice`,
        by default ``None``.
    reproject_method : str, optional
        The function to use for reprojecting the PSF to the same WCS as
        the beam. Must be one of ``"exact"`` (`reproject.reproject_exact`)
        or ``"subpixel"`` (`wfss_tools.grism.utils.reproject_subpixel`).
        By default, ``"exact"``.
    subpixel_sampling : int, optional
        The subpixel sampling factor to use for reprojection. Only used if
        ``reproject_method="subpixel"``. By default ``5``.

    Returns
    -------
    dict
        A dictionary with keys corresponding to each unique grism and filter
        combination, and values of the reprojected PSF image.
    """
    import stpsf

    if bounding_cutout_kwargs is None:
        bounding_cutout_kwargs = {}

    match reproject_method:
        case "exact":
            from reproject import reproject_exact as reproject_fn

            reproject_kwargs = dict(
                parallel=True,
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

    psf_aligned_images = {}

    for beam_cutout in multibeam.beams:
        beam_name = f"{beam_cutout.grism.pupil}-{beam_cutout.grism.filter}"
        if beam_name not in psf_aligned_images:
            header = beam_cutout.direct.header
            beam_wcs = beam_cutout.direct.wcs
            beam_shape = beam_cutout.direct.sh
            beam_area = beam_wcs.proj_plane_pixel_area().value

            inst = stpsf.instrument(header["INSTRUME"])
            inst.set_position_from_aperture_name("NIS_CEN")
            inst.filter = header["PUPIL"]
            dateobs = astropy.time.Time(header["DATE-BEG"])
            inst.load_wss_opd_by_date(
                dateobs, verbose=False, plot=False, choice="closest"
            )
            psf = inst.calc_psf(
                fov_pixels=np.nanmax(beam_wcs._naxis) * 2 + 1,
            )
            psf_data = psf["DET_DIST"].data
            if psf_data.dtype not in [np.float32, np.dtype(">f4")]:
                psf_data = psf_data.astype(np.float32)

            psf_wcs = WCS(naxis=2)
            psf_wcs.wcs.crpix = (np.asarray(psf_data.shape[::-1]) + 1) / 2
            psf_wcs.wcs.crval = [multibeam.ra, multibeam.dec]
            rotation_angle_rad = np.radians(header["PA_APER"] - 360)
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
                out_wcs=beam_wcs,
                out_shape=beam_shape,
                in_wcs=psf_wcs,
                in_shape=psf_data.shape,
                **bounding_cutout_kwargs,
            )

            sub_wcs = psf_wcs.slice([sly, slx])

            blotted = reproject_fn(
                (psf_data[sly, slx], sub_wcs),
                beam_wcs,
                shape_out=beam_shape,
                **reproject_kwargs,
            )

            if reproject_method == "exact":
                blotted *= beam_area / (sub_wcs.proj_plane_pixel_area().value)

            # Replace non-overlapping NaN values with zero
            blotted = np.nan_to_num(blotted, nan=0.0)

            psf_aligned_images[beam_name] = blotted.astype(np.float32)

    return psf_aligned_images
