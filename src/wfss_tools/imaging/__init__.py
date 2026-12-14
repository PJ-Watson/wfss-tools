"""
Stage 1 direct-image preparation, WCS alignment, PSF matching, and binning.

Included modules:

- ``aligner``: `BeamAligner` orchestrator for Stage 1 beam stacking,
  alignment, and spatial binning.
- ``reproject``: WCS manipulation, subpixel reprojection, and direct-image
  alignment.
- ``psf``: PSF model generation (`gen_stpsf`), PSF matching, and
  convolution.
- ``binning``: Spatial (hexagonal, Voronoi/PowerBin) and colour-space pixel
  binning.
- ``discovery``: FITS image discovery and filename pattern matching.
"""

from wfss_tools.imaging.aligner import BeamAligner
from wfss_tools.imaging.binning import (
    bin_and_save,
    colour_aggregate,
    constrained_adaptive,
    hexbin,
    permute_axes_subtract,
    save_binned_data_arr,
    save_binned_data_fits,
)
from wfss_tools.imaging.discovery import find_matches, parse_images_from_pattern
from wfss_tools.imaging.psf import (
    gen_stpsf,
    match_photutils,
    match_pypher,
    reproject_and_convolve,
)
from wfss_tools.imaging.reproject import (
    align_direct_images,
    calc_full_var,
    gen_new_wcs,
    get_bounding_cutout_slice,
    pad_wcs,
    pc_to_cd,
    reproject_image,
    reproject_subpixel,
    shift_and_accumulate_2d,
)

__all__ = [
    "BeamAligner",
    "align_direct_images",
    "bin_and_save",
    "calc_full_var",
    "colour_aggregate",
    "constrained_adaptive",
    "find_matches",
    "gen_new_wcs",
    "gen_stpsf",
    "get_bounding_cutout_slice",
    "hexbin",
    "match_photutils",
    "match_pypher",
    "pad_wcs",
    "parse_images_from_pattern",
    "pc_to_cd",
    "permute_axes_subtract",
    "reproject_and_convolve",
    "reproject_image",
    "reproject_subpixel",
    "save_binned_data_arr",
    "save_binned_data_fits",
    "shift_and_accumulate_2d",
]
