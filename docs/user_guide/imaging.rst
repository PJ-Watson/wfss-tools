.. _imaging:

******************************************
Image Preparation (``wfss_tools.imaging``)
******************************************

The :mod:`wfss_tools.imaging` subpackage is responsible for all Stage 1
direct-image preparation functionality, before SED and spectral fitting:

- **Reprojection & Alignment** (:mod:`wfss_tools.imaging.reproject`):
  Generate North-aligned target WCS frames
  (:func:`~wfss_tools.imaging.reproject.gen_new_wcs`), pad WCS headers
  (:func:`~wfss_tools.imaging.reproject.pad_wcs`), convert ``PC`` to ``CD``
  matrices (:func:`~wfss_tools.imaging.reproject.pc_to_cd`), compute full
  variance maps (:func:`~wfss_tools.imaging.reproject.calc_full_var`), and
  reproject imaging via Numba-accelerated subpixel kernels
  (:func:`~wfss_tools.imaging.reproject.reproject_subpixel`) or ``reproject``
  wrappers (:func:`~wfss_tools.imaging.reproject.reproject_image`,
  :func:`~wfss_tools.imaging.reproject.align_direct_images`), with configurable
  ``n_cores`` and ``reproject_method`` (``"exact"`` or ``"subpixel"``).
- **PSF Modelling & Matching** (:mod:`wfss_tools.imaging.psf`):
  Generate detector-sampled PSFs for JWST instruments and Roman WFI aligned to
  a target WCS via ``stpsf`` (:func:`~wfss_tools.imaging.psf.gen_stpsf`), build
  homogenisation kernels with ``photutils`` or ``pypher``
  (:func:`~wfss_tools.imaging.psf.match_photutils`,
  :func:`~wfss_tools.imaging.psf.match_pypher`), and batch-reproject and
  convolve mosaics (:func:`~wfss_tools.imaging.psf.reproject_and_convolve`,
  supporting custom ``oversample``, ``save_unconvolved``, and
  ``reproject_image_kw`` (including ``n_cores``)).
- **Spatial & Colour Binning** (:mod:`wfss_tools.imaging.binning`):
  Construct spatial regions with fixed hexagonal bins
  (:func:`~wfss_tools.imaging.binning.hexbin`), optional hexagonal inner bins
  combined with adaptive ``powerbin`` tessellations
  (:func:`~wfss_tools.imaging.binning.constrained_adaptive`), or colour-space
  agglomeration (:func:`~wfss_tools.imaging.binning.colour_aggregate`), and
  export binned photometry and segmentation maps to multi-extension FITS via
  :func:`~wfss_tools.imaging.binning.bin_and_save` and
  :func:`~wfss_tools.imaging.binning.save_binned_data_fits` (supporting
  ``"colour"``, ``"hexbin"``, and ``"powerbin"`` schemes).
- **Stage 1 Aligner** (:mod:`wfss_tools.imaging.aligner`):
  Coordinate beam stacking (optional ``grizli``), direct-image alignment, and
  spatial binning via :class:`~wfss_tools.imaging.aligner.BeamAligner`, using
  atomic writes when saving output products.
- **File Discovery** (:mod:`wfss_tools.imaging.discovery`):
  Discover multi-band science and variance mosaics from FITS headers
  (:func:`~wfss_tools.imaging.discovery.parse_images_from_pattern` and
  :func:`~wfss_tools.imaging.discovery.find_matches`).


Reference/API
=============

- :ref:`imaging-api`
