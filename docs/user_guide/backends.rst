.. _backends:

************************************************
Spectral Data Backends (``wfss_tools.backends``)
************************************************

The :mod:`wfss_tools.backends` subpackage isolates all instrument- and
extraction-format-specific code behind an abstract interface. This ensures that
Stage 3 fitting requires no knowledge of ``grizli`` or telescope-specific data
products.


Abstract Interface
==================

:mod:`wfss_tools.backends.base` defines:

- :class:`~wfss_tools.backends.base.SpectralDataModel`: Abstract base class
  managing observed data arrays (``sci``, ``ivar``, ``sivar``, ``weight``),
  forward modelling (using sparse CSC or a dense array), direct-image WCS/shape
  and segmentation metadata, quality control, post-fit 1D/2D outputs, and HDF5
  serialisation/deserialisation (with automatic backend registration via
  ``from_config`` and ``load_from_hdf5``). It also provides plugin-owned
  configuration validation (``config_cls``, ``validate_plugin_config``), batch
  resource planning (``plan_fitting_resources``), and Numba/runtime cache
  warmup hooks (``warmup_cache``).
- :class:`~wfss_tools.backends.base.LineModelData`: A frozen dataclass storing
  evaluated 1D continuum and emission-line vectors plus integrated S/N for each
  line passed to ``save_line_maps``.


Grizli Backend
==============

When the ``[grizli]`` extra is installed:

- :mod:`wfss_tools.backends.grizli` provides
  :class:`~wfss_tools.backends.grizli.GrizliBeamBackend` (registered as
  ``"grizli_multibeam"`` on the base class) and
  :class:`~wfss_tools.backends.grizli.GrizliBackendConfig` (for
  ``[backend.grizli_multibeam]``). These feature Numba-accelerated dispersion
  directly to sparse arrays, ``bad_pa_threshold`` position-angle outlier
  rejection, kernel cache warmup, and ``grizli``-compatible drizzled
  emission-line FITS and summary PNG outputs. Default ``grizli`` configuration
  constants such as ``DEFAULT_PLINE`` live here rather than in the core fitter.
- :mod:`wfss_tools.backends.grizli_utils` provides optional ``grizli`` beam
  utilities (:func:`~wfss_tools.backends.grizli_utils.cluster_beams_centres`,
  :func:`~wfss_tools.backends.grizli_utils.gen_stacked_beams`, and the
  ``MultiBeam`` :func:`~wfss_tools.backends.grizli_utils.gen_psf` wrapper).


Roman WFI Backend
=================

For Nancy Grace Roman Space Telescope Wide Field Instrument (WFI) slitless
spectroscopy (G150 grism and P127 prism):

- :mod:`wfss_tools.backends.roman` provides
  :class:`~wfss_tools.backends.roman.RomanWFIBeamBackend` (registered as
  ``"roman_wfi"`` on the base class) and
  :class:`~wfss_tools.backends.roman.RomanWFIBackendConfig` (for
  ``[backend.roman_wfi]``). It operates on raw, detector-native rectangular
  SCA cutouts and supports both a self-contained NumPy/Numba GDPS dispersion
  engine (``dispersion_engine="gdps"``) and an optional ``roman_disperser``
  JAX adapter (``dispersion_engine="roman_disperser"``), alongside
  Jacobian-projected 2D emission-line maps.
- :mod:`wfss_tools.backends.roman_utils` provides
  :class:`~wfss_tools.backends.roman_utils.RomanPointing`,
  :class:`~wfss_tools.backends.roman_utils.RomanOpticalModel`,
  :class:`~wfss_tools.backends.roman_utils.RomanSensitivity`,
  :class:`~wfss_tools.backends.roman_utils.RomanRawCutout`, L2 ASDF cutout
  extraction (:func:`~wfss_tools.backends.roman_utils.extract_cutout_from_l2`),
  ``roman-wfi-grizli`` FITS ingestion
  (:func:`~wfss_tools.backends.roman_utils.cutouts_from_roman_wfi_grizli`),
  and HDF5 archive helpers.


Reference/API
=============

- :ref:`backends-api`
