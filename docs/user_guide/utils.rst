.. _utils:

***************************************
Shared Utilities (``wfss_tools.utils``)
***************************************

:mod:`wfss_tools.utils` collects various instrument-agnostic helpers used
across all stages of ``wfss-tools``:

- **Floating-point precision configuration**: ``float_dtype`` derived from the
  ``MULTIREGION_FLOAT_DTYPE`` environment variable (by default ``float64``).
- **Dictionary & array helpers**:
  :func:`~wfss_tools.utils.recursive_merge` for merging nested configuration
  dictionaries, and :func:`~wfss_tools.utils.seg_slice` for computing padded 2D
  bounding slices from segmentation maps.
- **FITS header parsing**: :func:`~wfss_tools.utils.parse_filter_from_header`
  for extracting filter and pupil strings across HST (``ACS``, ``WFPC2``,
  ``WFC3``), JWST (``NIRISS``, ``NIRCAM``, ``MIRI``), Roman (``WFI``), and
  generic FITS headers.
- **NumPy-aware JSON serialisation**:
  :func:`~wfss_tools.utils.dumps_numpy_json` and
  :func:`~wfss_tools.utils.loads_numpy_json` for lossless HDF5 attribute
  round-tripping of ``ndarray`` objects, scalars, ``tuple`` values, and paths.
- **Logging**: :func:`~wfss_tools.utils.log_with_offset` alongside ANSI line
  controls ``LINE_UP`` and ``LINE_CLEAR``, enabling compact terminal logging.


Reference/API
=============

- :ref:`utils-api`
