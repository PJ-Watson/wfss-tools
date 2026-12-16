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
- **Concurrency, RAM & runtime setup**:
  :func:`~wfss_tools.utils.limit_threadpools` and
  :func:`~wfss_tools.utils.pin_worker_threads` (governing the thread environment
  variables in ``THREAD_ENV_VARS``),
  :func:`~wfss_tools.utils.configure_headless_matplotlib`,
  :func:`~wfss_tools.utils.configure_worker_environment`,
  :func:`~wfss_tools.utils.get_mp_context`,
  :func:`~wfss_tools.utils.available_ram_bytes`, and
  :func:`~wfss_tools.utils.warmup_numba_cache`.
- **Atomic file I/O & locking**:
  :func:`~wfss_tools.utils.atomic_write_path`,
  :func:`~wfss_tools.utils.atomic_copy`, and
  :func:`~wfss_tools.utils.file_lock` for safe multi-process file updates.
- **Plugin registry helper**: :func:`~wfss_tools.utils.resolve_plugin_class`
  for registry lookup with lazy optional-dependency imports.
- **Logging & progress control**: :func:`~wfss_tools.utils.log_with_offset`,
  :func:`~wfss_tools.utils.object_log_path`,
  :func:`~wfss_tools.utils.redirect_object_logs`, and
  :func:`~wfss_tools.utils.tqdm_disabled`, alongside ANSI line controls
  ``LINE_UP`` and ``LINE_CLEAR``.


Reference/API
=============

- :ref:`utils-api`
