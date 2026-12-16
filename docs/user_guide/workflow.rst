.. _workflow:

***********************************************
Workflow Coordination (``wfss_tools.workflow``)
***********************************************

The :mod:`wfss_tools.workflow` module provides
:class:`~wfss_tools.workflow.MultiRegionManager` to coordinate Stage 1 image
preparation, Stage 2 2D SED fitting, and Stage 3 forward-modelled grism/WFSS
fitting for a single object, alongside
:class:`~wfss_tools.workflow.BatchMultiRegionManager` for running staged
parallel batches across many galaxies from a single TOML configuration file.


Running the Full Pipeline
=========================

The simplest way of performing a fit is to write a TOML configuration file (see
``examples/example_config.toml`` for a full annotated reference, or
``examples/data/glass-a2744_03070/config_03070.toml`` for the worked GLASS ID
3070 example). This can then be passed along with the object ID and
redshift to :class:`~wfss_tools.workflow.MultiRegionManager`, calling
:meth:`~wfss_tools.workflow.MultiRegionManager.run_all`:

.. code-block:: python

    from wfss_tools.workflow import MultiRegionManager

    manager = MultiRegionManager(
        config_path="config.toml",
        obj_id=2938,
        obj_z=1.8873,
    )
    fit_hdf5 = manager.run_all()

Individual stages can also be run independently via
:meth:`~wfss_tools.workflow.MultiRegionManager.run_alignment`,
:meth:`~wfss_tools.workflow.MultiRegionManager.run_sed_fit`, and
:meth:`~wfss_tools.workflow.MultiRegionManager.run_grism_fit`.
They probably still need to be run sequentially, but this can be useful if the
per-process memory usage is vastly different between stages.


Configuration Layout
====================

Configuration files are validated and resolved by
:func:`~wfss_tools.config.load_config` into a two-layer
:class:`~wfss_tools.config.WFSSConfig` dataclass:

- **Core workflow tables** (validated directly by :mod:`wfss_tools.config`):

  - ``[workflow]``: Shared metadata and the base pseudorandom number generator
    (PRNG) seed (``title``, ``field_name``, ``seed``).
  - ``[paths]``: All cross-stage input/output paths (``root_dir``, ``out_dir``,
    ``extractions_dir``, ``info_dict``, ``binned_data_dir``,
    ``multiregion_dir``, ``temp_dir``).
  - ``[resources]``: The global computing budget (``n_cores``, ``max_workers``).
    By default this is inherited by individual stages, but can be overridden.
  - ``[imaging]``: Stage 1 direct-image reprojection and spatial binning
    (:mod:`wfss_tools.imaging`), with optional per-stage ``n_cores`` and
    ``n_workers`` overrides.
  - ``[fitting]`` and ``[fitting.nnls]``: Stage 3 multi-region forward-modelled
    fitting and NNLS solver settings (:mod:`wfss_tools.fitting`), including
    optional ``n_cores`` and ``n_workers`` overrides.

- **Plugin tables with namespaced subtables** (each plugin has its own
  :class:`~wfss_tools.config.ConfigSection` dataclass, and performs validation
  itself):

  - ``[backend]`` and ``[backend.<type>]``: Observational data backend
    selection and plugin options (e.g. ``[backend.grizli_multibeam]`` for
    :class:`~wfss_tools.backends.grizli.GrizliBackendConfig`).
  - ``[sed]`` and ``[sed.<method>]``: Stage 2 SED fitting selection and plugin
    options (e.g. ``[sed.bagpipes]`` for
    :class:`~wfss_tools.sed.bagpipes.BagpipesConfig`).
  - ``[sampler]`` and ``[sampler.<type>]``: Template synthesis settings and
    plugin options (e.g. ``[sampler.bagpipes]`` for
    :class:`~wfss_tools.samplers.bagpipes.BagpipesSamplerConfig` and
    ``[sampler.grizli]`` for
    :class:`~wfss_tools.samplers.grizli.GrizliSamplerConfig`).


Running in Parallel
===================

For single objects, :class:`~wfss_tools.workflow.MultiRegionManager` runs Stages
1–3 sequentially using the cores allocated via ``[resources].n_cores`` (or
per-stage overrides such as ``[fitting].n_cores`` and
``[sed.bagpipes].n_cores_atlas`` / ``[sed.bagpipes].n_cores_fit``). When
processing many galaxies together,
:class:`~wfss_tools.workflow.BatchMultiRegionManager` should be used instead,
providing parallel execution across the sample:

1. **Stage 1 (``imaging``)** via
   :meth:`~wfss_tools.workflow.BatchMultiRegionManager.run_alignment`:
   I/O-bounded alignment and spatial binning in a galaxy worker pool.
2. **Stage 2a (``sed_prepare``)** via
   :meth:`~wfss_tools.workflow.BatchMultiRegionManager.prepare_sed_inputs`:
   Optional plugin-defined sequential preparation (for example, building unique
   shared :mod:`bagpipes` model atlases once across all galaxies sharing a
   grid) before parallel fitting begins.
3. **Stage 2b (``sed_fit``)** via
   :meth:`~wfss_tools.workflow.BatchMultiRegionManager.run_sed_fits`:
   Plugin-planned SED fitting. This can use either parallel per-galaxy workers
   (as currently implemented for :mod:`bagpipes`), or a joint batched
   implementation (as expected for codes like CIGALE).
4. **Stage 3 (``fitting``)** via
   :meth:`~wfss_tools.workflow.BatchMultiRegionManager.run_grism_fits`:
   Parallel multi-region grism fitting, where the backend handles the resource
   planning and any cache warmup.

The full batch pipeline can be run end-to-end with
:meth:`~wfss_tools.workflow.BatchMultiRegionManager.run_all`:

.. code-block:: python

    from wfss_tools.workflow import BatchMultiRegionManager

    batch = BatchMultiRegionManager(
        config_path="config.toml",
        targets={2938: 1.8873, 3070: 1.34606},
    )
    fitting_alloc = batch.plan_resources("fitting")
    results = batch.run_all()
    summary = batch.summary_table()

``targets`` can be supplied as a ``{obj_id: obj_z}`` mapping, a sequence of
``(obj_id, obj_z)`` pairs, dictionaries, or
:class:`~wfss_tools.workflow.GalaxyTarget` instances, an Astropy
:class:`~astropy.table.Table` (with columns ``obj_id`` and ``obj_z``), or bare
object IDs paired with ``redshifts=...``.
Some of the key execution details include:

- **Resource planning and scheduling**:
  :meth:`~wfss_tools.workflow.BatchMultiRegionManager.plan_resources` computes
  a RAM-aware :class:`~wfss_tools.workflow.StageAllocation` for each stage via
  the configured SED and backend plugin hooks. Work items are ordered by
  descending ``n_regions`` (longest-processing-time first, or LPT) so large
  galaxies start first, avoiding poor resource utilisation towards the end of
  the target list.
- **Process safety and thread pinning**: Shared Numba kernels and backend
  caches are warmed before launching workers with a ``"forkserver"`` or
  ``"spawn"`` multiprocessing context, and BLAS/OpenMP threadpools are pinned
  inside each worker according to the stage allocation.
- **Logging and failure isolation**: By default (``log_to_file=True``), each
  galaxy writes the terminal output to its own per-object log file. With
  ``fail_fast=False`` (the default), failures in one galaxy are isolated,
  recorded in :class:`~wfss_tools.workflow.GalaxyRunResult`, and excluded from
  later stages rather than aborting the entire run.


Selecting SED and Data Backends
===============================

- ``config.sed.method`` (``[sed].method``) selects the Stage 2 SED fitter via
  :meth:`~wfss_tools.sed.base.SEDFitter2D.from_config`
  (``"bagpipes"`` by default, or ``"none"`` / ``"empirical"`` / ``"grizli"``
  for prior-free fitting with :class:`~wfss_tools.sed.base.NullSEDFitter`, or
  any registered :class:`~wfss_tools.sed.base.SEDFitter2D` subclass).
- ``config.backend.type`` (``[backend].type``) selects the observational
  :class:`~wfss_tools.backends.base.SpectralDataModel` backend via
  :meth:`~wfss_tools.backends.base.SpectralDataModel.from_config`
  (``"grizli_multibeam"`` by default).
- Supplying ``sed_fitter=...`` or ``data_model=...`` to
  :class:`~wfss_tools.workflow.MultiRegionManager` can override any
  :class:`~wfss_tools.sed.base.SEDFitter2D` or
  :class:`~wfss_tools.backends.base.SpectralDataModel` specified in the
  configuration file.
- :class:`~wfss_tools.workflow.BatchMultiRegionManager` validates both plugin
  subtables upfront and delegates stage resource planning, Stage 2a
  preparation, and Numba cache warmup through the resolved plugin classes.


Reference/API
=============

- :ref:`workflow-api`
- :ref:`config-api`
