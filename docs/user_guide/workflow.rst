.. _workflow:

***********************************************
Workflow Coordination (``wfss_tools.workflow``)
***********************************************

The :mod:`wfss_tools.workflow` module provides
:class:`~wfss_tools.workflow.MultiRegionManager` to coordinate Stage 1 image
preparation, Stage 2 2D SED fitting, and Stage 3 forward-modelled grism/WFSS
fitting from a single TOML configuration file.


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
    (:mod:`wfss_tools.imaging`).
  - ``[fitting]`` and ``[fitting.nnls]``: Stage 3 multi-region forward-modelled
    fitting and NNLS solver settings (:mod:`wfss_tools.fitting`).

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

Currently :class:`~wfss_tools.workflow.MultiRegionManager` only runs for one
object at a time, using the cores allocated via ``[resources].n_cores`` (or
per-stage overrides such as ``[fitting].n_cores`` and
``[sed.bagpipes].n_cores_atlas`` / ``[sed.bagpipes].n_cores_fit``). Although it
is thread-safe whenever ``n_cores = 1``, this is evidently not a very
efficient method of processing large datasets. TL;DR: properly parallelised
manager is a WIP.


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


Reference/API
=============

- :ref:`workflow-api`
- :ref:`config-api`
