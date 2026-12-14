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
``examples/data/glass-a2744_03070/config_03070.toml`` for an example config
with annotations). This can then be passed along with the object ID and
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


Running in Parallel
===================

Currently :class:`~wfss_tools.workflow.MultiRegionManager` only runs for one
object at a time, using all the cores allocated to it (see ``cpu_count`` for
:meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.fit_at_z`). Although it
is thread-safe whenever ``cpu_count = 1``, this is evidently not a very
efficient method of processing large datasets. TL;DR: properly parallelised
manager is a WIP.


Selecting SED and Data Backends
===============================

- ``config["sed"]["method"]`` selects the Stage 2 SED fitter
  (``"bagpipes"`` by default currently, or ``"none"`` / ``"empirical"`` /
  ``"grizli"`` for prior-free fitting with
  :class:`~wfss_tools.sed.base.NullSEDFitter`).
- Supplying ``sed_fitter=...`` or ``data_model=...`` to
  :class:`~wfss_tools.workflow.MultiRegionManager` can override any
  :class:`~wfss_tools.sed.base.SEDFitter2D` or
  :class:`~wfss_tools.backends.base.SpectralDataModel` specified in the
  configuration file.


Reference/API
=============

- :ref:`workflow-api`
