.. _sed:

***********************************
2D SED Fitting (``wfss_tools.sed``)
***********************************

One of the prerequisites for efficient multi-region WFSS fitting is obtaining
an informative prior for the spectral energy distribution (SED) in each spatial
region. Whilst flat or uniform priors can also be used (allowing for a full
exploration of the parameter space), grism forward modelling is typically
orders of magnitude more expensive than SED fitting, and so it is sensible to
place some constraints on the templates at this stage.

The :mod:`wfss_tools.sed` subpackage enables specific SED fitting
implementations, and defines the Stage 2 interface for spectral sampling (see
:ref:`samplers`).


Interfaces and Result Dataclass
===============================

:mod:`wfss_tools.sed.base` defines the minimal interface between Stage 2 and
Stage 3, alongside various hooks for batch processing:

- :class:`~wfss_tools.sed.base.SEDFitResult`: The standardised dataclass,
  containing the SED fitter name, ``binned_data_path``, optional
  catalogue/posterior paths, and any header metadata.
- :class:`~wfss_tools.sed.base.SEDBatchPlan` and
  :class:`~wfss_tools.sed.base.SEDBatchPreparation`: These dataclasses are
  returned by plugin batch hooks, to describe the resource allocation for Stage
  2 and any shared preparation artefacts (e.g. model atlases).
- :class:`~wfss_tools.sed.base.SEDFitter2D`: This is the abstract base class
  2D SED fitting. It implements plugin registration and dispatch
  (``from_config``, ``validate_plugin_config``), single-galaxy fitting and
  sampling (``fit``, ``get_sampler``, ``sampler_kwargs_from_config``), and
  optional batch orchestration hooks (``plan_batch_resources``,
  ``prepare_batch``, ``fit_batch``, ``apply_worker_core_budget``).
- :class:`~wfss_tools.sed.base.NullSEDFitter`: This is a pass-through fitter
  for prior-free empirical fitting (registered as ``"grizli_empirical"`` with
  aliases ``"none"``, ``"empirical"``, and ``"grizli"``), validating
  ``[sampler.grizli]``
  (:class:`~wfss_tools.samplers.grizli.GrizliSamplerConfig`) and forwarding
  ``region_ids`` and ``apply_IGM`` to
  :class:`~wfss_tools.samplers.grizli.GrizliTemplateSampler`.


Bagpipes 2D Fitting
===================

When the ``[bagpipes]`` extra is installed, :mod:`wfss_tools.sed.bagpipes`
provides :class:`~wfss_tools.sed.bagpipes.Bagpipes2D` (configured via
:class:`~wfss_tools.sed.bagpipes.BagpipesConfig` under ``[sed.bagpipes]``).
This class loads the Stage 1 binned photometry, resolves the bundled filter
throughput curves from ``wfss_tools/data/filter_throughputs``, fits
pixel/region SEDs with ``bagpipes-extended`` (a library to allow the use of
shared model grids when fitting large numbers of similar SEDs), and exposes
posterior draws via
:class:`~wfss_tools.samplers.bagpipes.BagpipesTemplateSampler`.

In batch mode, :class:`~wfss_tools.sed.bagpipes.Bagpipes2D` deduplicates unique
atlas parameter grids upfront in Stage 2a (``prepare_batch``), computes
RAM-aware worker counts for Stage 2a/2b (``plan_batch_resources``) with
separate ``n_cores_atlas`` and ``n_cores_fit`` budgets, and uses process-safe
locked writes and working directories.


Reference/API
=============

- :ref:`sed-api`
