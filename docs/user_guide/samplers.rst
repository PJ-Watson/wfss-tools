.. _samplers:

*******************************************
Template Samplers (``wfss_tools.samplers``)
*******************************************

The :mod:`wfss_tools.samplers` subpackage is responsible for generating
continuum and isolated emission-line model spectra on a target wavelength grid
for each spatial bin, acting as the bridge between the Stage 2 SED priors and
Stage 3 spectral fitting.


Base Class and HDF5 Registry
============================

:mod:`wfss_tools.samplers.base` defines the abstract base class
:class:`~wfss_tools.samplers.base.TemplateSampler`, which manages
multiprocessing worker pools (via ``initialise_process_pool`` with optional
``initializer`` / ``initargs`` on ``"forkserver"`` or ``"spawn"`` contexts,
cleaned up via ``close()`` and context management), template spectrum
evaluation, emission-line isolation, and HDF5 serialisation. Subclasses
automatically register under ``TemplateSampler._registry`` and are lazily
resolved and reconstructed via
:meth:`~wfss_tools.samplers.base.TemplateSampler.load_from_hdf5`.


Specific Samplers and Line Tables
=================================

- :mod:`wfss_tools.samplers.bagpipes` (requires the ``[bagpipes]`` optional
  extra): Defines
  :class:`~wfss_tools.samplers.bagpipes.BagpipesTemplateSampler` and
  :class:`~wfss_tools.samplers.bagpipes.BagpipesSamplerConfig` (for
  ``[sampler.bagpipes]``). This draws from per-region ``bagpipes`` posterior
  files, and supports optionally overriding or stripping the spectral
  resolution ``r_curve`` if present in the ``fit_instructions`` dictionary.
- :mod:`wfss_tools.samplers.grizli`: This defines
  :class:`~wfss_tools.samplers.grizli.GrizliTemplateSampler` and
  :class:`~wfss_tools.samplers.grizli.GrizliSamplerConfig` (for
  ``[sampler.grizli]``, controlling ``apply_igm``) for prior-free empirical
  ``grizli`` template fitting keyed by ``posterior_ids`` (requiring the
  ``[grizli]`` optional extra to be installed when running from raw inputs, and
  supporting standalone HDF5 reconstruction).
- :mod:`wfss_tools.samplers.agn`: Defines the backend-agnostic composite
  wrapper :class:`~wfss_tools.samplers.agn.AGNTemplateSampler`, its
  configuration schema :class:`~wfss_tools.samplers.agn.AGNSamplerConfig`
  (for ``[sampler.agn]``), and a function for selecting nuclear regions
  :func:`~wfss_tools.samplers.agn.select_nuclear_regions`. The class wraps any
  :class:`~wfss_tools.samplers.base.TemplateSampler` (such as
  :class:`~wfss_tools.samplers.bagpipes.BagpipesTemplateSampler`,
  :class:`~wfss_tools.samplers.grizli.GrizliTemplateSampler`, or custom SED
  samplers) and appends deterministic power-law continuum and
  multi-width broad-line Gaussian templates on selected nuclear spatial bins.
- :mod:`wfss_tools.samplers.lines`: Defines the canonical, backend-agnostic
  ``wfss-tools`` emission-line registry
  (:class:`~wfss_tools.samplers.lines.LineSpec`, ``CANONICAL_ATOMIC_LINES``,
  ``CANONICAL_BLENDS``, ``CANONICAL_LINES``, ``DEFAULT_USE_LINES``) and a
  function to resolve common aliases
  (:func:`~wfss_tools.samplers.lines.resolve_line`). The canonical line names
  are compact ``grizli``-style identifiers, safe for FITS headers (e.g.
  ``"Ha"``, ``"Ha+NII"``, ``"OIII-5007"``, ``"HeI-10830"``, ``"Ha_broad"``),
  paired with rest-frame vacuum wavelengths in Angstroms. Each
  :class:`~wfss_tools.samplers.base.TemplateSampler` translates these canonical
  names into its native line names internally (e.g. ``CLOUDY`` line names for
  :class:`~wfss_tools.samplers.bagpipes.BagpipesTemplateSampler`).


Reference/API
=============

- :ref:`samplers-api`
