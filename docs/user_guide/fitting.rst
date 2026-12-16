.. _fitting:

*********************************************
Multi-Region Fitting (``wfss_tools.fitting``)
*********************************************

The :mod:`wfss_tools.fitting` subpackage is responsible for Stage 3,
forward-modelling spectral templates and finding the best-fit combination
across all spatial bins simultaneously.


Multi-Region Solver
===================

:class:`~wfss_tools.fitting.multiregion.MultiRegionFit` combines:

- a :class:`~wfss_tools.backends.base.SpectralDataModel` handling observed
  data, forward-modelling templates, and any post-processing; and
- a :class:`~wfss_tools.samplers.base.TemplateSampler` generating template
  spectra (and optional isolated emission-line spectra) per spatial bin.

Via :meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.fit_at_z`, this
builds weighted design matrices (supporting both sparse CSC and dense paths),
and computes the weighted best-fit coefficients and covariance uncertainties.
It does this across multiple iterations with checkpoint/resume support
(``checkpoint_interval``, ``overwrite``), drawing a random set of template
spectra on each iteration, and optionally recomputing the best-fit model with
a smaller tolerance. A helper function
:func:`~wfss_tools.fitting.multiregion.deduplicate_region_spectra` removes
duplicate template draws within each region on a given iteration.

When the best-fit model is found, this atomically writes a self-contained HDF5
archive
(:meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.save_fit` /
:meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.load_fit`) alongside
optional 2D stacked spectra
(:meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.gen_stacked_spectra`)
and emission-line maps
(:meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.gen_line_maps`).


NNLS Solvers
============

:mod:`wfss_tools.fitting.nnls` implements internal sparse/dense non-negative
least-squares solver wrappers supporting ``adelie`` (optional high-speed
coordinate descent, bounded by ``[fitting.nnls].threads``) and ``scipy``, plus
active-set Gram-matrix Numba coordinate-descent polishing configured via
:class:`~wfss_tools.config.NNLSConfig`.


Reference/API
=============

- :ref:`fitting-api`
