.. _getting-started:

***************
Getting Started
***************

Installation
============

The core ``wfss-tools`` package only depends on standard scientific and
astronomical packages, and can be installed from a cloned repository (PyPI
release TBD, the ``refactor`` branch needs to be merged first) as:

.. code-block:: bash

    python -m pip install ./wfss-tools

All instrument-specific and modelling dependencies are grouped into optional
extras in ``pyproject.toml``:

- ``[grizli]``: Installs ``grizli[jwst]``, ``drizzlepac``, and
  ``scikit-learn`` for :mod:`wfss_tools.backends.grizli`,
  :mod:`wfss_tools.backends.grizli_utils`, and ``grizli`` beam stacking
  functions.
- ``[bagpipes]``: Installs ``bagpipes`` and ``bagpipes-extended`` for Stage 2
  2D SED fitting (:mod:`wfss_tools.sed.bagpipes`) and posterior template
  sampling (:mod:`wfss_tools.samplers.bagpipes`).
- ``[psf]``: Installs ``stpsf`` for simulated JWST and Roman WFI PSF
  generation via :func:`~wfss_tools.imaging.psf.gen_stpsf`.
- ``[adaptive-binning]``: Installs ``vorbin`` and ``powerbin`` for Voronoi /
  adaptive spatial binning in :mod:`wfss_tools.imaging.binning`. As ``vorbin``
  is now deprecated, this may change in future.
- ``[all]``: Installs all of the above extras together.

For large multi-region NNLS problems, installing ``adelie`` is strongly
recommended alongside the default ``scipy`` fallback, and can provide a
significant increase in speed. The installation instructions for ``adelie`` can
be found `here <https://github.com/JamesYang007/adelie/blob/main/docs/sphinx/\
user_guide/notebooks/installation.ipynb>`__. Note that the current recommended
repository is the fork found at
`NDevanathan/adelie <https://github.com/NDevanathan/adelie>`__, which provides
support for ``numpy>=2.0`` and ``scipy`` sparse arrays.


Workflow Architecture
=====================

``wfss-tools`` separates a multi-region spectral fit into three distinct
stages, with several standardised dataclasses serving as interfaces between
each of them:

1. **Stage 1 -- Image Preparation** (:ref:`imaging`): This stage encompasses all
   direct image preparation, which can include creating cutouts from large
   mosaics, reprojecting these to the target reference WCS, PSF matching, and
   spatial binning into ``*binned_data.fits`` products.
2. **Stage 2 -- 2D SED Fitting** (:ref:`sed`): This fits the broadband
   photometry in each spatial bin (using
   :class:`~wfss_tools.sed.bagpipes.Bagpipes2D`,
   :class:`~wfss_tools.sed.base.NullSEDFitter`, or a custom
   :class:`~wfss_tools.sed.base.SEDFitter2D` subclass) and produces a
   :class:`~wfss_tools.sed.base.SEDFitResult`.
3. **Stage 3 -- Forward-Modelled Spectral Fitting** (:ref:`fitting`): In the
   final stage, prior templates are drawn via a
   :class:`~wfss_tools.samplers.base.TemplateSampler` (:ref:`samplers`), and
   dispersed/forward-modelled through an observational
   :class:`~wfss_tools.backends.base.SpectralDataModel` (:ref:`backends`). This
   finds the best-fit non-negative template coefficients across all regions
   simultaneously, and produces a self-contained HDF5 archive, as well as any
   emission-line maps (optional).


Floating-Point Precision
========================

The floating-point precision used across template arrays, forward-modelled
arrays, and NNLS solvers defaults to ``float64`` (``"f8"``). If memory
requirements limit the analysis (e.g. a very extended galaxy with a huge number
of distinct regions), this can be overridden via the
``MULTIREGION_FLOAT_DTYPE`` environment variable before importing
``wfss_tools`` (exposed as :data:`~wfss_tools.utils.float_dtype`):

.. code-block:: bash

    export MULTIREGION_FLOAT_DTYPE=f4
