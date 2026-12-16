wfss-tools Documentation
========================

``wfss-tools`` provides a modular, spatially-resolved multi-region workflow for
forward-modelling wide-field slitless spectroscopy (WFSS) observations. It was
originally developed for JWST/NIRISS within the GLASS-JWST ERS collaboration,
and has now been generalised to handle many different instruments and data
formats.

The end-to-end analysis can be described as a three-stage pipeline, relying on
both instrument-specific backends and spectral template samplers:

.. code-block:: text

    imaging  ──▶  sed  ──▶  fitting
       │           │           ▲
       ▼           ▼           │
    backends ─── samplers ─────┘
             │
          workflow

- :ref:`imaging` handles Stage 1: image preparation. This can include WCS
  reprojection, PSF model generation and matching, spatial/colour pixel
  binning, and FITS file discovery.
- :ref:`sed` implements Stage 2: spatially-resolved 2D SED fitting, handling
  the interfaces and optional backends such as ``bagpipes``.
- :ref:`fitting` executes Stage 3: forward-modelled spectral fitting, with
  non-negative least-squares (NNLS) solvers, producing self-contained HDF5 fit
  archives and emission-line maps.
- :ref:`backends` and :ref:`samplers` decouple the observational data formats
  (such as those produced by ``grizli``) and spectral template generators from
  the core fitting routines.
- :ref:`workflow` coordinates Stages 1–3 via
  :class:`~wfss_tools.workflow.MultiRegionManager`.


Installation
------------

Install the core package (``grizli``, ``bagpipes``, and ``stpsf`` optional)
from a cloned copy of the repository:

.. code-block:: bash

    python -m pip install ./wfss-tools

Optional extras can be installed individually or together:

.. code-block:: bash

    python -m pip install "./wfss-tools[grizli]"
    python -m pip install "./wfss-tools[bagpipes]"
    python -m pip install "./wfss-tools[psf]"
    python -m pip install "./wfss-tools[adaptive-binning]"
    python -m pip install "./wfss-tools[all]"

For most users, at least one of these optional dependencies will probably be
required. However, to avoid package dependency conflicts, particularly with
``grizli``, ``jwst``, or any Roman-related packages, I would advise only
installing the packages that are needed, rather than selecting ``[all]``.

Documentation
-------------

.. toctree::
   :maxdepth: 2

   user_guide/index
   reference/index
