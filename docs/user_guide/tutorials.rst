.. _tutorials:

*********************************
Example Notebooks (GLASS ID 3070)
*********************************

Three worked Jupyter notebooks under ``examples/notebooks/`` demonstrate every
stage of a multi-region fit using galaxy **ID 3070** in **GLASS-JWST Abell
2744** (``z = 1.34606``), showing both standalone component calls and the
high-level wrappers driven by a TOML configuration file.

Bundled Example Dataset & Scope
===============================

Because full-field multi-band mosaics and unstacked per-exposure ``grizli``
beam extractions are too large to include in the git repository, the bundled
example dataset in ``examples/data/glass-a2744_03070/`` (~2.7 MB total) begins
from:

- ``binned_data/03070/conv_*_{sci,var}.fits``: ``66 x 66`` pixel PSF-matched
  photometric cutouts across 11 HST/ACS and JWST/NIRCam bands
  (``F435W``–``F200W``);
- ``binned_data/glass-a2744_03070.beams.fits``: 6 pre-stacked JWST/NIRISS
  grism beams (``F115W``, ``F150W``, and ``F200W`` in ``GR150R`` and
  ``GR150C``);
- ``photometry_info.yaml``: Portable imaging metadata table; and
- ``config_03070.toml``: Reference TOML configuration file.

The upstream mosaic discovery (:mod:`wfss_tools.imaging.discovery`),
full-mosaic reprojection and PSF homogenisation
(:mod:`wfss_tools.imaging.psf`), and raw grism beam stacking
(:mod:`wfss_tools.backends.grizli_utils`) steps that produce these inputs are
documented and illustrated in Notebook 01.

Note: these first steps may be included in the example at some later point,
when I'm near the hard drive containing the original mosaics.


Notebook Overview
=================

1. ``examples/notebooks/01_stage1_imaging_and_binning.ipynb`` — **Stage 1**:
   Inspects the 11-band cutouts and stacked beams, aligns cutouts with
   :func:`~wfss_tools.imaging.reproject.align_direct_images`, performs colour
   binning with :func:`~wfss_tools.imaging.binning.bin_and_save`, and runs
   :class:`~wfss_tools.imaging.aligner.BeamAligner`.
2. ``examples/notebooks/02_stage2_sed_fitting.ipynb`` — **Stage 2**:
   Fits spatially-resolved broadband SEDs with
   :class:`~wfss_tools.sed.bagpipes.Bagpipes2D`, visualises 2D stellar mass,
   dust attenuation, and SFR maps, generates templates via
   :class:`~wfss_tools.samplers.bagpipes.BagpipesTemplateSampler`, and
   summarises :class:`~wfss_tools.sed.base.NullSEDFitter`.
3. ``examples/notebooks/03_stage3_multiregion_fitting_and_workflow.ipynb`` —
   **Stage 3 & End-to-End Workflow**: Runs
   :class:`~wfss_tools.fitting.multiregion.MultiRegionFit` with
   :class:`~wfss_tools.backends.grizli.GrizliBeamBackend`, inspects
   convergence, 1D/2D spectra, and drizzled emission-line maps, reloads the
   self-contained HDF5 archive via
   :meth:`~wfss_tools.fitting.multiregion.MultiRegionFit.load_fit` to
   re-drizzle at ``0.04`` arcsec/pixel, and orchestrates the complete workflow
   via :class:`~wfss_tools.workflow.MultiRegionManager` and
   :class:`~wfss_tools.workflow.BatchMultiRegionManager`.

Running the Notebooks Locally
=============================

Install ``wfss-tools`` with the optional extras needed for the full NIRISS +
``bagpipes`` workflow (``grizli``, ``bagpipes``, and Jupyter), then launch
JupyterLab from the repository root:

.. code-block:: bash

    python -m pip install -e "./[grizli,bagpipes]"
    jupyter lab examples/notebooks/

Each notebook writes working intermediates into a gitignored scratch folder
(``examples/notebooks/_work_03070/``) so the bundled dataset remains
unmodified. If you wish to render notebooks directly inside Sphinx HTML builds,
install ``myst-nb`` or ``nbsphinx`` and enable the corresponding extension in
``docs/conf.py``.
