# wfss-tools
[![Documentation Status](https://readthedocs.org/projects/wfss-tools/badge/?version=latest)](https://wfss-tools.readthedocs.io/en/latest/?badge=latest)

`wfss-tools` provides a modular, spatially-resolved multi-region workflow for forward-modelling wide-field slitless spectroscopy (WFSS) observations. It was originally developed for JWST/NIRISS within the GLASS-JWST ERS collaboration, and has now been generalised to handle different instruments and data formats.

The end-to-end analysis is structured as a three-stage pipeline, decoupled from instrument-specific data backends and spectral template samplers:

```text
imaging  ──▶  sed  ──▶  fitting
   │           │           ▲
   ▼           ▼           │
backends ─── samplers ─────┘
         │
      workflow
```

- `imaging` — Stage 1: WCS reprojection, PSF model generation and matching, spatial/colour pixel binning, and FITS file discovery.
- `sed` — Stage 2: Spatially-resolved 2D SED fitting interfaces and optional backends such as `bagpipes`.
- `fitting` — Stage 3: Forward-modelled multi-region spectral fitting with non-negative least-squares (NNLS) solvers, producing self-contained HDF5 fit archives and emission-line maps.
- `backends` & `samplers` — Abstract interfaces and plugins (including `grizli` and `bagpipes`). These isolate observational formats and spectral template generators from the core fitter.
- `workflow` — Single-object (`MultiRegionManager`) and parallel batch (`BatchMultiRegionManager`) managers, which coordinate running stages 1-3.

## Installation

Clone this repository into a fresh Python (`>=3.13`) environment:

```bash
git clone https://github.com/PJ-Watson/wfss-tools.git
```

Install the core package using:

```bash
python -m pip install ./wfss-tools
```

### Optional dependencies

Optional feature extras can be installed individually or together:

```bash
python -m pip install "./wfss-tools[grizli]"            # grizli beam backend & beam stacking helpers
python -m pip install "./wfss-tools[bagpipes]"          # bagpipes template sampling & SED fitting
python -m pip install "./wfss-tools[psf]"               # stpsf PSF model generation
python -m pip install "./wfss-tools[adaptive-binning]"  # powerbin spatial binning
python -m pip install "./wfss-tools[all]"               # all optional dependencies
```

To avoid dependency conflicts (particularly with `grizli`, `jwst`, or Roman-related packages) I would advise only installing the extras needed for your workflow rather than `[all]`.

### Optional, but strongly recommended

Install [adelie](https://github.com/NDevanathan/adelie) as an alternative NNLS solver. This can provide a significant speed increase over `scipy` for higher-dimensional problems. Installation instructions can be found [here](https://github.com/JamesYang007/adelie/blob/main/docs/sphinx/user_guide/notebooks/installation.ipynb). Note that the current recommended version is a fork of the original repository, providing support for `numpy>=2` and `scipy` sparse arrays.

## Quickstart

Construct a TOML file to describe the desired workflow (see [examples/example_config.toml](examples/example_config.toml) for a full annotated reference) and run all stages for a single object via `MultiRegionManager`:

```python
from wfss_tools.workflow import MultiRegionManager

manager = MultiRegionManager(
    config_path="config.toml",
    obj_id=2938,
    obj_z=1.8873,
)
fit_hdf5 = manager.run_all()
```

For large galaxy samples, `BatchMultiRegionManager` is recommended instead. This coordinates RAM-aware, parallel execution across Stage 1 (`imaging`), Stage 2 (`sed_prepare` / `sed_fit`), and Stage 3 (`fitting`), and should make optimum use of all available computing resources.

## Documentation & Examples

- **Documentation:** The complete documentation can be found on [https://wfss-tools.readthedocs.io/](https://wfss-tools.readthedocs.io/en/latest/index.html). The source files live in [docs/](docs/) and can be built locally with `sphinx-build -b html docs docs/_build/html` (installing the documentation dependencies via `python -m pip install --group docs`).
- **Worked Examples:** Three executed Jupyter notebooks in [examples/notebooks/](examples/notebooks/) walk through each stage using the bundled GLASS-JWST Abell 2744 ID 3070 dataset (`examples/data/glass-a2744_03070/`):
  1. [01_stage1_imaging_and_binning.ipynb](examples/notebooks/01_stage1_imaging_and_binning.ipynb) — Stage 1 direct-image alignment and spatial binning
  2. [02_stage2_sed_fitting.ipynb](examples/notebooks/02_stage2_sed_fitting.ipynb) — Stage 2 2D SED fitting and template sampling
  3. [03_stage3_multiregion_fitting_and_workflow.ipynb](examples/notebooks/03_stage3_multiregion_fitting_and_workflow.ipynb) — Stage 3 multi-region fitting, HDF5 outputs, and `MultiRegionManager` / `BatchMultiRegionManager`

## FAQ

### Why can't I use older versions of Python?

You can, but I can't guarantee the package dependencies will resolve properly. If you manage to make it work, let me know and I'll update the installation instructions.

### Can I install this in an existing environment?

Probably, especially for the core package without the `[grizli]` extra. If you install `[grizli]`, you may find that some existing packages have been reinstalled (almost certainly `grizli`, `drizzlepac`, and `photutils`).

## Citation

If you make use of `wfss-tools` in a publication, please cite the original article describing the package (at that time named `niriss-tools`):

[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.1051/0004-6361/202661386&color=blue)](https://doi.org/10.1051/0004-6361/202661386)

Depending on which backends are used, I would recommend also citing the relevant publications for those dependencies (e.g. `grizli`, `bagpipes`).

## Licence

`wfss-tools` is distributed under the GNU General Public License v3.0 (GPLv3). See [LICENCE](LICENCE) for details.
