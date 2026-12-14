# Installation

Clone this repository into a fresh Python 3.13 environment:

```
git clone https://github.com/PJ-Watson/wfss-tools.git
```

Install the core package using:

```
python -m pip install ./wfss-tools
```

### Optional dependencies

Optional feature extras can be installed individually or together:

```
python -m pip install "./wfss-tools[grizli]"            # grizli beam backend & beam stacking helpers
python -m pip install "./wfss-tools[bagpipes]"          # bagpipes template sampling & SED fitting
python -m pip install "./wfss-tools[psf]"               # stpsf PSF model generation
python -m pip install "./wfss-tools[adaptive-binning]"  # vorbin / powerbin spatial binning
python -m pip install "./wfss-tools[all]"               # all optional dependencies
```

If installing `[grizli]`, navigate to line 177 of `site-packages/stsci/tools/stpyfits.py`, and change the `dtype` to `int`:

```
raw_data = np.zeros(shape=dims, dtype=int) + pixval
```

### Optional, but strongly recommended:

Install [adelie](https://github.com/NDevanathan/adelie) as an alternative NNLS solver. This can provide a significant speed increase over `scipy` for higher-dimensional problems. Installation instructions can be found [here](https://github.com/JamesYang007/adelie/blob/main/docs/sphinx/user_guide/notebooks/installation.ipynb). Note that the current recommended version is a fork of the original repository, providing support for `numpy>=2` and `scipy` sparse arrays.

## FAQ

### Why can't I use older versions of Python?

You can, but I can't guarantee the package dependencies will resolve properly. If you manage to make it work, let me know and I'll update the installation instructions.

### Can I install this in an existing environment?

Probably, especially for the core package without the `[grizli]` extra. If you install `[grizli]`, you may find that some existing packages have been reinstalled (almost certainly `grizli`, `drizzlepac`, and `photutils`).

### Why do I need to modify `stsci.tools`?

In Numpy 2.0, type promotion in this manner throws an exception when using `stsci.tools` (`[grizli]` extra). Until I (or someone else) checks that it isn't `grizli` or `drizzlepac` at fault here, this is the quickest solution.
