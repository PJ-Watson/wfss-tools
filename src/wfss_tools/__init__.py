"""
Spatially-resolved multi-region spectral fitting for WFSS data.

Originally developed for JWST/NIRISS with the GLASS-JWST ERS
collaboration, and generalised to support any wide-field slitless
spectroscopy dataset and spectral data backend.

The package is organised by workflow stage and responsibility:

- ``utils``: Shared instrument-agnostic helpers, miscellaneous
  utility functions, and NumPy JSON serialisation.
- ``config``: Centralised TOML configuration loading, schema validation,
  normalisation, and path/CPU core resolution.
- ``imaging``: Stage 1 image preparation - WCS reprojection, PSF matching
  and ``stpsf`` model generation, spatial/colour binning, file discovery,
  and beam/image alignment (`BeamAligner`).
- ``backends``: Modular observational spectral data backends
  (`SpectralDataModel`, `LineModelData`, and optional pipeline/instrument
  specific backends such as `wfss_tools.backends.grizli`).
- ``samplers``: Spectral template samplers (`TemplateSampler`,
  emission-line tables, and optional ``bagpipes``/``grizli`` samplers).
  These bridge Stage 2 and Stage 3.
- ``sed``: Stage 2 spatially-resolved 2D SED fitting (`SEDFitter2D`,
  `SEDFitResult`, `NullSEDFitter`, and optional `wfss_tools.sed.bagpipes`).
- ``fitting``: Stage 3 forward-modelled multi-region spectral fitting
  (`MultiRegionFit`) and NNLS solvers.
- ``workflow``: The top-level workflow coordinator (`MultiRegionManager`)
  across Stages 1–3.
"""

import warnings

# Quiet common Astropy and numerical warnings emitted during FITS/WCS handling
from astropy.io.fits.verify import VerifyWarning
from astropy.units import UnitsWarning
from astropy.wcs import FITSFixedWarning

from ._version import __version__, __version_tuple__

for w in [VerifyWarning, FITSFixedWarning, UnitsWarning, RuntimeWarning]:
    warnings.simplefilter("ignore", category=w)
