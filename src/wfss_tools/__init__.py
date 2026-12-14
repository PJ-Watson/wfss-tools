"""
Spatially-resolved multi-region spectral fitting for WFSS data.

Originally developed for JWST/NIRISS with the GLASS-JWST ERS
collaboration, and generalised to support any wide-field slitless
spectroscopy dataset and spectral data backend.
"""

import warnings

# Quiet common Astropy and numerical warnings emitted during FITS/WCS handling
from astropy.io.fits.verify import VerifyWarning
from astropy.units import UnitsWarning
from astropy.wcs import FITSFixedWarning

from ._version import __version__, __version_tuple__

for w in [VerifyWarning, FITSFixedWarning, UnitsWarning, RuntimeWarning]:
    warnings.simplefilter("ignore", category=w)
