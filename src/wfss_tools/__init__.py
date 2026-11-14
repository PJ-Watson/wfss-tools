"""
A complete pipeline for processing JWST/NIRISS data.

Originally developed for the GLASS-JWST ERS collaboration, and
since extended to work with any WFSS dataset.
"""

import warnings

# Quiet some of the common the grizli-induced warnings
from astropy.io.fits.verify import VerifyWarning
from astropy.units import UnitsWarning
from astropy.wcs import FITSFixedWarning

from ._version import __version__, __version_tuple__

for w in [VerifyWarning, FITSFixedWarning, UnitsWarning, RuntimeWarning]:
    warnings.simplefilter("ignore", category=w)
