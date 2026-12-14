"""
Stage 3 forward-modelled multi-region spectral fitting and NNLS solvers.

Included modules:

- ``multiregion``: `MultiRegionFit` class and spectrum deduplication
  utilities.
- ``nnls``: Custom Cholesky/Coordinate-Descent NNLS solvers (`CDNNLS`,
  `fnnls`, `fennls`).
"""

from wfss_tools.fitting.multiregion import (
    MultiRegionFit,
    deduplicate_region_spectra,
)

__all__ = [
    "MultiRegionFit",
    "deduplicate_region_spectra",
]
