"""
Stage 3 forward-modelled multi-region spectral fitting and NNLS solvers.

Included modules:

- ``multiregion``: `MultiRegionFit` class and spectrum deduplication
  utilities.
- ``nnls``: Sparse/dense NNLS solver wrappers (`adelie` / `scipy`) and
  active-set Gram-matrix coordinate-descent polishing.
"""

from wfss_tools.fitting.multiregion import (
    MultiRegionFit,
    deduplicate_region_spectra,
)

__all__ = [
    "MultiRegionFit",
    "deduplicate_region_spectra",
]
