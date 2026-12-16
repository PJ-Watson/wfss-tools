"""
Stage 2 spatially-resolved 2D SED fitting backends and result interfaces.

Optional SED fitting backends such as `wfss_tools.sed.bagpipes.Bagpipes2D`
are only imported on demand, so ``bagpipes`` and future backends such as
``CIGALE`` remain optional.
"""

from wfss_tools.sed.base import (
    NullSEDFitter,
    SEDBatchPlan,
    SEDBatchPreparation,
    SEDFitResult,
    SEDFitter2D,
)

__all__ = [
    "SEDBatchPlan",
    "SEDBatchPreparation",
    "SEDFitResult",
    "SEDFitter2D",
    "NullSEDFitter",
]
