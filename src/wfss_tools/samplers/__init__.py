"""
Spectral template samplers bridging Stage 2 SED fitting and Stage 3 fitting.

Optional concrete samplers (`wfss_tools.samplers.bagpipes` and
`wfss_tools.samplers.grizli`) are loaded on demand via
``TemplateSampler.from_hdf5`` so optional dependencies remain decoupled.
"""

from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.lines import CLOUDY_LINE_MAP, check_coverage

__all__ = [
    "CLOUDY_LINE_MAP",
    "TemplateSampler",
    "check_coverage",
]
