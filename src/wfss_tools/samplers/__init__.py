"""
Spectral template samplers bridging Stage 2 SED fitting and Stage 3 fitting.

Optional concrete samplers (`wfss_tools.samplers.bagpipes` and
`wfss_tools.samplers.grizli`) are loaded on demand via
``TemplateSampler.from_hdf5`` so optional dependencies remain decoupled.
"""

from wfss_tools.samplers.agn import (
    AGN_BROAD_LINE_WAVES,
    AGNSamplerConfig,
    AGNTemplateSampler,
    select_nuclear_regions,
)
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.lines import (
    CANONICAL_ATOMIC_LINES,
    CANONICAL_BLENDS,
    CANONICAL_LINES,
    CLOUDY_LINE_MAP,
    DEFAULT_USE_LINES,
    LineSpec,
    parse_line_request,
    resolve_line,
)

__all__ = [
    "AGN_BROAD_LINE_WAVES",
    "AGNSamplerConfig",
    "AGNTemplateSampler",
    "CANONICAL_ATOMIC_LINES",
    "CANONICAL_BLENDS",
    "CANONICAL_LINES",
    "CLOUDY_LINE_MAP",
    "DEFAULT_USE_LINES",
    "LineSpec",
    "TemplateSampler",
    "parse_line_request",
    "resolve_line",
    "select_nuclear_regions",
]
