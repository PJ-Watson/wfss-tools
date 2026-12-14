"""
Observational spectral data backends (`SpectralDataModel` & other models).

Only the abstract interfaces are imported eagerly, so dependencies such as
``grizli`` remain strictly optional, until a specific backend (e.g.
`wfss_tools.backends.grizli`) is requested.
"""

from wfss_tools.backends.base import LineModelData, SpectralDataModel

__all__ = [
    "LineModelData",
    "SpectralDataModel",
]
