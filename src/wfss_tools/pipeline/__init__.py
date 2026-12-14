"""
A subpackage to aid in running various components as part of a pipeline.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_IMPORTS: dict[str, str] = {
    "recursive_merge": "wfss_tools.utils",
    "seg_slice": "wfss_tools.utils",
    "parse_images_from_pattern": "wfss_tools.pipeline.utils",
    "find_matches": "wfss_tools.pipeline.utils",
    "MultiRegionManager": "wfss_tools.pipeline.managers",
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily import public pipeline symbols on first attribute access."""
    if name in _LAZY_IMPORTS:
        module = importlib.import_module(_LAZY_IMPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List public module attributes including lazy pipeline exports."""
    return sorted(set(globals()) | set(__all__))
