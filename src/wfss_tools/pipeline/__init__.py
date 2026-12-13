"""
A subpackage to aid in running various components as part of a pipeline.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_IMPORTS: dict[str, str] = {
    "recursive_merge": "wfss_tools.utils",
    "seg_slice": "wfss_tools.utils",
    "parse_files_grizli_aws": "wfss_tools.pipeline.misc",
    "regen_catalogue": "wfss_tools.pipeline.misc",
    "stsci_det1": "wfss_tools.pipeline.reduction",
    "run_det1": "wfss_tools.pipeline.reduction",
    "gen_associations": "wfss_tools.pipeline.reduction",
    "process_using_aws": "wfss_tools.pipeline.reduction",
    "load_assoc": "wfss_tools.pipeline.reduction",
    "grism_background_subtraction": "wfss_tools.pipeline.reduction",
    "extract_fits_info": "wfss_tools.pipeline.reduction",
    "gaia_catalogue_from_obs_table": "wfss_tools.pipeline.reduction",
    "radec_catalogue_from_obs_table": "wfss_tools.pipeline.reduction",
    "construct_exposure_table": "wfss_tools.pipeline.reduction",
    "parse_images_from_pattern": "wfss_tools.pipeline.utils",
    "find_matches": "wfss_tools.pipeline.utils",
    "getObsIdFromQuery": "wfss_tools.pipeline.utils",
    "getExpIdFromQuery": "wfss_tools.pipeline.utils",
    "queryMAST": "wfss_tools.pipeline.utils",
    "separate_oned_spectra": "wfss_tools.pipeline.utils",
    "gen_linefinding_outputs": "wfss_tools.pipeline.utils",
    "gen_pygcg_outputs": "wfss_tools.pipeline.utils",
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
