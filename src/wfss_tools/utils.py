"""Shared utility functions without any instrument dependencies."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["recursive_merge", "seg_slice"]


def recursive_merge(d1: dict, d2: dict) -> dict:
    """
    Recursively merge two dictionaries.

    Values from the second are prioritised in case of conflicts. Neither
    input dictionary is mutated.

    Parameters
    ----------
    d1 : dict
        The original dictionary.
    d2 : dict
        The new dictionary, which can overwrite values in ``d1``.

    Returns
    -------
    dict
        The merged dictionary.
    """
    out = d1.copy()
    for k, v in d2.items():
        if (
            k in out
            and isinstance(out[k], MutableMapping)
            and isinstance(v, MutableMapping)
        ):
            out[k] = recursive_merge(out[k], v)
        else:
            out[k] = v
    return out


def seg_slice(
    seg_map: ArrayLike,
    seg_id: int,
    padding: int = 50,
    equal_ratio: bool = False,
) -> tuple[slice, slice]:
    """
    Find the location of an object in a segmentation map.

    Parameters
    ----------
    seg_map : ArrayLike
        The segmentation map, where each pixel value indicates the ID of
        the object to which that pixel belongs.
    seg_id : int
        The ID of the object to find.
    padding : int, optional
        The extra padding to add to the object boundaries, by default 50.
    equal_ratio : bool, optional
        Force the slice to be a square, by default ``False``.

    Returns
    -------
    tuple of slice
        The indices of the object in the array.
    """
    import numpy as np

    x_idxs, y_idxs = (seg_map == seg_id).nonzero()

    x_min = np.nanmin(x_idxs)
    x_max = np.nanmax(x_idxs)
    y_min = np.nanmin(y_idxs)
    y_max = np.nanmax(y_idxs)

    x_pad = y_pad = padding
    if equal_ratio:
        x_width = x_max - x_min
        y_width = y_max - y_min
        if x_width > y_width:
            y_pad = (x_width - y_width) // 2 + padding
            x_pad = padding
        elif x_width > y_width:
            x_pad = (x_width - y_width) // 2 + padding
            y_pad = padding

    new_idxs = (
        slice(
            int(np.nanmax([x_min - x_pad, 0])),
            int(np.nanmin([x_max + x_pad, seg_map.shape[0]])),
        ),
        slice(
            int(np.nanmax([y_min - y_pad, 0])),
            int(np.nanmin([y_max + y_pad, seg_map.shape[1]])),
        ),
    )
    return new_idxs
