"""Unit tests for ``wfss_tools.utils``."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from wfss_tools.backends.base import SpectralDataModel
from wfss_tools.utils import (
    atomic_copy,
    atomic_write_path,
    available_ram_bytes,
    dumps_numpy_json,
    file_lock,
    get_mp_context,
    limit_threadpools,
    loads_numpy_json,
    log_with_offset,
    object_log_path,
    parse_filter_from_header,
    pin_worker_threads,
    recursive_merge,
    redirect_object_logs,
    resolve_plugin_class,
    seg_slice,
    tqdm_disabled,
    warmup_numba_cache,
)


def test_recursive_merge_non_mutating() -> None:
    """
    Verify `recursive_merge` merges nested dicts without mutating inputs.
    """
    d1 = {"a": 1, "nested": {"x": 10, "y": 20}}
    d2 = {"nested": {"y": 99, "z": 30}, "b": 2}
    merged = recursive_merge(d1, d2)

    assert merged == {"a": 1, "b": 2, "nested": {"x": 10, "y": 99, "z": 30}}
    assert d1["nested"]["y"] == 20


def test_seg_slice_padding_and_square() -> None:
    """
    Verify `seg_slice` extracts padded and square object bounding slices.
    """
    seg = np.zeros((30, 40), dtype=np.int32)
    seg[10:15, 20:30] = 7

    sly, slx = seg_slice(seg, 7, padding=2, equal_ratio=False)
    assert sly == slice(8, 16)
    assert slx == slice(18, 31)

    sq_y, sq_x = seg_slice(seg, 7, padding=2, equal_ratio=True)
    assert (sq_y.stop - sq_y.start) >= (sq_x.stop - sq_x.start) - 1


@pytest.mark.parametrize(
    ("header_dict", "kwargs", "expected"),
    [
        (
            {"INSTRUME": "ACS", "FILTER1": "CLEAR1L", "FILTER2": "F606W"},
            {},
            "F606W",
        ),
        ({"INSTRUME": "WFPC2", "FILTNAM1": "F555W"}, {}, "F555W"),
        (
            {
                "INSTRUME": "NIRISS",
                "PUPIL": "F150W",
                "FILTER": "GR150R",
                "DETECTOR": "NIS",
            },
            {"jwst_detector": True},
            "NIS-F150W-GR150R",
        ),
        (
            {
                "INSTRUME": "NIRCAM",
                "FILTER": "F444W",
                "PUPIL": "GRISMR",
                "DETECTOR": "NRCALONG",
            },
            {"jwst_detector": True},
            "NRCA5-F444W-GRISMR",
        ),
        (
            {"INSTRUME": "NIRCAM", "FILTER": "F200W", "PUPIL": "CLEAR"},
            {"filter_only": True},
            "F200W",
        ),
        ({"OPTICAL_ELEMENT": "F158"}, {}, "F158"),
    ],
)
def test_parse_filter_from_header(
    header_dict: dict[str, str], kwargs: dict[str, bool], expected: str
) -> None:
    """
    Verify filter parsing across supported instrument header conventions.

    Parameters
    ----------
    header_dict : dict of str to str
        Header keyword dictionary.
    kwargs : dict of str to bool
        Keyword flags forwarded to `parse_filter_from_header`.
    expected : str
        Expected uppercase filter string.
    """
    hdr = fits.Header(header_dict)
    assert parse_filter_from_header(hdr, **kwargs) == expected


def test_parse_filter_from_header_missing_raises() -> None:
    """
    Verify `parse_filter_from_header` when keywords lack filter.
    """
    with pytest.raises(KeyError):
        parse_filter_from_header(fits.Header({"INSTRUME": "UNKNOWN"}))


def test_numpy_json_round_trip(tmp_path: Path) -> None:
    """
    Verify NumPy JSON serialisation preserves all types.

    Tests arrays, scalars, tuples, and paths.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    payload = {
        "b_arr": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "a_tup": (1.5, np.float32(2.5), [1, 2]),
        "path": tmp_path / "item.fits",
    }
    raw = dumps_numpy_json(payload, sort_keys=True)
    restored = loads_numpy_json(raw)

    assert isinstance(restored["b_arr"], np.ndarray)
    assert restored["b_arr"].dtype == np.int32
    assert np.array_equal(restored["b_arr"], payload["b_arr"])
    assert isinstance(restored["a_tup"], tuple)
    assert restored["a_tup"][0] == pytest.approx(1.5)
    assert restored["a_tup"][2] == [1, 2]
    assert restored["path"] == str(payload["path"])


def test_atomic_io_and_file_lock(tmp_path: Path) -> None:
    """
    Verify atomic file writes, copies, cleanup on failure, and locking.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    target = tmp_path / "sub" / "data.fits.gz"
    with atomic_write_path(target) as tmp_file:
        assert tmp_file.name.endswith(".fits.gz")
        tmp_file.write_bytes(b"hello")
    assert target.read_bytes() == b"hello"

    failing = tmp_path / "fail.txt"
    with pytest.raises(RuntimeError):
        with atomic_write_path(failing) as tmp_fail:
            tmp_fail.write_text("partial", encoding="utf-8")
            raise RuntimeError("boom")
    assert not failing.exists()
    assert list(tmp_path.glob("*.tmp*")) == []

    copied = tmp_path / "copied.fits.gz"
    atomic_copy(target, copied)
    mtime = copied.stat().st_mtime_ns
    atomic_copy(target, copied, skip_if_identical=True)
    assert copied.stat().st_mtime_ns == mtime

    lock_file = tmp_path / "shared.lock"
    with file_lock(lock_file):
        assert lock_file.exists()
    assert not lock_file.exists()


def test_threading_mp_logging_and_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verify thread limits, context selection, RAM check, and logs.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    """
    with limit_threadpools(1):
        pin_worker_threads(1, user_api="blas")

    with pytest.raises(ValueError):
        with limit_threadpools(1, user_api="bad"):
            pass

    ctx = get_mp_context()
    expected = (
        "forkserver"
        if "forkserver" in multiprocessing.get_all_start_methods()
        else "spawn"
    )
    assert ctx.get_start_method() == expected
    with pytest.raises(ValueError):
        get_mp_context("fork")
    assert get_mp_context("fork", allow_fork=True).get_start_method() == "fork"

    assert available_ram_bytes() > 0

    monkeypatch.setenv("WFSS_DISABLE_TQDM", "1")
    assert tqdm_disabled() is True
    assert tqdm_disabled(disable=False) is False

    log_file = object_log_path(tmp_path, 42)
    with redirect_object_logs(log_file):
        print("inside redirect")
        log_with_offset("offset line", verbose=True)
    content = log_file.read_text(encoding="utf-8")
    assert "inside redirect" in content
    assert "offset line" in content
    assert "\x1b[" not in content


def test_resolve_plugin_class_and_numba_warmup() -> None:
    """
    Verify plugin registry resolution and core Numba cache warmup.
    """
    cls = resolve_plugin_class(
        "mock_spectral",
        SpectralDataModel._registry,
        SpectralDataModel._builtin_backends,
        kind="backend_type",
    )
    assert cls.backend_type == "mock_spectral"

    with pytest.raises(ValueError):
        resolve_plugin_class(
            "nonexistent",
            SpectralDataModel._registry,
            {},
            kind="backend_type",
        )

    with pytest.raises(ImportError, match=r"pip install wfss-tools\[extra\]"):
        resolve_plugin_class(
            "missing_mod",
            {},
            {"missing_mod": ("wfss_tools._definitely_missing_module", "extra")},
            kind="backend_type",
        )

    warmed = warmup_numba_cache(include_optional=False)
    assert warmed == [
        "shift_and_accumulate_2d",
        "_reproject_subpixel_fast_numba",
        "_nnls_gram_cd",
    ]
