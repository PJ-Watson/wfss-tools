"""Shared instrument-agnostic and miscellaneous utilities, and JSON helpers."""

from __future__ import annotations

import datetime
import filecmp
import json
import os
import shutil
import threading
import uuid
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np

if TYPE_CHECKING:
    from astropy.io import fits
    from numpy.typing import ArrayLike

__all__ = [
    "THREAD_ENV_VARS",
    "float_dtype",
    "recursive_merge",
    "seg_slice",
    "parse_filter_from_header",
    "log_with_offset",
    "limit_threadpools",
    "pin_worker_threads",
    "atomic_write_path",
    "atomic_copy",
    "file_lock",
    "dumps_numpy_json",
    "loads_numpy_json",
    "LINE_UP",
    "LINE_CLEAR",
]

THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}

# Allow for environment variable override if necessary
float_dtype = np.dtype(os.getenv("MULTIREGION_FLOAT_DTYPE", "f8")).type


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
        elif y_width > x_width:
            x_pad = (y_width - x_width) // 2 + padding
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


LINE_UP = "\033[1A"
LINE_CLEAR = "\x1b[2K"


def log_with_offset(
    s: str,
    blank_lines: int = 1,
    curr_line: str = "",
    logfile: Path | None = None,
    verbose: bool = True,
    timestamp: bool = True,
) -> None:
    """
    Print to previous lines on the console.

    Parameters
    ----------
    s : str
        The string to print.
    blank_lines : int, optional
        How many blank lines to leave between the current one and the
        previous, by default ``1``.
    curr_line : str, optional
        The string to print to the current line, by default ``""``.
    logfile : Path | None, optional
        The file to write all information to. If ``None`` (default),
        logs will only be printed to the console.
    verbose : bool, optional
        If ``True`` (default), logs will be printed to the console.
    timestamp : bool, optional
        If ``True`` (default), messages in ``logfile`` will include the
        current timestamp.
    """

    if verbose:
        print(
            (blank_lines + 1) * LINE_UP
            + LINE_CLEAR
            + s
            + (blank_lines + 1) * ("\n" + LINE_CLEAR)
            + curr_line,
            flush=True,
        )

    if timestamp:
        s = f"[{datetime.datetime.now()}] {s}"

    if logfile is not None:
        with open(logfile, "a") as f:
            print(s, file=f, flush=True)


def parse_filter_from_header(
    header: fits.Header | Mapping[str, str],
    filter_only: bool = False,
    jwst_detector: bool = False,
) -> str:
    """
    Parse the filter or dispersive-element name from a FITS header.

    Supports HST (`ACS`, `WFPC2`, `WFC3`), JWST (`NIRISS`, `NIRCAM`,
    `MIRI`), Roman (`WFI`), and generic FITS headers.

    Parameters
    ----------
    header : astropy.io.fits.Header or Mapping[str, str]
        FITS header or header-like mapping containing instrument keywords.
    filter_only : bool, optional
        If `True`, return only the `FILTER` keyword for JWST instruments
        with both `FILTER` and `PUPIL` wheels (`NIRISS`, `NIRCAM`),
        omitting the pupil element. Default is `False`.
    jwst_detector : bool, optional
        If `True`, prepend the `DETECTOR` name for `NIRISS` and `NIRCAM`
        (replacing `"LONG"` with `"5"` for `NIRCAM`). Default is `False`.

    Returns
    -------
    str
        Uppercase filter or combined pupil-filter string.

    Raises
    ------
    KeyError
        If no recognised filter keyword is present in `header`.
    """
    instrume = str(header.get("INSTRUME", "N/A")).strip()

    if instrume == "ACS":
        filt = str(header["FILTER1"])
        for i in (1, 2):
            candidate = str(header[f"FILTER{i}"])
            if "CLEAR" not in candidate:
                filt = candidate
                break
    elif instrume == "WFPC2":
        filt = str(header["FILTNAM1"])
    elif instrume == "NIRISS":
        if filter_only:
            filt = str(header["FILTER"])
        else:
            filt = f"{header['PUPIL']}-{header['FILTER']}"
        if jwst_detector:
            filt = f"{header['DETECTOR']}-{filt}"
    elif instrume == "NIRCAM":
        if filter_only:
            filt = str(header["FILTER"])
        else:
            filt = f"{header['FILTER']}-{header['PUPIL']}"
        if jwst_detector:
            filt = f"{header['DETECTOR']}-{filt}".replace("LONG", "5")
    elif "FILTER" in header:
        filt = str(header["FILTER"])
    elif "ELEMENT" in header:
        filt = str(header["ELEMENT"])
    elif "OPTICAL_ELEMENT" in header:
        filt = str(header["OPTICAL_ELEMENT"])
    else:
        raise KeyError(
            "Could not determine filter from header keywords "
            "(expected 'FILTER', 'ELEMENT', or 'OPTICAL_ELEMENT')."
        )

    return filt.upper()


def _numpy_json_default(obj: Any) -> Any:
    """
    Serialise NumPy arrays, NumPy scalars, and paths for JSON encoding.

    Parameters
    ----------
    obj : Any
        The object to convert into a JSON-serialisable representation.

    Returns
    -------
    Any
        A JSON-serialisable dictionary, scalar, or string representation of
        ``obj``.

    Raises
    ------
    TypeError
        If ``obj`` is not a supported NumPy or `~pathlib.Path` type.
    """
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _encode_json_tuples(obj: Any) -> Any:
    """
    Recursively tag tuples so JSON round-trips preserve tuples and lists.

    Parameters
    ----------
    obj : Any
        The nested data structure to traverse and encode.

    Returns
    -------
    Any
        A copy of ``obj`` with all `tuple` instances wrapped in
        ``{"__tuple__": [...]}`` mappings.
    """
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode_json_tuples(v) for v in obj]}
    if isinstance(obj, list):
        return [_encode_json_tuples(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _encode_json_tuples(v) for k, v in obj.items()}
    return obj


def _numpy_json_object_hook(data_dict: dict[str, Any]) -> Any:
    """
    Deserialise JSON objects containing tagged NumPy arrays and tuples.

    Parameters
    ----------
    data_dict : dict[str, Any]
        A decoded JSON dictionary passed by `json.loads`.

    Returns
    -------
    Any
        A reconstructed `~numpy.ndarray` or `tuple` if tagged, otherwise
        ``data_dict`` unchanged.
    """
    if "__ndarray__" in data_dict:
        return np.asarray(data_dict["__ndarray__"], dtype=data_dict["dtype"])
    if "__tuple__" in data_dict:
        return tuple(data_dict["__tuple__"])
    return data_dict


def dumps_numpy_json(data: dict[str, Any]) -> str:
    """
    Serialise a dictionary containing NumPy objects and tuples to JSON.

    Parameters
    ----------
    data : dict[str, Any]
        The dictionary to serialise. May contain nested `~numpy.ndarray`
        objects, NumPy scalars, `tuple` instances, and `~pathlib.Path`
        objects.

    Returns
    -------
    str
        A JSON-formatted string preserving array dtypes and tuples.
    """
    return json.dumps(_encode_json_tuples(data), default=_numpy_json_default)


def loads_numpy_json(raw: str) -> dict[str, Any]:
    """
    Deserialise a JSON string containing tagged NumPy objects and tuples.

    Parameters
    ----------
    raw : str
        A JSON string produced by `dumps_numpy_json`.

    Returns
    -------
    dict[str, Any]
        The reconstructed dictionary with NumPy arrays and tuples restored.
    """
    return json.loads(raw, object_hook=_numpy_json_object_hook)


def _validate_threadpool_user_api(user_api: str | None) -> None:
    """Validate optional ``threadpoolctl`` API selector."""
    if user_api is not None and user_api not in ("blas", "openmp"):
        raise ValueError(
            f"`user_api` must be None, 'blas', or 'openmp', got {user_api!r}."
        )


@contextmanager
def limit_threadpools(
    n_threads: int | None = 1,
    *,
    user_api: str | None = None,
) -> Iterator[None]:
    """
    Temporarily cap BLAS and OpenMP runtime thread pools.

    This only applies an upper-bound cap. Any libraries already running
    with fewer than or equal to the requested thread limit are left
    untouched, so any inner calls never override stricter outer thread
    limits. Previous thread counts are restored on exit.

    If ``threadpoolctl`` is unavailable, this returns without applying any
    cap.

    Parameters
    ----------
    n_threads : int or None, optional
        The maximum number of threads to allow. Negative values or ``None``
        will resolve to the process CPU affinity count via
        `~wfss_tools.config.resolve_n_cores`, and values ``<= 1`` clamp
        to ``1``. By default ``1``.
    user_api : {'blas', 'openmp'} or None, optional
        Restrict the limit to either ``"blas"`` or ``"openmp"`` libraries,
        or apply to both when ``None``. By default ``None``.

    Yields
    ------
    None
        Control returns while the thread-pool cap is active.

    Raises
    ------
    ValueError
        If ``user_api`` is not ``None``, ``"blas"``, or ``"openmp"``.
    """
    from wfss_tools.config import resolve_n_cores

    _validate_threadpool_user_api(user_api)
    eff_threads = resolve_n_cores(n_threads)

    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        yield
        return

    controller = ThreadpoolController()
    saved: list[tuple[Any, int]] = []
    for lib in controller.lib_controllers:
        if user_api is not None and lib.user_api != user_api:
            continue
        current = lib.get_num_threads()
        if current is not None and current > eff_threads:
            saved.append((lib, current))
            lib.set_num_threads(eff_threads)

    try:
        yield
    finally:
        for lib, prev in saved:
            lib.set_num_threads(prev)


def pin_worker_threads(
    n_threads: int = 1,
    *,
    user_api: str | None = None,
) -> None:
    """
    Pin BLAS and OpenMP environment variables and active thread pools.

    This sets standard threading environment variables so child libraries
    initialised later will inherit the limit, and caps any already-loaded
    BLAS or OpenMP runtimes whose active thread count exceeds the target.

    Parameters
    ----------
    n_threads : int, optional
        Maximum number of threads to allow. Negative values resolve to the
        process CPU affinity count via `~wfss_tools.config.resolve_n_cores`,
        and values ``<= 1`` clamp to ``1``. By default ``1``.
    user_api : {'blas', 'openmp'} or None, optional
        Restrict pinning to either ``"blas"`` or ``"openmp"`` settings, or
        pin both when ``None``. By default ``None``.

    Raises
    ------
    ValueError
        If ``user_api`` is not ``None``, ``"blas"``, or ``"openmp"``.
    """
    from wfss_tools.config import resolve_n_cores

    _validate_threadpool_user_api(user_api)
    eff_threads = resolve_n_cores(n_threads)
    thread_str = str(eff_threads)

    if user_api in (None, "openmp"):
        os.environ["OMP_NUM_THREADS"] = thread_str
        os.environ.setdefault("OMP_PROC_BIND", "FALSE")

    if user_api in (None, "blas"):
        for var in THREAD_ENV_VARS:
            if var != "OMP_NUM_THREADS":
                os.environ[var] = thread_str

    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return

    controller = ThreadpoolController()
    for lib in controller.lib_controllers:
        if user_api is not None and lib.user_api != user_api:
            continue
        current = lib.get_num_threads()
        if current is not None and current > eff_threads:
            lib.set_num_threads(eff_threads)


def _preserve_suffix(path: Path) -> str:
    """Return the compound compressed extension or final suffix of ``path``."""
    suffixes = path.suffixes
    if (
        len(suffixes) >= 2
        and suffixes[-1].lower() in {".gz", ".bz2", ".xz"}
        and suffixes[-2].lower()
        in {".fits", ".fit", ".fts", ".tar", ".ecsv", ".csv", ".txt"}
    ):
        return "".join(suffixes[-2:])
    return path.suffix


@contextmanager
def atomic_write_path(
    target: PathLike,
    *,
    suffix: str | None = None,
) -> Iterator[Path]:
    """
    Yield a temporary path and atomically replace ``target`` on exit.

    This creates ``target.parent`` if necessary and yields an unoccupied
    unique temporary path in the same directory, so writers (such as
    ``astropy``, ``h5py``, or ``shutil.copyfile``) can write using normal
    permissions and overwrite semantics. On a clean exit, the temporary
    file replaces ``target`` via `os.replace`; on an exception any
    temporary file is unlinked and the exception is re-raised.

    Parameters
    ----------
    target : PathLike
        The final destination filepath to attempt to publish to atomically.
    suffix : str or None, optional
        Explicit filename suffix appended to the temporary path. If
        ``None`` (default), preserves the final suffix (or compound
        compressed suffix such as ``".fits.gz"``) of ``target``.

    Yields
    ------
    Path
        Unique temporary filepath in ``Path(target).parent`` to write to.
    """
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    eff_suffix = suffix if suffix is not None else _preserve_suffix(target_path)
    tmp_path = target_path.parent / (
        f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp{eff_suffix}"
    )
    try:
        yield tmp_path
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_copy(
    src: PathLike,
    dst: PathLike,
    *,
    skip_if_identical: bool = True,
) -> Path:
    """
    Copy a file atomically, optionally skipping identical files.

    Parameters
    ----------
    src : PathLike
        Source filepath to copy from.
    dst : PathLike
        Destination filepath to populate atomically via
        `atomic_write_path`.
    skip_if_identical : bool, optional
        If ``True`` (default) and ``dst`` already exists with identical
        byte contents to ``src``, return ``Path(dst)`` without rewriting.

    Returns
    -------
    Path
        The resolved `~pathlib.Path` to ``dst``.
    """
    src_path = Path(src)
    dst_path = Path(dst)
    if dst_path.exists() and src_path.resolve() == dst_path.resolve():
        return dst_path

    if skip_if_identical and dst_path.is_file():
        try:
            if src_path.stat().st_size == dst_path.stat().st_size and filecmp.cmp(
                src_path, dst_path, shallow=False
            ):
                return dst_path
        except OSError:
            pass

    with atomic_write_path(dst_path) as tmp_path:
        shutil.copyfile(src_path, tmp_path)
    return dst_path


@contextmanager
def file_lock(lock_path: PathLike) -> Iterator[None]:
    """
    Serialise concurrent threads and processes on a sidecar lock file.

    Combines an in-process `threading.Lock` keyed by the resolved lock-file
    path with an exclusive POSIX `fcntl.flock` lock (when `fcntl` is
    available) so both multi-threaded and multi-process workers wait safely
    on shared outputs without unlinking the lock inode.

    Parameters
    ----------
    lock_path : PathLike
        Path to the sidecar lock file (created alongside its parent
        directory if absent).

    Yields
    ------
    None
        Control returns while the exclusive lock is held.
    """
    resolved = Path(lock_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with _FILE_LOCKS_GUARD:
        thread_lock = _FILE_LOCKS.get(resolved)
        if thread_lock is None:
            thread_lock = threading.Lock()
            _FILE_LOCKS[resolved] = thread_lock

    with thread_lock:
        with open(resolved, "a+b") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
