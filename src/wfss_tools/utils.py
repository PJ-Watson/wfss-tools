"""Shared instrument-agnostic and miscellaneous utilities, and JSON helpers."""

from __future__ import annotations

import datetime
import filecmp
import importlib
import json
import multiprocessing
import os
import re
import shutil
import sys
import threading
import uuid
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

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
    "configure_headless_matplotlib",
    "configure_worker_environment",
    "get_mp_context",
    "resolve_plugin_class",
    "warmup_numba_cache",
    "available_ram_bytes",
    "tqdm_disabled",
    "object_log_path",
    "redirect_object_logs",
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

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SUPPRESS_ANSI_DEFAULT = False
_SUPPRESS_TQDM_DEFAULT = False
_SUPPRESS_ANSI_VAR: ContextVar[bool | None] = ContextVar(
    "_wfss_suppress_ansi", default=None
)
_SUPPRESS_TQDM_VAR: ContextVar[bool | None] = ContextVar(
    "_wfss_suppress_tqdm", default=None
)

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
    ansi: bool | None = None,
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
    ansi : bool or None, optional
        Whether to emit ANSI cursor-control escape codes when printing to
        the console. If ``None`` (default), ANSI codes are emitted only
        when ANSI suppression is inactive and ``sys.stdout`` is a TTY.
    """
    suppress_ansi = _SUPPRESS_ANSI_VAR.get()
    if suppress_ansi is None:
        suppress_ansi = _SUPPRESS_ANSI_DEFAULT

    if ansi is not None:
        use_ansi = bool(ansi)
    else:
        use_ansi = not suppress_ansi and bool(
            getattr(sys.stdout, "isatty", lambda: False)()
        )

    clean_s = _ANSI_ESCAPE_RE.sub("", s)
    clean_curr = _ANSI_ESCAPE_RE.sub("", curr_line)

    if verbose:
        if use_ansi:
            print(
                (blank_lines + 1) * LINE_UP
                + LINE_CLEAR
                + s
                + (blank_lines + 1) * ("\n" + LINE_CLEAR)
                + curr_line,
                flush=True,
            )
        else:
            line = clean_s if clean_s else clean_curr
            if line:
                print(line, flush=True)

    if logfile is not None:
        log_msg = clean_s if clean_s else clean_curr
        if log_msg:
            if timestamp:
                log_msg = f"[{datetime.datetime.now()}] {log_msg}"
            log_path = Path(logfile)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                print(log_msg, file=f, flush=True)


def tqdm_disabled(disable: bool | None = None) -> bool:
    """
    Determine whether progress bars should be suppressed in this context.

    In order, this checks:

    * An explicit override,
    * The local context redirection state from `redirect_object_logs`,
    * The worker bootstrap state from `configure_worker_environment`,
    * The ``WFSS_DISABLE_TQDM`` environment variable.

    Parameters
    ----------
    disable : bool or None, optional
        Explicit override for progress bar suppression. If ``None``
        (default), this is determined from the active runtime context.

    Returns
    -------
    bool
        ``True`` if ``tqdm`` progress bars should be disabled.
    """
    if disable is not None:
        return bool(disable)
    ctx_val = _SUPPRESS_TQDM_VAR.get()
    if ctx_val is not None:
        return bool(ctx_val)
    if _SUPPRESS_TQDM_DEFAULT:
        return True
    return os.environ.get("WFSS_DISABLE_TQDM", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def object_log_path(out_dir: PathLike, obj_id: int | str) -> Path:
    """
    Build the per-object log file path ``<out_dir>/logs/<obj_id>.log``.

    Parameters
    ----------
    out_dir : PathLike
        Workflow output directory for the dataset or galaxy run.
    obj_id : int or str
        Source object identifier.

    Returns
    -------
    Path
        Path to ``<out_dir>/logs/<obj_id>.log``.
    """
    return Path(out_dir) / "logs" / f"{obj_id}.log"


@contextmanager
def redirect_object_logs(
    log_path: PathLike,
    *,
    suppress_tqdm: bool = True,
    suppress_ansi: bool = True,
) -> Iterator[Path]:
    """
    Route ``stdout`` and ``stderr`` for an object run into a log file.

    While active, suppresses ANSI cursor escapes in `log_with_offset` and
    (by default) disables nested ``tqdm`` progress bars via
    `tqdm_disabled`.

    Parameters
    ----------
    log_path : PathLike
        The destination log file path (created with parent directories if
        absent; opened in append mode).
    suppress_tqdm : bool, optional
        Disable inner ``tqdm`` progress bars while redirecting. By default
        ``True``.
    suppress_ansi : bool, optional
        Strip ANSI cursor escapes from `log_with_offset` output while
        redirecting. By default ``True``.

    Yields
    ------
    Path
        Resolved path to the active log file.
    """
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tok_ansi = _SUPPRESS_ANSI_VAR.set(bool(suppress_ansi))
    tok_tqdm = _SUPPRESS_TQDM_VAR.set(bool(suppress_tqdm))
    try:
        with open(target, "a", encoding="utf-8", buffering=1) as fh:
            with redirect_stdout(fh), redirect_stderr(fh):
                yield target
    finally:
        _SUPPRESS_TQDM_VAR.reset(tok_tqdm)
        _SUPPRESS_ANSI_VAR.reset(tok_ansi)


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
        If ``obj`` is not a supported NumPy, date/datetime, or
        `~pathlib.Path` type.
    """
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime.date):
        return obj.isoformat()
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


def dumps_numpy_json(data: dict[str, Any], *, sort_keys: bool = False) -> str:
    """
    Serialise a dictionary containing NumPy objects and tuples to JSON.

    Parameters
    ----------
    data : dict[str, Any]
        The dictionary to serialise. May contain nested `~numpy.ndarray`
        objects, NumPy scalars, `tuple` instances, and `~pathlib.Path`
        objects.
    sort_keys : bool, optional
        If ``True``, sort dictionary keys in the output JSON string for
        deterministic serialisation. Default is ``False``.

    Returns
    -------
    str
        A JSON-formatted string preserving array dtypes and tuples.
    """
    return json.dumps(
        _encode_json_tuples(data),
        default=_numpy_json_default,
        sort_keys=sort_keys,
    )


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
    """
    Return the compound compressed extension or final suffix of ``path``.
    """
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
    path with an inode-verified POSIX `fcntl.flock` lock (when `fcntl` is
    available) and unlinks the lock file before releasing the lock so stale
    ``.lock`` files do not accumulate on disk.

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
        if fcntl is None:
            with open(resolved, "a+b"):
                try:
                    yield
                finally:
                    resolved.unlink(missing_ok=True)
            return

        while True:
            lock_file = open(resolved, "a+b")
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                fd_stat = os.fstat(lock_file.fileno())
                try:
                    path_stat = os.stat(resolved)
                except FileNotFoundError:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    lock_file.close()
                    continue
                if (fd_stat.st_dev, fd_stat.st_ino) != (
                    path_stat.st_dev,
                    path_stat.st_ino,
                ):
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    lock_file.close()
                    continue
            except BaseException:
                lock_file.close()
                raise

            try:
                yield
            finally:
                try:
                    try:
                        cur_stat = os.stat(resolved)
                    except FileNotFoundError:
                        cur_stat = None
                    if cur_stat is not None and (
                        (fd_stat.st_dev, fd_stat.st_ino)
                        == (cur_stat.st_dev, cur_stat.st_ino)
                    ):
                        resolved.unlink(missing_ok=True)
                finally:
                    try:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    finally:
                        lock_file.close()
            break


def configure_headless_matplotlib() -> None:
    """
    Switch Matplotlib to the non-interactive ``"Agg"`` backend.

    Sets ``MPLBACKEND="Agg"`` and switches the active backend via
    ``matplotlib.use("Agg", force=True)`` if ``matplotlib`` is importable.
    """
    os.environ["MPLBACKEND"] = "Agg"
    try:
        import matplotlib
    except ImportError:
        return
    matplotlib.use("Agg", force=True)


def configure_worker_environment(
    n_threads: int = 1,
    *,
    headless_matplotlib: bool = True,
    suppress_tqdm: bool = True,
    suppress_ansi: bool = True,
) -> None:
    """
    Bootstrap a parallel worker process with safe thread and I/O defaults.

    Pins BLAS and OpenMP thread pools, optionally forces headless ``Agg``
    Matplotlib rendering, and configures non-TTY progress bar and ANSI
    escape character suppression in the output.

    Parameters
    ----------
    n_threads : int, optional
        Maximum BLAS/OpenMP threads permitted inside the worker. By default
        ``1``.
    headless_matplotlib : bool, optional
        If ``True`` (default), configure Matplotlib with ``"Agg"``.
    suppress_tqdm : bool, optional
        If ``True`` (default), suppress nested ``tqdm`` progress bars via
        `tqdm_disabled` and ``WFSS_DISABLE_TQDM=1``.
    suppress_ansi : bool, optional
        If ``True`` (default), suppress ANSI cursor escapes in
        `log_with_offset`.
    """
    global _SUPPRESS_ANSI_DEFAULT, _SUPPRESS_TQDM_DEFAULT

    pin_worker_threads(n_threads)
    if headless_matplotlib:
        configure_headless_matplotlib()

    _SUPPRESS_TQDM_DEFAULT = bool(suppress_tqdm)
    _SUPPRESS_ANSI_DEFAULT = bool(suppress_ansi)
    if suppress_tqdm:
        os.environ["WFSS_DISABLE_TQDM"] = "1"


def get_mp_context(
    method: str | None = None,
    *,
    allow_fork: bool = False,
) -> multiprocessing.context.BaseContext:
    """
    Return a thread-safe multiprocessing context avoiding ``"fork"``.

    Defaults to ``"forkserver"`` when supported on POSIX (falling back to
    ``"spawn"``), or uses ``WFSS_MP_START_METHOD`` when set. Rejects
    ``"fork"`` unless ``allow_fork=True`` because forking after OpenMP,
    HDF5, or Numba initialisation causes deadlocks and corrupted locks.

    Parameters
    ----------
    method : {'forkserver', 'spawn', 'fork'} or None, optional
        Explicit multiprocessing start method. If ``None`` (default), uses
        ``WFSS_MP_START_METHOD`` or selects ``"forkserver"`` / ``"spawn"``.
    allow_fork : bool, optional
        If ``True``, permit returning the ``"fork"`` context when
        explicitly requested. By default ``False``.

    Returns
    -------
    multiprocessing.context.BaseContext
        The configured multiprocessing context.

    Raises
    ------
    ValueError
        If ``method`` is unsupported or resolves to ``"fork"`` while
        ``allow_fork=False``.
    """
    available = multiprocessing.get_all_start_methods()
    eff_method = (
        method if method is not None else os.environ.get("WFSS_MP_START_METHOD")
    )
    if not eff_method:
        eff_method = "forkserver" if "forkserver" in available else "spawn"
    if eff_method not in available:
        raise ValueError(
            f"Unsupported multiprocessing start method {eff_method!r}; "
            f"available methods: {available}."
        )
    if eff_method == "fork" and not allow_fork:
        raise ValueError(
            "The 'fork' start method is unsafe after OpenMP/HDF5/Numba imports; "
            "use 'forkserver' or 'spawn', or pass `allow_fork=True`."
        )
    return multiprocessing.get_context(eff_method)


def available_ram_bytes() -> int:
    """
    Estimate currently available system memory in bytes.

    Queries ``psutil.virtual_memory().available`` when ``psutil`` is
    installed, falling back to ``MemAvailable`` in ``/proc/meminfo`` on
    Linux or a conservative ``16 GiB`` default.

    Returns
    -------
    int
        Estimated available RAM in bytes.
    """
    try:
        import psutil
    except ImportError:
        psutil = None  # type: ignore[assignment]

    if psutil is not None:
        return int(psutil.virtual_memory().available)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024

    return 16 * 1024**3


_TPlugin = TypeVar("_TPlugin")


def resolve_plugin_class(
    name: str,
    registry: Mapping[str, type[_TPlugin]],
    builtins: Mapping[str, tuple[str, str | None]],
    *,
    kind: str,
    key: str | None = None,
) -> type[_TPlugin]:
    """
    Look up a plugin class in a registry, lazily importing built-ins.

    Parameters
    ----------
    name : str
        User-facing plugin identifier (used in error messages).
    registry : Mapping[str, type]
        A mapping of registered plugin keys to plugin classes.
    builtins : Mapping[str, tuple[str, str or None]]
        A mpping of built-in plugin keys to ``(module_path, extra_name)``
        pairs used for lazy import when a key is not yet registered.
    kind : str
        Identifier of the plugin field or category shown in error messages
        (e.g. ``"backend_type"``, ``"sed.method"``, ``"sampler_type"``).
    key : str or None, optional
        Normalised lookup key into ``registry`` and ``builtins``. By
        default ``None`` (uses ``name`` directly).

    Returns
    -------
    type
        The registered plugin class matching ``key`` (or ``name``).

    Raises
    ------
    ImportError
        If a built-in plugin's optional dependencies fail to import.
    ValueError
        If the resolved key is not registered in ``registry``.
    """
    lookup_key = name if key is None else key
    if lookup_key not in registry and lookup_key in builtins:
        module_path, extra_name = builtins[lookup_key]
        try:
            importlib.import_module(module_path)
        except ImportError as exc:
            extra_hint = (
                f" Install the optional dependency with "
                f"`pip install wfss-tools[{extra_name}]`."
                if extra_name
                else ""
            )
            raise ImportError(
                f"Cannot load `{kind}` '{name}': failed to import "
                f"'{module_path}'.{extra_hint}"
            ) from exc
    if lookup_key not in registry:
        raise ValueError(
            f"Unknown `{kind}` '{name}'. Registered values: {sorted(registry.keys())}"
        )
    return registry[lookup_key]


def warmup_numba_cache(
    *,
    include_optional: bool = True,
    backend_type: str | None = None,
) -> list[str]:
    """
    Pre-compile cached Numba kernels in the parent process.

    Compiling each ``@jit(..., cache=True)`` kernel once avoids concurrent
    workers racing on ``.nbc`` / ``.nbi`` cache files when starting in
    parallel.

    Note that this function will have to be updated to include any future
    core functions also requiring compilation, while backend-specific
    kernels are delegated to `SpectralDataModel.warmup_cache()`.

    Note that interaction with JAX-based backends (such as Roman
    disperser models) has not yet been tested.

    Parameters
    ----------
    include_optional : bool, optional
        If ``True`` (default) and ``backend_type`` is ``None``, also warm
        optional registered and built-in spectral data backends whose
        dependencies are installed.
    backend_type : str | None, optional
        Specific registered spectral backend identifier (e.g.
        ``"grizli_multibeam"``) whose `warmup_cache()` hook should be
        invoked instead of probing all optional backends. By default
        ``None``.

    Returns
    -------
    list[str]
        Names of the kernels compiled or warmed from cache.
    """
    warmed: list[str] = []
    with limit_threadpools(1):
        from wfss_tools.fitting.nnls import _nnls_gram_cd
        from wfss_tools.imaging.reproject import (
            _reproject_subpixel_fast_numba,
            shift_and_accumulate_2d,
        )

        for dtype in (np.float32, np.float64):
            in_sci = np.zeros((2, 2), dtype=dtype)
            in_wht = np.ones((2, 2), dtype=dtype)
            out_sci = np.zeros((2, 2), dtype=dtype)
            out_wht = np.zeros((2, 2), dtype=dtype)
            shift_and_accumulate_2d(in_sci, in_wht, 0.5, 0.5, out_sci, out_wht)
        warmed.append("shift_and_accumulate_2d")

        in_sub = np.zeros((2, 2), dtype=np.float32)
        out_sub = np.zeros((2, 2), dtype=np.float32)
        map_xy = np.zeros((3, 3), dtype=np.float64)
        _reproject_subpixel_fast_numba(in_sub, map_xy, map_xy, out_sub, 2, 1.0)
        warmed.append("_reproject_subpixel_fast_numba")

        _nnls_gram_cd(
            np.eye(2, dtype=np.float64),
            np.ones(2, dtype=np.float64),
            max_iters=1,
            tol=1e-8,
        )
        warmed.append("_nnls_gram_cd")

        if backend_type is not None:
            from wfss_tools.backends.base import SpectralDataModel

            backend_cls = SpectralDataModel._resolve_backend_cls(backend_type)
            warmed.extend(backend_cls.warmup_cache())
        elif include_optional:
            from wfss_tools.backends.base import SpectralDataModel

            seen_cls: set[type[SpectralDataModel]] = set()
            candidates = sorted(
                set(SpectralDataModel._registry.keys())
                | set(SpectralDataModel._builtin_backends.keys())
            )
            for btype in candidates:
                try:
                    backend_cls = SpectralDataModel._resolve_backend_cls(btype)
                except (ImportError, ValueError):
                    continue
                if backend_cls in seen_cls:
                    continue
                seen_cls.add(backend_cls)
                warmed.extend(backend_cls.warmup_cache())

    return warmed
