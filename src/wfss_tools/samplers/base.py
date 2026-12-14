"""Base class and HDF5 registry for spectral template samplers."""

from __future__ import annotations

import importlib
import multiprocessing
import multiprocessing.pool
from multiprocessing.managers import SharedMemoryManager
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from wfss_tools.config import ConfigSection, resolve_n_cores
from wfss_tools.utils import float_dtype, get_mp_context

__all__ = ["TemplateSampler"]


class TemplateSampler:
    """
    The base class for spectral template sampling.

    Parameters
    ----------
    n_regions : int
        The number of regions for which templates will be generated.
    seed : int, optional
        The base seed for all sampling.
    **kwargs : dict
        Any additional keyword parameters.
    """

    sampler_type: str = "base"
    line_name_key: str = "name"
    config_cls: type[ConfigSection] = ConfigSection
    _registry: dict[str, type["TemplateSampler"]] = {}
    _builtin_samplers: dict[str, tuple[str, str | None]] = {
        "bagpipes": ("wfss_tools.samplers.bagpipes", "bagpipes"),
        "grizli": ("wfss_tools.samplers.grizli", "grizli"),
    }

    def __init__(self, n_regions: int, seed: int = 2744, **kwargs):

        self.n_regions = n_regions
        self.seed = seed

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Register subclasses in `TemplateSampler._registry`.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to ``super().__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        if getattr(cls, "sampler_type", "base") != "base":
            TemplateSampler._registry[cls.sampler_type] = cls

    def __enter__(self) -> Self:
        """
        Enter the runtime context for the template sampler.

        Returns
        -------
        Self
            The active sampler instance.
        """
        return self

    def __del__(self) -> None:
        """
        Ensure that the Pool is terminated correctly.
        """

        if hasattr(self, "_process_pool"):
            self._process_pool.close()
            self._process_pool.terminate()
            del self._process_pool
        if hasattr(self, "_process_pool_size"):
            del self._process_pool_size

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Exit the runtime context and clean up the multiprocessing pool.

        Parameters
        ----------
        exc_type : type[BaseException] | None
            The exception class, if an exception occurred within the
            context.
        exc_value : BaseException | None
            The exception instance, if an exception occurred within the
            context.
        traceback : TracebackType | None
            The traceback object, if an exception occurred within the
            context.
        """
        self.__del__()

    def close(self) -> None:
        """
        A method to explicitly destroy the object.
        """
        self.__del__()

    def initialise_process_pool(
        self,
        cpu_count: int,
        *,
        start_method: str | None = None,
    ) -> None:
        """
        Initialise a pool of processes.

        This is stored as a class attribute, to reduce the overhead of
        creating this each time it is needed.

        Parameters
        ----------
        cpu_count : int
            The number of processes to create. Negative values resolve via
            `~wfss_tools.config.resolve_n_cores`.
        start_method : {'forkserver', 'spawn', 'fork'} or None, optional
            Multiprocessing start method passed to
            `~wfss_tools.utils.get_mp_context`. By default ``None``
            (selects ``"forkserver"`` or ``"spawn"``).
        """
        eff_cpu_count = resolve_n_cores(cpu_count)
        if hasattr(self, "_process_pool"):
            self._process_pool.close()
            self._process_pool.terminate()
            del self._process_pool

        ctx = get_mp_context(start_method)
        self._process_pool = ctx.Pool(
            processes=eff_cpu_count,
        )
        self._process_pool_size = eff_cpu_count

    @property
    def process_pool(self) -> multiprocessing.pool.Pool:
        """The pool of workers for all multiprocessing (`~multiprocessing.Pool`, read-only)."""
        return self._process_pool

    @process_pool.setter
    def process_pool(self, value: None = None):  # numpydoc ignore=GL08
        raise AttributeError(
            "`self.process_pool` cannot be set directly. Initialise this "
            "attribute using `self.initialise_process_pool(cpu_count)` instead."
        )

    def gen_model_seeds_from_iter(
        self, iter_seed: int, n_samples: int, n_extra_regions: int = 0, **kwargs
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """
        Construct a list of model seeds for a given iteration.

        For a given `iter_seed`, this must return the exact same set of
        model seeds. This method must be implemented by subclasses.

        Parameters
        ----------
        iter_seed : int
            The seed for a given iteration, typically the number of
            iterations already performed.
        n_samples : int
            The number of model seeds to generate.
        n_extra_regions : int
            The number of additional regions that will be sampled, by
            default ``0``.
        **kwargs : dict
            Any additional keyword parameters.

        Returns
        -------
        model_seeds : np.NDArray[np.int_]
            The 1D array of model seeds.
        extra_region_idxs : np.NDArray[np.int_]
            The indices of the additional regions to sample.
        """

        raise NotImplementedError("Subclasses should implement this method.")

    def gen_all_spectra_from_seeds(
        self,
        model_seeds: np.ndarray[int],
        extra_region_idxs: np.ndarray[int] | None = None,
        n_extra_samples: int = 0,
        **kwargs,
    ) -> None:
        """
        Generate all model spectra given a set of model seeds.

        Optionally, generate ``n_extra_samples`` for each extra region
        enumerated in ``extra_region_idxs``.

        The implementation details are left to the subclasses.

        Parameters
        ----------
        model_seeds : np.ndarray[int]
            The set of model seeds. In `bagpipes`, these are interpreted
            as being the row indices in the 2D posterior parameter array.
        extra_region_idxs : np.ndarray[int] | None, optional
            A set of indices of extra regions to sample, by default
            ``None``. This is implemented as an offset which wraps around,
            providing a minimal description of the full set of sampled
            regions.
        n_extra_samples : int, optional
            For each additional region sampled by ``extra_region_idxs``,
            this number of additional models will be generated. This is
            implemented by indexing the array of ``model_seeds``, and is
            by default ``0``.
        **kwargs : dict, optional
            Any additional subclass-specific keyword arguments.
        """

        raise NotImplementedError("Subclasses should implement this method.")

    @classmethod
    def load_from_hdf5(cls, group: h5py.Group, **kwargs: Any) -> "TemplateSampler":
        """
        Reconstruct the appropriate subclass from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group created by `to_hdf5`.
        **kwargs : Any
            Optional subclass-specific keyword arguments forwarded to
            ``from_hdf5``.

        Returns
        -------
        TemplateSampler
            An initialised subclass instance.

        Raises
        ------
        ValueError
            If ``group.attrs["sampler_type"]`` is not registered in
            `TemplateSampler._registry`.
        """

        sampler_type = group.attrs["sampler_type"]
        if isinstance(sampler_type, bytes):
            sampler_type = sampler_type.decode("utf-8")

        if sampler_type not in cls._registry and sampler_type in cls._builtin_samplers:
            module_path, extra_name = cls._builtin_samplers[sampler_type]
            try:
                importlib.import_module(module_path)
            except ImportError as exc:
                extra_hint = (
                    " Install the optional dependency with "
                    f"`pip install wfss-tools[{extra_name}]`."
                    if extra_name
                    else ""
                )
                raise ImportError(
                    f"Cannot load `sampler_type` '{sampler_type}': failed to import "
                    f"'{module_path}'.{extra_hint}"
                ) from exc

        if sampler_type not in cls._registry:
            raise ValueError(
                f"Unknown `sampler_type` '{sampler_type}'. Registered types: "
                f"{list(cls._registry.keys())}"
            )
        return cls._registry[sampler_type].from_hdf5(group, **kwargs)

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise the sampler state into HDF5.

        The serialised state should contain enough information that the
        best fit spectra can be reconstructed without any external files.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group in which all relevant datasets and
            attributes will be written.
        """
        raise NotImplementedError("Subclasses should implement this method.")

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct a sampler instance from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group created by `to_hdf5`.

        Returns
        -------
        Self
            The reconstructed template sampler.
        """
        raise NotImplementedError("Subclasses should implement this method.")


def _test_process_affinity(task_id: int) -> None:
    """
    Print the current process and its CPU affinity mask for debugging.

    Parameters
    ----------
    task_id : int
        An identifier for the worker task being inspected.
    """

    import psutil

    print(f"{task_id} : {psutil.Process()} : {psutil.Process().cpu_affinity()}")
