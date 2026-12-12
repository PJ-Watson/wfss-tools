"""Classes for sampling model seeds and spectral templates."""

import importlib
import io
import json
import multiprocessing
import multiprocessing.pool
from multiprocessing.managers import SharedMemoryManager
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from wfss_tools.grism import float_dtype

__all__ = [
    "TemplateSampler",
    # "GrizliTemplateSampler",
]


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
    _registry: dict[str, type["TemplateSampler"]] = {}
    _builtin_samplers: dict[str, tuple[str, str | None]] = {
        "bagpipes": ("wfss_tools.grism.bagpipes_utils", "bagpipes"),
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

    def initialise_process_pool(self, cpu_count: int) -> None:
        """
        Initialise a pool of processes.

        This is stored as a class attribute, to reduce the overhead of
        creating this each time it is needed.

        Parameters
        ----------
        cpu_count : int
            The number of processes to create.
        """

        self._process_pool = multiprocessing.Pool(
            processes=cpu_count,
        )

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
    def load_from_hdf5(cls, group: h5py.Group) -> "TemplateSampler":
        """
        Reconstruct the appropriate subclass from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group created by `to_hdf5`.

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
        return cls._registry[sampler_type].from_hdf5(group)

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


class GrizliTemplateSampler(TemplateSampler):
    """
    A version of `TemplateSampler` using empirical templates from `grizli`.

    Parameters
    ----------
    posterior_dir : Path
        The directory containing the ``*.h5`` region files used to
        determine the spatial region IDs.
    seed : int, optional
        The base seed for all sampling, by default ``2744``.
    cpu_count : int, optional
        The number of CPUs to use for multiprocessing. Defaults to the
        number returned by `~multiprocessing.cpu_count()`.
    cache_all_spectra : bool, optional
        Retained for interface compatibility with `TemplateSampler`
        subclasses, by default ``True``.
    veldisp : float, optional
        The velocity dispersion (FWHM in km/s) passed to
        `grizli.utils.load_templates` for narrow emission lines, by
        default ``50``.
    spec_wavs : NDArray[np.floating], optional
        The wavelengths onto which the templates will be sampled, in
        Angstroms. By default, this is set to
        ``np.arange(10000.0, 23000.0, 22.5)``, covering the full range of
        JWST/NIRISS.
    apply_R_curve : bool, optional
        Retained for interface compatibility with `TemplateSampler`
        subclasses, by default ``False``.
    redshift : float, optional
        The redshift at which the templates are evaluated and redshifted,
        by default ``0``.
    apply_IGM : bool, optional
        Whether to apply IGM attenuation when rescaling templates in
        `grizli.utils.array_templates`, by default ``True``.
    """

    sampler_type: str = "grizli"
    line_name_key: str = "grizli"

    def __init__(
        self,
        posterior_dir: Path,
        seed: int = 2744,
        cpu_count: int = multiprocessing.cpu_count(),
        cache_all_spectra: bool = True,
        veldisp: float = 50,
        spec_wavs: NDArray[np.floating] | None = None,
        apply_R_curve: bool = False,
        redshift: float = 0,
        apply_IGM: bool = True,
    ):
        """
        Initialise `GrizliTemplateSampler` and load redshifted `grizli` templates.
        """

        super().__init__(seed)

        self.cpu_count = cpu_count

        self.veldisp = veldisp
        if spec_wavs is None:
            spec_wavs = np.arange(10000.0, 23000.0, 22.5)
        self.spec_wavs = spec_wavs

        # Temporary hack, need to actually pass the region IDs through to start with.
        # Currently order may not be exactly the same between the MultiRegionFitter
        # and this class.
        self.posterior_ids = [f.stem for f in posterior_dir.glob("*.h5")]
        try:
            self.posterior_ids.sort(key=int)
        except:
            self.posterior_ids.sort()

        import grizli.utils as grizli_utils

        all_SpectrumTemplate = grizli_utils.load_templates(
            fwhm=self.veldisp,
            line_complexes=False,
            fsps_templates=False,
            full_line_list=[
                "BrA",
                "BrB",
                "BrG",
                "PfG",
                "PfD",
                "PaA",
                "PaB",
                "PaG",
                "PaD",
                "HeI-1083",
                "SIII",
                "OII-7325",
                "ArIII-7138",
                "SII",
                "NII",
                "Ha",
                "OI-6302",
                "HeI-5877",
                "OIII",
                "Hb",
                "OIII-4363",
                "Hg",
                "Hd",
                "H7",
                "H8",
                "H9",
                "H10",
                "NeIII-3867",
                "OII",
                "NeVI-3426",
                "NeV-3346",
                "MgII",
                "CIV-1549",
                "CIII-1906",
                "CIII-1908",
                "OIII-1663",
                "HeII-1640",
                "NIII-1750",
                "NIV-1487",
                "NV-1240",
                "Lya",
            ],
        )
        broad_SpectrumTemplate = grizli_utils.load_templates(
            fwhm=1000, line_complexes=False, fsps_templates=False
        )
        agn_SpectrumTemplate = grizli_utils.load_templates(
            fwhm=2500, line_complexes=False, fsps_templates=False
        )
        for k, v in broad_SpectrumTemplate.items():
            if "line" in k:
                all_SpectrumTemplate[f"line broad {k.removeprefix("line ")}"] = v
        for k, v in agn_SpectrumTemplate.items():
            if ("line" in k) and np.isin(k, ["line Ha", "line Hb", "line Hg"]):
                all_SpectrumTemplate[f"line agn {k.removeprefix("line ")}"] = v

        # z_SpectrumTemplate = []
        # for s_i, s in all_SpectrumTemplate:
        #     z_SpectrumTemplate.append(s.zscale(z=redshift))

        z_SpectrumTemplate = {
            k: v.zscale(z=redshift) for k, v in all_SpectrumTemplate.items()
        }

        self.temp_names = np.array(list(z_SpectrumTemplate.keys()))

        wave, self.temp_flux_arr, self.temp_is_line = grizli_utils.array_templates(
            z_SpectrumTemplate, wave=self.spec_wavs, z=redshift, apply_igm=apply_IGM
        )

        ok_temp = np.nansum(self.temp_flux_arr, axis=-1) > 0

        self.temp_names = self.temp_names[ok_temp]
        self.temp_flux_arr = self.temp_flux_arr[ok_temp]
        self.temp_is_line = self.temp_is_line[ok_temp]

        self.Ntemp = self.temp_flux_arr.shape[0]

    def gen_all_spectra_from_seeds(
        self,
        model_seeds: NDArray[np.int_],
        extra_region_idxs: NDArray[np.int_] | None = None,
        n_extra_samples: int = 0,
        shared_memory_manger: SharedMemoryManager | None = None,
        shared_memory_name: str | None = None,
        shared_memory_shape: tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> tuple[str, tuple[int, ...]] | None:
        """
        Generate all model spectra given a set of model seeds.

        Templates indexed by ``model_seeds`` in `self.temp_flux_arr` are
        tiled across all regions in `self.posterior_ids` and stored in
        `self.model_spectra`.

        Parameters
        ----------
        model_seeds : NDArray[np.int_]
            A 1D array of template indices in `self.temp_flux_arr`.
        extra_region_idxs : NDArray[np.int_] | None, optional
            Accepted for compatibility with `TemplateSampler`; currently
            unused by this subclass. By default ``None``.
        n_extra_samples : int, optional
            Accepted for compatibility with `TemplateSampler`; currently
            unused by this subclass. By default ``0``.
        shared_memory_manger : SharedMemoryManager | None, optional
            A manager used to allocate a shared memory buffer for
            `self.model_spectra` during multiprocessing, by default
            ``None``.
        shared_memory_name : str | None, optional
            The name of an existing shared memory block to populate
            instead of allocating a new one. Must be supplied together
            with ``shared_memory_shape``. By default ``None``.
        shared_memory_shape : tuple[int, ...] | None, optional
            The shape of the existing shared memory array corresponding
            to ``shared_memory_name``, by default ``None``.
        **kwargs : Any
            Any additional keyword arguments.

        Returns
        -------
        tuple[str, tuple[int, ...]] | None
            If ``shared_memory_manger`` is provided, returns
            ``(name, shape)`` containing the shared memory block name and
            array shape of the populated spectra. Otherwise returns
            ``None``.
        """

        # all_models = np.zeros(
        #     (
        #         len(self.posterior_ids),
        #         len(model_seeds) + len(extra_region_idxs) * n_extra_samples,
        #     )
        # )
        all_models = np.tile(model_seeds, (len(self.posterior_ids), 1))

        print(all_models.shape)
        all_models_shape = all_models.shape

        unique_models, unique_models_inv = np.unique(
            all_models.ravel(), return_inverse=True
        )

        self.model_spectra = self.temp_flux_arr[unique_models_inv]

        if shared_memory_manger is not None:
            if (shared_memory_name is not None) and (shared_memory_shape is not None):
                shm_model_spectra = multiprocessing.shared_memory.SharedMemory(
                    name=shared_memory_name, create=False
                )
                model_spectra_arr = np.ndarray(
                    shared_memory_shape, dtype=float_dtype, buffer=shm_model_spectra.buf
                )
            else:
                shared_memory_shape = (*all_models_shape, self.model_spectra.shape[-1])
                shm_model_spectra = shared_memory_manger.SharedMemory(
                    size=np.dtype(float_dtype).itemsize * np.prod(shared_memory_shape),
                )
                model_spectra_arr = np.ndarray(
                    shared_memory_shape,
                    dtype=float_dtype,
                    buffer=shm_model_spectra.buf,
                )
            model_spectra_arr[:] = self.model_spectra.reshape(
                shared_memory_shape
            ).astype(float_dtype)
            return shm_model_spectra.name, model_spectra_arr.shape

    def gen_emline_spectra(
        self,
        emline: str | ArrayLike | None,
    ) -> None:
        """
        Generate emission line spectra from the loaded `grizli` templates.

        Selects matching narrow, broad, and AGN line templates from
        `self.temp_flux_arr` (zeroing out continuum and unselected lines),
        tiles them across `self.posterior_ids`, and stores the result in
        `self.model_emline_spectra`.

        Parameters
        ----------
        emline : str | ArrayLike | None
            The `grizli` name(s) of one or more emission lines (e.g.
            ``"Ha"``, ``"OIII-5007"``, ``"Hb"``) to retain in the output
            spectra. If ``"line Ha"`` is present, ``"line NII"`` is also
            included; ``"OIII-5007"`` is mapped to ``"OIII"``. If
            ``None``, all emission line templates indicated by
            `self.temp_is_line` are included.
        """

        if emline is None:
            line_mask = self.temp_is_line
        else:
            line_mask = np.zeros_like(self.temp_names, dtype=bool)
            emline = np.atleast_1d(emline)
            if "line Ha" in emline:
                emline = np.concatenate([emline, ["line NII"]])
            for e in emline:
                if e == "OIII-5007":
                    e = "OIII"
                line_mask |= np.isin(
                    self.temp_names, [f"line {e}", f"line broad {e}", f"line agn {e}"]
                )

        print(f"{emline}, {self.temp_flux_arr[line_mask].shape=}")

        emline_temps = np.zeros_like(self.temp_flux_arr)
        emline_temps[line_mask] = self.temp_flux_arr[line_mask]

        print(emline_temps.shape)

        self.model_emline_spectra = np.tile(
            emline_temps,
            (len(self.posterior_ids), 1),
        )

        return

    def gen_model_seeds_from_iter(
        self, iter_seed: int, n_samples: int, n_extra_regions: int = 0, **kwargs: Any
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """
        Construct a list of model seeds for a given iteration.

        This class does not implement stochastic model variation, so each
        iteration returns sequential template indices starting from ``0``.

        Parameters
        ----------
        iter_seed : int
            The seed for a given iteration, typically the number of
            iterations already performed.
        n_samples : int
            The number of model seeds to generate.
        n_extra_regions : int, optional
            The number of additional regions that will be sampled, by
            default ``0``.
        **kwargs : Any
            Any additional keyword parameters.

        Returns
        -------
        model_seeds : NDArray[np.int_]
            The 1D array of template indices.
        extra_region_idxs : NDArray[np.int_]
            A zero-filled 1D array of length ``n_extra_regions``.
        """

        return np.arange(self.temp_flux_arr.shape[0])[:n_samples].astype(int), np.zeros(
            n_extra_regions, dtype=int
        )

        # self.initialise_process_pool(self.cpu_count)

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise empirical `grizli` templates and metadata to HDF5.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group in which datasets and attributes will be written.
        """

        group.attrs["sampler_type"] = self.sampler_type
        group.attrs["veldisp"] = self.veldisp
        group.attrs["seed"] = self.seed

        str_dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(
            "posterior_ids",
            data=np.asarray([str(x) for x in self.posterior_ids], dtype=object),
            dtype=str_dtype,
        )
        group.create_dataset(
            "temp_names",
            data=np.asarray([str(x) for x in self.temp_names], dtype=object),
            dtype=str_dtype,
        )
        group.create_dataset("spec_wavs", data=self.spec_wavs)
        group.create_dataset(
            "temp_flux_arr", data=self.temp_flux_arr, compression="gzip"
        )
        group.create_dataset("temp_is_line", data=self.temp_is_line)

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> Self:
        """
        Reconstruct `GrizliTemplateSampler` from a saved HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group written by `to_hdf5`.

        Returns
        -------
        Self
            A standalone `GrizliTemplateSampler` initialised with the
            saved templates and metadata.
        """

        obj = cls.__new__(cls)
        TemplateSampler.__init__(
            obj,
            n_regions=len(group["posterior_ids"]),
            seed=int(group.attrs.get("seed", 2744)),
        )
        obj.cpu_count = multiprocessing.cpu_count()
        obj.veldisp = float(group.attrs["veldisp"])
        obj.posterior_ids = list(group["posterior_ids"].asstr()[:])
        obj.temp_names = group["temp_names"].asstr()[:]
        obj.spec_wavs = group["spec_wavs"][:]
        obj.temp_flux_arr = group["temp_flux_arr"][:]
        obj.temp_is_line = group["temp_is_line"][:].astype(bool)
        obj.Ntemp = obj.temp_flux_arr.shape[0]
        return obj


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


if __name__ == "__main__":

    posterior_dir = Path(
        "/media/sharedData/data/2025_12_06_glass-a2744/glass_niriss_bcgs/"
        "reduction_v9-TEST/sed_fitting/pipes/posterior/"
        "3070_colour_3_10_jwst-nircam-f150w"
    )

    template_sampler = GrizliTemplateSampler(
        posterior_dir=posterior_dir, cache_all_spectra=False, redshift=1.33
    )

    model_seeds, extra_region_idxs = template_sampler.gen_model_seeds_from_iter(
        0, 56, 0
    )
    print(model_seeds)
    template_sampler.gen_all_spectra_from_seeds(
        model_seeds=model_seeds, extra_region_idxs=extra_region_idxs, n_extra_samples=0
    )
    print(template_sampler.model_spectra.shape)
    import matplotlib.pyplot as plt

    for k, t, u in zip(
        template_sampler.temp_names,
        template_sampler.temp_flux_arr,
        template_sampler.temp_is_line,
    ):
        if u and np.nansum(t) > 0:
            plt.plot(template_sampler.spec_wavs, t, label=k)

    plt.legend()

    # plt.imshow(np.log10(template_sampler.model_spectra[:len(model_seeds)]))
    # plt.show()
    # for t in template_sampler.model_spectra[:len(model_seeds)][template_sampler.is_line]:
    #     plt.plot(template_sampler.spec_wavs, t)
    plt.show()
    # print(template_sampler.model_params.shape)
    template_sampler.gen_emline_spectra(
        # emline=["H  1  6562.80A", "N  2  6583.45A", "N  2  6548.05A"]
        # emline=["H  1  6562.80A"]
        None
    )
    print(template_sampler.model_emline_spectra.shape)

    # import matplotlib.pyplot as plt

    # for i, (m, l) in enumerate(
    #     zip(template_sampler.model_spectra, template_sampler.model_emline_spectra)
    # ):
    #     if i > 10:
    #         continue
    #     plt.plot(template_sampler.spec_wavs, m - l)

    # plt.xlim(xmin=1e4, xmax=2.3e4)
    # plt.show()

    # exit()
