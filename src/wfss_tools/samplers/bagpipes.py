"""Bagpipes posterior template sampler for spatially-resolved fitting."""

import ast
import multiprocessing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import repeat
from multiprocessing.managers import SharedMemoryManager
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np
from bagpipes import config
from bagpipes_extended.sed.specgen import BagpipesSpecGenerator, air_to_vac

# Grizli is much faster, but shouldn't be a required dependency
try:
    from grizli.utils_numba.interp import interp_conserve_c as interp_conserve_flux
except ImportError:
    from spectres import spectres

    interp_conserve_flux = partial(spectres, fill=0.0)

from numpy.typing import ArrayLike, NDArray

from wfss_tools.config import ConfigSection, resolve_n_cores, validate_number
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.utils import (
    configure_worker_environment,
    dumps_numpy_json,
    float_dtype,
    get_mp_context,
    limit_threadpools,
    loads_numpy_json,
)

__all__ = ["BagpipesSamplerConfig", "BagpipesTemplateSampler", "init_bagpipes_spec_gen"]


def _is_seq(value: Any) -> bool:
    """Return ``True`` for non-string, non-mapping iterables."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    return isinstance(value, Sequence) or hasattr(value, "__iter__")


def _validate_r_curve(value: Any) -> list[list[float]] | bool | None:
    """Validate ``sampler.bagpipes.r_curve``."""
    if value is None:
        return None
    if isinstance(value, bool):
        if value:
            raise ValueError(
                "`sampler.bagpipes.r_curve` cannot be True; pass False to strip an "
                "existing R_curve, None to preserve it, or a 2D (wavelength, R) sequence."
            )
        return False
    if not _is_seq(value):
        raise ValueError(
            "`sampler.bagpipes.r_curve` must be None, False, or a 2D sequence of "
            "(wavelength, R) pairs."
        )
    rows_raw = list(value)
    if not rows_raw:
        raise ValueError("`sampler.bagpipes.r_curve` must not be empty.")
    rows: list[list[float]] = []
    for row in rows_raw:
        if not _is_seq(row):
            raise ValueError(
                "`sampler.bagpipes.r_curve` must be a 2D sequence with shape (n_pts, 2)."
            )
        pair = list(row)
        if len(pair) != 2:
            raise ValueError(
                f"`sampler.bagpipes.r_curve` rows must each have length 2, got {len(pair)}."
            )
        rows.append(
            [
                float(
                    validate_number(
                        pair[0],
                        "sampler.bagpipes.r_curve[:, 0]",
                        strictly_positive=True,
                    )
                ),
                float(
                    validate_number(
                        pair[1],
                        "sampler.bagpipes.r_curve[:, 1]",
                        strictly_positive=True,
                    )
                ),
            ]
        )
    return rows


@dataclass
class BagpipesSamplerConfig(ConfigSection):
    """
    Plugin-specific configuration schema for ``[sampler.bagpipes]``.

    Attributes
    ----------
    r_curve : list[list[float]] | bool | None
        Optional spectral resolution override passed to
        `BagpipesTemplateSampler` (``False`` removes an existing curve;
        ``None`` preserves it).
    """

    r_curve: list[list[float]] | bool | None = None

    def __post_init__(self) -> None:
        self.r_curve = _validate_r_curve(self.r_curve)


def init_bagpipes_spec_gen(
    fit_instructions: dict, veldisp: float, spec_wavs: NDArray[np.floating]
):
    """
    Initialise an instance of the bagpipes spectral generator.

    This is used to separate data within multiprocessing.

    Parameters
    ----------
    fit_instructions : dict
        A dictionary containing information about the model to be
        generated.
    veldisp : float
        The velocity dispersion of the model galaxy in km/s.
    spec_wavs : ndarray of float, shape (n_wavs,)
        The wavelengths onto which the spectrum will be sampled, in
        Angstroms.
    """

    configure_worker_environment(1, suppress_tqdm=False, suppress_ansi=False)

    global spec_generator
    spec_generator = BagpipesSpecGenerator(
        fit_instructions=fit_instructions, veldisp=veldisp, spec_wavs=spec_wavs
    )


class BagpipesTemplateSampler(TemplateSampler):
    """
    A subclass of TemplateSampler to be used with SED fits from `bagpipes`.

    Parameters
    ----------
    posterior_ids : array_like, shape (n_regions,)
        IDs for the posterior files, corresponding to each spatial region.
    fit_instructions : dict, optional
        Model configuration dictionary passed to `BagpipesSpecGenerator`.
    posterior_dir : Path, optional
        The directory containing the posterior ``*.h5`` files.
    seed : int, optional
        The base seed for all sampling, by default ``2744``.
    cpu_count : int, optional
        The number of CPUs to use for multiprocessing. ``1`` runs only on a
        single process without creating a multiprocessing pool, whilst
        negative values resolve via `~wfss_tools.config.resolve_n_cores`
        to the process CPU affinity count. By default ``-1``.
    cache_all_spectra : bool, optional
        If ``True`` (default), then on initialisation all possible spectra
        will be pre-generated. If ``False``, these will be generated and
        cached on-the-fly during sampling. Which is more efficient depends
        on whether the total number of unique spectra is substantially
        lower than the number of spectra that may be sampled during
        fitting.

        TODO: Inlcude this explanation somewhere
        Why not cache spectra when generating the model atlas? bagpipes
        speed depends on the spectral resolution. Broad and medium band
        photometry is much faster than for a 2x oversampled NIRISS
        spectrum.
    veldisp : float, optional
        The velocity dispersion of the model galaxy in km/s, by default
        ``50``.
    spec_wavs : ndarray of float, shape (n_wavs,), optional
        The wavelengths onto which the spectrum will be sampled, in
        Angstroms. By default, this is set to
        ``np.arange(10000.0, 23000.0, 22.5)``, covering the full range of
        JWST/NIRISS.
    r_curve : ndarray of float or bool, shape (n_pts, 2), optional
        Optional override for ``fit_instructions["R_curve"]`` when
        generating spectra. If ``None`` (default), any ``"R_curve"`` entry
        already present in ``fit_instructions`` is preserved unchanged. If
        a 2D ``(wavelength, R)`` array is supplied, it replaces any
        existing ``"R_curve"``. If ``False``, any existing ``"R_curve"``
        entry is removed.
    """

    sampler_type: str = "bagpipes"
    line_name_key: str = "cloudy"
    config_cls: type[ConfigSection] = BagpipesSamplerConfig

    def __init__(
        self,
        posterior_ids: ArrayLike,
        fit_instructions: dict | None = None,
        posterior_dir: Path | None = None,
        seed: int = 2744,
        cpu_count: int = -1,
        cache_all_spectra: bool = True,
        veldisp: float = 50,
        spec_wavs: NDArray[np.floating] | None = None,
        r_curve: NDArray[np.floating] | bool | None = None,
    ):

        super().__init__(n_regions=len(posterior_ids), seed=seed)

        self.base_rng = np.random.Generator(np.random.PCG64(self.seed))

        self.posterior_ids = posterior_ids
        self.posterior_dir = posterior_dir
        self.cpu_count = resolve_n_cores(cpu_count)

        self.cache_all_spectra = cache_all_spectra

        if spec_wavs is None:
            spec_wavs = np.arange(10000.0, 23000.0, 22.5)
        self.spec_wavs = spec_wavs

        if fit_instructions is not None:
            self.fit_instructions = fit_instructions
        elif posterior_dir is not None:
            self.fit_instructions = self.load_fit_instructions(
                posterior_dir / f"{self.posterior_ids[0]}.h5"
            )
        else:
            raise ValueError(
                "One of `fit_instructions` or `posterior_dir` must be supplied in "
                "order to initialise an instance of this class."
            )

        if r_curve is not None:
            if isinstance(r_curve, bool):
                if r_curve:
                    raise ValueError(
                        "Pass a 2D (wavelength, R) array to `r_curve`, `False` to "
                        "remove an existing curve, or `None` to keep "
                        "`fit_instructions` unchanged."
                    )
                self.fit_instructions = dict(self.fit_instructions)
                self.fit_instructions.pop("R_curve", None)
            else:
                self.fit_instructions = dict(self.fit_instructions)
                self.fit_instructions["R_curve"] = np.asarray(r_curve)

        self.veldisp = veldisp

        with limit_threadpools(self.cpu_count):
            self.dummy_spec_gen = BagpipesSpecGenerator(
                self.fit_instructions, self.veldisp, self.spec_wavs
            )

        self.model_comp = self.dummy_spec_gen.model_components

        self.param_names = self.dummy_spec_gen.params

        posterior_paths = [posterior_dir / f"{i}.h5" for i in self.posterior_ids]
        if self.cpu_count <= 1 or len(posterior_paths) <= 1:
            params_lists = [self.load_model_params(p) for p in posterior_paths]
        else:
            self.initialise_process_pool(self.cpu_count)
            params_lists = self.process_pool.map(
                self.load_model_params,
                posterior_paths,
            )

        params_array = np.ascontiguousarray(
            np.concatenate(params_lists, axis=0), dtype=np.float64
        )

        # Normalise all masses to the median.
        # This allows templates to be close enough to their unnormalised
        # values (avoiding very large/small coefficients during the fit),
        # whilst minimising the number of unique templates to generate.
        for p_i, p in enumerate(self.param_names):
            if "massformed" in p:
                params_array[:, p_i] = np.nanmedian(params_array[:, p_i])

        # Ensure that -0.0 is read as +0.0, before getting unique values
        params_array += 0.0

        void_params = self._as_void_rows(params_array)
        _, unique_idx, inv = np.unique(
            void_params, return_index=True, return_inverse=True
        )

        self.all_model_params = np.ascontiguousarray(params_array[unique_idx])
        self._all_model_params_void = self._as_void_rows(self.all_model_params)
        self._all_model_params_sorter = np.argsort(self._all_model_params_void)

        self.posterior_params_map = inv.reshape(len(params_lists), -1)

        self.line_names = np.array(config.line_names)
        self.line_wavs_rf = np.array(config.line_wavs)

        n_unique = len(self.all_model_params)
        self.all_model_spectra = np.empty(
            (n_unique, len(self.spec_wavs)), dtype=float_dtype
        )
        self.all_model_line_fluxes = np.empty(
            (n_unique, len(self.line_names)), dtype=np.float64
        )
        self._cached_mask = np.zeros(n_unique, dtype=bool)

        if self.cache_all_spectra:
            self._populate_cache_indices(np.arange(n_unique, dtype=np.intp))
            self.close()

    def _populate_cache_indices(self, unique_idxs: NDArray[np.intp]) -> None:
        """
        Synthesise and cache any `all_model_params` rows not yet evaluated.

        Parameters
        ----------
        unique_idxs : ndarray of int, shape (n_unique,)
            Row indices into `self.all_model_params` to evaluate, if not
            already cached.
        """

        missing = unique_idxs[~self._cached_mask[unique_idxs]]
        if len(missing) == 0:
            return

        params_to_run = self.all_model_params[missing]
        if self.cpu_count <= 1 or len(missing) == 1:
            gen = self.dummy_spec_gen
            with limit_threadpools(self.cpu_count):
                results = [
                    gen.sample_spec(p, return_line_fluxes=True) for p in params_to_run
                ]
        else:
            if (
                not hasattr(self, "_process_pool")
                or getattr(self, "_process_pool_size", None) != self.cpu_count
            ):
                self.initialise_process_pool(self.cpu_count)
            results = self.process_pool.map(
                self.worker_gen_spec_and_fluxes, params_to_run
            )

        spec_lists, line_flux_dicts = zip(*results)
        self.all_model_spectra[missing] = np.asarray(spec_lists, dtype=float_dtype)
        self.all_model_line_fluxes[missing] = np.array(
            [[d.get(k, np.nan) for k in self.line_names] for d in line_flux_dicts],
            dtype=np.float64,
        )
        self._cached_mask[missing] = True

    @staticmethod
    def _as_void_rows(arr: NDArray[np.floating]) -> NDArray[np.void]:
        """
        View a 2D numeric array as a 1D array of fixed-size row records.

        Enables O(N log N) level `np.unique`, `np.argsort`, and
        `np.searchsorted` operations across parameter rows, without
        string serialization.

        Parameters
        ----------
        arr : ndarray of float, shape (n_rows, n_cols)
            A 2D numeric array whose rows will be viewed as fixed-size
            records.

        Returns
        -------
        void_rows : ndarray of void, shape (n_rows,)
            A 1D view of ``arr`` with each row packed into a single
            ``np.void`` element.
        """
        arr_c = np.ascontiguousarray(arr, dtype=np.float64) + 0.0
        row_dtype = np.dtype((np.void, arr_c.dtype.itemsize * arr_c.shape[1]))
        return arr_c.view(row_dtype).ravel()

    def _ensure_spec_gen_metadata(self) -> None:
        """Lazily initialise `dummy_spec_gen` and line tables after HDF5 restore."""
        if not hasattr(self, "line_names"):
            self.line_names = np.array(config.line_names)
        if not hasattr(self, "line_wavs_rf"):
            self.line_wavs_rf = np.array(config.line_wavs)
        if not hasattr(self, "dummy_spec_gen"):
            self.dummy_spec_gen = BagpipesSpecGenerator(
                self.fit_instructions, self.veldisp, self.spec_wavs
            )
            self.model_comp = self.dummy_spec_gen.model_components
            self.param_names = self.dummy_spec_gen.params

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serialise the best-fit Bagpipes parameters, line fluxes, and spectra.

        Parameters
        ----------
        group : h5py.Group
            Target HDF5 group in which datasets and attributes will be written.
        """
        group.attrs["sampler_type"] = self.sampler_type
        group.attrs["veldisp"] = self.veldisp
        group.attrs["seed"] = self.seed
        group.attrs["fit_instructions_json"] = dumps_numpy_json(self.fit_instructions)

        group.create_dataset("posterior_ids", data=np.asarray(self.posterior_ids))
        group.create_dataset("spec_wavs", data=np.asarray(self.spec_wavs))

        if hasattr(self, "model_params") and self.model_params is not None:
            group.create_dataset(
                "model_params",
                data=np.asarray(self.model_params, dtype=np.float64),
            )

        if hasattr(self, "model_line_fluxes") and self.model_line_fluxes is not None:
            group.create_dataset(
                "model_line_fluxes",
                data=np.asarray(self.model_line_fluxes),
                compression="gzip",
            )

        if hasattr(self, "model_spectra") and self.model_spectra is not None:
            group.create_dataset(
                "model_spectra",
                data=np.asarray(self.model_spectra),
                compression="gzip",
            )

    @classmethod
    def from_hdf5(cls, group: h5py.Group, cpu_count: int = 1) -> Self:
        """
        Reconstruct `BagpipesTemplateSampler` without needing posterior files.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group written by `to_hdf5`.
        cpu_count : int, optional
            Default worker count stored on the restored sampler. ``1`` runs
            in-process without creating a multiprocessing pool. By default
            ``1``.

        Returns
        -------
        Self
            A standalone `BagpipesTemplateSampler` ready for `gen_emline_spectra`
            or full spectral regeneration.
        """
        obj = cls.__new__(cls)
        posterior_ids = group["posterior_ids"][:]
        seed = int(group.attrs.get("seed", 2744))
        TemplateSampler.__init__(obj, n_regions=len(posterior_ids), seed=seed)

        obj.posterior_ids = posterior_ids
        obj.posterior_dir = None
        obj.cpu_count = resolve_n_cores(cpu_count)
        obj.veldisp = float(group.attrs["veldisp"])
        obj.spec_wavs = group["spec_wavs"][:]
        obj.fit_instructions = loads_numpy_json(group.attrs["fit_instructions_json"])
        obj.cache_all_spectra = True
        obj._cached_mask = np.empty(0, dtype=bool)

        if "model_params" in group:
            dset = group["model_params"]
            if h5py.check_string_dtype(dset.dtype) is not None:
                # Backward-compatible parse if loading a legacy string-encoded file
                raw_strs = dset.asstr()[:]
                obj.model_params = np.asarray(
                    [ast.literal_eval(s) for s in raw_strs.ravel()],
                    dtype=np.float64,
                )
            else:
                obj.model_params = np.asarray(dset[:], dtype=np.float64)

        if "model_line_fluxes" in group:
            obj.model_line_fluxes = group["model_line_fluxes"][:]

        if "model_spectra" in group:
            obj.model_spectra = group["model_spectra"][:]

        return obj

    def gen_all_spectra_from_seeds(
        self,
        model_seeds: NDArray[np.int_],
        extra_region_idxs: NDArray[np.int_] | None = None,
        n_extra_samples: int = 0,
        return_params: bool = False,
        shared_memory_manger: SharedMemoryManager | None = None,
        shared_memory_name: str | None = None,
        shared_memory_shape: tuple[int, ...] | None = None,
        **kwargs,
    ) -> tuple[str, tuple[int, ...]] | NDArray[np.float64] | None:
        """
        Generate all model spectra given a set of model seeds.

        Optionally, generate ``n_extra_samples`` for each extra region
        enumerated in ``extra_region_idxs``. The resulting spectra,
        emission line fluxes, and parameter vectors are stored in
        `self.model_spectra`, `self.model_line_fluxes`, and
        `self.model_params`, respectively. If the instance was restored
        from HDF5 without posterior files, cached spectra are reused
        directly.

        Parameters
        ----------
        model_seeds : ndarray of int, shape (n_samples,)
            A 1D array of sample indices within each region's posterior
            to evaluate.
        extra_region_idxs : ndarray of int, shape (n_extra_regions,), optional
            Index offsets specifying additional spatial regions from
            which to draw extra posterior samples for each region, by
            default ``None``.
        n_extra_samples : int, optional
            The number of seeds from ``model_seeds`` to sample for each
            additional region in ``extra_region_idxs``, by default ``0``.
            Must not exceed the length of ``model_seeds``.
        return_params : bool, optional
            If ``True``, return the selected parameter array without
            generating spectra or updating instance attributes. By
            default ``False``.
        shared_memory_manger : SharedMemoryManager, optional
            A manager used to allocate a shared memory buffer for
            `self.model_spectra` during multiprocessing, by default
            ``None``.
        shared_memory_name : str, optional
            The name of an existing shared memory block to populate
            instead of allocating a new one. Must be supplied together
            with ``shared_memory_shape``. By default ``None``.
        shared_memory_shape : tuple of int, optional
            The shape of the existing shared memory array corresponding
            to ``shared_memory_name``, by default ``None``.
        **kwargs : dict
            Any additional keyword parameters.

        Returns
        -------
        shm_info : tuple of (str, tuple of int) or None
            If ``shared_memory_manger`` is provided, returns
            ``(name, shape)`` containing the shared memory block name and
            array shape of the populated spectra. Otherwise returns
            ``None``.
        selected_params : ndarray of float, shape (n_regions, n_total_samples, n_params)
            Returned instead of ``shm_info`` when ``return_params`` is
            ``True``.
        """
        # If restored from HDF5 without posterior_dir, reuse cached best-fit spectra
        if (
            getattr(self, "posterior_dir", None) is None
            and not hasattr(self, "posterior_params_map")
            and hasattr(self, "model_spectra")
        ):
            if return_params:
                return self.model_params
            if shared_memory_manger is not None:
                if (shared_memory_name is not None) and (
                    shared_memory_shape is not None
                ):
                    shm_model_spectra = multiprocessing.shared_memory.SharedMemory(
                        name=shared_memory_name, create=False
                    )
                    model_spectra_arr = np.ndarray(
                        shared_memory_shape,
                        dtype=float_dtype,
                        buffer=shm_model_spectra.buf,
                    )
                else:
                    shared_memory_shape = (
                        len(self.posterior_ids),
                        -1,
                        self.model_spectra.shape[-1],
                    )
                    shm_model_spectra = shared_memory_manger.SharedMemory(
                        size=np.dtype(float_dtype).itemsize * self.model_spectra.size,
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
            return

        assert n_extra_samples <= len(model_seeds), (
            "The number of models per additional region cannot "
            "exceed the number of model seeds generated."
        )

        # Simple case: no extra samples
        # These are the indices of `self.all_model_params`, which
        # contains the actual model parameters. That array contains
        # only unique values, whilst this is not guaranteed to.
        all_models = self.posterior_params_map[:, model_seeds]

        if (
            (extra_region_idxs is not None)
            and (len(extra_region_idxs) > 0)
            and (n_extra_samples > 0)
        ):
            extra_ids = np.tile(
                np.arange(len(self.posterior_ids))[:, np.newaxis, np.newaxis],
                (1, len(extra_region_idxs), n_extra_samples),
            )

            # Ensure that the indexes don't exceed the length of the array
            extra_ids = np.remainder(
                extra_ids + extra_region_idxs[np.newaxis, :, np.newaxis],
                len(self.posterior_ids),
            )

            extra_models = self.posterior_params_map[
                extra_ids, model_seeds[:n_extra_samples]
            ].reshape((len(self.posterior_ids), -1))

            all_models = np.concatenate((all_models, extra_models), axis=-1)

        if return_params:
            return self.all_model_params[all_models]

        all_models_shape = all_models.shape

        unique_models, unique_models_inv = np.unique(
            all_models.ravel(), return_inverse=True
        )

        # Keep 2D (n_unique_models, n_params) shape intact
        self.last_model_ids = all_models
        unique_models, unique_models_inv = np.unique(
            all_models.ravel(), return_inverse=True
        )
        self._populate_cache_indices(unique_models)

        self.model_spectra = self.all_model_spectra[unique_models][unique_models_inv]
        self.model_line_fluxes = self.all_model_line_fluxes[unique_models][
            unique_models_inv
        ]
        self.model_params = self.all_model_params[unique_models][unique_models_inv]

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
            if self.model_spectra.dtype == float_dtype:
                model_spectra_arr.flat = self.model_spectra.flat
            else:
                model_spectra_arr[:] = self.model_spectra.reshape(
                    shared_memory_shape
                ).astype(float_dtype)
            return shm_model_spectra.name, model_spectra_arr.shape

        return

    def gen_spectra_from_params(
        self, params_array: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], NDArray[np.float64]]:
        """
        Generate resampled spectra from a 2D array of bagpipes parameters.

        If all models were already generated, this simply returns the
        relevant portions of those arrays.

        Parameters
        ----------
        params_array : ndarray of float, shape (m, n_params)
            A 2D array of model parameter vectors, following the setup
            specified in `self.fit_instructions`.

        Returns
        -------
        model_spectra : ndarray of float, shape (m, n_wavs)
            An array of resampled spectra, for ``m`` models in
            ``params_array``. The length of the spectra ``n_wavs`` is
            determined by ``self.spec_wavs``.
        model_line_fluxes : ndarray of float, shape (m, n_lines)
            An array of emission line fluxes, for ``m`` models in
            ``params_array`` and ``n_lines`` emission lines in
            `bagpipes.config.line_names`.
        """

        self.model_params = np.atleast_2d(np.asarray(params_array, dtype=np.float64))

        # Check if we already computed all possible spectra
        if getattr(self, "all_model_spectra", None) is not None:
            all_void = getattr(
                self,
                "_all_model_params_void",
                self._as_void_rows(self.all_model_params),
            )
            sorter = getattr(self, "_all_model_params_sorter", np.argsort(all_void))
            query_void = self._as_void_rows(self.model_params)

            sorted_pos = np.searchsorted(all_void, query_void, sorter=sorter)
            valid = sorted_pos < len(all_void)
            arr_idxs = np.empty(len(query_void), dtype=np.intp)
            arr_idxs[valid] = sorter[sorted_pos[valid]]

            if not np.all(valid) or not np.array_equal(all_void[arr_idxs], query_void):
                raise ValueError(
                    "One or more requested parameter vectors were not found in "
                    "`self.all_model_params`."
                )

            return (
                self.all_model_spectra[arr_idxs],
                self.all_model_line_fluxes[arr_idxs],
            )

        self._ensure_spec_gen_metadata()

        if self.cpu_count <= 1 or len(self.model_params) <= 1:
            gen = self.dummy_spec_gen
            with limit_threadpools(self.cpu_count):
                results = [
                    gen.sample_spec(p, return_line_fluxes=True)
                    for p in self.model_params
                ]
        else:
            if (
                not hasattr(self, "_process_pool")
                or getattr(self, "_process_pool_size", None) != self.cpu_count
            ):
                self.initialise_process_pool(self.cpu_count)
            results = self.process_pool.map(
                self.worker_gen_spec_and_fluxes,
                self.model_params,
            )

        spec_lists, line_flux_dicts = zip(*results)

        model_spectra = np.array(spec_lists)
        del spec_lists

        merged_line_flux_dict = {
            k: [d.get(k, np.nan) for d in line_flux_dicts] for k in self.line_names
        }
        model_line_fluxes = np.array(list(merged_line_flux_dict.values())).T
        del merged_line_flux_dict, line_flux_dicts

        return model_spectra, model_line_fluxes

    def gen_emline_spectra(
        self,
        emline: str | ArrayLike | None,
        cpu_count: int | None = None,
    ) -> None:
        """
        Generate emission line spectra from `self.model_params`.

        This method expects both `self.model_params` and
        `self.model_line_fluxes` to exist, so must typically be run after
        `self.gen_spectra_from_params()`, or
        `self.gen_all_spectra_from_seeds()`.

        Parameters
        ----------
        emline : str or array_like of str, shape (n_lines,), optional
            The names of one or more emission lines, for which a resampled
            spectrum will be calculated on the same wavelength grid as
            `self.model_spectra`. The names are based on the
            `Cloudy <https://www.nublado.org/>`__ naming convention (see
            `here
            <https://bagpipes.readthedocs.io/en/latest/model_galaxies.html\
#getting-observables-line-fluxes>`__
            for more details). If ``None``, then all emission lines will
            be modelled.
        cpu_count : int or None, optional
            Number of worker processes for wavelength resampling. ``1``
            runs strictly in-process without spawning a pool; ``None``
            (default) uses ``self.cpu_count``; negative values resolve via
            `~wfss_tools.config.resolve_n_cores`.
        """
        eff_cpu_count = (
            self.cpu_count if cpu_count is None else resolve_n_cores(cpu_count)
        )
        with limit_threadpools(eff_cpu_count):
            self._ensure_spec_gen_metadata()

            if emline is None:
                emline = self.line_names.copy()

            # Ensure that emission lines will always be an array
            emline = np.atleast_1d(emline)

            if not (
                hasattr(self, "model_params")
                and hasattr(self, "model_line_fluxes")
                and (len(self.model_params) == len(self.model_line_fluxes))
            ):
                raise ValueError(
                    "Either the model parameters or the line fluxes have not "
                    "been initialised correctly."
                )

            self.emline = emline

            params_2d = np.atleast_2d(np.asarray(self.model_params, dtype=np.float64))
            void_rows = self._as_void_rows(params_2d)
            _, unique_idxs, unique_inv = np.unique(
                void_rows, return_index=True, return_inverse=True
            )
            unique_params = params_2d[unique_idxs]
            unique_line_fluxes = self.model_line_fluxes[unique_idxs]

            use_pool = eff_cpu_count > 1 and len(unique_params) > 1
            if use_pool and (
                not hasattr(self, "_process_pool")
                or getattr(self, "_process_pool_size", None) != eff_cpu_count
            ):
                self.initialise_process_pool(eff_cpu_count)

            try:
                model_wavs_rf = self.dummy_spec_gen.model_gal.wavelengths
            except Exception:
                self.dummy_spec_gen.sample_spec(unique_params[0])
                model_wavs_rf = self.dummy_spec_gen.model_gal.wavelengths

            if "redshift" in self.param_names:
                z_idx = int((np.array(self.param_names) == "redshift").argmax())
                model_redshifts = unique_params[:, z_idx]

            # Find the exact index of each emission line name
            # (order must be preserved)
            sorter = np.argsort(self.line_names)
            emline_idxs = sorter[
                np.searchsorted(self.line_names, emline, sorter=sorter)
            ]

            emline_wavs_rf = self.line_wavs_rf[emline_idxs] * (
                1 + (self.model_comp["nebular"].get("velshift", 0) / (3 * 10**5))
            )

            wav_idxs = np.abs(model_wavs_rf[:, np.newaxis] - emline_wavs_rf).argmin(
                axis=0
            )

            line_templates = np.zeros((len(unique_params), len(model_wavs_rf)))

            for wav_idx, line_idx in zip(wav_idxs, emline_idxs):
                width = (model_wavs_rf[wav_idx + 1] - model_wavs_rf[wav_idx - 1]) / 2

                line_templates[:, wav_idx] += unique_line_fluxes[:, line_idx] / width

            # Replicate the same sampling used within bagpipes
            if "veldisp" in list(self.model_comp):
                vres = 3 * 10**5 / config.R_spec / 2.0
                sigma_pix = self.model_comp["veldisp"] / vres
                k_size = 4 * int(sigma_pix + 1)
                x_kernel_pix = np.arange(-k_size, k_size + 1)

                kernel = np.exp(-(x_kernel_pix**2) / (2 * sigma_pix**2))
                kernel /= np.trapezoid(kernel)  # Explicitly normalise kernel

                model_wavs_rf = model_wavs_rf[k_size:-k_size]

                convolved_line_templates = np.apply_along_axis(
                    np.convolve, -1, line_templates, kernel, mode="valid"
                )

            else:
                convolved_line_templates = line_templates

            redshifted_wavs = (1 + model_redshifts)[:, np.newaxis] * model_wavs_rf

            if "R_curve" in list(self.model_comp):
                oversample = 4  # Number of samples per FWHM at resolution R
                new_wavs = self.dummy_spec_gen.model_gal._get_R_curve_wav_sampling(
                    oversample=oversample
                )

                if use_pool:
                    resampled_spectra = np.array(
                        self.process_pool.starmap(
                            interp_conserve_flux,
                            zip(
                                repeat(new_wavs),
                                redshifted_wavs,
                                convolved_line_templates,
                            ),
                        )
                    )
                else:
                    resampled_spectra = np.array(
                        [
                            interp_conserve_flux(new_wavs, w, f)
                            for w, f in zip(redshifted_wavs, convolved_line_templates)
                        ]
                    )

                redshifted_wavs = np.tile(
                    new_wavs[np.newaxis, :], (resampled_spectra.shape[0], 1)
                )

                sigma_pix = oversample / 2.35  # sigma width of kernel in pixels
                k_size = 4 * int(sigma_pix + 1)
                x_kernel_pix = np.arange(-k_size, k_size + 1)

                kernel = np.exp(-(x_kernel_pix**2) / (2 * sigma_pix**2))
                kernel /= np.trapezoid(kernel)  # Explicitly normalise kernel

                # Disperse non-uniformly sampled spectrum
                # spectrum = np.convolve(spectrum, kernel, mode="valid")
                convolved_line_templates = np.apply_along_axis(
                    np.convolve, -1, resampled_spectra, kernel, mode="valid"
                )
                redshifted_wavs = redshifted_wavs[:, k_size:-k_size]

            vac_redshifted_wavs = air_to_vac(redshifted_wavs)

            if use_pool:
                self.model_emline_spectra = np.array(
                    self.process_pool.starmap(
                        interp_conserve_flux,
                        zip(
                            repeat(self.spec_wavs),
                            vac_redshifted_wavs,
                            convolved_line_templates,
                        ),
                    )
                )
            else:
                self.model_emline_spectra = np.array(
                    [
                        interp_conserve_flux(self.spec_wavs, w, f)
                        for w, f in zip(vac_redshifted_wavs, convolved_line_templates)
                    ]
                )

            self.model_emline_spectra /= (1 + model_redshifts)[:, np.newaxis]

            self.model_emline_spectra = self.model_emline_spectra[unique_inv]

            if self.dummy_spec_gen.model_gal.spec_units == "mujy":
                self.model_emline_spectra /= (
                    10**-29 * 2.9979 * 10**18 / self.spec_wavs**2
                )

    @staticmethod
    def worker_gen_spec_and_fluxes(
        param_vector: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], dict[str, float]]:
        """
        Generate a spectrum and emission line fluxes using `bagpipes`.

        Parameters
        ----------
        param_vector : ndarray of float, shape (n_params,)
            A 1D float array of input model parameters.

        Returns
        -------
        model_spectrum : ndarray of float, shape (n_wavs,)
            The model spectrum, generated on the wavelength grid used to
            initialise `spec_generator`.
        line_fluxes : dict
            The names and fluxes of all emission lines in the model
            spectrum.
        """
        return spec_generator.sample_spec(param_vector, return_line_fluxes=True)

    @staticmethod
    def load_model_params(posterior_path: Path) -> NDArray[np.float64]:
        """
        Load a 2D array of samples from a bagpipes posterior object.

        Each row in the array is an array of the input model parameters.

        Parameters
        ----------
        posterior_path : Path
            The path of the posterior object.

        Returns
        -------
        ndarray of float, shape (n_samples, n_params)
            A 2D array of model parameters.
        """

        with h5py.File(posterior_path, "r") as post_file:
            samples2d = np.array(post_file["samples2d"], dtype=np.float64)

        return samples2d

    @staticmethod
    def load_fit_instructions(posterior_path: Path) -> dict:
        """
        Load the bagpipes fit instructions from a posterior object.

        Parameters
        ----------
        posterior_path : Path
            The path of the posterior object.

        Returns
        -------
        dict
            The fit instructions as a key/value dictionary.
        """

        with h5py.File(posterior_path, "r") as test_post:
            fit_info_str = test_post.attrs["fit_instructions"]
            fit_info_str = fit_info_str.replace("array", "np.array")
            fit_info_str = fit_info_str.replace("float", "np.float")
            fit_info_str = fit_info_str.replace("np.np.", "np.")
            fit_instructions = eval(fit_info_str)

        return fit_instructions

    # Cache the model seeds in self
    # e.g. calling `self.sample_spec_from_iter(iter_seed, posterior_id)`
    # checks if self.model_seeds[iter_seed] already exists

    def gen_model_seeds_from_iter(
        self, iter_seed: int, n_samples: int, n_extra_regions: int = 0, **kwargs
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """
        Construct a list of model seeds for a given iteration.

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
        **kwargs : dict
            Any additional keyword parameters.

        Returns
        -------
        model_seeds : ndarray of int, shape (n_samples,)
            The list of model seeds.
        extra_region_idxs : ndarray of int, shape (n_extra_regions,)
            The indices of the additional regions to sample.
        """

        iter_rng = np.random.Generator(np.random.PCG64(self.seed + iter_seed))

        model_seeds = iter_rng.choice(
            np.arange(self.posterior_params_map.shape[-1]),
            size=n_samples,
            replace=False,
        ).astype(int)

        extra_region_idxs = iter_rng.choice(
            np.arange(len(self.posterior_ids)),
            size=n_extra_regions,
            replace=False if n_extra_regions <= len(self.posterior_ids) else True,
        ).astype(int)

        return model_seeds, extra_region_idxs

    def initialise_process_pool(
        self,
        cpu_count: int,
        *,
        start_method: str | None = None,
    ) -> None:
        """
        Initialise a pool of processes.

        This is stored as a class attribute, to reduce the overhead of
        creating this each time it is needed. This overrides the inherited
        base class method to initialise the `BagpipesSpecGenerator`
        instances for each process.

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
            initializer=init_bagpipes_spec_gen,
            initargs=(self.fit_instructions, self.veldisp, self.spec_wavs),
        )
        self._process_pool_size = eff_cpu_count


if __name__ == "__main__":

    posterior_dir = Path(
        "/media/sharedData/data/2025_12_06_glass-a2744/glass_niriss_bcgs/"
        "reduction_v9-TEST/sed_fitting/pipes/posterior/"
        "3070_colour_3_10_jwst-nircam-f150w"
    )

    template_sampler = BagpipesTemplateSampler(
        posterior_ids=np.arange(1, 186).astype(int),
        posterior_dir=posterior_dir,
        cache_all_spectra=False,
    )

    model_seeds, extra_region_idxs = template_sampler.gen_model_seeds_from_iter(0, 5, 5)
    template_sampler.gen_all_spectra_from_seeds(
        model_seeds=model_seeds, extra_region_idxs=extra_region_idxs, n_extra_samples=1
    )
    print(template_sampler.model_spectra.shape)
    print(template_sampler.model_params.shape)
    print(template_sampler.all_model_params.shape)
    template_sampler.gen_emline_spectra(
        emline=["H  1  6562.80A", "N  2  6583.45A", "N  2  6548.05A"]
        # emline=["H  1  6562.80A"]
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
