"""Empirical `grizli` template sampler for prior-free spectral fitting."""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass
from multiprocessing.managers import SharedMemoryManager
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from wfss_tools.config import ConfigSection, resolve_n_cores, validate_bool
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.utils import float_dtype

__all__ = ["GrizliSamplerConfig", "GrizliTemplateSampler"]


@dataclass
class GrizliSamplerConfig(ConfigSection):
    """
    Plugin-specific configuration schema for ``[sampler.grizli]``.

    Attributes
    ----------
    apply_igm : bool
        Whether to apply IGM attenuation when rescaling empirical
        templates.
    """

    apply_igm: bool = True

    def __post_init__(self) -> None:
        self.apply_igm = validate_bool(self.apply_igm, "sampler.grizli.apply_igm")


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
        The number of CPUs to use for multiprocessing. Negative values
        resolve via `~wfss_tools.config.resolve_n_cores` to the process
        CPU affinity count. By default ``-1``.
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
    redshift : float, optional
        The redshift at which the templates are evaluated and redshifted,
        by default ``0``.
    apply_IGM : bool, optional
        Whether to apply IGM attenuation when rescaling templates in
        `grizli.utils.array_templates`, by default ``True``.
    """

    sampler_type: str = "grizli"
    line_name_key: str = "grizli"
    config_cls: type[ConfigSection] = GrizliSamplerConfig

    def __init__(
        self,
        posterior_dir: Path,
        seed: int = 2744,
        cpu_count: int = -1,
        cache_all_spectra: bool = True,
        veldisp: float = 50,
        spec_wavs: NDArray[np.floating] | None = None,
        redshift: float = 0,
        apply_IGM: bool = True,
    ):
        """
        Initialise `GrizliTemplateSampler` and load redshifted `grizli` templates.
        """

        super().__init__(seed)

        self.cpu_count = resolve_n_cores(cpu_count)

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
        cpu_count: int | None = None,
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
        cpu_count : int or None, optional
            Accepted for interface parity with `BagpipesTemplateSampler`;
            unused because empirical template selection is vectorised
            in a single process here. By default ``None``.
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
    def from_hdf5(cls, group: h5py.Group, cpu_count: int = 1) -> Self:
        """
        Reconstruct `GrizliTemplateSampler` from a saved HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            The HDF5 group written by `to_hdf5`.
        cpu_count : int, optional
            Default worker count stored on the restored sampler. By
            default ``1``.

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
        obj.cpu_count = resolve_n_cores(cpu_count)
        obj.veldisp = float(group.attrs["veldisp"])
        obj.posterior_ids = list(group["posterior_ids"].asstr()[:])
        obj.temp_names = group["temp_names"].asstr()[:]
        obj.spec_wavs = group["spec_wavs"][:]
        obj.temp_flux_arr = group["temp_flux_arr"][:]
        obj.temp_is_line = group["temp_is_line"][:].astype(bool)
        obj.Ntemp = obj.temp_flux_arr.shape[0]
        return obj
