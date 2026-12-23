"""Empirical `grizli` template sampler for prior-free spectral fitting."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

from wfss_tools.config import ConfigSection, resolve_n_cores, validate_bool
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.lines import LineSpec, resolve_line

__all__ = ["GrizliSamplerConfig", "GrizliTemplateSampler"]

# Ordered preference table translating canonical ``wfss-tools`` atomic line
# IDs to ``grizli.utils.get_line_wavelengths`` template names (narrow exact
# match first, falling back to ``grizli`` doublet templates when loaded as
# unresolved pairs).
_CANONICAL_TO_GRIZLI: dict[str, tuple[str, ...]] = {
    "Lya": ("Lya",),
    "NV-1240": ("NV-1240",),
    "NIV-1487": ("NIV-1487",),
    "CIV-1549": ("CIV-1549",),
    "HeII-1640": ("HeII-1640",),
    "OIII-1661": ("OIII-1663",),
    "OIII-1666": ("OIII-1663",),
    "NIII-1750": ("NIII-1750",),
    "CIII-1907": ("CIII-1906", "CIII-1906x"),
    "CIII-1909": ("CIII-1908", "CIII-1906x"),
    "MgII-2796": ("MgII",),
    "MgII-2803": ("MgII",),
    "NeV-3346": ("NeV-3346",),
    "NeV-3426": ("NeVI-3426",),
    "OII-3726": ("OII",),
    "OII-3729": ("OII",),
    "H10": ("H10",),
    "H9": ("H9",),
    "NeIII-3869": ("NeIII-3867",),
    "HeI-3889": ("HeI-3889",),
    "H8": ("H8",),
    "NeIII-3967": ("NeIII-3968",),
    "H7": ("H7",),
    "Hd": ("Hd",),
    "Hg": ("Hg",),
    "OIII-4363": ("OIII-4363",),
    "HeI-4471": ("HeI-4472",),
    "HeII-4686": ("HeII-4687",),
    "Hb": ("Hb",),
    "OIII-4959": ("OIII-4959", "OIII"),
    "OIII-5007": ("OIII-5007", "OIII"),
    "OI-5577": ("OI-5578",),
    "HeI-5876": ("HeI-5877",),
    "OI-6300": ("OI-6302",),
    "SIII-6312": ("SIII-6314",),
    "OI-6364": ("OI-6302",),
    "NII-6548": ("NII-6549", "NII"),
    "Ha": ("Ha",),
    "NII-6584": ("NII-6584", "NII"),
    "HeI-6678": ("HeI-6680",),
    "SII-6716": ("SII-6717", "SII"),
    "SII-6731": ("SII-6731", "SII"),
    "HeI-7065": ("HeI-7065",),
    "ArIII-7136": ("ArIII-7138",),
    "OII-7320": ("OII-7323", "OII-7325"),
    "OII-7330": ("OII-7332", "OII-7325"),
    "ArIII-7751": ("ArIII-7753",),
    "Pa10": ("Pa10",),
    "SIII-9069": ("SIII-9068", "SIII"),
    "Pa9": ("Pa9",),
    "SIII-9531": ("SIII-9531", "SIII"),
    "Pa8": ("Pa8",),
    "PaD": ("PaD",),
    "HeI-10830": ("HeI-1083",),
    "PaG": ("PaG",),
    "FeII-12570": ("FeII-12570",),
    "PaB": ("PaB",),
    "FeII-16440": ("FeII-16440",),
    "BrF": ("BrF",),
    "BrE": ("BrE",),
    "PaA": ("PaA",),
    "BrD": ("BrD",),
    "BrG": ("BrG",),
    "BrB": ("BrB",),
    "BrA": ("BrA",),
}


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
    posterior_ids : ArrayLike or None, optional
        The ordered list of spatial region IDs to sample. Mutually optional
        with ``posterior_dir``. If omitted, region IDs are discovered from
        ``*.h5`` files in ``posterior_dir``.
    posterior_dir : Path or str or None, optional
        The directory containing the ``*.h5`` region files used to
        determine the spatial region IDs when ``posterior_ids`` is ``None``.
        By default ``None``.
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
    config_cls: type[ConfigSection] = GrizliSamplerConfig

    def __init__(
        self,
        posterior_ids: ArrayLike | None = None,
        posterior_dir: Path | str | None = None,
        seed: int = 2744,
        cpu_count: int = -1,
        cache_all_spectra: bool = True,
        veldisp: float = 50,
        spec_wavs: NDArray[np.floating] | None = None,
        redshift: float = 0,
        apply_IGM: bool = True,
    ):
        """
        Initialise `GrizliTemplateSampler`.

        This also loads redshifted `grizli` templates.
        """
        if posterior_ids is not None:
            self.posterior_ids = [str(rid) for rid in posterior_ids]
        elif posterior_dir is not None:
            self.posterior_ids = [f.stem for f in Path(posterior_dir).glob("*.h5")]
            try:
                self.posterior_ids.sort(key=int)
            except ValueError:
                self.posterior_ids.sort()
        else:
            raise ValueError(
                "Either `posterior_ids` or `posterior_dir` must be provided."
            )

        super().__init__(n_regions=len(self.posterior_ids), seed=seed)

        self.cpu_count = resolve_n_cores(cpu_count)
        self.cache_all_spectra = bool(cache_all_spectra)

        self.veldisp = veldisp
        if spec_wavs is None:
            spec_wavs = np.arange(10000.0, 23000.0, 22.5)
        self.spec_wavs = spec_wavs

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
        self._last_all_models: NDArray[np.int_] | None = None
        self._warned_truncation: bool = False

    def gen_all_spectra_from_seeds(
        self,
        model_seeds: NDArray[np.int_],
        extra_region_idxs: NDArray[np.int_] | None = None,
        n_extra_samples: int = 0,
        **kwargs: Any,
    ) -> None:
        """
        Generate all model spectra given a set of model seeds.

        Templates indexed by ``model_seeds`` in `self.temp_flux_arr` are
        tiled across all regions in `self.posterior_ids` and stored in
        `self.model_spectra`. Padding slots (negative indices, including
        any cross-region ``extra_region_idxs`` / ``n_extra_samples``
        slots) are zero-filled so the output row count always matches the
        shape expected by `MultiRegionFit`.

        Parameters
        ----------
        model_seeds : NDArray[np.int_]
            A 1D array of sample indices in `self.temp_flux_arr`. Negative
            indices produce zero spectra.
        extra_region_idxs : NDArray[np.int_] | None, optional
            Optional shifted region indices; each entry adds
            ``n_extra_samples`` zero-padded columns per region to match
            `MultiRegionFit` shape expectations. By default ``None``.
        n_extra_samples : int, optional
            Number of extra samples per entry in ``extra_region_idxs``.
            By default ``0``.
        **kwargs : Any
            Any additional keyword arguments.
        """

        del kwargs
        model_seeds = np.atleast_1d(np.asarray(model_seeds, dtype=int))
        n_extra = (
            len(extra_region_idxs) * int(n_extra_samples)
            if extra_region_idxs is not None
            and len(extra_region_idxs) > 0
            and n_extra_samples > 0
            else 0
        )
        if n_extra > 0:
            row_seeds = np.concatenate([model_seeds, np.full(n_extra, -1, dtype=int)])
        else:
            row_seeds = model_seeds

        all_models = np.tile(row_seeds, (len(self.posterior_ids), 1))
        self._last_all_models = all_models
        self.last_model_ids = all_models

        flat_models = all_models.ravel()
        out = np.zeros(
            (flat_models.size, len(self.spec_wavs)), dtype=self.temp_flux_arr.dtype
        )
        valid = (flat_models >= 0) & (flat_models < self.Ntemp)
        out[valid] = self.temp_flux_arr[flat_models[valid]]
        self.model_spectra = out

    def _match_grizli_name(
        self, grizli_name: str, *, broad_only: bool = False
    ) -> NDArray[np.bool_]:
        """
        Return a mask matching a ``grizli`` name in `self.temp_names`.
        """
        clean = str(grizli_name).removeprefix("line ").strip()
        if broad_only:
            candidates = [f"line broad {clean}", f"line agn {clean}"]
        else:
            candidates = [f"line {clean}", f"line broad {clean}", f"line agn {clean}"]
        return np.isin(self.temp_names, candidates)

    def gen_emline_spectra(
        self,
        emline: str | LineSpec | ArrayLike | None,
        cpu_count: int | None = None,
    ) -> None:
        """
        Generate emission line spectra from the loaded `grizli` templates.

        Selects matching narrow, broad, and AGN line templates from
        `self.temp_flux_arr` (zeroing out continuum and unselected lines),
        maps them onto the active model selection stored from
        `gen_all_spectra_from_seeds` (or tiles all templates if no
        selection is active), and stores the result in
        `self.model_emline_spectra`.

        Parameters
        ----------
        emline : str, LineSpec, or array_like thereof, optional
            Canonical ``wfss-tools`` emission-line name(s) (e.g. ``"Ha"``,
            ``"Ha+NII"``, ``"OIII-5007"``, ``"HeI-10830"``), `LineSpec`
            objects, or native `grizli` template names (e.g. ``"HeI-1083"``,
            ``"NeIII-3867"``). Pure ``"Ha"`` selects only ``"line Ha"``,
            one must request ``"Ha+NII"`` to include ``[NII]``. Individual
            doublet components (e.g. ``"OIII-5007"``, ``"SIII-9531"``) fall
            back to loaded `grizli` doublet templates (``"OIII"``,
            ``"SIII"``) when the split component is not present. If
            ``None``, all emission line templates indicated by
            `self.temp_is_line` are included.
        cpu_count : int or None, optional
            Accepted for interface parity with `BagpipesTemplateSampler`;
            unused because empirical template selection is vectorised
            in a single process here. By default ``None``.
        """

        del cpu_count
        if emline is None:
            line_mask = self.temp_is_line
        else:
            line_mask = np.zeros_like(self.temp_names, dtype=bool)
            raw_items = (
                [emline]
                if isinstance(emline, (str, LineSpec))
                else list(np.atleast_1d(emline))
            )
            for item in raw_items:
                if isinstance(item, str):
                    direct = self._match_grizli_name(item)
                    if np.any(direct):
                        line_mask |= direct
                        continue

                spec = resolve_line(item)

                # Check direct template match for blend name first (e.g. "Ha+NII")
                blend_direct = self._match_grizli_name(
                    spec.name, broad_only=spec.is_broad
                )
                if np.any(blend_direct):
                    line_mask |= blend_direct
                    continue

                for comp in spec.components:
                    for alt in _CANONICAL_TO_GRIZLI.get(comp, (comp,)):
                        matched = self._match_grizli_name(alt, broad_only=spec.is_broad)
                        if np.any(matched):
                            line_mask |= matched
                            break

        emline_temps = np.zeros_like(self.temp_flux_arr)
        emline_temps[line_mask] = self.temp_flux_arr[line_mask]

        if getattr(self, "_last_all_models", None) is not None:
            flat_models = self._last_all_models.ravel()
            out = np.zeros(
                (flat_models.size, len(self.spec_wavs)), dtype=emline_temps.dtype
            )
            valid = (flat_models >= 0) & (flat_models < self.Ntemp)
            out[valid] = emline_temps[flat_models[valid]]
            self.model_emline_spectra = out
        else:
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
        iteration returns sequential template indices starting from ``0``,
        padded with ``-1`` if ``n_samples`` exceeds `self.Ntemp`.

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
            The 1D array of template indices of length ``n_samples``.
        extra_region_idxs : NDArray[np.int_]
            A zero-filled 1D array of length ``n_extra_regions``.
        """
        del iter_seed, kwargs
        n_req = int(n_samples)
        n_use = min(n_req, self.Ntemp)
        if n_use < self.Ntemp and not getattr(self, "_warned_truncation", False):
            warnings.warn(
                f"`GrizliTemplateSampler` has {self.Ntemp} templates, but "
                f"`n_samples={n_req}` only selects the first {n_use}. "
                f"Set `n_region_samples >= {self.Ntemp}` to fit all templates.",
                UserWarning,
                stacklevel=2,
            )
            self._warned_truncation = True

        seeds = np.full(n_req, -1, dtype=int)
        seeds[:n_use] = np.arange(n_use, dtype=int)
        return seeds, np.zeros(int(n_extra_regions), dtype=int)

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
        if getattr(self, "_last_all_models", None) is not None:
            group.create_dataset(
                "last_all_models", data=np.asarray(self._last_all_models, dtype=int)
            )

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
        obj.cache_all_spectra = True
        obj.veldisp = float(group.attrs["veldisp"])
        obj.posterior_ids = list(group["posterior_ids"].asstr()[:])
        obj.temp_names = group["temp_names"].asstr()[:]
        obj.spec_wavs = group["spec_wavs"][:]
        obj.temp_flux_arr = group["temp_flux_arr"][:]
        obj.temp_is_line = group["temp_is_line"][:].astype(bool)
        obj.Ntemp = obj.temp_flux_arr.shape[0]
        obj._last_all_models = (
            group["last_all_models"][:] if "last_all_models" in group else None
        )
        obj.last_model_ids = obj._last_all_models
        obj._warned_truncation = False
        return obj
