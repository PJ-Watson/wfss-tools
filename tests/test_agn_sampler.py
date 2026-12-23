"""Unit tests for ``wfss_tools.samplers.agn``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from astropy.io import fits
from numpy.typing import ArrayLike

from tests.conftest import (
    MockDataModel,
    MockSEDFitter,
    MockTemplateSampler,
    make_standalone_grizli_sampler,
    make_tan_wcs,
    write_three_region_binned_fits,
)
from wfss_tools.config import load_config
from wfss_tools.fitting.multiregion import (
    MultiRegionFit,
    deduplicate_region_spectra,
)
from wfss_tools.samplers.agn import (
    AGN_BROAD_LINE_WAVES,
    AGNSamplerConfig,
    AGNTemplateSampler,
    _wavelength_bin_edges,
    select_nuclear_regions,
)
from wfss_tools.samplers.base import TemplateSampler
from wfss_tools.samplers.grizli import GrizliTemplateSampler
from wfss_tools.workflow import MultiRegionManager


class _TrackingMockSampler(MockTemplateSampler):
    """
    `MockTemplateSampler` subclass recording `gen_emline_spectra` calls.

    Sets ``sampler_type = "base"`` so it does not overwrite
    `MockTemplateSampler`'s registration in `TemplateSampler._registry`.
    """

    sampler_type: str = "base"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialise the tracking mock sampler."""
        super().__init__(*args, **kwargs)
        self.emline_calls: list[Any] = []

    def gen_emline_spectra(
        self,
        emline: str | ArrayLike | None,
        cpu_count: int | None = None,
    ) -> None:
        """
        Record ``emline`` and delegate emission-line generation to the base class.

        Parameters
        ----------
        emline : str or array_like of str or None
            Line name(s) to isolate, or ``None`` for all lines combined.
        cpu_count : int or None, optional
            Unused worker count parameter. By default ``None``.
        """
        self.emline_calls.append(emline)
        super().gen_emline_spectra(emline, cpu_count=cpu_count)


def test_agn_sampler_config_validation() -> None:
    """
    Verify ``[sampler.agn]`` plugin schema parsing and validation errors.
    """
    default_cfg = AGNSamplerConfig()
    assert default_cfg.enabled is False
    assert default_cfg.nuclear_radius_arcsec == pytest.approx(0.25)
    assert default_cfg.broad_lines == ["Ha", "Hb"]
    assert default_cfg.include_in_emline is False
    assert default_cfg.include_in_all_nebular is True

    # Two-layer plugin config resolution via load_config
    wfss_cfg = load_config(
        {
            "sampler": {
                "agn": {
                    "enabled": True,
                    "nuclear_radius_arcsec": 0.3,
                    "region_ids": [1, 3],
                    "broad_lines": [
                        "Halpha",
                        {"name": "FeII-4570", "wave": 4570.0},
                    ],
                    "broad_sigmas_kms": [800.0, 2200.0],
                    "powerlaw_slopes": [-1.5],
                    "broken_powerlaw_pairs": [[-1.7, -0.3]],
                    "break_wave_rest": 5000.0,
                    "include_in_emline": True,
                }
            }
        }
    )
    agn_cfg = wfss_cfg.sampler.plugin_config("agn", AGNSamplerConfig)
    assert agn_cfg.enabled is True
    assert agn_cfg.region_ids == [1, 3]
    assert agn_cfg.broad_lines == [
        "Ha",
        {"name": "FeII-4570", "wave": 4570.0},
    ]
    assert agn_cfg.broken_powerlaw_pairs == [[-1.7, -0.3]]

    # Disabled config with zero templates is allowed
    disabled_empty = AGNSamplerConfig(
        enabled=False,
        broad_lines=[],
        powerlaw_slopes=[],
        broken_powerlaw_pairs=[],
    )
    assert disabled_empty.enabled is False

    # Enabled config with zero templates raises ValueError
    with pytest.raises(ValueError, match="zero AGN templates"):
        AGNSamplerConfig(
            enabled=True,
            broad_lines=[],
            powerlaw_slopes=[],
            broken_powerlaw_pairs=[],
        )

    with pytest.raises(ValueError, match="Unknown broad line"):
        AGNSamplerConfig(broad_lines=["NotARealLine"])

    with pytest.raises(ValueError, match="broad_sigmas_kms"):
        AGNSamplerConfig(broad_sigmas_kms=[0.0])

    with pytest.raises(ValueError, match="length 2"):
        AGNSamplerConfig(broken_powerlaw_pairs=[[-1.5]])

    with pytest.raises(ValueError, match="region_ids"):
        AGNSamplerConfig(region_ids=[])

    with pytest.raises(ValueError, match="nuclear_radius_arcsec"):
        AGNSamplerConfig(nuclear_radius_arcsec=-0.1)


def test_select_nuclear_regions() -> None:
    """
    Verify nuclear region selection by aperture, explicit IDs, and fallback.
    """
    ra, dec = 150.0, 2.0
    shape = (24, 24)
    wcs = make_tan_wcs(shape=shape, crval=(ra, dec), pixscale_arcsec=0.1)
    seg_map = np.zeros(shape, dtype=np.int32)
    # Central bin 10 around (12, 12); neighbouring bin 20 starting at x=15
    seg_map[10:15, 10:15] = 10
    seg_map[10:15, 15:20] = 20
    seg_map[10:15, 5:10] = 30
    region_ids = np.array([10, 20, 30], dtype=np.int32)

    # Small aperture hits only central bin 10 (index 0)
    idx_small = select_nuclear_regions(
        seg_map, wcs, region_ids, ra, dec, radius_arcsec=0.15
    )
    assert np.array_equal(idx_small, np.array([0]))

    # Larger aperture (0.4 arcsec = 4 px) reaches bins 10, 20, and 30
    idx_large = select_nuclear_regions(
        seg_map, wcs, region_ids, ra, dec, radius_arcsec=0.4
    )
    assert np.array_equal(idx_large, np.array([0, 1, 2]))

    # Explicit region_ids override aperture selection
    idx_explicit = select_nuclear_regions(
        seg_map,
        wcs,
        region_ids,
        ra,
        dec,
        radius_arcsec=0.05,
        explicit_region_ids=[30, 20],
    )
    assert np.array_equal(idx_explicit, np.array([1, 2]))

    with pytest.raises(ValueError, match="not found in `region_ids`"):
        select_nuclear_regions(
            seg_map, wcs, region_ids, ra, dec, explicit_region_ids=[999]
        )

    # Fallback when (ra, dec) falls in an unsegmented hole -> nearest valid bin
    # Note: CRPIX=(12, 12) in 1-based FITS corresponds to 0-based pixel (11, 11).
    seg_hole = np.zeros_like(seg_map)
    seg_hole[10:15, 13:18] = 20  # nearest edge at x=13 (distance 2 px)
    seg_hole[10:15, 2:6] = 30  # nearest edge at x=5 (distance 6 px)
    idx_fallback = select_nuclear_regions(
        seg_hole, wcs, region_ids, ra, dec, radius_arcsec=0.1
    )
    assert np.array_equal(idx_fallback, np.array([1]))

    # Completely empty seg_map raises ValueError
    with pytest.raises(ValueError, match="No pixels in `seg_map` match"):
        select_nuclear_regions(
            np.zeros_like(seg_map), wcs, region_ids, ra, dec, radius_arcsec=0.25
        )


def test_agn_template_math_normalisation_and_cutoffs() -> None:
    """
    Verify unit-flux broad Gaussians, broken power laws, and Lyman cutoff.
    """
    # Coarse grid matching NIRISS/bagpipes default (22.5 A spacing)
    spec_wavs = np.arange(10000.0, 20000.0, 22.5, dtype=np.float64)
    w_lo, w_hi = _wavelength_bin_edges(spec_wavs)
    dlam = w_hi - w_lo
    z = 1.35

    base = MockTemplateSampler(region_ids=[1, 2], spec_wavs=spec_wavs, obj_z=z)
    sampler = AGNTemplateSampler(
        base_sampler=base,
        redshift=z,
        agn_region_idxs=[0],
        broad_lines=["Ha", "Hb", "Lya"],
        broad_sigmas_kms=[500.0, 2000.0, 3500.0],
        powerlaw_slopes=[-2.0, 0.0],
        broken_powerlaw_pairs=[[-2.0, -0.5]],
        break_wave_rest=6000.0,
        apply_lyman_cutoff=True,
    )

    # Verify broad-line templates integrate exactly to 1.0 when in-band and 0.0
    # when out of band (Lya at z=1.35 is at ~2857 A << 10000 A).
    for idx, (kind, line_name) in enumerate(
        zip(sampler.agn_template_kind, sampler.agn_template_line)
    ):
        tmpl = sampler.agn_templates[idx]
        if kind == "broad_line":
            integral = float(np.sum(tmpl * dlam))
            if line_name in {"Ha", "Hb"}:
                assert integral == pytest.approx(1.0, rel=1e-6)
                # Peak near expected observed wavelength
                expected_obs = AGN_BROAD_LINE_WAVES[line_name] * (1.0 + z)
                peak_wave = float(spec_wavs[int(np.argmax(tmpl))])
                assert abs(peak_wave - expected_obs) <= 25.0
            else:
                assert np.all(tmpl == 0.0)

    # Verify power-law continuum median normalisation & slope scaling
    pl_neg2 = sampler.agn_templates[0]
    assert np.median(pl_neg2[pl_neg2 > 0.0]) == pytest.approx(1.0, rel=1e-12)
    ratio_obs = pl_neg2[-1] / pl_neg2[0]
    ratio_exp = (spec_wavs[-1] / spec_wavs[0]) ** (-2.0)
    assert ratio_obs == pytest.approx(ratio_exp, rel=1e-10)

    # Verify broken power-law continuity at break_wave_rest * (1 + z)
    bpl = sampler.agn_templates[2]
    wav_break = 6000.0 * (1.0 + z)
    i_blue = int(np.searchsorted(spec_wavs, wav_break)) - 1
    i_red = i_blue + 1
    # Extrapolate blue side and red side right to wav_break
    val_from_blue = bpl[i_blue] * (wav_break / spec_wavs[i_blue]) ** (-2.0)
    val_from_red = bpl[i_red] * (wav_break / spec_wavs[i_red]) ** (-0.5)
    assert val_from_blue == pytest.approx(val_from_red, rel=1e-10)

    # Verify Lyman cutoff at high redshift (z=12 -> Lyman limit at 11852.75 A)
    z_hi = 12.0
    base_hi = MockTemplateSampler(region_ids=[1], spec_wavs=spec_wavs, obj_z=z_hi)
    s_cut = AGNTemplateSampler(
        base_sampler=base_hi,
        redshift=z_hi,
        agn_region_idxs=[0],
        broad_lines=[],
        powerlaw_slopes=[-1.0],
        apply_lyman_cutoff=True,
    )
    s_nocut = AGNTemplateSampler(
        base_sampler=base_hi,
        redshift=z_hi,
        agn_region_idxs=[0],
        broad_lines=[],
        powerlaw_slopes=[-1.0],
        apply_lyman_cutoff=False,
    )
    lyman_obs = 911.75 * (1.0 + z_hi)
    assert np.all(s_cut.agn_templates[0, spec_wavs < lyman_obs] == 0.0)
    assert np.all(s_cut.agn_templates[0, spec_wavs >= lyman_obs] > 0.0)
    assert np.all(s_nocut.agn_templates[0, spec_wavs < lyman_obs] > 0.0)


def test_agn_sampler_multi_backend_compatibility(tmp_path: Path) -> None:
    """
    Verify `AGNTemplateSampler` with `grizli`, tracking, and custom samplers.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    z = 1.35
    spec_wavs = np.linspace(10000.0, 26000.0, 320, dtype=np.float64)

    # ---------------------------------------------------------------------
    # 1. Real GrizliTemplateSampler (with -1 padding slots in seeds)
    # ---------------------------------------------------------------------
    ha_obs = 6564.614 * (1.0 + z)
    hei_obs = 10833.306 * (1.0 + z)
    civ_obs = 1549.062 * (1.0 + z)
    grizli_base = make_standalone_grizli_sampler(
        tmp_path,
        line_names=["line Ha", "line HeI-1083", "line CIV-1549"],
        spec_wavs=spec_wavs,
        region_ids=["1", "2", "3"],
        line_fluxes=[
            np.exp(-0.5 * ((spec_wavs - ha_obs) / 35.0) ** 2),
            np.exp(-0.5 * ((spec_wavs - hei_obs) / 35.0) ** 2),
            np.exp(-0.5 * ((spec_wavs - civ_obs) / 35.0) ** 2),
        ],
    )
    agn_grizli = AGNTemplateSampler(
        base_sampler=grizli_base,
        redshift=z,
        agn_region_idxs=[0],
        broad_lines=["Ha", "HeI-10830"],
        broad_sigmas_kms=[1000.0, 2500.0],
        powerlaw_slopes=[-1.0],
        include_in_emline=False,
    )
    assert agn_grizli.posterior_ids == ["1", "2", "3"]
    assert agn_grizli.n_agn_templates == 5
    # Request n_samples=6 > Ntemp=4 so Grizli pads unused slots with -1
    assert agn_grizli.n_templates_per_region(6, 0, 0) == 11

    seeds, shifts = agn_grizli.gen_model_seeds_from_iter(0, n_samples=6)
    assert np.any(seeds == -1)
    agn_grizli.gen_all_spectra_from_seeds(seeds, shifts, n_extra_samples=0)
    assert agn_grizli.model_spectra.shape == (3 * 11, len(spec_wavs))
    assert agn_grizli.last_model_ids is not None
    # AGN IDs must be strictly below -1 (no collision with Grizli's -1 padding)
    agn_ids = agn_grizli.last_model_ids[:, 6:]
    assert np.all(agn_ids < -1)

    # Non-nuclear AGN slots are identically zero and dropped by deduplication
    spec_3d = agn_grizli.model_spectra.reshape(3, 11, len(spec_wavs))
    assert np.all(spec_3d[1:, 6:, :] == 0.0)
    assert np.any(spec_3d[0, 6:, :] > 0.0)
    keep = deduplicate_region_spectra(spec_3d, template_ids=agn_grizli.last_model_ids)
    assert np.all(keep[0, 6:])
    assert not np.any(keep[1:, 6:])

    # Narrow "Ha" excludes broad AGN by default; "Ha_broad" isolates broad Ha
    agn_grizli.gen_emline_spectra("Ha")
    em_narrow = agn_grizli.model_emline_spectra.reshape(3, 11, len(spec_wavs))
    assert np.any(em_narrow[:, :6, :] > 0.0)
    assert np.all(em_narrow[:, 6:, :] == 0.0)

    agn_grizli.gen_emline_spectra("Ha_broad")
    em_broad = agn_grizli.model_emline_spectra.reshape(3, 11, len(spec_wavs))
    assert np.all(em_broad[:, :6, :] == 0.0)
    assert np.all(em_broad[0, 6, :] == 0.0)  # continuum slot zeroed
    assert np.any(em_broad[0, 7:9, :] > 0.0)  # 2 broad Ha sigmas active
    assert np.all(em_broad[0, 9:11, :] == 0.0)  # broad HeI-10830 zeroed

    # Mixed request ["Ha", "Ha_broad"] returns both narrow host Ha and broad Ha
    agn_grizli.gen_emline_spectra(["Ha", "Ha_broad"])
    em_mixed = agn_grizli.model_emline_spectra.reshape(3, 11, len(spec_wavs))
    assert np.any(em_mixed[:, :6, :] > 0.0)
    assert np.any(em_mixed[0, 7:9, :] > 0.0)

    # Grizli alias "HeI-1083" maps to canonical "HeI-10830" when flag is True
    agn_grizli.include_in_emline = True
    agn_grizli.gen_emline_spectra("HeI-1083")
    em_hei = agn_grizli.model_emline_spectra.reshape(3, 11, len(spec_wavs))
    assert np.any(em_hei[0, 9:11, :] > 0.0)

    # HDF5 round-trip of AGNTemplateSampler wrapping GrizliTemplateSampler
    rt_h5 = tmp_path / "agn_grizli_rt.h5"
    with h5py.File(rt_h5, "w") as f:
        agn_grizli.to_hdf5(f.create_group("template_sampler"))
    with h5py.File(rt_h5, "r") as f:
        restored_g = TemplateSampler.load_from_hdf5(f["template_sampler"])
    assert isinstance(restored_g, AGNTemplateSampler)
    assert isinstance(restored_g.base_sampler, GrizliTemplateSampler)
    assert np.allclose(restored_g.agn_templates, agn_grizli.agn_templates)

    # ---------------------------------------------------------------------
    # 2. Tracking host sampler verifying broad-only short-circuit & blend flag
    # ---------------------------------------------------------------------
    tracked_base = _TrackingMockSampler(
        region_ids=[1, 2], spec_wavs=spec_wavs, obj_z=z, n_templates=3
    )
    agn_tracked = AGNTemplateSampler(
        base_sampler=tracked_base,
        redshift=z,
        agn_region_idxs=[1],
        broad_lines=["Ha", "Hb"],
        broad_sigmas_kms=[1500.0],
        powerlaw_slopes=[-1.5],
        include_in_emline=False,
    )
    agn_tracked.gen_all_spectra_from_seeds(np.array([0, 1]))

    # Broad-only request must NOT call base_sampler.gen_emline_spectra
    calls_before = len(tracked_base.emline_calls)
    agn_tracked.gen_emline_spectra("broad Ha")
    assert len(tracked_base.emline_calls) == calls_before
    em_cb = agn_tracked.model_emline_spectra.reshape(2, 5, len(spec_wavs))
    assert np.all(em_cb[:, :2, :] == 0.0)
    assert np.all(em_cb[0, 2:, :] == 0.0)
    assert np.any(em_cb[1, 3, :] > 0.0)  # broad Ha on nuclear region 1

    # Canonical blend "Ha+NII" excludes broad Ha by default
    agn_tracked.gen_emline_spectra("Ha+NII")
    em_c_narrow = agn_tracked.model_emline_spectra.reshape(2, 5, len(spec_wavs))
    assert np.all(em_c_narrow[:, 2:, :] == 0.0)

    agn_tracked.include_in_emline = True
    agn_tracked.gen_emline_spectra("Ha+NII")
    em_c_both = agn_tracked.model_emline_spectra.reshape(2, 5, len(spec_wavs))
    assert np.any(em_c_both[1, 3, :] > 0.0)
    assert np.all(em_c_both[1, 4, :] == 0.0)  # Hb not requested

    # ---------------------------------------------------------------------
    # 3. Custom CIGALE-like TemplateSampler subclass + HDF5 round-trip
    # ---------------------------------------------------------------------
    class _MockCigaleSampler(MockTemplateSampler):
        """Minimal custom `TemplateSampler` subclass for HDF5 dispatch check."""

        sampler_type: str = "mock_cigale_test"

    try:
        cigale_base = _MockCigaleSampler(
            region_ids=[1, 2], spec_wavs=spec_wavs, obj_z=z, n_templates=3
        )
        agn_cigale = AGNTemplateSampler(
            base_sampler=cigale_base,
            redshift=z,
            agn_region_idxs=[0],
            broad_lines=["Ha"],
            broad_sigmas_kms=[2000.0],
            powerlaw_slopes=[-1.0],
        )
        agn_cigale.gen_all_spectra_from_seeds(np.array([0, 1]))
        cig_h5 = tmp_path / "agn_cigale_rt.h5"
        with h5py.File(cig_h5, "w") as f:
            agn_cigale.to_hdf5(f.create_group("template_sampler"))
        with h5py.File(cig_h5, "r") as f:
            restored_c = TemplateSampler.load_from_hdf5(f["template_sampler"])
        assert isinstance(restored_c, AGNTemplateSampler)
        assert isinstance(restored_c.base_sampler, _MockCigaleSampler)
        assert restored_c.n_agn_templates == 2
    finally:
        TemplateSampler._registry.pop("mock_cigale_test", None)


@pytest.mark.parametrize("sparse", [False, True])
def test_agn_multiregion_fit_recovery_and_hdf5_roundtrip(
    tmp_path: Path, sparse: bool
) -> None:
    """
    Verify exact nuclear broad-line recovery, line maps, and HDF5 reload.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    sparse : bool
        Whether to run with sparse CSC assembly enabled.
    """
    z = 1.35
    ra, dec = 150.0, 2.0
    spec_wavs = np.linspace(10000.0, 20000.0, 120, dtype=np.float64)
    binned_path = tmp_path / "binned" / "agn_test_00101_data.fits"
    meta = write_three_region_binned_fits(binned_path, ra=ra, dec=dec)

    base_sampler = MockTemplateSampler(
        region_ids=[1, 2, 3],
        spec_wavs=spec_wavs,
        obj_z=z,
        seed=2744,
        n_templates=3,
    )
    agn_sampler = AGNTemplateSampler(
        base_sampler=base_sampler,
        redshift=z,
        agn_region_idxs=[0],
        broad_lines=["Ha"],
        broad_sigmas_kms=[800.0, 2000.0, 3500.0],
        powerlaw_slopes=[-1.0],
        include_in_emline=False,
        include_in_all_nebular=True,
    )

    # Synthesise noiseless 3-region spectrum with known nuclear broad Ha
    # (sigma=2000 km/s, flux=250.0) and nuclear power-law (beta=-1.0, coeff=1.8).
    n_wavs = len(spec_wavs)
    agn_sampler.gen_all_spectra_from_seeds(np.array([0, 1, 2]))
    full_bank = agn_sampler.model_spectra.reshape(3, 7, n_wavs)

    true_host_coeffs = np.array(
        [
            [1.0, 0.5, 0.0],
            [0.8, 0.4, 0.0],
            [0.6, 0.3, 0.0],
        ]
    )
    true_pl_coeff = 1.8
    true_broad_flux = 250.0
    # AGN slot order: 0 -> pl(-1.0), 1 -> Ha(800), 2 -> Ha(2000), 3 -> Ha(3500)
    sci_parts = []
    for r in range(3):
        spec_r = np.tensordot(true_host_coeffs[r], full_bank[r, :3], axes=(0, 0))
        if r == 0:
            spec_r = (
                spec_r
                + true_pl_coeff * full_bank[0, 3]
                + true_broad_flux * full_bank[0, 5]
            )
        sci_parts.append(spec_r)
    sci_vec = np.concatenate(sci_parts)
    ivar_vec = np.full_like(sci_vec, 1e4)

    dm = MockDataModel(
        sci=sci_vec,
        ivar=ivar_vec,
        n_channels=len(sci_vec),
        sparse=sparse,
        pedestal=0.0,
        ref_wcs=meta["wcs"],
        ref_shape=meta["shape"],
        ref_seg_map=meta["seg_map"],
    )

    cfg = {
        "workflow": {"field_name": "agn-rec", "seed": 2744},
        "paths": {"root_dir": str(tmp_path), "out_dir": f"out_s{int(sparse)}"},
        "resources": {"n_cores": 1},
        "backend": {
            "type": "mock_spectral",
            "mock_spectral": {"n_channels": len(sci_vec), "sparse": sparse},
        },
        "fitting": {
            "fit_background": False,
            "poly_order": 0,
            "n_region_samples": 3,
            "n_iters": 1,
            "n_shifted": 0,
            "n_shifted_samples": 0,
            "save_stacks": True,
            "save_lines": True,
            "use_lines": ["Ha", "Ha_broad"],
            "nnls": {
                "method": "scipy",
                "iters": 500,
                "tol": 1e-10,
                "gram_polish": True,
            },
        },
    }

    with MultiRegionFit(
        config=cfg,
        obj_id=101,
        obj_z=z,
        binned_data_path=binned_path,
        template_sampler=agn_sampler,
        data_model=dm,
        run_all=False,
    ) as fitter:
        h5_path = fitter.fit_at_z(
            z,
            template_sampler=agn_sampler,
            spec_wavs=spec_wavs,
            **{k: v for k, v in fitter.grism_fit_kwargs.items() if k != "spec_wavs"},
        )
        assert h5_path.is_file()

        summary = agn_sampler.extract_agn_summary(
            fitter.out_coeffs,
            fitter.coeffs_errs,
            temp_offset=fitter.temp_offset,
            n_samples=fitter.n_samples,
            n_shifted=fitter.n_shifted,
            n_shifted_samples=fitter.n_shifted_samples,
            region_ids=fitter.regions_seg_ids,
        )
        assert summary["agn_region_idxs"] == [0]
        assert summary["agn_region_ids"] == [1]
        assert np.all(summary["coeffs"][1:] == 0.0)

        ha_info = summary["broad_lines"]["Ha"]
        assert ha_info["total_flux"] == pytest.approx(true_broad_flux, rel=2e-2)
        assert ha_info["effective_sigma_kms"] == pytest.approx(2000.0, rel=5e-2)
        assert ha_info["total_err"] is not None
        assert summary["continuum"]["agn_pl_beta-1.00"]["total_coeff"] == (
            pytest.approx(true_pl_coeff, rel=5e-2)
        )

        # Verify stacked products place AGN power-law in CONT and broad Ha in NEB
        stack_fits = fitter.multireg_out_dir / f"regions_00101_z_{z}_stacked.fits"
        assert stack_fits.is_file()
        with fits.open(stack_fits) as hdul:
            cont_nuc = hdul["CONT"].data[:n_wavs]
            neb_nuc = hdul["NEB"].data[:n_wavs]
            # Power-law continuum is nonzero well away from emission lines
            far_blue = spec_wavs < 10500.0
            assert np.all(cont_nuc[far_blue] > 0.0)
            assert np.allclose(neb_nuc[far_blue], 0.0, atol=1e-4)

        # Verify line maps contain both narrow Ha and isolated Ha_broad
        line_fits = fitter.multireg_out_dir / f"regions_00101_z_{z}.line.fits"
        assert line_fits.is_file()
        w_lo, w_hi = _wavelength_bin_edges(spec_wavs)
        dlam = w_hi - w_lo
        expected_narrow_nuc = (
            true_host_coeffs[0, 0] * base_sampler._line_bank["Ha"][0, 0]
            + true_host_coeffs[0, 1] * base_sampler._line_bank["Ha"][0, 1]
        )
        with fits.open(line_fits) as hdul:
            assert "Ha" in hdul[0].header["HASLINES"].split()
            assert "Ha_broad" in hdul[0].header["HASLINES"].split()
            broad_map = hdul["LINE", "Ha_broad"].data
            narrow_map = hdul["LINE", "Ha"].data
            assert np.allclose(
                broad_map[:n_wavs], true_broad_flux * full_bank[0, 5], rtol=2e-2
            )
            assert float(np.sum(broad_map[:n_wavs] * dlam)) == pytest.approx(
                true_broad_flux, rel=2e-2
            )
            assert np.all(broad_map[n_wavs:] == 0.0)
            # Narrow Ha map matches pure host narrow Ha (excludes broad AGN)
            assert np.allclose(
                narrow_map[:n_wavs], expected_narrow_nuc, rtol=2e-2, atol=1e-3
            )

    # Standalone HDF5 reload without external files
    reloaded = MultiRegionFit.load_fit(h5_path, out_dir=tmp_path / f"reload_{sparse}")
    assert isinstance(reloaded.template_sampler, AGNTemplateSampler)
    assert isinstance(reloaded.template_sampler.base_sampler, MockTemplateSampler)
    re_summary = reloaded.template_sampler.extract_agn_summary(
        reloaded.out_coeffs,
        reloaded.coeffs_errs,
        temp_offset=reloaded.temp_offset,
        n_samples=reloaded.n_samples,
        n_shifted=reloaded.n_shifted,
        n_shifted_samples=reloaded.n_shifted_samples,
        region_ids=reloaded.regions_seg_ids,
    )
    assert re_summary["broad_lines"]["Ha"]["total_flux"] == pytest.approx(
        summary["broad_lines"]["Ha"]["total_flux"], rel=1e-10
    )

    re_stack = reloaded.gen_stacked_spectra(cpu_count=1)
    assert re_stack.is_file()
    re_lines = reloaded.gen_line_maps(
        use_lines=["Ha", "Ha_broad"],
        save_png=False,
        cpu_count=1,
    )
    assert re_lines is not None and re_lines.is_file()


def test_agn_checkpoint_width_mismatch_and_workflow_integration(
    tmp_path: Path, synthetic_dataset: dict[str, Any]
) -> None:
    """
    Verify `MultiRegionManager` ``[sampler.agn]`` wiring and checkpoint guard.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    """
    base_cfg: dict[str, Any] = {
        "workflow": {"field_name": "agn-mgr", "seed": 2744},
        "paths": {
            "root_dir": str(tmp_path),
            "out_dir": "mgr_out",
            "info_dict": "photometry_info.yaml",
        },
        "resources": {"n_cores": 1},
        "imaging": {
            "bin_scheme": "colour",
            "target_sn": 50.0,
            "sn_filter": "band-b",
            "bin_diameter": 3,
            "bin_kwargs": {"plot": False, "quiet": True, "padding": 4},
        },
        "backend": {
            "type": "mock_spectral",
            "mock_spectral": {"n_channels": 48, "sparse": True},
        },
        "sed": {"method": "mock_sed"},
        "sampler": {
            "agn": {
                "enabled": False,
                "broad_lines": ["Ha"],
                "broad_sigmas_kms": [1000.0, 2000.0],
                "powerlaw_slopes": [-1.0],
            }
        },
        "fitting": {
            "n_region_samples": 2,
            "n_iters": 2,
            "n_shifted": 0,
            "n_shifted_samples": 0,
            "overwrite": False,
            "save_stacks": False,
            "save_lines": False,
            "nnls": {
                "method": "scipy",
                "iters": 50,
                "tol": 1e-4,
                "gram_polish": False,
            },
        },
    }

    # 1. Run with [sampler.agn].enabled = False -> base sampler stays unwrapped
    dm_off = MockDataModel(
        ref_wcs=synthetic_dataset["wcs"],
        ref_shape=synthetic_dataset["shape"],
        ref_seg_map=synthetic_dataset["seg_map"],
        sparse=True,
    )
    mgr_off = MultiRegionManager(
        config_path=base_cfg,
        obj_id=101,
        obj_z=1.35,
        sed_fitter=MockSEDFitter(obj_z=1.35, config=base_cfg),
        data_model=dm_off,
    )
    h5_off = mgr_off.run_all()
    loaded_off = MultiRegionFit.load_fit(h5_off)
    assert isinstance(loaded_off.template_sampler, MockTemplateSampler)
    assert not isinstance(loaded_off.template_sampler, AGNTemplateSampler)

    # 2. Re-run into the SAME out_dir with [sampler.agn].enabled = True and
    #    overwrite = False -> stale non-AGN ECSV checkpoint has narrower bin_*
    #    columns and must be cleanly invalidated rather than crashing.
    agn_cfg = {
        **base_cfg,
        "sampler": {
            "agn": {
                "enabled": True,
                "nuclear_radius_arcsec": 0.25,
                "broad_lines": ["Ha"],
                "broad_sigmas_kms": [1000.0, 2000.0],
                "powerlaw_slopes": [-1.0],
            }
        },
    }
    dm_on = MockDataModel(
        ref_wcs=synthetic_dataset["wcs"],
        ref_shape=synthetic_dataset["shape"],
        ref_seg_map=synthetic_dataset["seg_map"],
        sparse=True,
    )
    mgr_on = MultiRegionManager(
        config_path=agn_cfg,
        obj_id=101,
        obj_z=1.35,
        sed_fitter=MockSEDFitter(obj_z=1.35, config=agn_cfg),
        data_model=dm_on,
    )
    h5_on = mgr_on.run_all()
    loaded_on = MultiRegionFit.load_fit(h5_on)
    assert isinstance(loaded_on.template_sampler, AGNTemplateSampler)
    assert isinstance(loaded_on.template_sampler.base_sampler, MockTemplateSampler)
    assert loaded_on.template_sampler.n_agn_templates == 3
    assert len(loaded_on.template_sampler.agn_region_idxs) >= 1
