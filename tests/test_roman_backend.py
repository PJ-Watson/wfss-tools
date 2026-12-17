"""Unit and integration tests for the Roman WFI spectral data backend."""

from __future__ import annotations

import datetime
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import asdf
import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from tests.conftest import (
    MockTemplateSampler,
    create_synthetic_imaging_dataset,
    make_tan_wcs,
)
from wfss_tools.backends.base import SpectralDataModel
from wfss_tools.backends.roman import RomanWFIBackendConfig, RomanWFIBeamBackend
from wfss_tools.backends.roman_utils import (
    RomanOpticalModel,
    RomanPointing,
    RomanRawCutout,
    RomanSensitivity,
    build_roman_contamination,
    cutouts_from_roman_wfi_grizli,
    extract_cutout_from_l2,
    load_roman_cutouts,
    save_roman_cutouts,
)
from wfss_tools.config import normalise_config
from wfss_tools.fitting.multiregion import MultiRegionFit
from wfss_tools.imaging.aligner import BeamAligner
from wfss_tools.utils import warmup_numba_cache


def _build_synthetic_optmodel_dict(
    *,
    with_distortion: bool = True,
    wl_transform: str = "linear",
    element: str = "GRISM",
) -> dict[str, Any]:
    """Build a synthetic GDPS/CRDS-compatible Roman optical model mapping."""
    naxis = 4088
    crpix = 2044.5
    sca_centers = {
        4: [-22.1, 42.3],
        11: [0.0, 0.0],
        16: [22.1, -42.3],
    }

    detector_model: dict[str, Any] = {
        "naxis1": naxis,
        "naxis2": naxis,
        "crpix1": crpix,
        "crpix2": crpix,
        "pos_angle_detector": 0.0,
        "pixel_scale": 0.11,
        "plate_scale": 100.0,
        "xy_centers": sca_centers,
    }
    if with_distortion:
        # Mild quadratic chip distortion + exact leading inverse terms
        xdist = [[0.0, 0.0], [1.0, 0.0]]
        ydist = [[0.0, 1.0], [0.0, 0.0]]
        detector_model["chip_distortion"] = {
            sca: {
                "xdist_ij_coeff": xdist,
                "ydist_ij_coeff": ydist,
                "xdist_inv_ij_coeff": xdist,
                "ydist_inv_ij_coeff": ydist,
            }
            for sca in sca_centers
        }

    # Dispersion along +Y (~11 A/px -> ~0.091 px/A -> 0.0091 mm/um) with slight X tilt
    if wl_transform == "log":
        wl_min, wl_max, wl_ref = 0.75, 1.80, 1.25
        # log10(1.80/0.75) ~ 0.38; span ~2 mm (~200 px)
        ids_1 = [[[0.0]], [[5.2]]]
    else:
        wl_min, wl_max, wl_ref = 1.00, 1.93, 1.50
        # 1 mm/um * 100 px/mm = 1000 px over 1 um -> ~9.3 A/px
        ids_1 = [[[0.0]], [[10.0]]]

    crv_1 = [[[0.0]], [[0.03]]]

    # MPA scale: (3600 arcsec/deg) / (0.11 arcsec/px * 100 px/mm) = 327.2727 mm/deg
    mm_per_deg = 3600.0 / (0.11 * 100.0)

    return {
        "roman": {
            "meta": {"optical_element": element},
            "detector_model": detector_model,
            "optical_model": {
                "wl_transform": wl_transform,
                "wl_reference": wl_ref,
                "wl_min": wl_min,
                "wl_max": wl_max,
                "dimen_map": {"i": 2, "j": 2},
                "dimen_crv": {"i": 2, "j": 1, "k": 1},
                "dimen_ids": {"i": 2, "j": 1, "k": 1},
                "orders_defined": ["1", "0"],
                "orders": {
                    "1": {
                        "xmap_ij_coeff": [[0.0, 0.0], [mm_per_deg, 0.0]],
                        "ymap_ij_coeff": [[0.0, mm_per_deg], [0.0, 0.0]],
                        "crv_ijk_coeff": crv_1,
                        "ids_ijk_coeff": ids_1,
                    },
                    "0": {
                        "xmap_ij_coeff": [[0.0, 0.0], [mm_per_deg, 0.0]],
                        "ymap_ij_coeff": [[-5.0, mm_per_deg], [0.0, 0.0]],
                        "crv_ijk_coeff": [[[0.0]]],
                        "ids_ijk_coeff": [[[0.0]]],
                    },
                },
            },
        }
    }


def _build_synthetic_cutout_pair(
    opt_model: RomanOpticalModel,
    sens: RomanSensitivity,
    ra: float,
    dec: float,
    *,
    sca: int = 11,
    roll_pa_list: tuple[float, ...] = (0.0, 90.0),
    pad_x: int = 24,
    pad_y: int = 24,
) -> list[RomanRawCutout]:
    """Create two roll-angle `RomanRawCutout` instances centred on ``(ra, dec)``."""
    cutouts: list[RomanRawCutout] = []
    wav_probe = np.linspace(opt_model.wavelength_min, opt_model.wavelength_max, 128)
    for idx, pa in enumerate(roll_pa_list):
        pointing = RomanPointing(
            target_aperture="WFI_CEN",
            target_ra=ra,
            target_dec=dec,
            pa_aperture=pa,
            va_scale_factor=1.0,
            cal_version="1.2.0",
        )
        tx, ty = opt_model.trace_from_sky(pointing, sca, ra, dec, wav_probe, order="1")
        x0 = max(0, int(np.floor(np.nanmin(tx))) - pad_x)
        x1 = min(opt_model.naxis1, int(np.ceil(np.nanmax(tx))) + pad_x + 1)
        y0 = max(0, int(np.floor(np.nanmin(ty))) - pad_y)
        y1 = min(opt_model.naxis2, int(np.ceil(np.nanmax(ty))) + pad_y + 1)
        ny, nx = y1 - y0, x1 - x0
        cutout = RomanRawCutout(
            sci=np.zeros((ny, nx), dtype=np.float64),
            err=np.full((ny, nx), 0.01, dtype=np.float64),
            dq=np.zeros((ny, nx), dtype=np.int64),
            contam=np.zeros((ny, nx), dtype=np.float64),
            sca=sca,
            element="G150",
            window=(y0, x0, ny, nx),
            pointing=pointing,
            trace_offset=(0.0, 0.0),
            roll_pa=pa,
            exposure_name=f"synth_roll_{idx:02d}.asdf",
        )
        cutouts.append(cutout)
    assert sens.wavelength_range(sca) is not None
    return cutouts


def test_roman_pointing_wfi_cen_and_v1_attitude() -> None:
    """Verify `RomanPointing` frame resolution, Cal 1.0 aberration, and round-trip."""
    p_cen = RomanPointing(
        target_aperture="WFI_CEN",
        target_ra=268.5,
        target_dec=64.9,
        pa_aperture=45.0,
        va_scale_factor=1.0001,
        cal_version="1.2.0",
    )
    ra_f, dec_f, pa_f, scale_f = p_cen.wfi_cen_frame()
    assert np.isclose(ra_f, 268.5)
    assert np.isclose(dec_f, 64.9)
    assert np.isclose(pa_f, 45.0)
    assert np.isclose(scale_f, 1.0001)

    # Cal 1.0.x forces effective va_scale_factor = 1.0
    p_cal10 = RomanPointing.from_l2_meta(
        {
            "pointing": {
                "target_aperture": "WFI04_FULL",
                "ra_v1": 268.0,
                "dec_v1": 64.5,
                "pa_v3": 120.0,
            },
            "velocity_aberration": {"scale_factor": 1.0002},
            "calibration_software_version": "1.0.3",
        }
    )
    _, _, _, scale_10 = p_cal10.wfi_cen_frame()
    assert scale_10 == 1.0

    p_cal12 = RomanPointing.from_dict({**p_cal10.to_dict(), "cal_version": "1.2.0"})
    ra12, dec12, pa12, scale_12 = p_cal12.wfi_cen_frame()
    assert np.isfinite(ra12) and np.isfinite(dec12) and 0.0 <= pa12 < 360.0
    assert np.isclose(scale_12, 1.0002)

    fx, fy = p_cen.sky_to_field([268.5, 268.52], [64.9, 64.91])
    assert fx.shape == (2,)
    assert np.allclose([fx[0], fy[0]], [0.0, 0.0], atol=1e-12)

    bad = RomanPointing(target_aperture="WFI04_FULL")
    with pytest.raises(ValueError, match="RomanPointing requires"):
        bad.wfi_cen_frame()


def test_roman_optical_model_transforms_jacobian_and_yaml(tmp_path: Path) -> None:
    """
    Verify `RomanOpticalModel` linear/log dispersion, distortion, and Jacobian.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    yaml_path = tmp_path / "optmodel.yaml"
    raw_dict = _build_synthetic_optmodel_dict(
        with_distortion=True, wl_transform="linear"
    )
    yaml_path.write_text(yaml.safe_dump(raw_dict), encoding="utf-8")

    model = RomanOpticalModel(yaml_path)
    assert model.element == "G150"
    assert model.has_distortion is True
    assert set(model.orders) == {"1", "0"}

    # Round-trip field <-> SCA
    fx_in = np.array([0.01, -0.015])
    fy_in = np.array([-0.02, 0.01])
    xs, ys = model.field_to_sca(11, fx_in, fy_in)
    fx_out, fy_out = model.sca_to_field(11, xs, ys)
    assert np.allclose(fx_out, fx_in, atol=1e-10)
    assert np.allclose(fy_out, fy_in, atol=1e-10)

    # Out-of-domain chip distortion returns NaN
    x_bad, y_bad = model.apply_chip_distortion(
        11, np.array([-1500.0]), np.array([100.0])
    )
    assert np.isnan(x_bad[0]) and np.isnan(y_bad[0])

    # Trace offset + Jacobian consistency
    pointing = RomanPointing(
        target_aperture="WFI_CEN", target_ra=10.0, target_dec=-20.0, pa_aperture=30.0
    )
    wav = np.array([12000.0, 15000.0, 18000.0])
    tx0, ty0 = model.trace_from_sky(pointing, 11, 10.0, -20.0, wav)
    tx1, ty1 = model.trace_from_sky(
        pointing, 11, 10.0, -20.0, wav, trace_offset=(1.5, -2.0)
    )
    assert np.allclose(tx1 - tx0, 1.5)
    assert np.allclose(ty1 - ty0, -2.0)

    jac = model.sky_to_detector_jacobian(pointing, 11, 10.0, -20.0, 15000.0)
    assert jac.shape == (2, 2)
    # 0.11 arcsec/px -> ~1 / 0.11^2 ~ 82.6 px^2 / arcsec^2
    det_j = abs(float(np.linalg.det(jac)))
    assert 70.0 < det_j < 95.0

    # P127 log transform without chip distortion
    prism = RomanOpticalModel.from_dict(
        _build_synthetic_optmodel_dict(
            with_distortion=False, wl_transform="log", element="PRISM"
        )
    )
    assert prism.element == "P127"
    assert prism.has_distortion is False
    ptx, pty = prism.trace_from_sky(pointing, 11, 10.0, -20.0, [9000.0, 15000.0])
    assert np.all(np.isfinite(ptx)) and pty[1] > pty[0]


def test_roman_sensitivity_asdf_conventions(tmp_path: Path) -> None:
    """
    Verify `RomanSensitivity` CRDS vs GDPS ABSFLUX ASDF loading and round-trip.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    wl_nm = np.linspace(1000.0, 1900.0, 19)
    raw_vals = np.full_like(wl_nm, 50.0)

    for fname, conv, expected_per_a in (
        ("roman_wfi_grism_absflux_0001.asdf", "crds", 0.001),  # 50/50 nm * 0.001
        ("roman_wfi_grism_absflux_20261214.asdf", "gdps", 0.05),  # 50 * 0.001
    ):
        tree = {
            "roman": {
                "meta": {
                    "reftype": "ABSFLUX",
                    "unit_wl": "nm",
                    "unit_flux": "m2 DN nm / (W s)",
                    "optical_element": "GRISM",
                    "filename": fname,
                },
                "products": {
                    "WFI11": {"wavelength": wl_nm, "sensitivity": raw_vals},
                },
            }
        }
        out_asdf = tmp_path / fname
        asdf.AsdfFile(tree).write_to(out_asdf)

        sens = RomanSensitivity.from_asdf(out_asdf, convention="auto")
        assert sens.convention == conv
        assert sens.element == "G150"
        resp = sens.response(11, 15000.0, bin_width=10.0)
        assert np.isclose(resp, expected_per_a * 10.0)
        assert sens.wavelength_range(11) == (10000.0, 19000.0)

        reloaded = RomanSensitivity.from_dict(sens.to_dict())
        assert np.isclose(reloaded.response(11, 15000.0, bin_width=10.0), resp)


def test_extract_l2_asdf_and_ingest_roman_wfi_grizli(tmp_path: Path) -> None:
    """
    Verify L2 ASDF slicing, ``roman-wfi-grizli`` unpacking, and HDF5 archive.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    raw_opt = _build_synthetic_optmodel_dict(
        with_distortion=True, wl_transform="linear"
    )
    raw_opt["roman"]["meta"]["date"] = datetime.datetime(2026, 12, 14, 10, 30)
    raw_opt["roman"]["meta"]["calib_date"] = datetime.date(2026, 12, 14)
    opt_model = RomanOpticalModel(raw_opt)
    ra, dec = 10.0, -20.0
    pointing = RomanPointing(
        target_aperture="WFI_CEN",
        target_ra=ra,
        target_dec=dec,
        pa_aperture=15.0,
        va_scale_factor=1.0,
        cal_version="1.2.0",
    )

    # Synthetic L2 ASDF exposure (smaller detector size tested via shape)
    ny_det, nx_det = 4088, 4088
    sci_full = np.full((ny_det, nx_det), 1.25, dtype=np.float32)
    err_full = np.full((ny_det, nx_det), 0.1, dtype=np.float32)
    dq_full = np.zeros((ny_det, nx_det), dtype=np.uint32)
    dq_full[2000, 2000] = 4

    l2_path = tmp_path / "r00001_0001_wfi11_grism_cal.asdf"
    l2_tree = {
        "roman": {
            "meta": {
                "instrument": {
                    "name": "WFI",
                    "detector": "WFI11",
                    "optical_element": "GRISM",
                },
                "pointing": pointing.to_dict(),
                "velocity_aberration": {"scale_factor": 1.0},
                "calibration_software_version": "1.2.0",
            },
            "data": sci_full,
            "err": err_full,
            "dq": dq_full,
        }
    }
    asdf.AsdfFile(l2_tree).write_to(l2_path)

    cut_l2 = extract_cutout_from_l2(
        l2_path, ra, dec, opt_model, pad_x=15, pad_y=15, trace_offset=(0.5, -0.25)
    )
    assert cut_l2.sca == 11
    assert cut_l2.element == "G150"
    assert cut_l2.trace_offset == (0.5, -0.25)
    assert np.all(cut_l2.sci == 1.25)
    assert cut_l2.fit_mask.shape == cut_l2.shape

    # Synthetic roman-wfi-grizli FITS with trace stepping across X columns
    n_wave = 20
    n_cross = 7
    off = np.arange(-(n_cross // 2), n_cross // 2 + 1)
    y_bins = np.arange(100, 100 + n_wave)
    x_center = 200 + (np.arange(n_wave) // 7)  # Steps across X columns
    det_x = x_center[None, :] + off[:, None]
    det_y = np.broadcast_to(y_bins[None, :], det_x.shape).copy()

    sci_strip = (det_y * 0.01 + det_x * 0.001).astype(np.float64)
    err_strip = np.full_like(sci_strip, 0.05)
    con_strip = np.zeros_like(sci_strip)
    con_strip[:, 3] = np.nan  # NaNs in CONTAMINATION must not crash ingestion
    val_strip = np.ones_like(sci_strip, dtype=np.uint8)
    val_strip[:, 3] = 0

    spec_tbl = Table({"wavelength": np.linspace(10000.0, 19000.0, n_wave)})
    phdr = fits.Header({"RA": ra, "DEC": dec, "DISPERSE": "G150", "NEXTEXP": 1})
    spec_hdu = fits.BinTableHDU(spec_tbl, name="SPECTRUM", ver=1)
    spec_hdu.header.update(
        EXPOSURE=l2_path.name,
        DETECTOR="WFI11",
        DISPERSE="G150",
        TRACE_DX=-0.75,
        TRACE_DY=0.25,
        PA_APER=15.0,
    )
    rwg_fits = tmp_path / "rwg_extracted.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(header=phdr),
            spec_hdu,
            fits.ImageHDU(sci_strip, name="SCIENCE", ver=1),
            fits.ImageHDU(err_strip, name="ERROR", ver=1),
            fits.ImageHDU(con_strip, name="CONTAMINATION", ver=1),
            fits.ImageHDU(val_strip, name="VALID", ver=1),
            fits.ImageHDU(det_x, name="DETECTOR_X", ver=1),
            fits.ImageHDU(det_y, name="DETECTOR_Y", ver=1),
        ]
    ).writeto(rwg_fits)

    ingested, ing_ra, ing_dec = cutouts_from_roman_wfi_grizli(
        rwg_fits,
        l2_dir=tmp_path,
        use_valid_mask=False,
        use_contamination=True,
    )
    assert np.isclose(ing_ra, ra) and np.isclose(ing_dec, dec)
    assert len(ingested) == 1
    c_in = ingested[0]
    assert c_in.window[0] == 100 and c_in.window[1] == int(det_x.min())
    assert c_in.trace_offset == (-0.75, 0.25)
    # Corner pixels outside the stepped strip remain masked
    assert not c_in.fit_mask[0, -1]
    # Native pixels inside the strip are recovered bit-for-bit
    iy = det_y - c_in.y0
    ix = det_x - c_in.x0
    assert np.allclose(c_in.sci[iy, ix], sci_strip)
    assert np.all(np.isfinite(c_in.contam))

    # Missing pointing metadata raises a clear error
    with pytest.raises(ValueError, match="Cannot resolve L2 pointing metadata"):
        cutouts_from_roman_wfi_grizli(rwg_fits)

    # Save / load HDF5 archive round-trip (including datetime YAML meta & int64 IDs)
    euclid_id = 2685644582648761309
    seg64 = np.zeros((8, 8), dtype=np.int64)
    seg64[3:6, 3:6] = euclid_id
    dir_sci = np.ones((8, 8), dtype=np.float64)
    dir_wcs = make_tan_wcs((8, 8), crval=(ra, dec), pixscale_arcsec=0.055)
    arc_path = save_roman_cutouts(
        tmp_path / "roman_cutouts.h5",
        [cut_l2],
        ra,
        dec,
        direct_sci=dir_sci,
        direct_wcs=dir_wcs,
        direct_seg=seg64,
        optical_model=opt_model,
    )
    loaded = load_roman_cutouts(arc_path)
    assert len(loaded["cutouts"]) == 1
    assert loaded["cutouts"][0].window == cut_l2.window
    assert np.allclose(loaded["cutouts"][0].sci, cut_l2.sci)
    assert int(loaded["direct_seg"][4, 4]) == euclid_id
    assert loaded["direct_wcs"] is not None
    assert loaded["optical_model"] is not None
    dm_64 = RomanWFIBeamBackend(cutouts=arc_path)
    assert int(dm_64.direct_seg[4, 4]) == euclid_id
    assert dm_64.optical_model is not None
    dm_64.close()


def test_roman_config_and_plugin_resolution(tmp_path: Path) -> None:
    """
    Verify `RomanWFIBackendConfig` validation and `SpectralDataModel.from_config`.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    cfg = normalise_config(
        {
            "paths": {"root_dir": str(tmp_path)},
            "backend": {
                "type": "roman_wfi",
                "roman_wfi": {
                    "orders": ["1", "0"],
                    "fcontam": 0.15,
                    "dispersion_engine": "gdps",
                },
            },
        }
    )
    parsed = cfg.backend.plugin_config("roman_wfi", RomanWFIBackendConfig)
    assert parsed.orders == ["1", "0"]
    assert np.isclose(parsed.fcontam, 0.15)

    with pytest.raises(ValueError, match="Unknown key"):
        RomanWFIBackendConfig.from_dict({"bad_key": 1})
    with pytest.raises(ValueError, match="dispersion_engine"):
        RomanWFIBackendConfig(dispersion_engine="invalid")

    # End-to-end SpectralDataModel.from_config with saved archive + YAML
    opt_model = RomanOpticalModel(_build_synthetic_optmodel_dict())
    opt_yaml = tmp_path / "opt.yaml"
    opt_yaml.write_text(yaml.safe_dump(opt_model.to_dict()), encoding="utf-8")
    sens = RomanSensitivity.from_table([10000.0, 20000.0], [0.05, 0.05])
    cutouts = _build_synthetic_cutout_pair(opt_model, sens, 10.0, -20.0)
    arc = save_roman_cutouts(tmp_path / "arc.h5", cutouts, 10.0, -20.0)

    cfg2 = normalise_config(
        {
            "paths": {"root_dir": str(tmp_path)},
            "backend": {
                "type": "roman_wfi",
                "roman_wfi": {"optmodel_path": "opt.yaml", "orders": ["1"]},
            },
        }
    )
    dm = SpectralDataModel.from_config(cfg2, beam_path=arc, sensitivity=sens)
    assert isinstance(dm, RomanWFIBeamBackend)
    assert dm.optical_model is not None
    assert dm.orders == ("1",)
    dm.close()


def test_roman_sparse_dense_equivalence_and_flux_conservation() -> None:
    """Verify GDPS flux conservation and `build_weighted_csc` vs `forward_model`."""
    ra, dec = 10.0, -20.0
    opt_model = RomanOpticalModel(_build_synthetic_optmodel_dict())
    sens_val = 0.05
    sens = RomanSensitivity.from_table([9500.0, 20000.0], [sens_val, sens_val])
    cutouts = _build_synthetic_cutout_pair(opt_model, sens, ra, dec)

    wcs = make_tan_wcs(shape=(24, 24), crval=(ra, dec), pixscale_arcsec=0.11)
    seg_map = np.zeros((24, 24), dtype=np.int32)
    seg_map[10:14, 10:14] = 1
    seg_map[10:14, 14:17] = 2
    seg_ids = np.array([1, 2], dtype=int)

    backend = RomanWFIBeamBackend(
        cutouts=cutouts,
        optical_model=opt_model,
        sensitivity=sens,
        direct_wcs=wcs,
        direct_seg=seg_map,
        ra=ra,
        dec=dec,
    )
    spec_wavs = np.arange(11000.0, 18000.0, 20.0)
    backend.prepare_fit(
        spec_wavs, seg_map, wcs, seg_ids, fit_background=True, poly_order=1
    )

    # Flux conservation for unit flat spectrum inside [11000, 18000] A
    flat = np.ones((2, 1, len(spec_wavs)), dtype=np.float64)
    dense_out = np.zeros((2, backend.n_active), dtype=np.float64)
    backend.forward_model(flat, dense_out, cpu_count=1)
    expected_rate_per_cutout = sens_val * (spec_wavs[-1] - spec_wavs[0] + 20.0)
    # Interior regions avoid boundary loss; both cutouts get full integrated flux
    assert np.isclose(np.sum(dense_out[0]), 2.0 * expected_rate_per_cutout, rtol=1e-3)

    # CSC vs dense equivalence across cpu_count=1 and cpu_count=2
    rng = np.random.default_rng(7)
    spectra = rng.uniform(0.1, 2.0, size=(2, 3, len(spec_wavs)))
    keep = np.array([[True, False, True], [True, True, False]])
    dense_all = np.zeros((6, backend.n_active), dtype=np.float64)
    backend.forward_model(spectra, dense_all, cpu_count=2)

    X_csc, norms, ok_mask = backend.build_weighted_csc(
        spectra,
        keep_mask=keep,
        cpu_count=2,
        weight_by_sivar=True,
        normalise_cols=True,
        include_nuisance=False,
    )
    assert X_csc.has_canonical_format
    reconstructed = (X_csc.toarray() * norms[np.newaxis, :]).T
    expected_weighted = dense_all[keep.ravel()] * backend.sivar[np.newaxis, :]
    assert np.allclose(reconstructed, expected_weighted, rtol=1e-12, atol=1e-12)
    assert np.array_equal(ok_mask, keep.ravel())
    backend.close()


def test_roman_end_to_end_multiregion_fit_aligner_and_products(
    tmp_path: Path,
) -> None:
    """
    Verify Stage 1 alignment, Stage 3 recovery, HDF5 reload, and line maps.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    dataset = create_synthetic_imaging_dataset(tmp_path, obj_ids=(101,), shape=(24, 24))
    ra = float(dataset["wcs"].wcs.crval[0])
    dec = float(dataset["wcs"].wcs.crval[1])

    opt_model = RomanOpticalModel(_build_synthetic_optmodel_dict())
    sens = RomanSensitivity.from_table([9500.0, 20000.0], [0.05, 0.05])
    cutouts = _build_synthetic_cutout_pair(opt_model, sens, ra, dec)

    # Verify Stage 1 BeamAligner works directly with RomanWFIBeamBackend geometry
    dm_stage1 = RomanWFIBeamBackend(
        cutouts=cutouts,
        optical_model=opt_model,
        sensitivity=sens,
        ra=ra,
        dec=dec,
        direct_sci=np.ones((24, 24), dtype=np.float64),
        direct_wcs=dataset["wcs"],
        direct_seg=dataset["seg_map"],
    )
    stage1_cfg = {
        "workflow": {"field_name": "roman-test"},
        "paths": {
            "root_dir": str(tmp_path),
            "out_dir": "stage1_out",
            "info_dict": "photometry_info.yaml",
        },
        "imaging": {
            "bin_scheme": "colour",
            "target_sn": 50.0,
            "sn_filter": "band-b",
            "bin_diameter": 3,
            "bin_kwargs": {"plot": False, "quiet": True, "padding": 4},
        },
        "backend": {"type": "roman_wfi"},
    }
    aligner = BeamAligner(obj_id=101, config=stage1_cfg, data_model=dm_stage1)
    _, binned_path = aligner.run_all()
    assert binned_path.is_file()
    dm_stage1.close()

    phot_cat = Table.read(binned_path, hdu="PHOT_CAT")
    seg_map = fits.getdata(binned_path, "SEG_MAP")
    seg_wcs = WCS(fits.getheader(binned_path, "SEG_MAP"))
    seg_ids = np.asarray(phot_cat["bin_id"], dtype=int)

    obj_z = 1.35
    spec_wavs = np.arange(10500.0, 18500.0, 20.0)
    sampler = MockTemplateSampler(
        region_ids=seg_ids,
        spec_wavs=spec_wavs,
        obj_z=obj_z,
        seed=2744,
        n_templates=5,
    )

    # Synthesise noiseless observations from known templates + per-cutout bg
    dm_truth = RomanWFIBeamBackend(
        cutouts=_build_synthetic_cutout_pair(opt_model, sens, ra, dec),
        optical_model=opt_model,
        sensitivity=sens,
        ra=ra,
        dec=dec,
        direct_sci=np.ones_like(seg_map, dtype=np.float64),
        direct_wcs=seg_wcs,
        direct_seg=seg_map,
    )
    A_nuis, _ = dm_truth.prepare_fit(
        spec_wavs, seg_map, seg_wcs, seg_ids, fit_background=True, poly_order=0
    )
    seeds_true, shifts_true = sampler.gen_model_seeds_from_iter(0, 2, 1)
    sampler.gen_all_spectra_from_seeds(
        seeds_true, extra_region_idxs=shifts_true, n_extra_samples=1
    )
    n_spec_per_reg = 3
    spectra_3d = sampler.model_spectra.reshape(len(seg_ids), n_spec_per_reg, -1)
    A_tmpl = np.zeros((len(seg_ids) * n_spec_per_reg, dm_truth.n_active))
    dm_truth.forward_model(spectra_3d, A_tmpl)

    true_bg = np.array([0.15, 0.25], dtype=np.float64)
    true_coeffs = np.zeros(len(seg_ids) * n_spec_per_reg, dtype=np.float64)
    for r in range(len(seg_ids)):
        true_coeffs[r * n_spec_per_reg] = 1.2 + 0.25 * r
    y_obs = true_bg @ A_nuis + true_coeffs @ A_tmpl

    obs_cutouts = _build_synthetic_cutout_pair(opt_model, sens, ra, dec)
    offset = 0
    for c in obs_cutouts:
        n_fit = int(np.count_nonzero(c.fit_mask))
        c.sci[c.fit_mask] = y_obs[offset : offset + n_fit]
        offset += n_fit
    dm_truth.close()

    dm = RomanWFIBeamBackend(
        cutouts=obs_cutouts,
        optical_model=opt_model,
        sensitivity=sens,
        ra=ra,
        dec=dec,
        direct_sci=np.ones_like(seg_map, dtype=np.float64),
        direct_wcs=seg_wcs,
        direct_seg=seg_map,
    )

    fit_cfg = {
        "workflow": {"field_name": "roman-test", "seed": 2744},
        "paths": {"root_dir": str(tmp_path), "out_dir": "stage3_out"},
        "backend": {"type": "roman_wfi"},
        "fitting": {
            "n_region_samples": 2,
            "n_iters": 2,
            "n_shifted": 1,
            "n_shifted_samples": 1,
            "overwrite": True,
            "save_stacks": True,
            "save_lines": True,
            "nnls": {"method": "scipy", "iters": [500, 1000], "tol": [1e-4, 1e-8]},
        },
    }
    use_lines = [
        {"name": "Ha", "wave": 6564.697},
        {"name": "OIII-5007", "wave": 5008.240},
    ]

    with MultiRegionFit(
        config=fit_cfg,
        obj_id=101,
        obj_z=obj_z,
        binned_data_path=binned_path,
        template_sampler=sampler,
        data_model=dm,
        run_all=False,
    ) as fitter:
        hdf5_path = fitter.fit_at_z(
            obj_z,
            spec_wavs=spec_wavs,
            n_samples=2,
            n_iters=2,
            n_shifted=1,
            n_shifted_samples=1,
            cpu_count=1,
            overwrite=True,
            use_lines=use_lines,
            save_stacks=True,
            save_lines=True,
            nnls_method="scipy",
            nnls_iters=[500, 1000],
            nnls_tol=[1e-4, 1e-8],
            verbose=False,
        )
        assert hdf5_path.is_file()
        assert fitter.best_chi2 < 1e-3
        assert np.allclose(fitter.out_coeffs[:2], true_bg, atol=1e-2)

        stacked_path = (
            fitter.multireg_out_dir / f"regions_{101:05d}_z_{obj_z}_stacked.fits"
        )
        assert stacked_path.is_file()
        with fits.open(stacked_path) as shdul:
            assert ("SCI", 0) in shdul and ("MODEL", 1) in shdul

        line_fits = (
            fitter.multireg_out_dir
            / f"regions_{101:05d}_z_{obj_z}_0.11arcsec.line.fits"
        )
        line_png = (
            fitter.multireg_out_dir / f"regions_{101:05d}_z_{obj_z}_0.11arcsec.line.png"
        )
        assert line_fits.is_file()
        assert line_png.is_file()
        with fits.open(line_fits) as lhdul:
            assert lhdul[0].header["NUMLINES"] == 2
            assert ("LINE", "Ha") in lhdul
            assert ("MODEL", "Ha") in lhdul
            assert ("STAT_ERR", "Ha") in lhdul
            assert ("NEXP", "Ha") in lhdul
            assert "SEG" in lhdul

        restored = MultiRegionFit.load_fit(hdf5_path)
        assert isinstance(restored.data_model, RomanWFIBeamBackend)
        assert np.allclose(restored.out_coeffs, fitter.out_coeffs)
        restored.close()


def test_roman_warmup_and_roman_disperser_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Numba cache warmup and ``roman_disperser`` engine error/adapter path.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for patching attributes during tests.
    """
    warmed = warmup_numba_cache(include_optional=False, backend_type="roman_wfi")
    assert "_project_csr_to_csc_chunk" in warmed
    assert "_deposit_gdps_region_dense" in warmed

    opt_model = RomanOpticalModel(_build_synthetic_optmodel_dict())
    sens = RomanSensitivity.from_table([9500.0, 20000.0], [0.05, 0.05])
    cutouts = _build_synthetic_cutout_pair(
        opt_model, sens, 10.0, -20.0, roll_pa_list=(0.0,)
    )
    wcs = make_tan_wcs(shape=(12, 12), crval=(10.0, -20.0), pixscale_arcsec=0.11)
    seg_map = np.zeros((12, 12), dtype=np.int32)
    seg_map[4:8, 4:8] = 1

    backend = RomanWFIBeamBackend(
        cutouts=cutouts,
        optical_model=opt_model,
        sensitivity=sens,
        dispersion_engine="roman_disperser",
        ra=10.0,
        dec=-20.0,
    )
    spec_wavs = np.arange(11000.0, 16000.0, 100.0)

    # When jax / roman_disperser is unavailable, prepare_fit raises ImportError
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "roman_disperser", None)
        for mod_name in [k for k in sys.modules if k.startswith("roman_disperser.")]:
            mp.setitem(sys.modules, mod_name, None)
        with pytest.raises(ImportError, match="roman_disperser"):
            backend.prepare_fit(spec_wavs, seg_map, wcs, np.array([1]))

    # Verify in-memory GDPS optical_model is serialised for roman_disperser
    class _DummyRdModel:
        def __init__(self, path: str) -> None:
            self.config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    def _fail_path(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("should not be called when GDPS optical_model is supplied")

    dummy_rd_om = SimpleNamespace(RomanOpticalModel=_DummyRdModel)
    dummy_rd_paths = SimpleNamespace(optical_model_path=_fail_path)
    loaded = backend._load_roman_disperser_optical_model(
        dummy_rd_om, dummy_rd_paths, None
    )
    assert loaded.config["roman"]["meta"]["optical_element"] == "GRISM"

    # With a mocked operator extractor, the CSR/CSC assembly works identically
    def _fake_extract(
        cutout: RomanRawCutout,
        stamp_os: Any,
        ra_c: float,
        dec_c: float,
        wavs: np.ndarray,
    ) -> np.ndarray:
        del stamp_os, ra_c, dec_c
        n_fit = int(np.count_nonzero(cutout.fit_mask))
        mat = np.zeros((n_fit, len(wavs)), dtype=np.float64)
        for j in range(len(wavs)):
            mat[j % n_fit, j] = 1.0
        return mat

    monkeypatch.setattr(backend, "_extract_roman_disperser_operator", _fake_extract)
    backend.prepare_fit(spec_wavs, seg_map, wcs, np.array([1]))
    spectra = np.ones((1, 2, len(spec_wavs)), dtype=np.float64)
    X_csc, _, _ = backend.build_weighted_csc(spectra, include_nuisance=False)
    assert X_csc.nnz > 0
    backend.close()


def test_roman_wfi_filter_throughputs_bundled(tmp_path: Path) -> None:
    """
    Verify bundled Roman WFI throughput tables and `Bagpipes2D` loading.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    import wfss_tools

    filter_dir = Path(wfss_tools.__file__).parent / "data" / "filter_throughputs"
    roman_names = [
        "roman-wfi-f062",
        "roman-wfi-f087",
        "roman-wfi-f106",
        "roman-wfi-f129",
        "roman-wfi-f146",
        "roman-wfi-f158",
        "roman-wfi-f184",
        "roman-wfi-f213",
    ]
    for name in roman_names:
        fpath = filter_dir / f"{name}.txt"
        assert fpath.is_file()
        arr = np.loadtxt(fpath)
        assert arr.ndim == 2 and arr.shape[1] == 2
        assert np.all(np.diff(arr[:, 0]) > 0.0)
        assert np.all((arr[:, 1] >= 0.0) & (arr[:, 1] <= 1.0))
        assert float(arr[:, 1].max()) > 0.3

    pytest.importorskip("bagpipes")
    from wfss_tools.sed.bagpipes import Bagpipes2D

    fitter = Bagpipes2D(obj_z=1.35, root_dir=tmp_path, out_dir=tmp_path)
    loaded = fitter.load_filters_from_names(roman_names)
    assert len(loaded) == len(roman_names)
    assert all(Path(p).is_file() for p in loaded)


def test_build_roman_contamination_and_subtraction(tmp_path: Path) -> None:
    """
    Verify `build_roman_contamination`, refinement, and backend subtraction.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.
    """
    opt_model = RomanOpticalModel(
        _build_synthetic_optmodel_dict(with_distortion=True, wl_transform="linear")
    )
    sens = RomanSensitivity.from_table([9500.0, 20000.0], [1.0e15, 1.0e15])
    ra, dec = 10.0, -20.0
    cutout = _build_synthetic_cutout_pair(
        opt_model, sens, ra, dec, roll_pa_list=(0.0,), pad_x=24, pad_y=24
    )[0]

    # Target self (same ID or within radius), bright overlapping neighbour,
    # faint excluded neighbour (> mag_limit), and far off-cutout source.
    cat = Table(
        {
            "object_id": [1, 2, 3, 4, 5],
            "ra": [ra, ra + 0.0001, ra + 0.0004, ra - 0.0004, ra + 0.02],
            "dec": [dec, dec, dec, dec, dec],
            "mag": [20.0, 20.5, 21.0, 26.5, 19.0],
            "fwhm": [0.22, 0.22, 0.25, 0.25, 0.25],
        }
    )

    c_base, info = build_roman_contamination(
        cutout,
        cat,
        opt_model,
        sens,
        orders=("1",),
        mag_limit=24.5,
        target_ra=ra,
        target_dec=dec,
        target_id=1,
        target_exclude_arcsec=0.75,
        in_place=False,
    )
    assert info["n_candidates"] == 2  # excludes target_id=1, close ID=2, faint ID=4
    assert info["n_overlapping"] == 1
    assert info["sources"][0]["source_id"] == 3
    assert c_base.shape == cutout.shape
    assert float(np.sum(c_base)) > 0.0

    # Tier-2 off-target refinement rescales bright neighbour and shields target trace
    true_scale = 2.4
    wav_t = np.linspace(opt_model.wavelength_min, opt_model.wavelength_max, 256)
    tx_t, ty_t = opt_model.trace_from_sky(
        cutout.pointing, cutout.sca, ra, dec, wav_t, order="1"
    )
    cutout.sci = (true_scale * c_base + 0.05).astype(cutout.sci.dtype)
    iy_t = np.rint(ty_t.ravel()).astype(int) - cutout.y0
    ix_t = np.rint(tx_t.ravel()).astype(int) - cutout.x0
    for dx_t in (-1, 0, 1):
        in_t = (iy_t >= 0) & (iy_t < cutout.shape[0]) & (ix_t + dx_t >= 0)
        in_t &= ix_t + dx_t < cutout.shape[1]
        cutout.sci[iy_t[in_t], ix_t[in_t] + dx_t] += 10.0
    c_ref, info_ref = build_roman_contamination(
        cutout,
        cat,
        opt_model,
        sens,
        orders=("1",),
        mag_limit=24.5,
        target_ra=ra,
        target_dec=dec,
        target_id=1,
        refine_bright_mag=22.0,
        refine_poly_order=0,
        in_place=True,
        fcontam=0.2,
    )
    assert info_ref["n_refined"] == 1
    assert np.isclose(
        float(np.sum(c_ref)) / float(np.sum(c_base)), true_scale, rtol=0.15
    )
    assert np.allclose(cutout.contam, c_ref)
    assert float(np.min(cutout.weight)) < 1.0

    # Backend subtracts cutout.contam from backend.sci and exports CONTAM HDU
    dm = RomanWFIBeamBackend(
        cutouts=[cutout],
        optical_model=opt_model,
        sensitivity=sens,
        ra=ra,
        dec=dec,
    )
    expected_sci = (cutout.sci - cutout.contam)[cutout.fit_mask]
    assert np.allclose(dm.sci, expected_sci)
    stacked = dm.save_model_products(
        tmp_path / "contam_stacked.fits",
        full_model=np.zeros(dm.n_active, dtype=np.float64),
        cont_model=np.zeros(dm.n_active, dtype=np.float64),
        neb_model=np.zeros(dm.n_active, dtype=np.float64),
        fit_meta={
            "obj_z": 1.35,
            "chi2": 1.0,
            "dof": dm.n_active,
            "unique_temp": 1,
            "chi2nu": 0.1,
        },
    )
    with fits.open(stacked) as hdul:
        assert ("CONTAM", 0) in hdul
        assert np.allclose(hdul["CONTAM", 0].data, cutout.contam)
    dm.close()
