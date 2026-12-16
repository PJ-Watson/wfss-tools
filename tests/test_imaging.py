"""Unit tests for ``wfss_tools.imaging``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, Sip

from tests.conftest import MockDataModel, make_tan_wcs
from wfss_tools.imaging.aligner import BeamAligner
from wfss_tools.imaging.binning import (
    bin_and_save,
    colour_aggregate,
    hexbin,
    permute_axes_subtract,
    save_binned_data_fits,
)
from wfss_tools.imaging.discovery import find_matches, parse_images_from_pattern
from wfss_tools.imaging.psf import match_photutils, reproject_and_convolve
from wfss_tools.imaging.reproject import (
    align_direct_images,
    gen_new_wcs,
    get_bounding_cutout_slice,
    pad_wcs,
    pc_to_cd,
    reproject_image,
    reproject_subpixel,
    shift_and_accumulate_2d,
)


def test_hexbin_colour_aggregate_and_bin_and_save(
    tmp_path: Path, synthetic_dataset: dict[str, Any]
) -> None:
    """
    Verify hexagonal binning, colour-space aggregation, and FITS export.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    """
    yy, xx = np.mgrid[:12, :12]
    sig = np.full((12, 12), 10.0)
    noise = np.full((12, 12), 2.0)

    labels, nbins, sn, inv = hexbin(
        xx.ravel(), yy.ravel(), sig.ravel(), noise.ravel(), bin_diameter=4
    )
    assert nbins > 1
    assert len(labels) == 144
    assert len(sn) == nbins
    assert len(inv) == 144

    diff = permute_axes_subtract(np.array([[1.0, 2.0], [4.0, 7.0]]))
    assert diff.shape == (2, 2, 2)
    assert np.allclose(diff[0, 1], [3.0, 5.0])

    orig_imgs = [np.full((12, 12), v) for v in (1.0, 2.0, 4.0)]
    c_labels, c_nbins, c_sn, _ = colour_aggregate(
        orig_imgs, sig, noise, target_sn=12.0, plot=False, quiet=True
    )
    assert c_labels.shape == (12, 12)
    assert c_nbins >= 2
    assert len(c_sn) == c_nbins

    out_dir = tmp_path / "binned"
    binned_path = bin_and_save(
        obj_id=101,
        out_dir=out_dir,
        seg_map=synthetic_dataset["seg_map"],
        info_dict=synthetic_dataset["info_dict"],
        sn_filter="band-b",
        target_sn=80.0,
        bin_scheme="colour",
        bin_diameter=3,
        padding=4,
        plot=False,
        quiet=True,
        overwrite=False,
        primary_header_items={"OBJID": (101, "Object ID")},
    )
    binned_path = Path(binned_path)
    assert binned_path.is_file()

    with fits.open(binned_path) as hdul:
        assert hdul[0].header["OBJID"] == 101
        assert "SEG_MAP" in hdul
        assert "PHOT_CAT" in hdul
        phot = Table(hdul["PHOT_CAT"].data)
        assert len(phot) >= 1
        assert "band-b_sci" in phot.colnames
        assert "band-b_var" in phot.colnames

    # Overwrite guard on bin_and_save and save_binned_data_fits
    with pytest.raises(OSError):
        bin_and_save(
            obj_id=101,
            out_dir=out_dir,
            seg_map=synthetic_dataset["seg_map"],
            info_dict=synthetic_dataset["info_dict"],
            sn_filter="band-b",
            target_sn=80.0,
            bin_scheme="colour",
            bin_diameter=3,
            padding=4,
            plot=False,
            quiet=True,
            overwrite=False,
        )

    with pytest.raises(OSError):
        save_binned_data_fits(
            bin_labels=(synthetic_dataset["seg_map"] > 0).astype(int),
            out_path=binned_path,
            filter_keys=["band-a"],
            signal_paths=[synthetic_dataset["info_dict"]["band-a"]["sci"]],
            var_paths=[synthetic_dataset["info_dict"]["band-a"]["var"]],
            overwrite=False,
        )


def test_wcs_padding_and_reprojection_kernels(tmp_path: Path) -> None:
    """
    Verify ``pc_to_cd``, ``pad_wcs``, ``gen_new_wcs``, and subpixel kernels.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    wcs = make_tan_wcs(shape=(20, 30))
    pc_hdr = wcs.to_header()
    cd_hdr = pc_to_cd(pc_hdr)
    assert "CD1_1" in cd_hdr and "PC1_1" not in cd_hdr

    # Scalar, asymmetric, and SIP distortion padding
    w_sip = make_tan_wcs(shape=(80, 100))
    a = np.zeros((3, 3))
    a[2, 0] = 1e-6
    b = np.zeros((3, 3))
    b[0, 2] = 1e-6
    w_sip.sip = Sip(a, b, None, None, list(w_sip.wcs.crpix))

    w_scalar = pad_wcs(w_sip, 10)
    assert tuple(w_scalar._naxis) == (120, 100)

    w_asym = pad_wcs(w_sip, (20, 5))
    assert tuple(w_asym._naxis) == (110, 120)
    ra0, dec0 = w_sip.all_pix2world(30.0, 40.0, 0)
    ra1, dec1 = w_asym.all_pix2world(35.0, 60.0, 0)
    assert np.allclose([ra0, dec0], [ra1, dec1], atol=1e-10)

    # gen_new_wcs with asymmetric padding
    nonsq_path = tmp_path / "nonsq.fits"
    nonsq = np.ones((40, 80), dtype=np.float32)
    w_ns = make_tan_wcs(shape=(40, 80), pixscale_arcsec=0.04)
    fits.writeto(nonsq_path, nonsq, header=w_ns.to_header(), overwrite=True)
    new_wcs, new_shape = gen_new_wcs(nonsq_path, resolution=0.04, padding=(12, 4))
    assert isinstance(new_wcs, WCS)
    assert new_shape[0] > 40 + 12 and new_shape[1] > 80

    # Shift-and-accumulate flux conservation
    in_sci = np.zeros((16, 16), dtype=np.float32)
    in_sci[6:10, 6:10] = 2.5
    in_wht = np.ones((16, 16), dtype=np.float32)
    out_sci = np.zeros((16, 16), dtype=np.float32)
    out_wht = np.zeros((16, 16), dtype=np.float32)
    shift_and_accumulate_2d(in_sci, in_wht, 1.25, -0.75, out_sci, out_wht)
    assert np.isclose(out_sci.sum(), in_sci.sum(), rtol=1e-5)

    # Subpixel reprojection flux conservation
    repr_sub = reproject_subpixel(
        (in_sci, make_tan_wcs((16, 16))), make_tan_wcs((16, 16)), (16, 16)
    )
    assert np.isclose(repr_sub.sum(), in_sci.sum(), rtol=1e-4)

    # Non-overlapping bounding slice raises ValueError
    far_wcs = make_tan_wcs(shape=(16, 16), crval=(10.5, -20.0))
    with pytest.raises(ValueError, match="No spatial overlap"):
        get_bounding_cutout_slice(far_wcs, (16, 16), w_ns, (40, 80))

    # reproject_image with str path and non-square preliminary_buffer
    out_repr = tmp_path / "repr_nonsq.fits"
    w_out = make_tan_wcs(shape=(28, 60), pixscale_arcsec=0.04)
    reproject_image(
        input_path=nonsq_path,
        output_path=str(out_repr),
        output_wcs=w_out,
        output_shape=(28, 60),
        method="exact",
        preliminary_buffer=4,
        overwrite=True,
    )
    arr_out = fits.getdata(out_repr)
    assert arr_out.shape == (28, 60)
    assert np.allclose(arr_out, 1.0, atol=1e-3)

    with pytest.raises(ValueError):
        reproject_image(
            nonsq_path,
            tmp_path / "bad.fits",
            w_out,
            (28, 60),
            method="bad",
        )


def test_align_direct_images_and_discovery(
    tmp_path: Path, synthetic_dataset: dict[str, Any]
) -> None:
    """
    Verify direct image alignment variants and FITS file discovery helpers.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    """
    ref_wcs = synthetic_dataset["wcs"]
    ref_shape = synthetic_dataset["shape"]

    aligned_exact = align_direct_images(
        ref_beam=(ref_wcs, ref_shape),
        info_dict=synthetic_dataset["info_dict"],
        out_dir=tmp_path / "aligned_exact",
        reproject_method="exact",
        overwrite=True,
    )
    assert Path(aligned_exact["band-a"]["sci"]).is_file()

    dm = MockDataModel(ref_wcs=ref_wcs, ref_shape=ref_shape)
    aligned_sub = align_direct_images(
        dm,
        info_dict=synthetic_dataset["info_dict"],
        out_dir=tmp_path / "aligned_sub",
        reproject_method="subpixel",
        subpixel_sampling=3,
        overwrite=True,
    )
    assert Path(aligned_sub["band-c"]["var"]).is_file()

    with pytest.raises(ValueError):
        align_direct_images(info_dict=None)
    with pytest.raises(ValueError):
        align_direct_images(
            info_dict=synthetic_dataset["info_dict"], ref_wcs=ref_wcs, ref_shape=None
        )

    img_dir = Path(synthetic_dataset["info_dict"]["band-a"]["sci"]).parent
    found = parse_images_from_pattern(img_dir, pattern="*_sci.fits")
    assert set(found.keys()) == {
        "test-cam-f115w",
        "test-cam-f150w",
        "test-cam-f200w",
    }
    matched = find_matches(img_dir, found, pattern="*{filt}*_var.fits", key_name="var")
    assert all(
        "var" in meta and Path(meta["var"]).is_file() for meta in matched.values()
    )


def test_psf_matching_and_reproject_and_convolve(tmp_path: Path) -> None:
    """
    Verify `match_photutils` and `reproject_and_convolve` edge cases.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    yy, xx = np.mgrid[:15, :15]
    psf1 = np.exp(-((xx - 7) ** 2 + (yy - 7) ** 2) / (2 * 1.1**2))
    psf2 = np.exp(-((xx - 7) ** 2 + (yy - 7) ** 2) / (2 * 1.8**2))
    psf1_orig = psf1.copy()

    k_arr = match_photutils(psf1, psf2, oversample=1)
    assert np.array_equal(psf1, psf1_orig)
    assert np.isclose(k_arr.sum(), 1.0)

    psf1_path = tmp_path / "psf1.fits"
    psf2_path = tmp_path / "psf2.fits"
    fits.writeto(psf1_path, psf1, overwrite=True)
    fits.writeto(psf2_path, psf2, overwrite=True)
    k_path = tmp_path / "kernel.fits"
    k_file = match_photutils(
        str(psf1_path), str(psf2_path), out_path=str(k_path), oversample=1
    )
    assert k_path.is_file() and np.allclose(k_file, k_arr)

    wcs = make_tan_wcs(shape=(30, 30), pixscale_arcsec=0.04)
    img_path = tmp_path / "img.fits"
    data = np.zeros((30, 30), dtype=np.float32)
    data[12:18, 12:18] = 1.0
    fits.writeto(img_path, data, header=wcs.to_header(), overwrite=True)

    rc_dir = tmp_path / "rc_out"
    paths = reproject_and_convolve(
        ref_path=img_path,
        orig_images=img_path,
        psfs=str(psf1_path),
        out_dir=rc_dir,
        psf_target=str(psf2_path),
        psf_method="photutils",
        oversample=1,
        new_names=None,
    )
    assert (rc_dir / "psf1_matched_psf2.fits").is_file()
    assert not (rc_dir.parent / "psf1_matched_psf2.fits").exists()
    assert len(paths) == 1 and Path(paths[0]).is_file()

    # ArrayLike PSF, identical PSF shortcut, and psfs=None skip
    arr_paths = reproject_and_convolve(
        ref_path=img_path,
        orig_images=[img_path],
        psfs=psf1,
        out_dir=tmp_path / "rc_arr",
        psf_target=psf2,
        psf_method="photutils",
        oversample=1,
    )
    assert len(arr_paths) == 1 and Path(arr_paths[0]).is_file()

    same_paths = reproject_and_convolve(
        ref_path=img_path,
        orig_images=[img_path],
        psfs=psf2,
        out_dir=tmp_path / "rc_same",
        psf_target=psf2,
        psf_method="photutils",
        save_unconvolved=False,
    )
    assert len(same_paths) == 1 and Path(same_paths[0]).is_file()

    none_paths = reproject_and_convolve(
        ref_path=img_path,
        orig_images=[img_path],
        psfs=None,
        out_dir=tmp_path / "rc_none",
        psf_target=psf2,
    )
    assert none_paths == [None]

    with pytest.raises(ValueError):
        reproject_and_convolve(
            img_path, img_path, psf1, tmp_path, psf2, convolve_method="bad"
        )
    with pytest.raises(ValueError):
        reproject_and_convolve(
            img_path, img_path, psf1, tmp_path, psf2, psf_method="bad"
        )


def test_beam_aligner_relative_yaml_and_run_all(
    tmp_path: Path,
    synthetic_dataset: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify `BeamAligner` resolves relative YAML paths regardless of CWD.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    """
    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    cfg = {
        "workflow": {"field_name": "test-field"},
        "paths": {
            "root_dir": str(tmp_path),
            "out_dir": "aligner_out",
            "info_dict": "photometry_info.yaml",
        },
        "imaging": {
            "bin_scheme": "colour",
            "target_sn": 60.0,
            "sn_filter": "band-b",
            "bin_diameter": 3,
            "bin_kwargs": {"plot": False, "quiet": True, "padding": 4},
        },
        "backend": {"type": "mock_spectral"},
    }

    dm = MockDataModel(
        ref_wcs=synthetic_dataset["wcs"],
        ref_shape=synthetic_dataset["shape"],
        ref_seg_map=synthetic_dataset["seg_map"],
    )
    aligner = BeamAligner(obj_id=101, config=cfg, data_model=dm)
    for band_meta in aligner.info_dict.values():
        assert Path(band_meta["sci"]).is_file()
        assert Path(band_meta["var"]).is_file()

    beam_path, binned_path = aligner.run_all()
    assert beam_path is None
    assert binned_path.is_file()

    # Also test explicit ref_wcs / ref_shape / seg_map without data_model
    aligner_explicit = BeamAligner(
        obj_id=101,
        config=cfg,
        out_dir="aligner_explicit_out",
        ref_wcs=synthetic_dataset["wcs"],
        ref_shape=synthetic_dataset["shape"],
        seg_map=synthetic_dataset["seg_map"],
    )
    beam_path2, binned_path2 = aligner_explicit.run_all()
    assert beam_path2 is None
    assert binned_path2.is_file()
