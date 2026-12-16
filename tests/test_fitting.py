"""Unit tests for ``wfss_tools.fitting``, ``samplers``, and ``sed`` base."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from astropy.io import fits
from astropy.table import Table

from tests.conftest import MockDataModel, MockTemplateSampler
from wfss_tools.backends.base import SpectralDataModel
from wfss_tools.fitting.multiregion import (
    MultiRegionFit,
    deduplicate_region_spectra,
)
from wfss_tools.fitting.nnls import (
    _nnls_gram_cd,
    _polish_active_set_gram,
    _solve_nnls,
)
from wfss_tools.imaging.aligner import BeamAligner
from wfss_tools.samplers.lines import CLOUDY_LINE_MAP
from wfss_tools.sed.base import NullSEDFitter


def test_nnls_solvers_dense_sparse_and_gram_polish() -> None:
    """
    Verify NNLS solvers and polishing on dense and sparse inputs.
    """
    rng = np.random.default_rng(123)
    X_dense = rng.uniform(0.1, 1.0, size=(30, 5))
    true_beta = np.array([2.0, 0.0, 1.5, 0.0, 0.8], dtype=np.float64)
    y = X_dense @ true_beta

    G = X_dense.T @ X_dense
    c = X_dense.T @ y
    beta_cd, iters = _nnls_gram_cd(G, c, max_iters=2000, tol=1e-10)
    assert iters >= 1
    assert np.allclose(beta_cd, true_beta, atol=1e-5)

    X_csc = sp.csc_matrix(X_dense)
    beta_scipy_dense, _ = _solve_nnls(
        np.asfortranarray(X_dense),
        y,
        method="scipy",
        max_iters=500,
        tol=1e-8,
        nnls_threads=1,
    )
    beta_scipy_sparse, _ = _solve_nnls(
        X_csc, y, method="scipy", max_iters=500, tol=1e-8, nnls_threads=1
    )
    assert np.allclose(beta_scipy_dense, true_beta, atol=1e-6)
    assert np.allclose(beta_scipy_sparse, true_beta, atol=1e-6)

    polished = _polish_active_set_gram(
        X_csc, y, np.array([1.9, 0.0, 1.4, 0.0, 0.7]), kkt_tol=1e-6
    )
    assert np.allclose(polished, true_beta, atol=1e-5)

    with pytest.raises(ValueError, match="Unsupported `nnls_method`"):
        _solve_nnls(
            X_dense, y, method="invalid", max_iters=10, tol=1e-4, nnls_threads=1
        )


def test_deduplicate_region_spectra_and_line_table() -> None:
    """
    Verify template deduplication and ``CLOUDY_LINE_MAP`` schema integrity.
    """
    spec_a = np.array([1.0, 2.0, 3.0])
    spec_b = np.array([2.0, 1.0, 0.5])
    spec_zero = np.zeros(3)

    spectra = np.array(
        [
            [spec_a, spec_a, spec_zero, spec_b],
            [spec_zero, spec_b, spec_b, spec_a],
        ]
    )
    keep = deduplicate_region_spectra(spectra)
    assert np.array_equal(
        keep,
        np.array(
            [
                [True, False, False, True],
                [False, True, False, True],
            ]
        ),
    )

    tids = np.array([[10, 10, 11, 12], [99, 12, 12, 10]])
    keep_ids = deduplicate_region_spectra(spectra, template_ids=tids)
    assert np.array_equal(keep_ids, keep)

    assert len(CLOUDY_LINE_MAP) > 0
    for entry in CLOUDY_LINE_MAP:
        assert entry["wave"] > 0
        assert any(k in entry for k in ("name", "grizli", "cloudy"))


def _prepare_binned_for_fitting(tmp_path: Path, dataset: dict[str, Any]) -> Path:
    """Run Stage 1 binning with ``MockDataModel`` to produce ``*_data.fits``."""
    cfg = {
        "workflow": {"field_name": "fit-test"},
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
        "backend": {"type": "mock_spectral"},
    }
    dm = MockDataModel(
        ref_wcs=dataset["wcs"],
        ref_shape=dataset["shape"],
        ref_seg_map=dataset["seg_map"],
    )
    aligner = BeamAligner(obj_id=101, config=cfg, data_model=dm)
    _, binned_path = aligner.run_all()
    return binned_path


@pytest.mark.parametrize(
    ("sparse", "memmap"),
    [
        (False, False),
        (False, True),
        (True, False),
    ],
)
def test_multiregion_fit_and_hdf5_round_trip(
    tmp_path: Path,
    synthetic_dataset: dict[str, Any],
    sparse: bool,
    memmap: bool,
) -> None:
    """
    Verify ``MultiRegionFit`` recovery, checkpointing, and HDF5 reload.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    sparse : bool
        Whether the mock backend uses sparse CSC dispersion.
    memmap : bool
        Whether dense fallback uses a disk-backed memmap buffer.
    """
    binned_path = _prepare_binned_for_fitting(tmp_path, synthetic_dataset)
    phot_cat = Table.read(binned_path, hdu="PHOT_CAT")
    seg_map = fits.getdata(binned_path, "SEG_MAP")
    seg_wcs = synthetic_dataset["wcs"]
    seg_ids = np.asarray(phot_cat["bin_id"], dtype=int)

    obj_z = 1.35
    sampler = MockTemplateSampler(
        region_ids=seg_ids,
        obj_z=obj_z,
        seed=2744,
        n_templates=5,
    )

    # Synthesise exact noiseless observations from known template amplitudes + bg
    dm_truth = MockDataModel(
        n_channels=48,
        sparse=sparse,
        pedestal=0.05,
        ref_wcs=seg_wcs,
        ref_shape=synthetic_dataset["shape"],
    )
    A_nuis, _ = dm_truth.prepare_fit(
        sampler.spec_wavs,
        seg_map,
        seg_wcs,
        seg_ids,
        fit_background=True,
        poly_order=0,
    )
    seeds_true, shifts_true = sampler.gen_model_seeds_from_iter(0, 2, 1)
    sampler.gen_all_spectra_from_seeds(
        seeds_true, extra_region_idxs=shifts_true, n_extra_samples=1
    )
    n_spec_per_reg = 2 + 1
    spectra_3d = sampler.model_spectra.reshape(len(seg_ids), n_spec_per_reg, -1)
    A_tmpl = np.zeros((len(seg_ids) * n_spec_per_reg, dm_truth.n_active))
    dm_truth.forward_model(spectra_3d, A_tmpl)

    true_bg = 0.2
    true_tmpl_coeffs = np.zeros(len(seg_ids) * n_spec_per_reg, dtype=np.float64)
    for r in range(len(seg_ids)):
        true_tmpl_coeffs[r * n_spec_per_reg] = 1.5 + 0.3 * r
    y_obs = true_bg * A_nuis[0] + true_tmpl_coeffs @ A_tmpl

    dm = MockDataModel(
        sci=y_obs,
        ivar=np.full_like(y_obs, 100.0),
        weight=np.ones_like(y_obs),
        sparse=sparse,
        pedestal=0.05,
        ref_wcs=seg_wcs,
        ref_shape=synthetic_dataset["shape"],
    )

    cfg = {
        "workflow": {"field_name": "fit-test", "seed": 2744},
        "paths": {
            "root_dir": str(tmp_path),
            "out_dir": "stage3_out",
            "temp_dir": "scratch",
        },
        "backend": {
            "type": "mock_spectral",
            "mock_spectral": {"sparse": sparse},
        },
        "fitting": {
            "n_region_samples": 2,
            "n_iters": 2,
            "n_shifted": 1,
            "n_shifted_samples": 1,
            "memmap": memmap,
            "overwrite": True,
            "save_stacks": True,
            "save_lines": True,
            "nnls": {
                "method": "scipy",
                "iters": [50, 200],
                "tol": [1e-4, 1e-8],
                "gram_polish": False,
            },
        },
    }

    use_lines = [
        {"name": "Ha", "wave": 6564.697},
        {"name": "OIII-5007", "wave": 5008.240},
    ]

    with MultiRegionFit(
        config=cfg,
        obj_id=101,
        obj_z=obj_z,
        binned_data_path=binned_path,
        template_sampler=sampler,
        data_model=dm,
        run_all=False,
    ) as fitter:
        hdf5_path = fitter.fit_at_z(
            obj_z,
            n_samples=2,
            n_iters=2,
            n_shifted=1,
            n_shifted_samples=1,
            memmap=memmap,
            cpu_count=1,
            overwrite=True,
            use_lines=use_lines,
            save_stacks=True,
            save_lines=True,
            nnls_method="scipy",
            nnls_iters=[50, 200],
            nnls_tol=[1e-4, 1e-8],
            verbose=False,
        )
        assert hdf5_path.is_file()
        assert fitter.best_chi2 < 1e-4
        assert np.allclose(fitter.out_coeffs[0], true_bg, atol=1e-3)
        assert fitter.output_table_path.is_file()

        stacked_path = (
            fitter.multireg_out_dir / f"regions_{101:05d}_z_{obj_z}_stacked.fits"
        )
        line_path = fitter.multireg_out_dir / f"regions_{101:05d}_z_{obj_z}.line.fits"
        assert stacked_path.is_file()
        assert line_path.is_file()

        # Resume path (overwrite=False) reuses checkpoint table cleanly
        resumed_path = fitter.fit_at_z(
            obj_z,
            n_samples=2,
            n_iters=2,
            n_shifted=1,
            n_shifted_samples=1,
            memmap=memmap,
            cpu_count=1,
            overwrite=False,
            use_lines=use_lines,
            save_stacks=False,
            save_lines=False,
            nnls_method="scipy",
            nnls_iters=[50, 200],
            nnls_tol=[1e-4, 1e-8],
            verbose=False,
        )
        assert resumed_path == hdf5_path

    # Self-contained HDF5 reload and product regeneration
    reloaded_dir = tmp_path / "reloaded_products"
    with MultiRegionFit.load_fit(hdf5_path) as restored:
        assert restored.obj_id == 101
        assert restored.obj_z == pytest.approx(obj_z)
        assert isinstance(restored.data_model, MockDataModel)
        assert isinstance(restored.template_sampler, MockTemplateSampler)

        regen_stack = restored.gen_stacked_spectra(out_dir=reloaded_dir, cpu_count=1)
        regen_lines = restored.gen_line_maps(
            use_lines=use_lines, out_dir=reloaded_dir, save_png=False, cpu_count=1
        )
        assert regen_stack.is_file()
        assert regen_lines is not None and regen_lines.is_file()
        assert fits.getval(regen_lines, "HASLINES", ext=0) == "Ha OIII-5007"


def test_null_sed_fitter_and_backend_from_config(
    tmp_path: Path, synthetic_dataset: dict[str, Any]
) -> None:
    """
    Verify ``NullSEDFitter`` pass-through.

    Also verify ``SpectralDataModel.from_config``.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    """
    binned_path = _prepare_binned_for_fitting(tmp_path, synthetic_dataset)
    null_fitter = NullSEDFitter(obj_z=1.35)
    res = null_fitter.fit(binned_data_path=binned_path)
    assert res.fitter_name == "grizli_empirical"
    assert res.binned_data_path == binned_path

    dm = SpectralDataModel.from_config(
        {
            "backend": {
                "type": "mock_spectral",
                "mock_spectral": {"n_channels": 24, "sparse": True, "pedestal": 0.1},
            }
        }
    )
    assert isinstance(dm, MockDataModel)
    assert dm.n_active == 24
    assert dm.supports_sparse is True
    assert dm.background_pedestal == pytest.approx(0.1)
