"""Unit tests for ``wfss_tools.workflow``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from astropy.table import Table

from tests.conftest import (
    MockDataModel,
    MockSEDFitter,
    create_synthetic_imaging_dataset,
)
from wfss_tools.workflow import (
    BatchMultiRegionManager,
    GalaxyTarget,
    MultiRegionManager,
    _normalise_targets,
)


def test_galaxy_target_and_normalise_targets() -> None:
    """
    Verify target normalisation across all supported input representations.
    """
    with pytest.raises(TypeError):
        GalaxyTarget(obj_id=True, obj_z=1.0)  # type: ignore[arg-type]

    from_map = _normalise_targets({101: 1.2, 102: 2.3})
    assert [t.obj_id for t in from_map] == [101, 102]

    tbl = Table({"obj_id": [101, 102], "z": [1.2, 2.3], "field": ["a", "b"]})
    from_tbl = _normalise_targets(tbl)
    assert from_tbl[0].meta["field"] == "a"

    from_pairs = _normalise_targets([(101, 1.2), (102, 2.3)])
    from_dicts = _normalise_targets([{"id": 101, "redshift": 1.2}])
    from_objs = _normalise_targets([GalaxyTarget(101, 1.2)])
    from_bare = _normalise_targets([101, 102], redshifts=[1.2, 2.3])
    assert from_pairs[0].obj_z == pytest.approx(1.2)
    assert from_dicts[0].obj_id == 101
    assert from_objs[0].obj_id == 101
    assert [t.obj_z for t in from_bare] == [1.2, 2.3]

    with pytest.raises(ValueError, match="Duplicate `obj_id`"):
        _normalise_targets([(101, 1.0), (101, 2.0)])
    with pytest.raises(ValueError):
        _normalise_targets([101, 102], redshifts=[1.0])


def test_multiregion_manager_end_to_end_and_logging(
    tmp_path: Path, synthetic_dataset: dict[str, Any]
) -> None:
    """
    Verify `MultiRegionManager` end-to-end and stage-by-stage execution.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    synthetic_dataset : dict[str, Any]
        Synthetic multi-band dataset fixture.
    """
    cfg = {
        "workflow": {"field_name": "mgr-test", "seed": 2744},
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
        "fitting": {
            "n_region_samples": 2,
            "n_iters": 2,
            "n_shifted": 1,
            "n_shifted_samples": 1,
            "save_stacks": True,
            "save_lines": True,
            "use_lines": [{"name": "Ha", "wave": 6564.697}],
            "nnls": {"method": "scipy", "iters": 50, "tol": 1e-4, "gram_polish": False},
        },
    }

    dm = MockDataModel(
        ref_wcs=synthetic_dataset["wcs"],
        ref_shape=synthetic_dataset["shape"],
        ref_seg_map=synthetic_dataset["seg_map"],
        sparse=True,
    )
    sed_fitter = MockSEDFitter(obj_z=1.35, config=cfg)

    manager = MultiRegionManager(
        config_path=cfg,
        obj_id=101,
        obj_z=1.35,
        sed_fitter=sed_fitter,
        data_model=dm,
        log_to_file=True,
    )
    hdf5_path = manager.run_all()
    assert hdf5_path.is_file()
    assert manager.log_path.is_file()

    # Stage-by-stage execution
    beam_p, binned_p = manager.run_alignment()
    assert beam_p is None
    assert binned_p.is_file()
    sed_res = manager.run_sed_fit(binned_data_path=binned_p)
    assert sed_res.catalogue_path is not None and sed_res.catalogue_path.is_file()
    fit_p = manager.run_grism_fit(
        beam_path=beam_p, binned_data_path=binned_p, sed_fit_result=sed_res
    )
    assert fit_p.is_file()


def _batch_base_config(
    base_dir: Path,
    *,
    max_workers: int = 1,
    sed_method: str = "mock_sed",
    fail_obj_ids: list[int] | None = None,
    fail_stage: str = "fit",
) -> dict[str, Any]:
    """
    Build a core-only configuration dictionary for batch workflow tests.
    """
    return {
        "workflow": {"field_name": "batch-test", "seed": 2744},
        "paths": {
            "root_dir": str(base_dir),
            "out_dir": "batch_out",
            "info_dict": "photometry_info.yaml",
        },
        "resources": {"n_cores": 2, "max_workers": max_workers},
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
        "sed": {
            "method": sed_method,
            sed_method: (
                {
                    "fail_obj_ids": fail_obj_ids or [],
                    "fail_stage": fail_stage,
                }
                if sed_method in {"mock_sed", "mock_sed_joint"}
                else {}
            ),
        },
        "fitting": {
            "n_region_samples": 2,
            "n_iters": 1,
            "n_shifted": 1,
            "n_shifted_samples": 1,
            "save_stacks": False,
            "save_lines": False,
            "nnls": {"method": "scipy", "iters": 50, "tol": 1e-4, "gram_polish": False},
        },
    }


def test_batch_manager_resource_planning_and_lpt(tmp_path: Path) -> None:
    """
    Verify `BatchMultiRegionManager.plan_resources` and LPT ordering.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    create_synthetic_imaging_dataset(tmp_path, obj_ids=(101, 102))
    cfg = _batch_base_config(tmp_path, max_workers=1)
    batch = BatchMultiRegionManager(
        config_path=cfg,
        targets={101: 1.2, 102: 1.5},
        log_to_file=False,
        progress=False,
    )

    for stage in ("imaging", "sed_prepare", "sed_fit", "fitting"):
        alloc0 = batch.plan_resources(stage, n_items=0)
        assert alloc0.n_workers == 0
        alloc1 = batch.plan_resources(stage, n_items=1)
        assert alloc1.n_workers == 1
        alloc8 = batch.plan_resources(stage, n_items=8)
        assert alloc8.n_workers >= 1

    with pytest.raises(ValueError, match="Unknown workflow stage"):
        batch.plan_resources("bad_stage")

    batch.results[101].n_regions = 3
    batch.results[102].n_regions = 12
    ordered = batch._ordered_targets_by_regions(batch.targets)
    assert [t.obj_id for t in ordered] == [102, 101]


@pytest.mark.parametrize("sed_method", ["mock_sed", "mock_sed_joint"])
def test_batch_manager_end_to_end_and_joint_sed(
    tmp_path: Path, sed_method: str
) -> None:
    """
    Verify `BatchMultiRegionManager` across per-galaxy and joint SED plugins.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    sed_method : str
        Registered SED plugin identifier (``mock_sed`` or ``mock_sed_joint``).
    """
    dataset = create_synthetic_imaging_dataset(tmp_path, obj_ids=(101, 102))
    cfg = _batch_base_config(tmp_path, max_workers=1, sed_method=sed_method)

    batch = BatchMultiRegionManager(
        config_path=cfg,
        targets={101: 1.2, 102: 1.5},
        log_to_file=True,
        progress=False,
    )
    results = batch.run_all(
        imaging_kwargs={
            "ref_wcs": dataset["wcs"],
            "ref_shape": dataset["shape"],
            "seg_map": dataset["seg_map"],
        }
    )

    assert len(results) == 2
    assert all(r.status == "done" for r in results)
    assert all(
        r.grism_fit_path is not None and r.grism_fit_path.is_file() for r in results
    )
    assert (tmp_path / "batch_out" / "mock_sed_prep.txt").is_file()
    assert batch._sed_worker_overrides == {"prepared_flag": True}

    summary = batch.summary_table()
    assert len(summary) == 2
    assert list(summary["status"]) == ["done", "done"]


def test_batch_manager_failure_isolation_and_fail_fast(tmp_path: Path) -> None:
    """
    Verify failure isolation (``fail_fast=False``) and ``fail_fast=True``.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    dataset = create_synthetic_imaging_dataset(tmp_path, obj_ids=(101, 102))
    img_kw = {
        "ref_wcs": dataset["wcs"],
        "ref_shape": dataset["shape"],
        "seg_map": dataset["seg_map"],
    }

    cfg_isolated = _batch_base_config(
        tmp_path, max_workers=1, sed_method="mock_sed", fail_obj_ids=[101]
    )
    batch = BatchMultiRegionManager(
        config_path=cfg_isolated,
        targets={101: 1.2, 102: 1.5},
        fail_fast=False,
        log_to_file=False,
        progress=False,
    )
    batch.run_all(imaging_kwargs=img_kw)
    assert batch.results[101].status == "failed"
    assert batch.results[101].failed_stage == "sed_fit"
    assert "Simulated fit failure" in (batch.results[101].error or "")
    assert batch.results[102].status == "done"

    cfg_fast = _batch_base_config(
        tmp_path, max_workers=1, sed_method="mock_sed", fail_obj_ids=[101]
    )
    batch_fast = BatchMultiRegionManager(
        config_path=cfg_fast,
        targets={101: 1.2, 102: 1.5},
        fail_fast=True,
        log_to_file=False,
        progress=False,
    )
    batch_fast.run_alignment(**img_kw)
    with pytest.raises(RuntimeError, match="Simulated fit failure"):
        batch_fast.run_sed_fits()


def test_batch_manager_multiprocess_stage1(tmp_path: Path) -> None:
    """
    Verify real multi-process Stage 1 worker execution with ``max_workers=2``.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    dataset = create_synthetic_imaging_dataset(tmp_path, obj_ids=(101, 102))
    cfg = _batch_base_config(tmp_path, max_workers=2, sed_method="none")
    batch = BatchMultiRegionManager(
        config_path=cfg,
        targets={101: 1.2, 102: 1.5},
        log_to_file=True,
        progress=False,
    )
    res = batch.run_alignment(
        ref_wcs=dataset["wcs"],
        ref_shape=dataset["shape"],
        seg_map=dataset["seg_map"],
    )
    assert all(
        res[oid].binned_data_path is not None and res[oid].binned_data_path.is_file()
        for oid in (101, 102)
    )
    assert all(
        res[oid].log_path is not None and res[oid].log_path.is_file()
        for oid in (101, 102)
    )
