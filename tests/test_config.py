"""Unit tests for ``wfss_tools.config``."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import MockBackendConfig
from wfss_tools.config import (
    NNLSConfig,
    WFSSConfig,
    load_config,
    normalise_config,
    resolve_n_cores,
    resolve_paths,
)


def test_default_config_and_example_tomls() -> None:
    """
    Verify default config creation and loading of repository TOML examples.
    """
    default_cfg = load_config(None)
    assert isinstance(default_cfg, WFSSConfig)
    assert default_cfg.sed.seed == default_cfg.workflow.seed
    assert default_cfg.fitting.seed == default_cfg.workflow.seed

    repo_root = Path(__file__).resolve().parents[1]
    ex_cfg = load_config(repo_root / "examples" / "example_config.toml")
    assert ex_cfg.backend.type == "grizli_multibeam"
    assert ex_cfg.sed.method == "bagpipes"

    worked_cfg = load_config(
        repo_root / "examples" / "data" / "glass-a2744_03070" / "config_03070.toml"
    )
    assert worked_cfg.workflow.field_name == "glass-a2744"
    assert worked_cfg.fitting.n_iters == 50


def test_resource_and_seed_propagation() -> None:
    """
    Verify global resource and seed propagation plus explicit overrides.
    """
    cfg = normalise_config(
        {
            "workflow": {"seed": 42},
            "resources": {"n_cores": 6, "max_workers": 2},
            "imaging": {"n_cores": 2},
            "fitting": {"seed": 99},
        }
    )
    assert cfg.imaging.n_cores == 2
    assert cfg.sed.n_cores == 6
    assert cfg.fitting.n_cores == 6
    assert cfg.sed.seed == 42
    assert cfg.fitting.seed == 99

    # Input mapping is not mutated by normalise_config
    raw = {"workflow": {"seed": 11}}
    cfg2 = normalise_config(raw)
    assert cfg2.sed.seed == 11
    assert "sed" not in raw


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"unknown_section": {}},
        {"workflow": {"bad_key": 1}},
        {"workflow": {"seed": True}},
        {"resources": {"n_cores": 0}},
        {"resources": {"n_cores": -2}},
        {"resources": {"n_cores": True}},
        {"imaging": {"reproject_method": "nearest"}},
        {"imaging": {"bin_scheme": "voronoi"}},
        {"imaging": {"target_sn": 0}},
        {"fitting": {"nnls": {"method": "unknown"}}},
        {"fitting": {"nnls": {"iters": [10, 20, 30]}}},
        {"fitting": {"nnls": {"tol": [1e-4, -1.0]}}},
        {"fitting": {"use_lines": ["NotARealLine"]}},
        {"fitting": {"use_lines": [{"name": "Ha", "wave": 6564.7}]}},
        {"sampler": {"spec_wavs": []}},
        {"sampler": {"veldisp": False}},
    ],
)
def test_config_validation_rejects_invalid_inputs(bad_cfg: dict) -> None:
    """
    Verify strict schema validation rejects malformed or unknown keys.

    Parameters
    ----------
    bad_cfg : dict
        Invalid configuration dictionary expected to fail validation.
    """
    with pytest.raises(ValueError):
        normalise_config(bad_cfg)


def test_load_config_invalid_type() -> None:
    """
    Verify `load_config` rejects unsupported config object types.
    """
    with pytest.raises(TypeError):
        load_config(12345)  # type: ignore[arg-type]


def test_plugin_section_round_trip() -> None:
    """
    Verify `PluginSection` preserves subtables and drops ``None`` values.
    """
    cfg = normalise_config(
        {
            "backend": {
                "type": "mock_spectral",
                "mock_spectral": {"n_channels": 32, "sparse": True},
            },
            "sed": {
                "method": "mock_sed",
                "mock_sed": {"fail_obj_ids": [999]},
            },
        }
    )
    assert cfg.backend.plugin_dict("mock_spectral") == {
        "n_channels": 32,
        "sparse": True,
    }
    dumped = cfg.to_dict(drop_none=True)
    assert "n_workers" not in dumped["imaging"]
    assert dumped["backend"]["mock_spectral"]["sparse"] is True

    parsed = cfg.backend.plugin_config("mock_spectral", MockBackendConfig)
    assert isinstance(parsed, MockBackendConfig)
    assert parsed.n_channels == 32
    assert parsed.sparse is True

    nnls = NNLSConfig.from_dict({"iters": [10, 100], "tol": [1e-3, 1e-6]})
    assert nnls.iters == [10, 100]
    assert nnls.tol == [1e-3, 1e-6]


def test_resolve_n_cores_and_paths(tmp_path: Path) -> None:
    """
    Verify CPU core resolution and relative/override path resolution.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    assert resolve_n_cores(3) == 3
    assert resolve_n_cores(-1) >= 1
    assert resolve_n_cores(None) >= 1
    with pytest.raises(ValueError):
        resolve_n_cores(True)  # type: ignore[arg-type]

    info_abs = tmp_path / "abs_info.yaml"
    cfg = normalise_config(
        {
            "paths": {
                "root_dir": str(tmp_path),
                "out_dir": "outputs",
                "extractions_dir": "raw",
                "info_dict": "phot.yaml",
            }
        }
    )
    paths = resolve_paths(cfg)
    assert paths["root_dir"] == tmp_path
    assert paths["out_dir"] == tmp_path / "outputs"
    assert paths["extractions_dir"] == tmp_path / "raw"
    assert paths["binned_data_dir"] == tmp_path / "outputs" / "binned_data"
    assert paths["multiregion_dir"] == tmp_path / "outputs" / "multiregion"
    assert paths["temp_dir"] is None
    assert paths["info_dict"] == tmp_path / "phot.yaml"

    overridden = resolve_paths(cfg, temp_dir="scratch", info_dict=info_abs)
    assert overridden["temp_dir"] == tmp_path / "scratch"
    assert overridden["info_dict"] == info_abs
