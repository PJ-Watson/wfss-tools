"""Unit tests for ``wfss_tools.samplers.lines`` and line translation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from tests.conftest import (
    MockDataModel,
    MockTemplateSampler,
    make_standalone_grizli_sampler,
    write_three_region_binned_fits,
)
from wfss_tools.config import load_config
from wfss_tools.fitting.multiregion import MultiRegionFit
from wfss_tools.samplers.agn import AGNTemplateSampler
from wfss_tools.samplers.lines import (
    CANONICAL_ATOMIC_LINES,
    CANONICAL_BLENDS,
    CANONICAL_LINES,
    DEFAULT_USE_LINES,
    LineSpec,
    resolve_line,
)


def test_canonical_registry_integrity() -> None:
    """
    Verify canonical tables, vacuum wavelengths, blends, and default lines.
    """
    for key, spec in CANONICAL_ATOMIC_LINES.items():
        assert spec.name == key
        assert spec.wave > 0.0
        assert spec.components == (key,)
        assert spec.is_broad is False

    for key, spec in CANONICAL_BLENDS.items():
        assert spec.name == key
        assert spec.wave > 0.0
        assert len(spec.components) >= 2
        for comp in spec.components:
            assert comp in CANONICAL_ATOMIC_LINES

    for name in DEFAULT_USE_LINES:
        spec = resolve_line(name)
        assert spec.name == name
        assert spec.wave > 0.0

    # Key NIR lines use rest-frame vacuum wavelengths
    assert CANONICAL_LINES["SIII-9531"].wave == pytest.approx(9533.21, abs=0.1)
    assert CANONICAL_LINES["SIII-9069"].wave == pytest.approx(9071.11, abs=0.1)
    assert CANONICAL_LINES["HeI-10830"].wave == pytest.approx(10833.306, abs=0.1)


@pytest.mark.parametrize(
    ("raw", "expected_name", "expected_components", "expected_broad"),
    [
        # Canonical names
        ("Ha", "Ha", ("Ha",), False),
        ("Ha+NII", "Ha+NII", ("Ha", "NII-6548", "NII-6584"), False),
        ("OIII-5007", "OIII-5007", ("OIII-5007",), False),
        ("OIII", "OIII", ("OIII-4959", "OIII-5007"), False),
        ("HeI-10830", "HeI-10830", ("HeI-10830",), False),
        ("NeIII-3869", "NeIII-3869", ("NeIII-3869",), False),
        ("NeV-3426", "NeV-3426", ("NeV-3426",), False),
        # grizli aliases (including documented grizli conflicts)
        ("HeI-1083", "HeI-10830", ("HeI-10830",), False),
        ("NeIII-3867", "NeIII-3869", ("NeIII-3869",), False),
        ("NeVI-3426", "NeV-3426", ("NeV-3426",), False),
        ("NII-6549", "NII-6548", ("NII-6548",), False),
        ("SII-6717", "SII-6716", ("SII-6716",), False),
        ("SIII-9068", "SIII-9069", ("SIII-9069",), False),
        ("HeI-5877", "HeI-5876", ("HeI-5876",), False),
        ("CIII-1906x", "CIII", ("CIII-1907", "CIII-1909"), False),
        ("line Ha", "Ha", ("Ha",), False),
        # CIGALE aliases (nanometre format)
        ("line.Halpha", "Ha", ("Ha",), False),
        ("line.OIII-500.7", "OIII-5007", ("OIII-5007",), False),
        ("line.NII-658.3", "NII-6584", ("NII-6584",), False),
        ("line.OII-372.7", "OII", ("OII-3726", "OII-3729"), False),
        # Human / paper aliases
        ("[OIII] 5007", "OIII-5007", ("OIII-5007",), False),
        ("Hα", "Ha", ("Ha",), False),
        ("Hβ", "Hb", ("Hb",), False),
        ("CIV", "CIV-1549", ("CIV-1549",), False),
        # Dynamic blends and broad qualifiers
        ("Hb+OIII", "Hb+OIII", ("Hb", "OIII-4959", "OIII-5007"), False),
        ("Halpha + [NII]", "Ha+NII", ("Ha", "NII-6548", "NII-6584"), False),
        ("Ha_broad", "Ha_broad", ("Ha",), True),
        ("broad Hβ", "Hb_broad", ("Hb",), True),
        ("agn_broad_PaB", "PaB_broad", ("PaB",), True),
        ("line broad CIV-1549", "CIV-1549_broad", ("CIV-1549",), True),
    ],
)
def test_resolve_line_aliases_blends_and_broad(
    raw: str,
    expected_name: str,
    expected_components: tuple[str, ...],
    expected_broad: bool,
) -> None:
    """
    Verify cross-backend alias, blend, and broad-qualifier normalisation.

    Parameters
    ----------
    raw : str
        Input emission-line identifier or alias.
    expected_name : str
        Expected canonical `LineSpec.name`.
    expected_components : tuple of str
        Expected atomic components tuple.
    expected_broad : bool
        Expected broad-component flag.
    """
    spec = resolve_line(raw)
    assert isinstance(spec, LineSpec)
    assert spec.name == expected_name
    assert spec.components == expected_components
    assert spec.is_broad is expected_broad
    assert spec.wave > 0.0


def test_resolve_line_strict_validation() -> None:
    """
    Verify `LineSpec` pass-through and strict rejection of bad/Cloudy inputs.
    """
    custom = LineSpec(name="FeII-4570", wave=4570.0)
    assert resolve_line(custom) is custom

    with pytest.raises(TypeError, match="expected str or LineSpec"):
        resolve_line({"name": "Ha", "wave": 6564.614})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown emission line"):
        resolve_line("NotARealLine")

    # Raw Cloudy strings are no longer accepted by the canonical resolver
    with pytest.raises(ValueError, match="Unknown emission line"):
        resolve_line("H  1  6562.80A")

    with pytest.raises(ValueError, match="cannot be empty"):
        resolve_line("   ")

    with pytest.raises(ValueError, match="Malformed blended"):
        resolve_line("Ha+")


def test_config_use_lines_accepts_canonical_strings() -> None:
    """
    Verify ``[fitting].use_lines`` validates and normalises string names.
    """
    cfg = load_config(
        {
            "fitting": {
                "use_lines": [
                    "Ha+NII",
                    "[OIII] 5007",
                    "HeI-1083",
                    "Ha_broad",
                ]
            }
        }
    )
    assert cfg.fitting.use_lines == [
        "Ha+NII",
        "OIII-5007",
        "HeI-10830",
        "Ha_broad",
    ]

    with pytest.raises(ValueError, match="Unknown emission line"):
        load_config({"fitting": {"use_lines": ["DefinitelyNotALine"]}})

    with pytest.raises(ValueError, match="must be a string line name"):
        load_config({"fitting": {"use_lines": [{"name": "Ha", "wave": 6564.614}]}})


def test_grizli_sampler_canonical_translation_and_conflicts(tmp_path: Path) -> None:
    """
    Verify `GrizliTemplateSampler` translates canonical names cleanly.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    spec_wavs = np.linspace(10000.0, 20000.0, 100, dtype=np.float64)
    # Include the actual grizli template labels (with its naming quirks)
    grizli_lines = [
        "line Ha",
        "line NII",
        "line broad Ha",
        "line OIII",
        "line SIII",
        "line SII",
        "line OII",
        "line HeI-1083",
        "line NeIII-3867",
        "line NeVI-3426",
        "line CIII-1906",
        "line CIII-1908",
    ]
    sampler = make_standalone_grizli_sampler(
        tmp_path, grizli_lines, spec_wavs, seed=7, filename="grizli_lines.h5"
    )
    seeds, shifts = sampler.gen_model_seeds_from_iter(0, n_samples=sampler.Ntemp)
    sampler.gen_all_spectra_from_seeds(seeds, shifts)

    def _active_templates(emline_req: str | list[str]) -> set[str]:
        sampler.gen_emline_spectra(emline_req)
        em = sampler.model_emline_spectra.reshape(sampler.Ntemp, len(spec_wavs))
        return {
            str(sampler.temp_names[i])
            for i in range(sampler.Ntemp)
            if np.any(em[i] > 0.0)
        }

    # Pure "Ha" does NOT include "line NII" (explicit "Ha+NII" does)
    assert _active_templates("Ha") == {"line Ha", "line broad Ha"}
    assert _active_templates("Ha+NII") == {"line Ha", "line broad Ha", "line NII"}
    # Explicit "Ha_broad" matches ONLY broad/AGN template, not narrow "line Ha"
    assert _active_templates("Ha_broad") == {"line broad Ha"}

    # Canonical names translating across grizli naming conflicts & doublet fallbacks
    assert _active_templates("OIII-5007") == {"line OIII"}
    assert _active_templates("SIII-9069") == {"line SIII"}
    assert _active_templates("SIII-9531") == {"line SIII"}
    assert _active_templates("SII-6716") == {"line SII"}
    assert _active_templates("OII-3726") == {"line OII"}
    assert _active_templates("HeI-10830") == {"line HeI-1083"}
    assert _active_templates("NeIII-3869") == {"line NeIII-3867"}
    assert _active_templates("NeV-3426") == {"line NeVI-3426"}
    assert _active_templates("CIII") == {"line CIII-1906", "line CIII-1908"}
    # Legacy native grizli labels continue working directly
    assert _active_templates("NeVI-3426") == {"line NeVI-3426"}
    assert _active_templates("HeI-1083") == {"line HeI-1083"}


def test_bagpipes_sampler_canonical_to_cloudy_translation() -> None:
    """
    Verify `BagpipesTemplateSampler` translates canonical lines to Cloudy.
    """
    pytest.importorskip("bagpipes")
    from bagpipes import config as bp_config

    from wfss_tools.samplers.bagpipes import BagpipesTemplateSampler

    # Construct lightweight instance with real bagpipes Cloudy line_names
    sampler = BagpipesTemplateSampler.__new__(BagpipesTemplateSampler)
    sampler.line_names = np.asarray(bp_config.line_names)

    assert sampler._translate_to_cloudy_lines("Ha") == ["H  1  6562.80A"]
    assert sampler._translate_to_cloudy_lines("Ha+NII") == [
        "H  1  6562.80A",
        "N  2  6548.05A",
        "N  2  6583.45A",
    ]
    assert sampler._translate_to_cloudy_lines("OIII") == [
        "O  3  4958.91A",
        "O  3  5006.84A",
    ]
    assert sampler._translate_to_cloudy_lines("HeI-10830") == ["Blnd  1.08302m"]
    assert sampler._translate_to_cloudy_lines("SIII-9069") == ["S  3  9068.62A"]
    assert sampler._translate_to_cloudy_lines("NeIII-3869") == ["Ne 3  3868.76A"]
    # Native Cloudy pass-through and CIGALE alias both work
    assert sampler._translate_to_cloudy_lines("H  1  6562.80A") == ["H  1  6562.80A"]
    assert sampler._translate_to_cloudy_lines("line.OIII-500.7") == ["O  3  5006.84A"]
    # Line absent from bagpipes Cloudy table returns [] safely (no bad index)
    assert sampler._translate_to_cloudy_lines("CIV-1549") == []


def test_bagpipes_sampler_hdf5_reload_gen_emline_spectra(tmp_path: Path) -> None:
    """
    Verify `BagpipesTemplateSampler` generates line spectra after HDF5 reload.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    import h5py

    pytest.importorskip("bagpipes")
    from bagpipes import config as bp_config
    from bagpipes_extended.sed.specgen import BagpipesSpecGenerator

    from wfss_tools.samplers.bagpipes import BagpipesTemplateSampler
    from wfss_tools.samplers.base import TemplateSampler
    from wfss_tools.utils import float_dtype

    z = 0.5
    spec_wavs = np.arange(9500.0, 10200.0, 10.0)
    fit_instructions = {
        "redshift": z,
        "exponential": {
            "massformed": 9.0,
            "age": 0.1,
            "tau": 0.5,
            "metallicity": 0.4,
        },
        "nebular": {"logU": -2.5},
    }
    gen = BagpipesSpecGenerator(
        fit_instructions=fit_instructions, veldisp=100.0, spec_wavs=spec_wavs
    )
    full_flux, line_dict = gen.sample_spec([], return_line_fluxes=True)
    line_names = np.asarray(bp_config.line_names)
    line_vec = np.array([line_dict[str(k)] for k in line_names], dtype=np.float64)

    sampler = BagpipesTemplateSampler.__new__(BagpipesTemplateSampler)
    TemplateSampler.__init__(sampler, n_regions=1, seed=2744)
    sampler.posterior_ids = np.array([1])
    sampler.posterior_dir = None
    sampler.cpu_count = 1
    sampler.veldisp = 100.0
    sampler.spec_wavs = spec_wavs
    sampler.fit_instructions = fit_instructions
    sampler.model_params = np.empty((1, 0), dtype=np.float64)
    sampler.model_line_fluxes = line_vec[np.newaxis, :]
    sampler.model_spectra = full_flux[np.newaxis, :].astype(float_dtype)

    h5_path = tmp_path / "bp_sampler.h5"
    with h5py.File(h5_path, "w") as h5f:
        sampler.to_hdf5(h5f.create_group("template_sampler"))

    with h5py.File(h5_path, "r") as h5f:
        restored = TemplateSampler.load_from_hdf5(h5f["template_sampler"])

    assert restored.posterior_dir is None
    assert restored.model_line_fluxes.shape == (1, len(line_names))

    # Single line: H-alpha
    restored.gen_emline_spectra("Ha")
    assert restored.emline.tolist() == ["H  1  6562.80A"]
    assert restored.model_emline_spectra.shape == (1, spec_wavs.size)
    assert restored.model_emline_spectra.dtype == float_dtype
    ha_spec = restored.model_emline_spectra[0]
    np.testing.assert_allclose(
        np.trapezoid(ha_spec, spec_wavs),
        line_dict["H  1  6562.80A"],
        rtol=2e-2,
    )
    assert np.argmax(ha_spec) == np.argmax(full_flux)

    # Blended line: Ha+NII has >= Ha flux
    restored.gen_emline_spectra("Ha+NII")
    assert set(restored.emline.tolist()) == {
        "H  1  6562.80A",
        "N  2  6548.05A",
        "N  2  6583.45A",
    }
    assert np.sum(restored.model_emline_spectra) > np.sum(ha_spec)

    # Missing line returns zeros cleanly
    restored.gen_emline_spectra("CIV-1549")
    assert restored.emline.size == 0
    assert np.all(restored.model_emline_spectra == 0.0)

    # None includes all lines
    restored.gen_emline_spectra(None)
    assert restored.emline.size == len(line_names)
    assert restored.model_emline_spectra.shape == (1, spec_wavs.size)
    assert np.any(restored.model_emline_spectra > 0.0)

    # Lazy reload must not have needed to instantiate model_gal
    assert restored.dummy_spec_gen.model_gal is None


def test_agn_sampler_and_multiregion_fit_with_string_use_lines(
    tmp_path: Path,
) -> None:
    """
    Verify canonical string ``use_lines`` and custom broad AGN line tags.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory fixture.
    """
    z = 1.35
    spec_wavs = np.linspace(10000.0, 20000.0, 60, dtype=np.float64)
    binned_path = tmp_path / "binned" / "canon_00101_data.fits"
    meta = write_three_region_binned_fits(binned_path)

    base = MockTemplateSampler(
        region_ids=[1, 2, 3], spec_wavs=spec_wavs, obj_z=z, n_templates=3
    )
    agn = AGNTemplateSampler(
        base_sampler=base,
        redshift=z,
        agn_region_idxs=[0],
        broad_lines=[
            "Ha",
            "CIV",  # "CIV" alias normalises to "CIV-1549"
            {"name": "FeII-4570", "wave": 4570.0},
        ],
        broad_sigmas_kms=[1500.0],
        powerlaw_slopes=[-1.0],
        include_in_emline=False,
    )
    assert "CIV-1549" in agn.agn_template_line
    assert "FeII-4570" in agn.agn_template_line
    assert CANONICAL_LINES["CIV-1549"].wave == pytest.approx(1549.062)

    # Custom broad AGN tag works directly via _parse_emline_item
    agn.gen_all_spectra_from_seeds(np.array([0, 1]))
    agn.gen_emline_spectra("FeII-4570_broad")
    em_fe = agn.model_emline_spectra.reshape(3, 6, len(spec_wavs))
    assert np.all(em_fe[:, :5, :] == 0.0)
    assert np.any(em_fe[0, 5, :] > 0.0)

    # End-to-end MultiRegionFit using plain canonical string use_lines
    dm = MockDataModel(
        sci=np.ones(180, dtype=np.float64),
        ivar=np.ones(180, dtype=np.float64),
        n_channels=180,
        sparse=True,
        pedestal=0.0,
        ref_wcs=meta["wcs"],
        ref_shape=meta["shape"],
        ref_seg_map=meta["seg_map"],
    )
    cfg = {
        "workflow": {"field_name": "canon-fit", "seed": 2744},
        "paths": {"root_dir": str(tmp_path), "out_dir": "out_canon"},
        "resources": {"n_cores": 1},
        "backend": {
            "type": "mock_spectral",
            "mock_spectral": {"n_channels": 180, "sparse": True},
        },
        "fitting": {
            "fit_background": False,
            "n_region_samples": 2,
            "n_iters": 1,
            "n_shifted": 0,
            "n_shifted_samples": 0,
            "save_stacks": False,
            "save_lines": True,
            "use_lines": ["Ha+NII", "OIII-5007", "Ha_broad"],
            "nnls": {"method": "scipy", "iters": 100, "tol": 1e-6},
        },
    }
    with MultiRegionFit(
        config=cfg,
        obj_id=101,
        obj_z=z,
        binned_data_path=binned_path,
        template_sampler=agn,
        data_model=dm,
        run_all=False,
    ) as fitter:
        fitter.fit_at_z(
            z,
            template_sampler=agn,
            spec_wavs=spec_wavs,
            **{k: v for k, v in fitter.grism_fit_kwargs.items() if k != "spec_wavs"},
        )
        line_fits = fitter.multireg_out_dir / f"regions_00101_z_{z}.line.fits"
        assert line_fits.is_file()
        with fits.open(line_fits) as hdul:
            assert hdul[0].header["HASLINES"].split() == [
                "Ha+NII",
                "OIII-5007",
                "Ha_broad",
            ]
