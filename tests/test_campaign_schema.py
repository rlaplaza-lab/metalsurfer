"""Tests for YAML campaign schema and run_campaign dispatch."""

from pathlib import Path

import pytest

from metalsurfer.campaign_schema import load_campaign_yaml, parse_campaign_dict
from metalsurfer.campaigns import run_campaign

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "campaigns"


@pytest.mark.parametrize(
    ("yaml_name", "campaign"),
    [
        ("smoke_adsorption.yaml", "adsorption"),
        ("smoke_adsorption_bo.yaml", "adsorption_bo"),
        ("smoke_saturation.yaml", "saturation"),
        ("smoke_saturation_bo.yaml", "saturation_bo"),
    ],
)
def test_load_smoke_campaign_yaml(yaml_name, campaign):
    doc = load_campaign_yaml(FIXTURES / yaml_name)
    assert doc.campaign == campaign
    assert doc.surface_type == yaml_name.removesuffix(".yaml")
    assert doc.molecules == [("O", "water")]
    assert doc.config.num_placements == 4
    assert doc.config.device == "cpu"
    assert doc.substrate["bulk_id"] == "mp-30"
    assert doc.substrate["miller_indices"] == (1, 1, 1)


def test_load_campaign_yaml_missing_file():
    with pytest.raises(ValueError, match="Campaign file not found"):
        load_campaign_yaml("/nonexistent/campaign.yaml")


def test_load_campaign_yaml_empty_file(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Campaign file is empty"):
        load_campaign_yaml(empty)


def test_load_campaign_yaml_malformed(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("campaign: [\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read campaign file"):
        load_campaign_yaml(bad)


def test_load_campaign_yaml_unreadable_directory(tmp_path):
    # Path is a directory → IsADirectoryError (OSError subclass).
    with pytest.raises(ValueError, match="Could not read campaign file"):
        load_campaign_yaml(tmp_path)


def test_parse_campaign_rejects_unknown_substrate_key():
    with pytest.raises(ValueError, match="unknown keys"):
        parse_campaign_dict(
            {
                "campaign": "saturation",
                "surface_type": "bad",
                "substrate": {
                    "bulk_id": "mp-30",
                    "material_type": "slab",
                    "unexpected": True,
                },
                "molecules": [{"smiles": "C", "name": "methane"}],
                "config": {},
            }
        )


def test_parse_campaign_rejects_non_atoms_slab():
    with pytest.raises(ValueError, match="substrate.slab must be"):
        parse_campaign_dict(
            {
                "campaign": "saturation",
                "surface_type": "bad",
                "substrate": {"slab": "not-an-atoms", "material_type": "slab"},
                "molecules": [{"smiles": "C", "name": "methane"}],
                "config": {},
            }
        )


def test_parse_campaign_rejects_unknown_root_key():
    with pytest.raises(ValueError, match="unknown keys"):
        parse_campaign_dict(
            {
                "campaign": "saturation",
                "surface_type": "bad",
                "confgi": "oops",
                "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
                "molecules": [{"smiles": "C", "name": "methane"}],
            }
        )


def test_parse_campaign_rejects_unknown_config_key():
    with pytest.raises(ValueError, match="unknown key"):
        parse_campaign_dict(
            {
                "campaign": "saturation",
                "surface_type": "bad",
                "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
                "molecules": [{"smiles": "C", "name": "methane"}],
                "config": {"num_placementz": 5},
            }
        )


@pytest.mark.parametrize(
    "removed_key",
    [
        "optimize_isolated_sequentially",
        "saturation_autobatcher_reuse",
        "saturation_autobatcher_reuse_growth_atoms",
        "saturation_autobatcher_reuse_growth_fraction",
    ],
)
def test_parse_campaign_rejects_removed_config_keys(removed_key):
    with pytest.raises(ValueError, match=rf"unknown keys:.*{removed_key}"):
        parse_campaign_dict(
            {
                "campaign": "saturation",
                "surface_type": "bad",
                "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
                "molecules": [{"smiles": "C", "name": "methane"}],
                "config": {removed_key: True},
            }
        )


_VALID_BASE = {
    "campaign": "saturation",
    "surface_type": "ok",
    "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
    "molecules": [{"smiles": "C", "name": "methane"}],
    "config": {},
}


@pytest.mark.parametrize(
    "kind",
    ["adsorption", "adsorption_bo", "saturation", "saturation_bo"],
)
def test_parse_campaign_accepts_all_valid_kinds(kind):
    doc = parse_campaign_dict({**_VALID_BASE, "campaign": kind})
    assert doc.campaign == kind


def test_parse_campaign_rejects_invalid_kind():
    with pytest.raises(ValueError, match="campaign must be "):
        parse_campaign_dict({**_VALID_BASE, "campaign": "vibrations"})


@pytest.mark.parametrize("bad", [None, "", "   "])
def test_parse_campaign_rejects_missing_or_empty_surface_type(bad):
    # Missing key and explicit null both reach the same isinstance guard.
    with pytest.raises(ValueError, match="surface_type must be a non-empty"):
        parse_campaign_dict({**_VALID_BASE, "surface_type": bad})


@pytest.mark.parametrize(
    "molecules_raw",
    [
        None,  # key missing and explicit null both hit the same guard
        [],
        "water",
        [{"name": "no-smiles"}],
        [{"smiles": "C", "name": ""}],
        [
            {"smiles": "C", "name": "methane"},
            {"smiles": "CC", "name": "methane"},
        ],
    ],
)
def test_parse_campaign_rejects_invalid_molecules(molecules_raw):
    with pytest.raises(ValueError, match="molecules"):
        parse_campaign_dict({**_VALID_BASE, "molecules": molecules_raw})


def test_parse_campaign_accepts_task_name_config_key():
    doc = parse_campaign_dict({**_VALID_BASE, "config": {"task_name": "oc20"}})
    assert doc.config.task_name == "oc20"


def test_parse_campaign_saturation_reservoir_yaml_round_trip():
    doc = parse_campaign_dict(
        {
            **_VALID_BASE,
            "molecules": [
                {"smiles": "O", "name": "water"},
                {"smiles": "O=C=O", "name": "CO2"},
            ],
            "config": {
                "multi_molecule_saturation": True,
                "saturation_temperature": 423.15,
                "saturation_pressure": 10.0,
                "saturation_activities": [1.0, 1.0e-3],
                "saturation_omega_shift": 0.05,
            },
        }
    )
    assert doc.config.saturation_temperature == pytest.approx(423.15)
    assert doc.config.saturation_pressure == pytest.approx(10.0)
    assert doc.config.saturation_activities == (1.0, 1.0e-3)
    assert doc.config.saturation_omega_shift == pytest.approx(0.05)


def test_parse_campaign_coerces_saturation_omega_shift_sequence():
    doc = parse_campaign_dict(
        {
            **_VALID_BASE,
            "molecules": [
                {"smiles": "O", "name": "water"},
                {"smiles": "O=C=O", "name": "CO2"},
            ],
            "config": {"saturation_omega_shift": [0.05, 0.0]},
        }
    )
    assert doc.config.saturation_omega_shift == (0.05, 0.0)


def test_parse_campaign_rejects_non_mapping_config():
    with pytest.raises(ValueError, match="config must be a mapping"):
        parse_campaign_dict({**_VALID_BASE, "config": 5})


def test_parse_campaign_rejects_non_mapping_root(tmp_path):
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="campaign root must be a mapping"):
        load_campaign_yaml(list_yaml)


def test_parse_campaign_requires_exactly_one_substrate_source():
    with pytest.raises(ValueError, match="exactly one of bulk_id"):
        parse_campaign_dict({**_VALID_BASE, "substrate": {"material_type": "slab"}})


def test_parse_campaign_rejects_wrong_length_miller_indices():
    with pytest.raises(
        ValueError, match="substrate.miller_indices must be a 3-element"
    ):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "substrate": {
                    "bulk_id": "mp-30",
                    "material_type": "slab",
                    "miller_indices": [1, 1],
                },
            }
        )


@pytest.mark.parametrize("tuple_key", ["miller_indices", "supercell"])
def test_parse_campaign_rejects_fractional_geometry_tuples(tuple_key):
    with pytest.raises(
        ValueError, match=rf"substrate\.{tuple_key}\[0\].*exact integer"
    ):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "substrate": {
                    "bulk_id": "mp-30",
                    "material_type": "slab",
                    tuple_key: [1.9, 1.0, 1.0],
                },
            }
        )


@pytest.mark.parametrize("tuple_key", ["miller_indices", "supercell"])
def test_parse_campaign_accepts_integral_float_geometry_tuples(tuple_key):
    doc = parse_campaign_dict(
        {
            **_VALID_BASE,
            "substrate": {
                "bulk_id": "mp-30",
                "material_type": "slab",
                tuple_key: [1.0, 1.0, 1.0],
            },
        }
    )
    assert doc.substrate[tuple_key] == (1, 1, 1)


def test_parse_campaign_accepts_nested_bo_config():
    doc = parse_campaign_dict(
        {
            "campaign": "saturation_bo",
            "surface_type": "ok",
            "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
            "molecules": [{"smiles": "C", "name": "methane"}],
            "config": {
                "bo": {"transfer": {"enabled": False, "weight_cap": 0.25}},
            },
        }
    )
    assert doc.config.bo.transfer.enabled is False
    assert doc.config.bo.transfer.weight_cap == pytest.approx(0.25)


def test_parse_campaign_requires_substrate_material_type():
    with pytest.raises(ValueError, match="substrate.material_type is required"):
        parse_campaign_dict(
            {
                "campaign": "saturation",
                "surface_type": "ok",
                "substrate": {"bulk_id": "mp-30"},
                "molecules": [{"smiles": "C", "name": "methane"}],
                "config": {},
            }
        )


def test_parse_campaign_rejects_config_material_type():
    with pytest.raises(ValueError, match="material_type belongs under substrate"):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "config": {"material_type": "slab"},
            }
        )


def test_run_campaign_dispatches_with_mocks(monkeypatch):
    doc = load_campaign_yaml(FIXTURES / "smoke_saturation.yaml")
    calls: dict[str, object] = {}

    class _FakeSlab:
        pass

    def fake_prepare_substrate(**kwargs):
        calls["substrate"] = kwargs
        return _FakeSlab()

    def fake_run_saturation(**kwargs):
        calls["run"] = kwargs
        return type("Result", (), {"runs": []})()

    import metalsurfer.campaigns as campaigns_module

    monkeypatch.setattr(
        "metalsurfer.campaigns.prepare_substrate",
        fake_prepare_substrate,
    )
    monkeypatch.setitem(campaigns_module._RUNNERS, "saturation", fake_run_saturation)

    run_campaign(doc, skip_existing=False)

    assert calls["substrate"]["bulk_id"] == "mp-30"
    assert calls["substrate"]["config"] is doc.config
    assert calls["run"]["molecules"] == doc.molecules
    assert calls["run"]["skip_existing"] is False


def test_substrate_keys_match_prepare_substrate_signature():
    import inspect

    from metalsurfer.campaign_schema import _SUBSTRATE_KEYS
    from metalsurfer.surface_prep import prepare_substrate

    expected = frozenset(inspect.signature(prepare_substrate).parameters) - {
        "config",
        "results_dir",
    }
    assert expected == _SUBSTRATE_KEYS


def test_import_campaign_schema_does_not_import_torch():
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, metalsurfer.campaign_schema; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_parse_campaign_rejects_path_traversal_and_cross_field_mismatches():
    with pytest.raises(ValueError, match="surface_type"):
        parse_campaign_dict({**_VALID_BASE, "surface_type": "../escape"})
    with pytest.raises(ValueError, match="molecules\\[0\\]\\.name"):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "molecules": [{"smiles": "C", "name": "bad/name"}],
            }
        )
    with pytest.raises(ValueError, match="incompatible"):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "substrate": {"slab_file": "mof.cif", "material_type": "porous"},
                "config": {"site_generator": "topology"},
            }
        )
    with pytest.raises(ValueError, match="saturation_activities"):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "config": {"saturation_activities": [1.0, 0.5]},
            }
        )
    with pytest.raises(
        ValueError,
        match="multi_molecule_saturation with saturation_molecules_per_step > 1",
    ):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "campaign": "saturation_bo",
                "molecules": [
                    {"smiles": "O", "name": "water"},
                    {"smiles": "C", "name": "methane"},
                ],
                "config": {
                    "multi_molecule_saturation": True,
                    "saturation_molecules_per_step": 2,
                },
            }
        )


def test_parse_campaign_rejects_unknown_molecule_entry_key():
    with pytest.raises(ValueError, match="unknown keys"):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "molecules": [{"smiles": "C", "name": "methane", "activity": 1.0}],
            }
        )


def test_results_dir_or_manual_only_maps_none():
    from metalsurfer.result_paths import results_dir_or_manual

    assert results_dir_or_manual(None) == Path("results_manual")
    assert results_dir_or_manual("cu111") == Path("results_cu111")
    with pytest.raises(ValueError, match="non-empty string"):
        results_dir_or_manual("")


@pytest.mark.parametrize(
    ("sub_patch", "match"),
    [
        ({"miller_indices": [0, 0, 0]}, "miller_indices"),
        ({"supercell": [2, 0, 1]}, "supercell"),
        ({"supercell": [2, 2, 2]}, r"substrate\.supercell\[2\] must be 1"),
        ({"alloy_fraction": -0.1}, "alloy_fraction"),
        ({"alloy_fraction": None}, "must be a number"),
        ({"alloy_fraction": 0.25}, r"substrate\.alloy_guest is required"),
        ({"adatom_coverage": -0.1}, "adatom_coverage"),
        ({"adatom_coverage": 1.5}, "adatom_coverage"),
        ({"adatom_coverage": None}, "must be a number"),
        ({"adatom_coverage": 0.1}, r"substrate\.adatom_symbol is required"),
        ({"relax_top_layer": None}, "must be a bool"),
        ({"relax_top_layer": "false"}, r"substrate\.relax_top_layer"),
        ({"enforce_top_layer_fraction": None}, "must be a bool"),
        ({"slab_relaxation_mode": "ionic"}, "slab_relaxation_mode"),
        ({"adatom_relaxation_optimizer": "adam"}, "adatom_relaxation_optimizer"),
        ({"slab_relaxation_fmax": -0.1}, "slab_relaxation_fmax"),
        ({"slab_relaxation_steps": 0}, "slab_relaxation_steps"),
        ({"freeze_symbols": "Pt"}, "freeze_symbols"),
    ],
)
def test_parse_campaign_validates_substrate_options_early(sub_patch, match):
    with pytest.raises(ValueError, match=match):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "substrate": {**_VALID_BASE["substrate"], **sub_patch},
            }
        )


def test_parse_campaign_accepts_zero_alloy_and_adatom_coverage():
    parsed = parse_campaign_dict(
        {
            **_VALID_BASE,
            "substrate": {
                **_VALID_BASE["substrate"],
                "alloy_fraction": 0.0,
                "adatom_coverage": 0.0,
                "freeze_symbols": [" Pt ", " Cu "],
            },
        }
    )
    assert parsed.substrate["alloy_fraction"] == 0.0
    assert parsed.substrate["adatom_coverage"] == 0.0
    assert parsed.substrate["freeze_symbols"] == ["Pt", "Cu"]


@pytest.mark.parametrize(
    "extra",
    [{"supercell": [2, 2, 1]}, {"miller_indices": [1, 1, 1]}],
)
def test_parse_campaign_rejects_bulk_only_keys_with_slab_file(extra):
    with pytest.raises(ValueError, match="can only be used with substrate.bulk_id"):
        parse_campaign_dict(
            {
                **_VALID_BASE,
                "substrate": {
                    "slab_file": "slab.cif",
                    "material_type": "slab",
                    **extra,
                },
            }
        )
