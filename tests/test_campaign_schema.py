"""Tests for YAML campaign schema and run_campaign dispatch."""

from pathlib import Path

import pytest

from metalsurfer.campaign_schema import load_campaign_yaml, parse_campaign_dict
from metalsurfer.campaigns import run_campaign

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "campaigns"

_VALID_BASE = {
    "campaign": "saturation",
    "surface_type": "ok",
    "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
    "molecules": [{"smiles": "C", "name": "methane"}],
    "config": {},
}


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


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        (
            {"substrate": {**_VALID_BASE["substrate"], "unexpected": True}},
            "unknown keys",
        ),
        (
            {"substrate": {"slab": "not-an-atoms", "material_type": "slab"}},
            "substrate.slab must be",
        ),
        ({"confgi": "oops"}, "unknown keys"),
        ({"config": {"num_placementz": 5}}, "unknown key"),
        (
            {"config": {"optimize_isolated_sequentially": True}},
            r"unknown keys:.*optimize_isolated_sequentially",
        ),
        (
            {"config": {"saturation_autobatcher_reuse": True}},
            r"unknown keys:.*saturation_autobatcher_reuse",
        ),
        (
            {"config": {"saturation_autobatcher_reuse_growth_atoms": True}},
            r"unknown keys:.*saturation_autobatcher_reuse_growth_atoms",
        ),
        (
            {"config": {"saturation_autobatcher_reuse_growth_fraction": True}},
            r"unknown keys:.*saturation_autobatcher_reuse_growth_fraction",
        ),
        ({"campaign": "vibrations"}, "campaign must be "),
        ({"config": 5}, "config must be a mapping"),
        ({"substrate": {"material_type": "slab"}}, "exactly one of bulk_id"),
        (
            {"substrate": {**_VALID_BASE["substrate"], "miller_indices": [1, 1]}},
            "substrate.miller_indices must be a 3-element",
        ),
        ({"substrate": {"bulk_id": "mp-30"}}, "substrate.material_type is required"),
        (
            {"config": {"material_type": "slab"}},
            "material_type belongs under substrate",
        ),
        (
            {"molecules": [{"smiles": "C", "name": "methane", "activity": 1.0}]},
            "unknown keys",
        ),
        ({"surface_type": "../escape"}, "surface_type"),
        (
            {"molecules": [{"smiles": "C", "name": "bad/name"}]},
            r"molecules\[0\]\.name",
        ),
        (
            {
                "substrate": {"slab_file": "mof.cif", "material_type": "porous"},
                "config": {"site_generator": "topology"},
            },
            "incompatible",
        ),
        ({"config": {"saturation_activities": [1.0, 0.5]}}, "saturation_activities"),
        (
            {
                "campaign": "saturation_bo",
                "molecules": [
                    {"smiles": "O", "name": "water"},
                    {"smiles": "C", "name": "methane"},
                ],
                "config": {
                    "multi_molecule_saturation": True,
                    "saturation_molecules_per_step": 2,
                },
            },
            "multi_molecule_saturation with saturation_molecules_per_step > 1",
        ),
        (
            {
                "substrate": {
                    "slab_file": "slab.cif",
                    "material_type": "slab",
                    "supercell": [2, 2, 1],
                }
            },
            "can only be used with substrate.bulk_id",
        ),
        (
            {
                "substrate": {
                    "slab_file": "slab.cif",
                    "material_type": "slab",
                    "miller_indices": [1, 1, 1],
                }
            },
            "can only be used with substrate.bulk_id",
        ),
        (
            {
                "substrate": {
                    "slab_file": "slab.xyz",
                    "material_type": "slab",
                    "termination_index": 1,
                }
            },
            "termination_index.*can only be used with",
        ),
        (
            {
                "substrate": {
                    **_VALID_BASE["substrate"],
                    "alloy_fraction": 0.0,
                    "enforce_top_layer_fraction": True,
                }
            },
            "enforce_top_layer_fraction",
        ),
        (
            {
                "substrate": {
                    **_VALID_BASE["substrate"],
                    "freeze_symbols": ["Cu"],
                    "relax_top_layer": True,
                }
            },
            "freeze_symbols.*relax_top_layer",
        ),
        (
            {"substrate": {**_VALID_BASE["substrate"], "termination_index": -1}},
            "termination_index.*non-negative integer",
        ),
        (
            {"substrate": {**_VALID_BASE["substrate"], "termination_index": True}},
            "termination_index.*non-negative integer",
        ),
    ],
)
def test_parse_campaign_rejects_invalid_payloads(patch, match):
    with pytest.raises(ValueError, match=match):
        parse_campaign_dict({**_VALID_BASE, **patch})


@pytest.mark.parametrize(
    "kind",
    ["adsorption", "adsorption_bo", "saturation", "saturation_bo"],
)
def test_parse_campaign_accepts_all_valid_kinds(kind):
    doc = parse_campaign_dict({**_VALID_BASE, "campaign": kind})
    assert doc.campaign == kind


@pytest.mark.parametrize("bad", ["", "   "])
def test_parse_campaign_rejects_empty_surface_type(bad):
    with pytest.raises(ValueError, match="surface_type must be a non-empty"):
        parse_campaign_dict({**_VALID_BASE, "surface_type": bad})


def test_parse_campaign_defaults_missing_or_null_surface_type():
    without_key = {k: v for k, v in _VALID_BASE.items() if k != "surface_type"}
    assert parse_campaign_dict(without_key).surface_type == "default"
    assert (
        parse_campaign_dict({**_VALID_BASE, "surface_type": None}).surface_type
        == "default"
    )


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


def test_parse_campaign_rejects_non_mapping_root(tmp_path):
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="campaign root must be a mapping"):
        load_campaign_yaml(list_yaml)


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
            **_VALID_BASE,
            "campaign": "saturation_bo",
            "config": {
                "bo": {"transfer": {"enabled": False, "weight_cap": 0.25}},
            },
        }
    )
    assert doc.config.bo.transfer.enabled is False
    assert doc.config.bo.transfer.weight_cap == pytest.approx(0.25)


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


@pytest.mark.parametrize(
    ("sub_patch", "match"),
    [
        ({"miller_indices": [0, 0, 0]}, "miller_indices"),
        ({"supercell": [2, 0, 1]}, "supercell"),
        ({"supercell": [2, 2, 2]}, r"substrate\.supercell\[2\] must be 1"),
        ({"alloy_fraction": -0.1}, "alloy_fraction"),
        ({"alloy_fraction": 0.25}, r"substrate\.alloy_guest is required"),
        ({"adatom_coverage": -0.1}, "adatom_coverage"),
        ({"adatom_coverage": 1.5}, "adatom_coverage"),
        ({"adatom_coverage": 0.1}, r"substrate\.adatom_symbol is required"),
        ({"relax_top_layer": "false"}, r"substrate\.relax_top_layer"),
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


def test_parse_campaign_accepts_valid_substrate_options():
    parsed = parse_campaign_dict(
        {
            **_VALID_BASE,
            "substrate": {
                **_VALID_BASE["substrate"],
                "miller_indices": None,
                "supercell": None,
                "termination_index": 2,
                "alloy_fraction": 0.0,
                "adatom_coverage": 0.0,
                "freeze_symbols": [" Pt ", " Cu "],
            },
        }
    )
    assert "miller_indices" not in parsed.substrate
    assert "supercell" not in parsed.substrate
    assert parsed.substrate["termination_index"] == 2
    assert parsed.substrate["alloy_fraction"] == 0.0
    assert parsed.substrate["adatom_coverage"] == 0.0
    assert parsed.substrate["freeze_symbols"] == ["Pt", "Cu"]

    alloy_doc = parse_campaign_dict(
        {
            **_VALID_BASE,
            "substrate": {
                **_VALID_BASE["substrate"],
                "alloy_fraction": 0.25,
                "alloy_guest": "Cu",
                "enforce_top_layer_fraction": True,
                "freeze_symbols": [],
                "relax_top_layer": True,
            },
        }
    )
    assert alloy_doc.substrate["alloy_fraction"] == pytest.approx(0.25)
    assert alloy_doc.substrate["enforce_top_layer_fraction"] is True
    assert alloy_doc.substrate["freeze_symbols"] == []
    assert alloy_doc.substrate["relax_top_layer"] is True

    # Explicit YAML nulls on defaulted substrate options fall back cleanly.
    null_defaults_doc = parse_campaign_dict(
        {
            **_VALID_BASE,
            "substrate": {
                **_VALID_BASE["substrate"],
                "termination_index": None,
                "alloy_fraction": None,
                "adatom_coverage": None,
                "relax_top_layer": None,
                "enforce_top_layer_fraction": None,
            },
        }
    )
    for k in (
        "termination_index",
        "alloy_fraction",
        "adatom_coverage",
        "relax_top_layer",
        "enforce_top_layer_fraction",
    ):
        assert k not in null_defaults_doc.substrate


def test_run_campaign_forwards_optional_runner_kwargs(monkeypatch):
    """run_campaign forwards save_results, write_settings, run_metadata_out, process_kwargs, system_name."""
    import metalsurfer.campaigns as campaigns_module

    doc = load_campaign_yaml(FIXTURES / "smoke_saturation.yaml")
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "metalsurfer.campaigns.prepare_substrate",
        lambda **_kw: object(),
    )

    def _fake_runner(**kwargs):
        captured.update(kwargs)
        return type("Result", (), {"runs": []})()

    monkeypatch.setitem(campaigns_module._RUNNERS, "saturation", _fake_runner)

    meta: dict[str, object] = {}
    proc_kw = {"base_slab_for_sites_n": 4}
    run_campaign(
        doc,
        skip_existing=False,
        save_results=False,
        write_settings=False,
        run_metadata_out=meta,
        process_kwargs=proc_kw,
        system_name="Cu111_yaml",
    )
    assert captured["save_results"] is False
    assert captured["write_settings"] is False
    assert captured["run_metadata_out"] is meta
    assert captured["process_kwargs"] is proc_kw
    assert captured["system_name"] == "Cu111_yaml"
