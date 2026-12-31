"""Unit tests for campaign facade symbols and result contracts."""

import logging

import pytest

from metalsurfer import (
    BindingCampaignResult,
    SaturationCampaignResult,
)
from metalsurfer.campaigns import (
    run_adsorption,
    run_saturation,
    run_saturation_bo,
)
from metalsurfer.config import AdsorptionConfig
from metalsurfer.models import (
    SaturationRunResult,
)
from metalsurfer.workflow.shared import MoleculeScreenOutcome
from tests.conftest import (
    make_screening_result,
    make_slab,
    make_substrate,
    patch_saturation_campaign,
)
from tests.factories import make_multi_mol_saturation_run, make_saturation_run


def _patch_binding_bootstrap(monkeypatch, slab_container, ref=None):
    from metalsurfer.workflow.shared import ScreeningRunBootstrap

    if ref is None:
        ref = object()

    monkeypatch.setattr(
        "metalsurfer.campaigns._bootstrap_screening_run",
        lambda _slab, pairs, _config: ScreeningRunBootstrap(
            calculator=object(),
            ts_model=object(),
            ref=ref,
            t_ref_s=0.0,
            slab=slab_container,
        ),
    )


def _patch_saturation_screening(monkeypatch, processed):
    from metalsurfer.workflow.shared import ScreeningRunBootstrap
    from tests.conftest import DummyReferenceEnergies, make_water

    ref = DummyReferenceEnergies(constant_energy=-5.0)

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._bootstrap_screening_run",
        lambda slab, *_args, **_kwargs: ScreeningRunBootstrap(
            calculator=object(),
            ts_model=None,
            ref=ref,
            t_ref_s=0.0,
            slab=slab,
        ),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.create_conformers_from_smiles",
        lambda *_args, **_kwargs: ([make_water()], [0.0]),
    )

    def fake_process(_smi, mol, *_args, **_kwargs):
        processed.append(mol)
        return MoleculeScreenOutcome(results=[])

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.process_molecule", fake_process
    )


def test_run_saturation_bo_passes_bo_enabled_and_preserves_multi_molecule(monkeypatch):
    captured: dict[str, object] = {}

    def _fake_run_saturation_screening(*, config, **kwargs):
        captured["config"] = config
        captured["kwargs"] = kwargs
        return [make_multi_mol_saturation_run(molecules=["demo"], steps=[])]

    patch_saturation_campaign(monkeypatch, screening_fn=_fake_run_saturation_screening)

    campaign = run_saturation_bo(
        substrate=make_substrate(),
        molecules=[("C", "demo")],
        config=AdsorptionConfig(
            multi_molecule_saturation=True,
        ),
        surface_type="demo",
        skip_existing=False,
        save_results=False,
        write_settings=False,
    )

    assert isinstance(campaign, SaturationCampaignResult)
    assert len(campaign.runs) == 1
    config = captured["config"]
    assert isinstance(config, AdsorptionConfig)
    assert captured["kwargs"]["bo_enabled"] is True
    assert config.multi_molecule_saturation is True


def test_run_saturation_passes_config_to_save_saturation_results(monkeypatch):
    """save_saturation_results receives the same AdsorptionConfig as the run."""
    captured: dict[str, object] = {}

    def fake_save(
        results: list[SaturationRunResult],
        surface_type: str = "default",
        config: AdsorptionConfig | None = None,
        *,
        material_type: str = "slab",
        write_settings: bool = True,
        system_name: str | None = None,
    ) -> None:
        del material_type, write_settings
        captured["save_config"] = config
        captured["surface_type"] = surface_type
        captured["n_results"] = len(results)
        captured["system_name"] = system_name

    patch_saturation_campaign(
        monkeypatch,
        screening_fn=lambda **_kwargs: [make_saturation_run(molecule="demo", steps=[])],
        save_fn=fake_save,
    )

    cfg = AdsorptionConfig(seed=999, saturation_save_all_placements=False)
    campaign = run_saturation(
        substrate=make_substrate(),
        molecules=[("C", "demo")],
        config=cfg,
        surface_type="st_save_cfg",
        skip_existing=False,
        write_settings=False,
    )
    assert isinstance(campaign, SaturationCampaignResult)
    assert captured["save_config"] is cfg
    assert captured["surface_type"] == "st_save_cfg"
    assert captured["n_results"] == 1


@pytest.mark.parametrize(
    ("multi_mol", "expected_label"),
    [(False, "demo_step_001"), (True, "demo_other_step_001_demo")],
)
def test_run_saturation_save_benchmark_dataset(monkeypatch, multi_mol, expected_label):
    captured: dict[str, object] = {}

    def fake_save_summary(
        run_results,
        surface_type="default",
        config=None,
        *,
        material_type="slab",
        include_structure_paths=True,
        **kwargs,
    ):
        del material_type, kwargs
        captured["summary_runs"] = run_results
        captured["surface_type"] = surface_type
        captured["include_structure_paths"] = include_structure_paths

    def fake_screening(**_kwargs):
        if multi_mol:
            return [make_multi_mol_saturation_run(molecules=["demo", "other"])]
        return [make_saturation_run(molecule="demo")]

    monkeypatch.setattr("metalsurfer.campaigns.save_summary_results", fake_save_summary)
    patch_saturation_campaign(monkeypatch, screening_fn=fake_screening)

    cfg = AdsorptionConfig(save_benchmark_dataset=True)
    run_saturation(
        substrate=make_substrate(),
        molecules=[("C", "demo")],
        config=cfg,
        surface_type="st_bench",
        skip_existing=False,
        write_settings=False,
    )
    assert "summary_runs" in captured
    assert captured["surface_type"] == "st_bench"
    assert captured["include_structure_paths"] is False
    flattened = captured["summary_runs"]
    assert len(flattened) == 1
    assert flattened[0].molecule == expected_label


def test_run_saturation_write_settings_persists_json(workdir, monkeypatch):
    """write_settings=True must persist campaign + timing metadata in one write."""
    import json

    run_metadata: dict[str, float] = {}

    def fake_screening(*, run_metadata_out=None, **_kwargs):
        if run_metadata_out is not None:
            run_metadata_out.update(
                n_molecules=2.0,
                total_configs=7.0,
                t_ref_s=1.0,
                t_total_s=3.5,
            )
        return [make_multi_mol_saturation_run(molecules=["demo", "other"])]

    patch_saturation_campaign(monkeypatch, screening_fn=fake_screening)

    campaign = run_saturation(
        substrate=make_substrate(),
        molecules=[("C", "demo")],
        config=AdsorptionConfig(seed=1),
        surface_type="st_meta",
        skip_existing=False,
        write_settings=True,
        run_metadata_out=run_metadata,
    )
    assert isinstance(campaign, SaturationCampaignResult)

    path = workdir / "results_st_meta" / "run_metadata.json"
    assert path.exists()
    with open(path) as f:
        meta = json.load(f)
    assert meta["campaign"] == "saturation"
    assert "mode" not in meta
    assert "campaign_kind" not in meta
    assert meta["input"]["n_molecules"] == 2
    assert meta["molecules"] == ["demo", "other"]
    assert meta["results"]["total_configurations"] == 7
    assert meta["timing"]["reference_energies_s"] == pytest.approx(1.0)
    assert meta["timing"]["total_wall_clock_s"] == pytest.approx(3.5)


def _patch_binding_campaign(
    monkeypatch,
    slab_container,
    *,
    process_fn,
    save_single=None,
    save_summary=None,
    patch_setup: bool = True,
):
    _patch_binding_bootstrap(monkeypatch, slab_container)
    monkeypatch.setattr("metalsurfer.campaigns.process_molecule", process_fn)
    if save_single is not None:
        monkeypatch.setattr("metalsurfer.campaigns.save_molecule_results", save_single)
    if save_summary is not None:
        monkeypatch.setattr("metalsurfer.campaigns.save_summary_results", save_summary)
    if patch_setup:
        monkeypatch.setattr(
            "metalsurfer.campaigns.setup_directories",
            lambda surface_types, **kwargs: None,
        )


def test_run_adsorption_csv_path_unified_with_inline(workdir, monkeypatch):
    """CSV input uses the same binding path as in-memory lists."""
    csv_path = workdir / "demo.csv"
    csv_path.write_text("C,demo\n")

    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    saved_summary: dict[str, object] = {}
    slab_container = make_substrate()

    def fake_save_summary(
        run_results,
        surface_type="default",
        config=None,
        *,
        material_type="slab",
        **kwargs,
    ):
        del material_type, kwargs
        saved_summary["run_results"] = run_results
        saved_summary["surface_type"] = surface_type

    _patch_binding_campaign(
        monkeypatch,
        slab_container,
        process_fn=lambda *_a, **_k: MoleculeScreenOutcome(results=[placement]),
        save_single=lambda *_a, **_k: None,
        save_summary=fake_save_summary,
    )

    campaign = run_adsorption(
        substrate=slab_container,
        molecules=str(csv_path),
        config=AdsorptionConfig(seed=1),
        surface_type="csv_demo",
        skip_existing=False,
        write_settings=False,
    )

    assert isinstance(campaign, BindingCampaignResult)
    assert len(campaign.molecule_summaries) == 1
    assert campaign.molecule_summaries[0].molecule == "demo"
    assert campaign.molecule_summaries[0].best_adsorption_energy == -1.0
    assert campaign.n_molecules == 1
    assert saved_summary["surface_type"] == "csv_demo"
    assert len(saved_summary["run_results"]) == 1


def test_run_adsorption_skip_existing_inline_list(workdir, monkeypatch):
    """In-memory molecule lists honor skip_existing via summary CSV."""
    import pandas as pd

    results_dir = workdir / "results_skip_inline"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecule": ["water"]}).to_csv(
        results_dir / "adsorption_energies_detailed.csv",
        index=False,
    )

    captured: dict[str, int] = {"count": 0}
    slab_container = make_substrate()

    def fake_process(_smi, mol, *_args, **_kwargs):
        captured["count"] += 1
        return MoleculeScreenOutcome(results=[])

    _patch_binding_campaign(monkeypatch, slab_container, process_fn=fake_process)

    campaign = run_adsorption(
        substrate=slab_container,
        molecules=[("O", "water"), ("CCO", "ethanol")],
        config=AdsorptionConfig(seed=1),
        surface_type="skip_inline",
        skip_existing=True,
        save_results=False,
        write_settings=False,
    )

    assert campaign.n_molecules == 1
    assert captured["count"] == 1


def test_run_adsorption_warns_when_all_skipped(workdir, caplog):
    surface_type = "skip_all"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir()
    (results_dir / "adsorption_energies_detailed.csv").write_text(
        "molecule,energy_adsorption\nwater,-1.0\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.shared"):
        campaign = run_adsorption(
            substrate=make_substrate(),
            molecules=[("O", "water")],
            config=AdsorptionConfig(seed=1),
            surface_type=surface_type,
            skip_existing=True,
            save_results=False,
            write_settings=False,
        )
    assert any(
        "adsorption_energies_detailed" in record.getMessage()
        for record in caplog.records
    )
    assert campaign.n_molecules == 0
    assert "No molecules processed" in campaign.format_summary(
        results_dir=f"results_{surface_type}"
    )


def test_run_saturation_skip_existing_inline_list(workdir, monkeypatch):
    import pandas as pd

    surface_type = "skip_saturation_inline"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecules": ["water_CO2"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    processed = []
    slab_container = make_substrate()
    _patch_saturation_screening(monkeypatch, processed)
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )

    campaign = run_saturation(
        substrate=slab_container,
        molecules=[
            ("O", "water_CO2"),
            ("O", "water"),
            ("C", "CO2"),
            ("CCO", "ethanol"),
        ],
        config=AdsorptionConfig(seed=1),
        surface_type=surface_type,
        skip_existing=True,
        save_results=False,
        write_settings=False,
    )

    assert processed == ["water", "CO2", "ethanol"]
    assert campaign.runs == []


def test_run_saturation_logs_when_all_skipped(workdir, monkeypatch, caplog):
    import pandas as pd

    surface_type = "skip_saturation_all"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecules": ["water", "ethanol"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    processed = []
    slab_container = make_substrate()
    _patch_saturation_screening(monkeypatch, processed)
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )

    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.saturation"):
        campaign = run_saturation(
            substrate=slab_container,
            molecules=[("O", "water"), ("CCO", "ethanol")],
            config=AdsorptionConfig(seed=1),
            surface_type=surface_type,
            skip_existing=True,
            save_results=False,
            write_settings=False,
        )

    assert processed == []
    assert campaign.runs == []
    assert any(
        "all inputs already listed" in record.getMessage()
        and "saturation_summary.csv" in record.getMessage()
        for record in caplog.records
    )


def test_run_adsorption_warns_when_input_empty(workdir, caplog):
    csv_path = workdir / "empty.csv"
    csv_path.write_text("smiles,name\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.shared"):
        campaign = run_adsorption(
            substrate=make_substrate(),
            molecules=str(csv_path),
            config=AdsorptionConfig(seed=1),
            surface_type="empty_input",
            skip_existing=False,
            save_results=False,
            write_settings=False,
        )
    assert any("no valid rows" in record.getMessage() for record in caplog.records)
    assert campaign.n_molecules == 0


def test_run_adsorption_save_results_false_skips_disk_writes(workdir, monkeypatch):
    """save_results=False skips structure and summary writes for CSV input."""
    csv_path = workdir / "demo.csv"
    csv_path.write_text("C,demo\n")

    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    saved: dict[str, bool] = {"single": False, "summary": False}
    slab_container = make_substrate()

    _patch_binding_campaign(
        monkeypatch,
        slab_container,
        process_fn=lambda *_a, **_k: MoleculeScreenOutcome(results=[placement]),
        save_single=lambda *_a, **_k: saved.__setitem__("single", True),
        save_summary=lambda *_a, **_k: saved.__setitem__("summary", True),
        patch_setup=False,
    )

    campaign = run_adsorption(
        substrate=slab_container,
        molecules=str(csv_path),
        config=AdsorptionConfig(seed=1),
        surface_type="no_save_csv",
        skip_existing=False,
        save_results=False,
        write_settings=False,
    )

    assert isinstance(campaign, BindingCampaignResult)
    assert campaign.n_molecules == 1
    assert saved == {"single": False, "summary": False}
    assert not (workdir / "results_no_save_csv").exists()


def test_bootstrap_screening_run_validates_substrate_before_model(monkeypatch):
    from metalsurfer.workflow.shared import _bootstrap_screening_run

    model_called = {"value": False}

    def fake_accept(*_args, **_kwargs):
        raise ValueError("bad substrate")

    def fake_setup(*_args, **_kwargs):
        model_called["value"] = True
        return object(), object()

    monkeypatch.setattr(
        "metalsurfer.workflow.shared.accept_substrate_for_api",
        fake_accept,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.setup_single_model",
        fake_setup,
    )

    with pytest.raises(ValueError, match="bad substrate"):
        _bootstrap_screening_run(
            object(),
            [("C", "demo")],
            AdsorptionConfig(),
        )
    assert model_called["value"] is False


@pytest.mark.parametrize(
    ("cfg_model", "cfg_task", "expect_reload"),
    [
        pytest.param("uma-s-1p1", "oc20", False, id="matching_reuses_calculator"),
        pytest.param("uma-s-1p2", "oc25", True, id="mismatch_reloads_calculator"),
    ],
)
def test_bootstrap_screening_run_calculator_reuse_or_reload(
    monkeypatch, cfg_model, cfg_task, expect_reload
):
    """Reuse attached TorchSimCalculator iff model/device/task match config."""
    from metalsurfer.models import ReferenceEnergies
    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.workflow.shared import _bootstrap_screening_run

    attached_model = object()
    attached_calc = TorchSimCalculator(
        attached_model,
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
    )
    slab = make_substrate()
    slab.atoms.calc = attached_calc
    slab.finalized = True

    fresh_calc, fresh_model = object(), object()
    setup_calls: list[tuple[str, str, str, str]] = []

    def fake_setup(model_name, device, task_name="oc25", *, dispersion="none"):
        setup_calls.append((model_name, device, task_name, dispersion))
        return fresh_calc, fresh_model

    monkeypatch.setattr("metalsurfer.workflow.shared.setup_single_model", fake_setup)
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.accept_substrate_for_api",
        lambda s, config=None: s,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.reference.calculate_reference_energies",
        lambda *_a, **_kw: ReferenceEnergies(slab_energy=0.0),
    )

    bootstrap = _bootstrap_screening_run(
        slab,
        [("C", "demo")],
        AdsorptionConfig(model_name=cfg_model, device="cpu", task_name=cfg_task),
    )
    if expect_reload:
        assert setup_calls == [(cfg_model, "cpu", cfg_task, "none")]
        assert bootstrap.calculator is fresh_calc
        assert bootstrap.ts_model is fresh_model
    else:
        assert setup_calls == []
        assert bootstrap.calculator is attached_calc
        assert bootstrap.ts_model is attached_model


def test_write_settings_alone_writes_timing_metadata(workdir, monkeypatch):
    """write_settings=True (default) also persists timing into run_metadata.json."""
    import json

    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    slab_container = make_substrate()
    _patch_binding_campaign(
        monkeypatch,
        slab_container,
        process_fn=lambda *_a, **_k: MoleculeScreenOutcome(results=[placement]),
        save_single=lambda *_a, **_k: None,
        save_summary=lambda *_a, **_k: None,
    )

    run_adsorption(
        substrate=slab_container,
        molecules=[("C", "demo")],
        config=AdsorptionConfig(seed=1),
        surface_type="meta_or",
        skip_existing=False,
        write_settings=True,
    )

    path = workdir / "results_meta_or" / "run_metadata.json"
    assert path.exists()
    with open(path) as f:
        meta = json.load(f)
    assert meta["campaign"] == "adsorption"
    assert "mode" not in meta
    assert "campaign_kind" not in meta
    assert meta["config"]["seed"] == 1
    assert meta["results"]["total_molecules"] == 1
    assert meta["results"]["total_configurations"] == 1
    assert meta["timing"]["reference_energies_s"] == pytest.approx(0.0, abs=1e-6)
    assert meta["timing"]["total_wall_clock_s"] >= 0.0
    assert meta["timing"]["molecules_per_second"] >= 0.0
    assert meta["timing"]["configs_per_second"] >= 0.0


def test_run_saturation_all_skipped_preserves_existing_run_metadata(workdir):
    """Completed saturation resume must not overwrite existing run_metadata.json."""
    import json

    surface_type = "preserve_meta_sat"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    (results_dir / "saturation_summary.csv").write_text(
        "molecule,n_molecules_at_saturation\nwater,2\n", encoding="utf-8"
    )
    sentinel = {"campaign": "saturation", "molecules": ["water"], "sentinel": True}
    meta_path = results_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(sentinel), encoding="utf-8")

    campaign = run_saturation(
        substrate=make_substrate(),
        molecules=[("O", "water")],
        config=AdsorptionConfig(seed=1),
        surface_type=surface_type,
        skip_existing=True,
        write_settings=True,
    )
    assert campaign.runs == []
    assert json.loads(meta_path.read_text(encoding="utf-8")) == sentinel


def test_run_campaign_short_circuits_before_prepare_substrate_when_all_skipped(
    workdir, monkeypatch
):
    """When skip_existing=True leaves no work, prepare_substrate must not run."""
    from metalsurfer.campaign_schema import parse_campaign_dict
    from metalsurfer.campaigns import run_campaign
    from metalsurfer.models import saturation_molecule_label

    surface_type = "skip_before_prep"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    combo = saturation_molecule_label(["water", "methane"])
    (results_dir / "saturation_summary.csv").write_text(
        f"molecules,n_molecules_at_saturation\n{combo},2\n", encoding="utf-8"
    )

    doc = parse_campaign_dict(
        {
            "campaign": "saturation",
            "surface_type": surface_type,
            "substrate": {"bulk_id": "mp-30", "material_type": "slab"},
            "molecules": [
                {"smiles": "O", "name": "water"},
                {"smiles": "C", "name": "methane"},
            ],
            "config": {"multi_molecule_saturation": True},
        }
    )
    prep_called = {"called": False}
    monkeypatch.setattr(
        "metalsurfer.campaigns.prepare_substrate",
        lambda **_kw: prep_called.__setitem__("called", True),
    )

    result = run_campaign(doc, skip_existing=True)
    assert isinstance(result, SaturationCampaignResult)
    assert result.runs == []
    assert prep_called["called"] is False


def test_run_adsorption_missing_csv_does_not_create_output_dir(workdir):
    """Nonexistent CSV path with skip_existing=False must fail before mkdir."""
    missing_csv = str(workdir / "does_not_exist.csv")
    with pytest.raises(FileNotFoundError, match="does_not_exist.csv"):
        run_adsorption(
            substrate=make_substrate(),
            molecules=missing_csv,
            config=AdsorptionConfig(seed=1),
            surface_type="no_dir_on_bad_csv",
            skip_existing=False,
            write_settings=False,
        )
    assert not (workdir / "results_no_dir_on_bad_csv").exists()


@pytest.mark.parametrize("fn", [run_adsorption, run_saturation])
def test_empty_worklist_still_rejects_bare_atoms(workdir, fn):
    """Campaign entrypoints must validate substrate before empty-worklist early exit."""
    empty_csv = workdir / "empty.csv"
    empty_csv.write_text("smiles,name\n", encoding="utf-8")
    with pytest.raises(TypeError, match="Substrate"):
        fn(
            substrate=make_slab(),  # type: ignore[arg-type]
            molecules=str(empty_csv),
            config=AdsorptionConfig(seed=1),
            surface_type="bare_atoms_empty",
            skip_existing=False,
            save_results=False,
            write_settings=False,
        )


def test_run_campaign_saturation_no_double_preflight_when_can_forward_false(
    workdir, monkeypatch
):
    """Saturation with activities (can_forward=False) must only preflight once in run_campaign."""
    import metalsurfer.campaigns as campaigns_mod
    from metalsurfer.campaign_schema import parse_campaign_dict
    from metalsurfer.campaigns import run_campaign

    doc = parse_campaign_dict(
        {
            "campaign": "saturation",
            "surface_type": "no_double_preflight",
            "substrate": {"slab": make_slab(), "material_type": "slab"},
            "molecules": [{"smiles": "O", "name": "water"}],
            "config": {"saturation_activities": [1.0]},
        }
    )

    preflight_calls = {"count": 0}
    real_preflight = campaigns_mod._preflight_worklist

    def _counting_preflight(*args, **kwargs):
        preflight_calls["count"] += 1
        return real_preflight(*args, **kwargs)

    monkeypatch.setattr(campaigns_mod, "_preflight_worklist", _counting_preflight)
    monkeypatch.setattr(
        campaigns_mod, "prepare_substrate", lambda **_kw: make_substrate()
    )
    patch_saturation_campaign(monkeypatch, screening_fn=lambda **_kw: [])

    result = run_campaign(doc, skip_existing=True)
    assert isinstance(result, SaturationCampaignResult)
    assert preflight_calls["count"] == 1


def test_empty_worklist_early_exits_populate_run_metadata_out(workdir):
    """Both binding and saturation early exits populate caller's run_metadata_out."""
    empty_csv = workdir / "empty_meta.csv"
    empty_csv.write_text("smiles,name\n", encoding="utf-8")

    binding_meta: dict[str, object] = {}
    run_adsorption(
        substrate=make_substrate(),
        molecules=str(empty_csv),
        config=AdsorptionConfig(seed=1),
        surface_type="empty_meta_bind",
        skip_existing=False,
        save_results=False,
        write_settings=False,
        run_metadata_out=binding_meta,
    )
    assert binding_meta == {
        "n_molecules": 0,
        "total_configs": 0,
        "t_ref_s": 0.0,
        "t_total_s": 0.0,
    }

    sat_meta: dict[str, object] = {}
    run_saturation(
        substrate=make_substrate(),
        molecules=str(empty_csv),
        config=AdsorptionConfig(seed=1),
        surface_type="empty_meta_sat",
        skip_existing=False,
        save_results=False,
        write_settings=False,
        run_metadata_out=sat_meta,
    )
    assert sat_meta == {
        "molecules": [],
        "n_molecules": 0,
        "total_configs": 0,
        "t_ref_s": 0.0,
        "t_total_s": 0.0,
    }


def test_empty_inline_molecules_list_uses_early_exit(workdir):
    """run_adsorption / run_saturation with molecules=[] exit cleanly like an empty CSV."""
    bind_res = run_adsorption(
        substrate=make_substrate(),
        molecules=[],
        config=AdsorptionConfig(seed=1),
        surface_type="empty_inline_bind",
        skip_existing=False,
        save_results=False,
        write_settings=False,
    )
    assert bind_res.run_results == []
    assert bind_res.n_molecules == 0

    sat_res = run_saturation(
        substrate=make_substrate(),
        molecules=[],
        config=AdsorptionConfig(seed=1),
        surface_type="empty_inline_sat",
        skip_existing=False,
        save_results=False,
        write_settings=False,
    )
    assert sat_res.runs == []


def test_run_saturation_campaign_preserves_authored_config_and_json_metadata(
    workdir, monkeypatch
):
    """run_saturation records as-authored config, canonical campaign, and shallow-merged resolved_configs."""
    import json
    from dataclasses import replace

    cfg = AdsorptionConfig(num_placements=None, seed=7)
    resolved_a = replace(cfg, num_placements=12)
    resolved_b = replace(cfg, num_placements=20)

    def _fake_screening(**kwargs):
        meta = kwargs["run_metadata_out"]
        assert meta is not None
        meta.update(
            molecules=["water", "methane"],
            n_molecules=2,
            total_configs=6,
            t_ref_s=0.1,
            t_total_s=0.5,
            resolved_configs={
                "water": resolved_a.to_dict(),
                "methane": resolved_b.to_dict(),
            },
        )
        return [
            make_saturation_run(molecule="water", steps=[]),
            make_saturation_run(molecule="methane", steps=[]),
        ]

    patch_saturation_campaign(
        monkeypatch,
        screening_fn=_fake_screening,
        save_fn=lambda *_a, **_k: None,
    )

    caller_meta: dict[str, object] = {"resolved_config": "caller_sentinel"}
    run_saturation(
        substrate=make_substrate(),
        molecules=[("O", "water"), ("C", "methane")],
        config=cfg,
        surface_type="sat_authored_meta",
        skip_existing=False,
        save_results=True,
        write_settings=True,
        run_metadata_out=caller_meta,
    )
    # Caller's dict was not popped and remains JSON-serializable.
    assert caller_meta["resolved_config"] == "caller_sentinel"
    json.dumps(caller_meta)

    meta_path = workdir / "results_sat_authored_meta" / "run_metadata.json"
    written = json.loads(meta_path.read_text(encoding="utf-8"))
    assert written["campaign"] == "saturation"
    assert "mode" not in written
    assert "campaign_kind" not in written
    assert written["config"]["num_placements"] is None
    assert written["resolved_configs"]["water"]["num_placements"] == 12
    assert written["resolved_configs"]["methane"]["num_placements"] == 20

    # Re-running with new molecules shallow-merges resolved_configs; explicit num_placements clears it.
    for mols, run_cfg, resolved_map in (
        (
            [("CCO", "ethanol")],
            cfg,
            {"ethanol": replace(cfg, num_placements=10).to_dict()},
        ),
        ([("CCO", "ethanol")], AdsorptionConfig(num_placements=6, seed=7), None),
    ):

        def _fake_rerun(_mols=mols, _rmap=resolved_map, **kwargs):
            meta = kwargs["run_metadata_out"]
            meta.update(
                molecules=[name for _, name in _mols],
                n_molecules=len(_mols),
                total_configs=2,
                t_ref_s=0.1,
                t_total_s=0.2,
            )
            if _rmap is not None:
                meta["resolved_configs"] = _rmap
            return [make_saturation_run(molecule=name, steps=[]) for _, name in _mols]

        patch_saturation_campaign(
            monkeypatch, screening_fn=_fake_rerun, save_fn=lambda *_a, **_k: None
        )
        run_saturation(
            substrate=make_substrate(),
            molecules=mols,
            config=run_cfg,
            surface_type="sat_authored_meta",
            skip_existing=False,
            save_results=False,
            write_settings=True,
        )
        rerun_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if resolved_map is not None:
            assert set(rerun_meta["resolved_configs"]) == {
                "water",
                "methane",
                "ethanol",
            }
        else:
            assert "resolved_configs" not in rerun_meta


def test_campaign_metadata_writes_canonical_campaign_for_all_runners(
    workdir, monkeypatch
):
    """All four campaign runners write the single canonical 'campaign' key."""
    import json

    from metalsurfer.campaigns import run_adsorption_bo

    def _fake_process(smiles, molecule_name, slab, *_a, **_k):
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(molecule=molecule_name, energy_adsorption=-0.5)
            ]
        )

    sub = make_substrate()
    for runner, expected_campaign in (
        (run_adsorption, "adsorption"),
        (run_adsorption_bo, "adsorption_bo"),
    ):
        monkeypatch.setattr("metalsurfer.campaigns.process_molecule", _fake_process)
        monkeypatch.setattr(
            "metalsurfer.campaigns.process_molecule_bayesian", _fake_process
        )
        _patch_binding_bootstrap(monkeypatch, sub)
        st = f"kind_{expected_campaign}"
        runner(
            substrate=sub,
            molecules=[("O", "water")],
            config=AdsorptionConfig(num_placements=1),
            surface_type=st,
            skip_existing=False,
            save_results=False,
            write_settings=True,
        )
        written = json.loads(
            (workdir / f"results_{st}" / "run_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        assert written["campaign"] == expected_campaign
        assert "mode" not in written
        assert "campaign_kind" not in written

    patch_saturation_campaign(
        monkeypatch,
        screening_fn=lambda **_k: [make_saturation_run(molecule="water", steps=[])],
        save_fn=lambda *_a, **_k: None,
    )
    for sat_runner, expected_sat_campaign in (
        (run_saturation, "saturation"),
        (run_saturation_bo, "saturation_bo"),
    ):
        st = f"kind_{expected_sat_campaign}"
        sat_runner(
            substrate=sub,
            molecules=[("O", "water")],
            config=AdsorptionConfig(num_placements=1),
            surface_type=st,
            skip_existing=False,
            save_results=False,
            write_settings=True,
        )
        written_sat = json.loads(
            (workdir / f"results_{st}" / "run_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        assert written_sat["campaign"] == expected_sat_campaign
        assert "mode" not in written_sat
        assert "campaign_kind" not in written_sat


def test_run_campaign_rejects_missing_or_invalid_material_type():
    """run_campaign validates document.substrate['material_type'] before preflight."""
    from metalsurfer.campaign_schema import CampaignDocument
    from metalsurfer.campaigns import run_campaign

    for bad_substrate in ({}, {"material_type": None}, {"material_type": "invalid"}):
        doc = CampaignDocument(
            campaign="adsorption",
            surface_type="bad_mat",
            substrate=bad_substrate,
            molecules=[("O", "water")],
            config=AdsorptionConfig(num_placements=1),
        )
        with pytest.raises(ValueError, match="material_type"):
            run_campaign(doc, skip_existing=True)


def test_run_saturation_skip_existing_preserves_prior_resolved_configs(
    workdir, monkeypatch
):
    """Subset saturation runs (direct and via YAML run_campaign) preserve prior molecules' resolved_configs."""
    import json
    from dataclasses import replace

    from metalsurfer.campaign_schema import parse_campaign_dict
    from metalsurfer.campaigns import run_campaign

    cfg = AdsorptionConfig(num_placements=None, seed=7)
    st = "sat_resume_resolved"
    meta_path = workdir / f"results_{st}" / "run_metadata.json"

    def _run_with(mols, resolved_map, *, skip_existing: bool, via_yaml: bool = False):
        def _fake_screening(**kwargs):
            meta = kwargs["run_metadata_out"]
            assert meta is not None
            meta.update(
                molecules=[name for _, name in mols],
                n_molecules=len(mols),
                total_configs=2,
                t_ref_s=0.1,
                t_total_s=0.2,
                resolved_configs=resolved_map,
            )
            return [make_saturation_run(molecule=name, steps=[]) for _, name in mols]

        patch_saturation_campaign(
            monkeypatch,
            screening_fn=_fake_screening,
            save_fn=lambda *_a, **_k: None,
        )
        if via_yaml:
            doc = parse_campaign_dict(
                {
                    "campaign": "saturation",
                    "surface_type": st,
                    "substrate": {"slab": make_slab(), "material_type": "slab"},
                    "molecules": [{"smiles": s, "name": n} for s, n in mols],
                    "config": {"num_placements": None, "seed": 7},
                }
            )
            monkeypatch.setattr(
                "metalsurfer.campaigns.prepare_substrate",
                lambda **_kw: make_substrate(),
            )
            run_campaign(
                doc,
                skip_existing=skip_existing,
                save_results=False,
                write_settings=True,
            )
        else:
            run_saturation(
                substrate=make_substrate(),
                molecules=mols,
                config=cfg,
                surface_type=st,
                skip_existing=skip_existing,
                save_results=False,
                write_settings=True,
            )

    # Initial run writes water + methane resolved_configs.
    _run_with(
        [("O", "water"), ("C", "methane")],
        {
            "water": replace(cfg, num_placements=12).to_dict(),
            "methane": replace(cfg, num_placements=16).to_dict(),
        },
        skip_existing=False,
    )
    # Resumed subset run with skip_existing=True preserves water + methane and adds ethanol.
    _run_with(
        [("CCO", "ethanol")],
        {"ethanol": replace(cfg, num_placements=10).to_dict()},
        skip_existing=True,
    )
    resumed = json.loads(meta_path.read_text(encoding="utf-8"))
    assert set(resumed["resolved_configs"]) == {"water", "methane", "ethanol"}
    assert resumed["resolved_configs"]["water"]["num_placements"] == 12
    assert resumed["resolved_configs"]["ethanol"]["num_placements"] == 10

    # YAML run_campaign(..., skip_existing=True) also preserves prior resolved_configs.
    _run_with(
        [("CO", "methanol")],
        {"methanol": replace(cfg, num_placements=14).to_dict()},
        skip_existing=True,
        via_yaml=True,
    )
    resumed_yaml = json.loads(meta_path.read_text(encoding="utf-8"))
    assert set(resumed_yaml["resolved_configs"]) == {
        "water",
        "methane",
        "ethanol",
        "methanol",
    }
    assert resumed_yaml["resolved_configs"]["methanol"]["num_placements"] == 14


def test_run_campaign_skip_existing_false_validates_molecule_names(workdir):
    """run_campaign(skip_existing=False) must still validate molecule names and SMILES."""
    from metalsurfer.campaign_schema import CampaignDocument
    from metalsurfer.campaigns import run_campaign

    doc = CampaignDocument(
        campaign="adsorption",
        surface_type="validate_names",
        substrate={"slab": make_slab(), "material_type": "slab"},
        molecules=[("O", "../escape")],
        config=AdsorptionConfig(seed=1),
    )
    with pytest.raises(ValueError, match="molecule_name"):
        run_campaign(doc, skip_existing=False, save_results=False, write_settings=False)


def test_binding_campaign_preserves_prior_resolved_configs_and_empty_dict_not_deleted(
    workdir, monkeypatch
):
    """Binding campaigns sharing a results dir preserve saturation resolved_configs; {} is kept."""
    import json

    from metalsurfer.campaigns import _write_campaign_run_settings
    from metalsurfer.io_results import write_run_settings

    st = "shared_resolved_meta"
    cfg = AdsorptionConfig(seed=1)
    write_run_settings(
        st,
        cfg,
        campaign="saturation",
        resolved_configs={"water": {"num_placements": 12}},
    )

    slab_container = make_substrate()
    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    _patch_binding_campaign(
        monkeypatch,
        slab_container,
        process_fn=lambda *_a, **_k: MoleculeScreenOutcome(results=[placement]),
        save_single=lambda *_a, **_k: None,
        save_summary=lambda *_a, **_k: None,
    )
    run_adsorption(
        substrate=slab_container,
        molecules=[("C", "demo")],
        config=cfg,
        surface_type=st,
        skip_existing=False,
        write_settings=True,
    )
    meta_path = workdir / f"results_{st}" / "run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["campaign"] == "adsorption"
    assert meta["resolved_configs"] == {"water": {"num_placements": 12}}

    # {} writes {} (not deleted), while None explicitly deletes resolved_configs.
    for rc_arg, expected in (({}, {}), (None, None)):
        _write_campaign_run_settings(
            st,
            cfg,
            campaign="saturation",
            molecule_names=["water"],
            resolved_configs=rc_arg,
        )
        updated = json.loads(meta_path.read_text(encoding="utf-8"))
        assert updated.get("resolved_configs") == expected
        if expected is None:
            assert "resolved_configs" not in updated


def test_run_adsorption_skip_existing_false_prunes_stale_rows_on_zero_results(
    workdir, monkeypatch
):
    """Rerunning with skip_existing=False when a molecule yields 0 results prunes its CSV rows."""
    import pandas as pd

    from metalsurfer.io_results import save_summary_results
    from metalsurfer.models import ScreeningRunResult, build_molecule_summary

    st = "prune_zero_results"
    cfg = AdsorptionConfig(seed=1)
    save_summary_results(
        [
            ScreeningRunResult(
                molecule=mol,
                results=(
                    rows := [
                        make_screening_result(molecule=mol, energy_adsorption=energy)
                    ]
                ),
                summary=build_molecule_summary(mol, rows),
            )
            for mol, energy in (("water", -1.5), ("other", -0.8))
        ],
        surface_type=st,
        config=cfg,
        material_type="slab",
    )

    slab_container = make_substrate()
    _patch_binding_campaign(
        monkeypatch,
        slab_container,
        process_fn=lambda *_a, **_k: MoleculeScreenOutcome(results=[]),
        save_single=lambda *_a, **_k: None,
        patch_setup=False,
    )
    run_adsorption(
        substrate=slab_container,
        molecules=[("O", "water")],
        config=cfg,
        surface_type=st,
        skip_existing=False,
        save_results=True,
        write_settings=False,
    )
    results_dir = workdir / f"results_{st}"
    det_df = pd.read_csv(results_dir / "adsorption_energies_detailed.csv")
    sum_df = pd.read_csv(results_dir / "adsorption_energy_summary.csv")
    assert list(det_df["molecule"]) == ["other"]
    assert list(sum_df["molecule"]) == ["other"]
