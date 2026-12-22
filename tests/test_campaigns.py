"""Unit tests for campaign facade symbols and result contracts."""

import logging

import pytest

from metalsurfer import (
    BindingCampaignResult,
    MoleculeCampaignSummary,
    SaturationCampaignResult,
)
from metalsurfer.campaigns import (
    run_adsorption,
    run_saturation,
    run_saturation_bo,
)
from metalsurfer.config import AdsorptionConfig
from metalsurfer.models import (
    MultiMolSaturationRunResult,
    SaturationRunResult,
)
from metalsurfer.surface_prep import Substrate
from metalsurfer.workflow.shared import MoleculeScreenOutcome
from tests.conftest import make_screening_result, make_slab
from tests.factories import make_multi_mol_saturation_run, make_saturation_run


def _dummy_substrate():
    return Substrate(make_slab(), material_type="slab")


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


def _patch_saturation_screening(monkeypatch, slab_container, processed):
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
        "metalsurfer.workflow.saturation.create_conformers_from_smiles",
        lambda *_args, **_kwargs: ([make_water()], [0.0]),
    )

    def fake_process(_smi, mol, *_args, **_kwargs):
        processed.append(mol)
        return MoleculeScreenOutcome(results=[])

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.process_molecule", fake_process
    )


def test_campaign_result_dataclasses():
    summary = MoleculeCampaignSummary(
        molecule="ethane",
        n_valid_placements=10,
        best_adsorption_energy=-0.5,
    )
    result = BindingCampaignResult(
        mode="non_bo",
        surface_type="demo",
        run_results=[],
        molecule_summaries=[summary],
        total_configurations=10,
        n_molecules=1,
        t_ref_s=1.0,
        t_total_s=2.0,
    )
    assert result.mode == "non_bo"
    assert result.molecule_summaries[0].molecule == "ethane"


def test_run_saturation_bo_passes_bo_enabled_and_preserves_multi_molecule(monkeypatch):
    captured: dict[str, object] = {}

    def _fake_run_saturation_screening(*, config, **kwargs):
        captured["config"] = config
        captured["kwargs"] = kwargs
        return [
            MultiMolSaturationRunResult(
                molecules=["demo"],
                steps=[],
                n_molecules_at_saturation=0,
                final_slab_atoms=make_slab(),
            )
        ]

    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        _fake_run_saturation_screening,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_saturation_results",
        lambda *args, **kwargs: None,
    )

    campaign = run_saturation_bo(
        substrate=_dummy_substrate(),
        molecules="demo.csv",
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
        surface_type: str = "manual",
        config: AdsorptionConfig | None = None,
        *,
        material_type: str = "slab",
        write_settings: bool = True,
    ) -> None:
        del material_type, write_settings
        captured["save_config"] = config
        captured["surface_type"] = surface_type
        captured["n_results"] = len(results)

    def fake_screening(**_kwargs):
        return [
            SaturationRunResult(
                molecule="demo",
                steps=[],
                n_molecules_at_saturation=0,
                final_slab_atoms=make_slab(),
            )
        ]

    monkeypatch.setattr("metalsurfer.campaigns.save_saturation_results", fake_save)
    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        fake_screening,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )

    cfg = AdsorptionConfig(seed=999, saturation_save_all_placements=False)
    campaign = run_saturation(
        substrate=_dummy_substrate(),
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
    [(False, "demo_step_001"), (True, "demo_other_step_001")],
)
def test_run_saturation_save_benchmark_dataset(monkeypatch, multi_mol, expected_label):
    captured: dict[str, object] = {}

    def fake_save_summary(
        run_results, surface_type="manual", config=None, *, material_type="slab"
    ):
        del material_type
        captured["summary_runs"] = run_results
        captured["surface_type"] = surface_type

    def fake_screening(**_kwargs):
        if multi_mol:
            return [make_multi_mol_saturation_run(molecules=["demo", "other"])]
        return [make_saturation_run(molecule="demo")]

    monkeypatch.setattr(
        "metalsurfer.campaigns.save_summary_results",
        fake_save_summary,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_saturation_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        fake_screening,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )

    cfg = AdsorptionConfig(save_benchmark_dataset=True)
    run_saturation(
        substrate=_dummy_substrate(),
        molecules=[("C", "demo")],
        config=cfg,
        surface_type="st_bench",
        skip_existing=False,
        write_settings=False,
    )
    assert "summary_runs" in captured
    assert captured["surface_type"] == "st_bench"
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

    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        fake_screening,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_saturation_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )

    campaign = run_saturation(
        substrate=_dummy_substrate(),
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
    assert meta["input"]["n_molecules"] == 2
    assert meta["molecules"] == ["demo", "other"]
    assert meta["results"]["total_configurations"] == 7
    assert meta["timing"]["reference_energies_s"] == pytest.approx(1.0)
    assert meta["timing"]["total_wall_clock_s"] == pytest.approx(3.5)


def test_run_adsorption_csv_path_unified_with_inline(workdir, monkeypatch):
    """CSV input uses the same binding path as in-memory lists."""
    from metalsurfer.surface_prep import Substrate
    from tests.conftest import make_slab

    csv_path = workdir / "demo.csv"
    csv_path.write_text("C,demo\n")

    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    saved_summary: dict[str, object] = {}
    slab_container = Substrate(make_slab(), material_type="slab")

    def fake_process(_smi, mol, *_args, **_kwargs):
        return MoleculeScreenOutcome(results=[placement])

    def fake_save_summary(
        run_results, surface_type="manual", config=None, *, material_type="slab"
    ):
        del material_type
        saved_summary["run_results"] = run_results
        saved_summary["surface_type"] = surface_type

    _patch_binding_bootstrap(monkeypatch, slab_container)
    monkeypatch.setattr("metalsurfer.campaigns.process_molecule", fake_process)
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_single_molecule_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_summary_results",
        fake_save_summary,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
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

    from metalsurfer.surface_prep import Substrate
    from tests.conftest import make_slab

    results_dir = workdir / "results_skip_inline"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecule": ["water"]}).to_csv(
        results_dir / "adsorption_energies_detailed.csv",
        index=False,
    )

    captured: dict[str, int] = {"count": 0}
    slab_container = Substrate(make_slab(), material_type="slab")

    def fake_process(_smi, mol, *_args, **_kwargs):
        captured["count"] += 1
        return MoleculeScreenOutcome(results=[])

    _patch_binding_bootstrap(monkeypatch, slab_container)
    monkeypatch.setattr("metalsurfer.campaigns.process_molecule", fake_process)
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )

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
            substrate=_dummy_substrate(),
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

    from metalsurfer.surface_prep import Substrate
    from tests.conftest import make_slab

    surface_type = "skip_saturation_inline"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecules": ["water_CO2"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    processed = []
    slab_container = Substrate(make_slab(), material_type="slab")
    _patch_saturation_screening(monkeypatch, slab_container, processed)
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

    from metalsurfer.surface_prep import Substrate
    from tests.conftest import make_slab

    surface_type = "skip_saturation_all"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecules": ["water", "ethanol"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    processed = []
    slab_container = Substrate(make_slab(), material_type="slab")
    _patch_saturation_screening(monkeypatch, slab_container, processed)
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
            substrate=_dummy_substrate(),
            molecules=str(csv_path),
            config=AdsorptionConfig(seed=1),
            surface_type="empty_input",
            skip_existing=False,
            save_results=False,
            write_settings=False,
        )
    assert any("no valid rows" in record.getMessage() for record in caplog.records)
    assert campaign.n_molecules == 0


def test_run_saturation_write_settings_includes_campaign_metadata(monkeypatch):
    captured: dict[str, object] = {}

    def fake_write_settings(surface_type, config, **run_info):
        captured["surface_type"] = surface_type
        captured["run_info"] = run_info

    monkeypatch.setattr(
        "metalsurfer.campaigns.write_run_settings",
        fake_write_settings,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        lambda **kwargs: [
            SaturationRunResult(
                molecule="demo",
                steps=[],
                n_molecules_at_saturation=0,
                final_slab_atoms=make_slab(),
            )
        ],
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_saturation_results",
        lambda *args, **kwargs: None,
    )

    run_saturation(
        substrate=_dummy_substrate(),
        molecules=[("C", "demo")],
        config=AdsorptionConfig(seed=1),
        surface_type="st_meta_settings",
        skip_existing=False,
        write_settings=True,
    )

    run_info = captured["run_info"]
    assert run_info["campaign"] == "saturation"
    assert run_info["mode"] == "non_bo"
    assert run_info["n_molecules"] == 1
    assert run_info["molecules"] == ["demo"]


def test_run_adsorption_save_results_false_skips_disk_writes(workdir, monkeypatch):
    """save_results=False skips structure and summary writes for CSV input."""
    from metalsurfer.surface_prep import Substrate
    from tests.conftest import make_slab

    csv_path = workdir / "demo.csv"
    csv_path.write_text("C,demo\n")

    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    saved: dict[str, bool] = {"single": False, "summary": False}
    slab_container = Substrate(make_slab(), material_type="slab")

    def fake_process(_smi, mol, *_args, **_kwargs):
        return MoleculeScreenOutcome(results=[placement])

    _patch_binding_bootstrap(monkeypatch, slab_container)
    monkeypatch.setattr("metalsurfer.campaigns.process_molecule", fake_process)
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_single_molecule_results",
        lambda *args, **kwargs: saved.__setitem__("single", True),
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_summary_results",
        lambda *args, **kwargs: saved.__setitem__("summary", True),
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


def test_bootstrap_screening_run_reuses_torchsim_calculator(monkeypatch):
    """Reuse TorchSimCalculator when setup identity matches config."""
    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.surface_prep import Substrate
    from metalsurfer.workflow.shared import _bootstrap_screening_run
    from tests.conftest import make_slab

    config = AdsorptionConfig(model_name="uma-s-1p1", device="cpu", task_name="oc20")
    fake_model = object()
    calc = TorchSimCalculator(
        fake_model,
        model_name=config.model_name,
        device=config.device,
        task_name=config.task_name,
    )

    slab = Substrate(make_slab(), material_type="slab")
    slab.atoms.calc = calc
    slab.finalized = True

    setup_called = {"value": False}

    def fake_setup(*_args, **_kwargs):
        setup_called["value"] = True
        return object(), object()

    def fake_ref(*_args, **_kwargs):
        from metalsurfer.models import ReferenceEnergies

        return ReferenceEnergies(slab_energy=0.0)

    monkeypatch.setattr(
        "metalsurfer.workflow.shared.setup_single_model",
        fake_setup,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.accept_substrate_for_api",
        lambda s, config=None: s,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.reference.calculate_reference_energies",
        fake_ref,
    )

    bootstrap = _bootstrap_screening_run(slab, [("C", "demo")], config)
    assert setup_called["value"] is False
    assert bootstrap.calculator is calc
    assert bootstrap.ts_model is fake_model


def test_bootstrap_screening_run_reloads_on_model_mismatch(monkeypatch):
    """Do not reuse a calculator built for a different model/device/task."""
    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.surface_prep import Substrate
    from metalsurfer.workflow.shared import _bootstrap_screening_run
    from tests.conftest import make_slab

    attached = TorchSimCalculator(
        object(),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
    )
    slab = Substrate(make_slab(), material_type="slab")
    slab.atoms.calc = attached
    slab.finalized = True

    fresh_calc = object()
    fresh_model = object()
    setup_called = {"value": False}

    def fake_setup(model_name, device, task_name="oc25", *, dispersion="none"):
        setup_called["value"] = True
        assert model_name == "uma-s-1p2"
        assert device == "cpu"
        assert task_name == "oc25"
        assert dispersion == "none"
        return fresh_calc, fresh_model

    def fake_ref(*_args, **_kwargs):
        from metalsurfer.models import ReferenceEnergies

        return ReferenceEnergies(slab_energy=0.0)

    monkeypatch.setattr(
        "metalsurfer.workflow.shared.setup_single_model",
        fake_setup,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.accept_substrate_for_api",
        lambda s, config=None: s,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.reference.calculate_reference_energies",
        fake_ref,
    )

    bootstrap = _bootstrap_screening_run(
        slab,
        [("C", "demo")],
        AdsorptionConfig(model_name="uma-s-1p2", device="cpu", task_name="oc25"),
    )
    assert setup_called["value"] is True
    assert bootstrap.calculator is fresh_calc
    assert bootstrap.ts_model is fresh_model


def test_write_settings_alone_writes_timing_metadata(workdir, monkeypatch):
    """write_settings=True (default) also persists timing into run_metadata.json."""
    import json

    from metalsurfer.surface_prep import Substrate
    from tests.conftest import make_slab

    placement = make_screening_result(molecule="demo", energy_adsorption=-1.0)
    slab_container = Substrate(make_slab(), material_type="slab")

    def fake_process(_smi, mol, *_args, **_kwargs):
        return MoleculeScreenOutcome(results=[placement])

    _patch_binding_bootstrap(monkeypatch, slab_container)
    monkeypatch.setattr("metalsurfer.campaigns.process_molecule", fake_process)
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_single_molecule_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_summary_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda surface_types, **kwargs: None,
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
    assert meta["campaign"] == "multi_molecule_binding"
    assert "timing" in meta
    assert "config" in meta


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
        substrate=_dummy_substrate(),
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

    surface_type = "skip_before_prep"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    (results_dir / "saturation_summary.csv").write_text(
        "molecules,n_molecules_at_saturation\nwater_methane,2\n", encoding="utf-8"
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
