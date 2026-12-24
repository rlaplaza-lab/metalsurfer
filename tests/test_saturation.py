"""Tests for sequential saturation feature."""

import logging
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.io import read

from metalsurfer._numeric_defaults import (
    K_B_EV_PER_K,
    STANDARD_PRESSURE_BAR,
    STANDARD_TEMPERATURE_K,
)
from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig
from metalsurfer.io_results import (
    save_multi_mol_saturation_results,
    save_saturation_results,
    setup_directories,
)
from metalsurfer.models import (
    BOStepMemory,
    BOTransferInfo,
    MultiMolSaturationRunResult,
    MultiMolSaturationStepResult,
    SaturationRunResult,
    SaturationStepResult,
    _saturation_step_eads_xyz_name,
    saturation_molecule_label,
)
from metalsurfer.placement import (
    distribute_placement_budget,
    get_hollow_sites_for_adatoms,
)
from metalsurfer.placement.generators import (
    estimate_conformer_count,
    estimate_placement_spec_capacity,
)
from metalsurfer.reporting import (
    BOPlacementFailure,
    ConformerFailure,
    ReferenceFailure,
)
from metalsurfer.surface_prep import (
    Substrate,
    auto_resize_substrate_for_molecule,
    prepare_substrate,
)
from metalsurfer.symmetry import SymmetryAnalysisError
from metalsurfer.workflow import load_molecules, run_saturation_screening
from metalsurfer.workflow.joint_tuplet import JointTupletScreenOutcome
from metalsurfer.workflow.saturation import (
    _filter_saturation_topology_results,
    _n_at_saturation_from_steps,
    _reference_smiles_units_multi_molecule,
    _saturation_adsorbate_topology_ok,
    _saturation_symmetry_broken_vs_reference,
    _slab_after_saturation_step,
)
from metalsurfer.workflow.shared import (
    MoleculeScreenOutcome,
    ScreeningRunBootstrap,
    _build_surface_reference_slab,
    adsorption_ranking_energy,
    resolve_saturation_activities,
    tuplet_ranking_energy,
)

from .conftest import (
    DummyReferenceEnergies,
    assert_paths_exist,
    make_h2,
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_water,
    place_molecule_on_slab,
)
from .factories import (
    REF_A_B,
    REF_CONSTANT,
    REF_WATER_CO2,
    make_multi_mol_saturation_run,
    make_saturation_run,
    make_saturation_step,
)
from .mlip_marks import gpu_mlip_test


def _mock_saturation_config(**kwargs) -> AdsorptionConfig:
    """AdsorptionConfig for mocked saturation loops without real adsorbate geometries."""
    return AdsorptionConfig(
        num_placements=100,
        saturation_discard_topology_rearrangements=False,
        **kwargs,
    )


def _uniform_placement_budget(
    complexities: dict[str, float], total: int
) -> dict[str, int]:
    n = len(complexities)
    return {mol: total // n for mol in complexities}


def _result_for_step(
    molecule: str, current_slab: Substrate, e_ads: float, placement_id: int = 0
):
    return MoleculeScreenOutcome(
        results=[
            make_screening_result(
                molecule=molecule,
                placement_id=placement_id,
                energy_adsorption=e_ads,
                atoms=current_slab.atoms.copy(),
                slab_size=len(current_slab.atoms),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(
                    placement_id=placement_id
                ),
            )
        ]
    )


def _make_schedule_process(
    schedules: dict[str, list[float]],
) -> Callable[..., list]:
    counts = {m: 0 for m in schedules}

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **_kwargs):
        counts[mol] += 1
        vals = schedules[mol]
        idx = min(counts[mol] - 1, len(vals) - 1)
        return _result_for_step(mol, current_slab, vals[idx])

    return _fake_process_molecule


def _make_bootstrap_mock(
    *,
    ref: DummyReferenceEnergies,
    slab: Substrate | Atoms | None = None,
) -> ScreeningRunBootstrap:
    if slab is None:
        slab = Substrate(
            Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10]), material_type="slab"
        )
    elif not isinstance(slab, Substrate):
        slab = Substrate(slab, material_type="slab")
    return ScreeningRunBootstrap(
        calculator=object(),
        ts_model=None,
        ref=ref,
        t_ref_s=0.0,
        slab=slab,
    )


def _patch_saturation_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ref: DummyReferenceEnergies,
    molecule: str | None = None,
    smiles: str | None = None,
    molecules: list[str] | None = None,
    smiles_list: list[str] | None = None,
    process_molecule: Callable[..., list] | None = None,
    process_molecule_bayesian: Callable[..., list] | None = None,
    slab_energy: float | None = None,
    budget_fn: Callable[[dict[str, float], int], dict[str, int]] | None = None,
) -> None:
    """Monkeypatch saturation I/O; pass molecule/smiles or molecules/smiles_list."""
    multi = molecules is not None
    if multi:
        if (process_molecule is None) == (process_molecule_bayesian is None):
            raise ValueError(
                "pass exactly one of process_molecule or process_molecule_bayesian"
            )
        pairs = list(zip(smiles_list, molecules, strict=True))
        energy = -100.0 if slab_energy is None else slab_energy
    else:
        pairs = [(smiles, molecule)]
        energy = -10.0 if slab_energy is None else slab_energy

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._normalize_molecules_input",
        lambda *_a, **_kw: (pairs, "ok", "<inline-molecules>"),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._bootstrap_screening_run",
        lambda slab, *_a, **_kw: _make_bootstrap_mock(ref=ref, slab=slab),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._compute_slab_energy",
        lambda *_a, **_kw: energy,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.create_conformers_from_smiles",
        lambda *_a, **_kw: ([make_water()], [0.0]),
    )
    if multi:
        monkeypatch.setattr(
            "metalsurfer.workflow.saturation.distribute_placement_budget",
            budget_fn or _uniform_placement_budget,
        )
    if process_molecule is not None:
        monkeypatch.setattr(
            "metalsurfer.workflow.saturation.process_molecule",
            process_molecule,
        )
    else:
        monkeypatch.setattr(
            "metalsurfer.workflow.saturation.process_molecule_bayesian",
            process_molecule_bayesian,
        )


# ---------------------------------------------------------------------------
# load_molecules skip_saturation_file
# ---------------------------------------------------------------------------


def test_load_molecules_skip_saturation_file(workdir):
    """When skip_saturation_file=True, skip molecules in saturation_summary.csv."""
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    summary = pd.DataFrame({"molecule": ["water"], "n_molecules_at_saturation": [3]})
    summary.to_csv(results_dir / "saturation_summary.csv", index=False)
    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=False,
        skip_saturation_file=True,
        surface_type="manual",
    )
    assert molecules == ["ethanol"]
    assert smiles == ["CCO"]
    assert status == "ok"


def test_load_molecules_skip_saturation_file_plural_opaque_label(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text(
        "O,water_CO2\nO,water\nC,CO2\nO,Water_CO2\nO,water_CO2_extra\nCCO,ethanol\n"
    )
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["water_CO2"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=True,
        skip_saturation_file=True,
        surface_type="manual",
    )

    assert molecules == ["water", "CO2", "Water_CO2", "water_CO2_extra", "ethanol"]
    assert smiles == ["O", "C", "O", "O", "CCO"]
    assert status == "ok"


def test_load_molecules_skip_saturation_file_unions_key_columns(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water_CO2\nO,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["water_CO2"], "molecule": ["water"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=True,
        skip_saturation_file=True,
        surface_type="manual",
    )

    assert molecules == ["ethanol"]
    assert smiles == ["CCO"]
    assert status == "ok"


def test_load_molecules_skip_existing_ignores_plural_binding_summary(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["water"]}).to_csv(
        results_dir / "adsorption_energies_detailed.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path), skip_existing=True, surface_type="manual"
    )

    assert molecules == ["water", "ethanol"]
    assert smiles == ["O", "CCO"]
    assert status == "ok"


def test_load_molecules_skip_saturation_file_unknown_schema_fails_open(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"other": ["water"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=True,
        skip_saturation_file=True,
        surface_type="manual",
    )

    assert molecules == ["water", "ethanol"]
    assert smiles == ["O", "CCO"]
    assert status == "ok"


def test_load_molecules_skip_unreadable_summary_raises(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    # Invalid UTF-8 triggers UnicodeDecodeError -> OSError("Existing results CSV is unreadable ...").
    (results_dir / "saturation_summary.csv").write_bytes(b"\xff\xfe\x00\x00")

    with pytest.raises(OSError, match="unreadable"):
        load_molecules(
            str(csv_path),
            skip_existing=True,
            skip_saturation_file=True,
            surface_type="manual",
        )


def test_load_molecules_empty_input_with_skip_returns_empty_file(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["water"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=True,
        skip_saturation_file=True,
        surface_type="manual",
    )

    assert molecules == []
    assert smiles == []
    assert status == "empty_file"


def test_load_molecules_skip_saturation_file_all_skipped(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["water", "ethanol"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=True,
        skip_saturation_file=True,
        surface_type="manual",
    )

    assert molecules == []
    assert smiles == []
    assert status == "all_skipped"


def test_load_molecules_skip_saturation_file_no_matches_keeps_order(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["methanol"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=True,
        skip_saturation_file=True,
        surface_type="manual",
    )

    assert molecules == ["water", "ethanol"]
    assert smiles == ["O", "CCO"]
    assert status == "ok"


def test_load_molecules_without_skip_flags_ignores_summary(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame({"molecules": ["water"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    molecules, smiles, status = load_molecules(
        str(csv_path),
        skip_existing=False,
        skip_saturation_file=False,
        surface_type="manual",
    )

    assert molecules == ["water", "ethanol"]
    assert smiles == ["O", "CCO"]
    assert status == "ok"


@pytest.mark.parametrize("break_summary", ["truncated", "directory"])
def test_load_molecules_broken_saturation_summary_raises(workdir, break_summary):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    summary = results_dir / "saturation_summary.csv"
    if break_summary == "truncated":
        summary.write_text('a,b\n"unterminated,water\n')
    else:
        summary.mkdir()

    with pytest.raises(OSError, match="unreadable"):
        load_molecules(
            str(csv_path),
            skip_existing=False,
            skip_saturation_file=True,
            surface_type="manual",
        )


# ---------------------------------------------------------------------------
# save_saturation_results
# ---------------------------------------------------------------------------


def test_save_saturation_results_empty_list_returns_early(workdir):
    """save_saturation_results with empty list returns without writing."""
    setup_directories(["empty_test"])
    save_saturation_results(
        [],
        surface_type="empty_test",
        config=AdsorptionConfig(),
        material_type="slab",
    )
    assert not (workdir / "results_empty_test" / "saturation_summary.csv").exists()


def test_save_saturation_results_handles_multiple_single_results(workdir, caplog):
    """Multiple single-molecule results save without spurious truncation warnings."""
    slab = make_slab()
    combined = place_molecule_on_slab(slab, make_water())
    sr = make_saturation_run(
        atoms=combined,
        slab_size=len(slab),
        final_slab_atoms=combined.copy(),
    )
    setup_directories(["multi_single_test"])
    with caplog.at_level(logging.WARNING, logger="metalsurfer.io_results"):
        save_saturation_results(
            [sr, sr],
            surface_type="multi_single_test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
    assert not any(
        re.search(r"received 2 single-molecule", r.message) for r in caplog.records
    )
    assert (workdir / "results_multi_single_test" / "saturation_summary.csv").exists()


def test_save_saturation_results_writes_csv_and_xyz(workdir):
    """save_saturation_results writes saturation_summary, details, and XYZ."""
    slab = make_slab()
    combined = place_molecule_on_slab(slab, make_water())
    best = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=combined,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    other = make_screening_result(
        molecule="water",
        placement_id=1,
        energy_adsorption=-0.5,
        atoms=combined.copy(),
        slab_size=len(slab),
        distance=2.6,
        placement_descriptor=make_placement_descriptor(placement_id=1),
    )
    step = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=best,
        all_results=[best, other],
        bo_transfer_enabled=True,
        transfer=BOTransferInfo(
            transfer_used=True,
            transfer_disabled_reason=None,
            transfer_weight_share=0.2,
            transfer_bad_rounds=0,
            transfer_last_mae_delta=-0.01,
        ),
    )
    sr = SaturationRunResult(
        molecule="water",
        steps=[step],
        n_molecules_at_saturation=1,
        final_slab_atoms=combined.copy(),
    )
    setup_directories(["saturation_test"])
    save_saturation_results(
        [sr],
        surface_type="saturation_test",
        config=AdsorptionConfig(),
        material_type="slab",
    )
    output_dir = workdir / "results_saturation_test"
    summary_path = output_dir / "saturation_summary.csv"
    details_path = output_dir / "saturation_details.csv"
    stable_xyz_path = (
        output_dir / "xyz_structures/water_saturation/step_001_best_slab.xyz"
    )
    eads_xyz = _saturation_step_eads_xyz_name(1, best.energy_adsorption)
    assert_paths_exist(
        output_dir,
        [
            "saturation_summary.csv",
            "saturation_details.csv",
            "saturation_placements_detailed.csv",
            f"xyz_structures/water_saturation/{eads_xyz}",
            "xyz_structures/water_saturation/step_001_best_slab.xyz",
            "xyz_structures/water_saturation/step_001_placements/conformer_000.xyz",
            "xyz_structures/water_saturation/step_001_placements/conformer_001.xyz",
            "xyz_structures/water_saturation/step_001_placements/conformer_000_adsorbate.xyz",
            "xyz_structures/water_saturation/step_001_placements/conformer_001_adsorbate.xyz",
            "xyz_structures/water_saturation/final_saturated_slab.xyz",
        ],
    )
    summary_df = pd.read_csv(summary_path)
    assert len(summary_df) == 1
    assert summary_df.iloc[0]["molecule"] == "water"
    assert summary_df.iloc[0]["n_molecules_at_saturation"] == 1
    assert str(summary_df.iloc[0]["final_slab_path"]).endswith(
        "water_saturation/final_saturated_slab.xyz"
    )

    details_df = pd.read_csv(details_path)
    assert len(details_df) == 1
    assert details_df.iloc[0]["step"] == 1
    assert bool(details_df.iloc[0]["bo_transfer_enabled"]) is True
    assert bool(details_df.iloc[0]["bo_transfer_used"]) is True
    assert float(details_df.iloc[0]["bo_transfer_weight_share"]) > 0.0
    assert str(details_df.iloc[0]["step_structure_path"]).endswith(
        "water_saturation/step_001_best_slab.xyz"
    )
    step_energy_path = str(details_df.iloc[0]["step_structure_energy_path"])
    assert "water_saturation/step_001_Eads_" in step_energy_path
    assert step_energy_path.endswith(".xyz")

    # extxyz writes preserve full lattice/PBC metadata for downstream reload.
    loaded_step = read(stable_xyz_path)
    cell = loaded_step.get_cell()
    assert cell.lengths()[0] > 0.0
    assert cell.lengths()[1] > 0.0
    assert bool(loaded_step.get_pbc()[0])
    assert bool(loaded_step.get_pbc()[1])

    placements_df = pd.read_csv(output_dir / "saturation_placements_detailed.csv")
    assert len(placements_df) == 2
    assert set(placements_df["placement_id"]) == {0, 1}
    assert "poscar_path" not in placements_df.columns


def test_save_saturation_results_writes_vasp_when_enabled(workdir):
    """VASP bundles are written only when write_vasp_inputs=True."""
    slab = make_slab()
    combined = place_molecule_on_slab(slab, make_water())
    best = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=combined,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    step = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=best,
        all_results=[best],
    )
    sr = SaturationRunResult(
        molecule="water",
        steps=[step],
        n_molecules_at_saturation=1,
        final_slab_atoms=combined.copy(),
    )
    cfg = AdsorptionConfig(write_vasp_inputs=True)
    save_saturation_results(
        [sr], surface_type="saturation_vasp_test", config=cfg, material_type="slab"
    )
    output_dir = workdir / "results_saturation_vasp_test"
    assert_paths_exist(
        output_dir,
        [
            "vasp_inputs/water_saturation/step_001/POSCAR",
            "vasp_inputs/water_saturation/step_001_placements/conformer_000/POSCAR",
        ],
    )


def test_save_saturation_results_skips_all_placements_when_disabled(workdir):
    """When saturation_save_all_placements is False, omit step_*_placements tree."""
    slab = make_slab()
    combined = place_molecule_on_slab(slab, make_water())
    best = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=combined,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    step = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=best,
        all_results=[best],
        bo_transfer_enabled=False,
        transfer=BOTransferInfo(),
    )
    sr = SaturationRunResult(
        molecule="water",
        steps=[step],
        n_molecules_at_saturation=1,
        final_slab_atoms=combined.copy(),
    )
    setup_directories(["saturation_no_placements"])
    cfg = AdsorptionConfig(saturation_save_all_placements=False)
    save_saturation_results(
        [sr], surface_type="saturation_no_placements", config=cfg, material_type="slab"
    )
    output_dir = workdir / "results_saturation_no_placements"
    assert not (output_dir / "saturation_placements_detailed.csv").exists()
    assert not (
        output_dir / "xyz_structures/water_saturation/step_001_placements"
    ).exists()


# ---------------------------------------------------------------------------
# slab_for_sites uses resized slab (placement coverage)
# ---------------------------------------------------------------------------


def test_saturation_slab_for_sites_uses_resized_slab():
    """Placement site detection uses metal atoms of current slab, not original base.

    When auto_resize expands the slab, hollow sites must be computed from the
    resized slab so placements span the full cell. This test verifies that
    resizing increases hollow site count (sites scale with unit cells).

    Uses a deliberately small slab (2x2x2, cell ~5.4 A) and min_separation=8.0
    so that resize is required (5.4 < 0.74 + 8 = 8.74).
    """
    slab = Substrate(make_slab(nx=2, ny=2, n_layers=2), material_type="slab")
    cell_diag = min(
        slab.atoms.get_cell()[0, 0],
        slab.atoms.get_cell()[1, 1],
    )
    h2 = make_h2()
    min_sep = 8.0
    required = 0.74 + min_sep
    assert cell_diag < required, (
        f"Test setup: slab cell {cell_diag:.1f} A must be < {required:.1f} A "
        "to trigger resize"
    )
    resized, was_resized = auto_resize_substrate_for_molecule(
        slab, [h2], min_separation=min_sep
    )
    assert was_resized, (
        "Slab must be resized for this test; check auto_resize_substrate_for_molecule logic"
    )
    sites_original = get_hollow_sites_for_adatoms(slab.atoms, material_type="slab")
    sites_resized = get_hollow_sites_for_adatoms(resized.atoms, material_type="slab")
    assert len(sites_resized) > len(sites_original), (
        "Resized slab should have more hollow sites than original"
    )


def test_saturation_validate_posed_adsorbate_overlap_reason():
    """Under coverage, clash with prior adsorbate yields adsorbate_overlap."""
    from metalsurfer.placement.pose import _validate_posed_adsorbate

    slab = make_slab(nx=2, ny=2, n_layers=3)
    water = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    pos = water.get_positions()
    pos -= np.mean(pos, axis=0)
    pos[:, 2] += float(np.max(slab.get_positions()[:, 2])) + 2.2
    pos[:, 0] += 2.0
    pos[:, 1] += 2.0
    water.set_positions(pos)
    covered = slab + water
    reason = _validate_posed_adsorbate(
        water.copy(),
        covered,
        AdsorptionConfig(),
        slab_for_sites=slab,
        material_type="slab",
    )
    assert reason == "adsorbate_overlap"


# ---------------------------------------------------------------------------
# run_saturation_screening (real GPU integration test)
# ---------------------------------------------------------------------------


def test_slab_after_saturation_step_restores_material_pbc():
    """Calculator-time [T,T,T] PBC must not leak into the next saturation step."""
    slab = make_slab()
    combined = slab.copy()
    combined.set_pbc([True, True, True])

    restored = _slab_after_saturation_step(combined, "slab")

    assert list(restored.atoms.get_pbc()) == [True, True, False]
    assert restored.material_type == "slab"


@gpu_mlip_test
def test_run_saturation_screening_h2_ni111_real_gpu(workdir):
    """Saturation screening with real MLIP on GPU: H2 on Ni(111).

    Runs actual run_saturation_screening (no mocks). Verifies:
    - Saturation loop terminates (capped by saturation_max_steps for bounded runtime)
    - Steps and n_molecules_at_saturation are consistent
    - All E_ads in steps are physically reasonable
    """
    config = AdsorptionConfig(
        model_name="uma-s-1p1",
        task_name="oc20",
        seed=42,
        num_conformers=1,
        num_placements=6,
        device="cuda",
        slab_relaxation_mode="none",
        skip_topology_check=True,
        skip_desorption_check=False,
        relaxation_steps=96,
        saturation_max_steps=8,
    )
    # FairChem Slab.from_bulk_get_specific_millers expands mp-23 (111) to a
    # 96-atom 4x4x6 cell (~8.68 A perp spacing); (2, 2, 1) -> 384 atoms (~17.4 A)
    # satisfies min_pbc_image_separation + adsorbate diameter without 864-atom bloat.
    slab = prepare_substrate(
        bulk_id="mp-23",
        miller_indices=(1, 1, 1),
        supercell=(2, 2, 1),
        config=config,
        results_dir="results_test_saturation",
        material_type="slab",
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("[H][H],H2\n")
        smiles_path = f.name

    try:
        results = run_saturation_screening(
            slab,
            molecules=smiles_path,
            config=config,
            surface_type="test_saturation",
            skip_existing=False,
        )
    finally:
        os.unlink(smiles_path)

    if not results:
        pytest.fail(
            "Saturation screening returned no results; expected at least one "
            "SaturationRunResult for H2 on Ni(111)"
        )

    assert len(results) == 1
    sr = results[0]
    assert sr.molecule == "H2"
    if not sr.steps:
        pytest.fail(
            "Saturation produced zero steps; expected at least one recorded step"
        )

    # Saturation logic: last step either has E_ads >= 0 (stopped) or E_ads < 0 (added)
    last = sr.steps[-1]
    if last.best_result.energy_adsorption >= 0:
        n_at_sat = last.n_molecules_on_slab
    else:
        n_at_sat = last.n_molecules_on_slab + 1
    assert sr.n_molecules_at_saturation == n_at_sat

    # All E_ads should be physically reasonable (not wildly unphysical).
    # Dissociative H on Ni(111) under UMA is strongly exothermic but not
    # multi-eV-per-H pathological.
    for step in sr.steps:
        e = step.best_result.energy_adsorption
        assert -4.0 <= e <= 2.0, f"E_ads {e:.3f} eV out of reasonable range"


def test_run_saturation_screening_symmetry_none_falls_back_to_c1(monkeypatch, caplog):
    """Saturation continues with full site sampling when symmetry fails."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config()

    monkeypatch.setattr(
        "metalsurfer.symmetry.SymmetryAnalyzer.detect_symmetry_breaking",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            SymmetryAnalysisError("spglib.get_symmetry_dataset returned None")
        ),
    )

    symmetry_flags: list[bool] = []

    def _fake_process_molecule(
        _smi,
        mol,
        current_slab,
        *_args,
        symmetry_broken=False,
        **_kwargs,
    ):
        symmetry_flags.append(bool(symmetry_broken))
        step_idx = len(symmetry_flags)
        e_ads = -0.3 if step_idx == 1 else 0.2
        return _result_for_step(mol, current_slab, e_ads)

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_fake_process_molecule,
    )

    with caplog.at_level(logging.WARNING):
        out = run_saturation_screening(
            slab,
            molecules="unused.csv",
            config=config,
            surface_type="symmetry_fallback",
            skip_existing=False,
        )

    assert len(out) == 1
    assert len(out[0].steps) == 2
    assert symmetry_flags == [False, True]
    assert any("assuming C1" in rec.getMessage() for rec in caplog.records)


# ---------------------------------------------------------------------------
# Multi-molecule saturation: budget distribution
# ---------------------------------------------------------------------------


def test_distribute_placement_budget_proportional():
    """Budget is split proportionally to complexity scores."""
    budgets = distribute_placement_budget({"A": 100.0, "B": 400.0}, 250)
    assert budgets["A"] + budgets["B"] == 250
    # B has 4× complexity → should receive roughly 4× the placements
    assert budgets["B"] > budgets["A"]


def test_distribute_placement_budget_sums_to_total():
    """Allocations always sum to exactly total_budget regardless of rounding."""
    for total in (10, 11, 13, 100, 250):
        budgets = distribute_placement_budget({"X": 1.0, "Y": 3.0, "Z": 2.0}, total)
        assert sum(budgets.values()) == total, (
            f"total={total}: sum={sum(budgets.values())}"
        )


def test_distribute_placement_budget_min_one():
    """Every molecule gets at least 1 placement even with tiny complexity."""
    budgets = distribute_placement_budget(
        {"tiny": 1.0, "huge": 10000.0}, total_budget=5
    )
    assert budgets["tiny"] >= 1
    assert budgets["huge"] >= 1
    assert sum(budgets.values()) == 5


def test_distribute_placement_budget_below_n_keeps_top_complexity():
    """When budget < n molecules, keep top-budget by complexity (1 each)."""
    budgets = distribute_placement_budget(
        {"low": 1.0, "mid": 10.0, "high": 100.0},
        total_budget=2,
    )
    assert budgets == {"high": 1, "mid": 1}
    assert "low" not in budgets
    budgets_one = distribute_placement_budget(
        {"a": 5.0, "b": 50.0, "c": 1.0},
        total_budget=1,
    )
    assert budgets_one == {"b": 1}


def test_saturation_symmetry_uses_substrate_prefix_not_adsorbates():
    """Covered slab must not auto-break symmetry vs bare base (L1)."""
    base = make_slab()
    covered = base.copy()
    covered.extend(
        Atoms(
            "O",
            positions=[[1.0, 1.0, float(np.max(base.positions[:, 2])) + 2.0]],
        )
    )
    substrate = _build_surface_reference_slab(covered, base, material_type="slab")
    assert not _saturation_symmetry_broken_vs_reference(
        substrate,
        base,
        symmetry_tolerance=0.1,
        material_type="slab",
    )
    # Full covered vs bare still breaks (historical adsorbate contamination).
    assert _saturation_symmetry_broken_vs_reference(
        covered,
        base,
        symmetry_tolerance=0.1,
        material_type="slab",
    )


def test_saturation_symmetry_mode_follows_material_not_atoms_pbc(monkeypatch):
    """A slab with all-false PBC is still analyzed as a periodic cell."""
    from metalsurfer.symmetry import SymmetryAnalyzer
    from metalsurfer.workflow import saturation as saturation_mod

    slab = make_slab()
    slab.set_pbc([False, False, False])
    modes: list[str] = []
    real = SymmetryAnalyzer

    def _capturing(*args, **kwargs):
        modes.append(str(kwargs.get("mode", "auto")))
        return real(*args, **kwargs)

    monkeypatch.setattr(saturation_mod, "SymmetryAnalyzer", _capturing)
    assert not _saturation_symmetry_broken_vs_reference(
        slab,
        slab.copy(),
        symmetry_tolerance=0.1,
        material_type="slab",
    )
    assert modes == ["periodic"]


def test_distribute_placement_budget_extreme_skew_sums_to_total():
    """Min-1 floor must not overshoot total_budget under extreme score skew."""
    complexities = {"A": 1000.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0}
    budgets = distribute_placement_budget(complexities, total_budget=5)
    assert sum(budgets.values()) == 5
    assert all(v >= 1 for v in budgets.values())
    budgets4 = distribute_placement_budget(
        {f"m{i}": (1000.0 if i == 0 else 1.0) for i in range(4)},
        total_budget=4,
    )
    assert sum(budgets4.values()) == 4
    assert all(v >= 1 for v in budgets4.values())


@pytest.mark.parametrize(
    "complexities,total,expected",
    [
        ({"H2": 50.0}, 100, lambda b: b["H2"] == 100),
        (
            {"A": 100.0, "B": 100.0},
            10,
            lambda b: sum(b.values()) == 10 and abs(b["A"] - b["B"]) <= 1,
        ),
    ],
)
def test_distribute_placement_budget_edge_cases(complexities, total, expected):
    budgets = distribute_placement_budget(complexities, total_budget=total)
    assert expected(budgets)


# ---------------------------------------------------------------------------
# Multi-molecule saturation: estimate_placement_spec_capacity
# ---------------------------------------------------------------------------


def test_estimate_placement_spec_capacity_positive():
    """Capacity score must be >= 1.0 for any valid molecule."""
    slab = make_slab()
    # minimal linear molecule (CO-like)
    linear = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]])
    config = AdsorptionConfig(num_conformers=1, num_placements=50)
    score = estimate_placement_spec_capacity(
        [linear], slab, config, smiles="[C-]#[O+]", material_type="slab"
    )
    assert score >= 1.0


def test_estimate_placement_spec_capacity_more_conformers_higher_score():
    """More conformers always give a higher capacity score (n_conformers is a direct multiplier)."""
    slab = make_slab()
    config = AdsorptionConfig(num_conformers=3, num_placements=50)

    mol = make_h2()

    score_one = estimate_placement_spec_capacity(
        [mol], slab, config, smiles="[H][H]", material_type="slab"
    )
    score_three = estimate_placement_spec_capacity(
        [mol, mol, mol], slab, config, smiles="[H][H]", material_type="slab"
    )

    assert score_three > score_one, (
        f"Three-conformer score ({score_three}) should exceed single-conformer ({score_one})"
    )


def test_estimate_conformer_count_returns_conformer_count():
    """Conformer count equals the number of conformers (floor 1)."""
    mol = make_h2()
    assert estimate_conformer_count([mol]) == 1.0
    assert estimate_conformer_count([mol, mol, mol]) == 3.0
    assert estimate_conformer_count([]) == 1.0


def test_estimate_conformer_count_is_simple_count():
    """estimate_conformer_count does not depend on slab or config."""
    mol = make_h2()
    score = estimate_conformer_count([mol, mol])
    assert score == 2.0


# ---------------------------------------------------------------------------
# Multi-molecule saturation: loop logic (mocked)
# ---------------------------------------------------------------------------


def test_multi_mol_saturation_picks_best_across_molecules(monkeypatch):
    """The step winner is the molecule with the overall lowest E_ads."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies(REF_WATER_CO2)

    fake_process = _make_schedule_process({"water": [-0.5, 0.1], "CO2": [-1.2, 0.1]})

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=ref,
        process_molecule=fake_process,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="multi_mol_test",
        skip_existing=False,
    )

    assert len(out) == 1
    result = out[0]
    assert isinstance(result, MultiMolSaturationRunResult)
    assert len(result.steps) == 2
    assert result.steps[0].winning_molecule == "CO2"


def test_adsorption_ranking_energy_satp_and_scaling():
    e_ads = -1.0
    assert adsorption_ranking_energy(
        e_ads, 1.0, STANDARD_TEMPERATURE_K, STANDARD_PRESSURE_BAR
    ) == pytest.approx(e_ads)
    omega = adsorption_ranking_energy(
        e_ads, 10.0, STANDARD_TEMPERATURE_K, STANDARD_PRESSURE_BAR
    )
    assert omega == pytest.approx(
        e_ads - K_B_EV_PER_K * STANDARD_TEMPERATURE_K * np.log(10.0)
    )
    assert adsorption_ranking_energy(
        e_ads, 1.0, STANDARD_TEMPERATURE_K, 10.0
    ) == pytest.approx(omega)
    assert tuplet_ranking_energy(
        -2.0, ["A", "B"], {"A": 10.0, "B": 1.0}, STANDARD_TEMPERATURE_K, 1.0
    ) == pytest.approx(-2.0 - K_B_EV_PER_K * STANDARD_TEMPERATURE_K * np.log(10.0))


def test_missing_reference_is_recorded(monkeypatch):
    slab = Substrate(make_slab(), material_type="slab")
    ref = DummyReferenceEnergies({"water": -1.0})
    ref.get_molecule_energy = lambda _mol: None
    _patch_saturation_mocks(
        monkeypatch,
        ref=ref,
        molecule="water",
        smiles="O",
        process_molecule=lambda *_a, **_k: pytest.fail("screen should not run"),
    )
    summaries: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(),
        surface_type="missing_reference",
        skip_existing=False,
        failure_summary_out=summaries,
    )
    assert out == []
    assert isinstance(summaries["water"], ReferenceFailure)
    assert "water" in summaries["water"].reason


def test_missing_conformers_are_recorded(monkeypatch):
    slab = Substrate(make_slab(), material_type="slab")
    _patch_saturation_mocks(
        monkeypatch,
        ref=DummyReferenceEnergies({"water": -1.0}),
        molecule="water",
        smiles="O",
        process_molecule=lambda *_a, **_k: pytest.fail("screen should not run"),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.create_conformers_from_smiles",
        lambda *_a, **_k: None,
    )
    summaries: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(),
        surface_type="missing_conformers",
        skip_existing=False,
        failure_summary_out=summaries,
    )
    assert out == []
    assert isinstance(summaries["water"], ConformerFailure)


def test_joint_bo_failure_summary_is_recorded(monkeypatch):
    slab = Substrate(make_slab(), material_type="slab")
    failure = BOPlacementFailure(n_candidate_specs=4, n_valid_pool=0)

    def _fake_joint(*_args, **_kwargs):
        return JointTupletScreenOutcome(
            [],
            [],
            failure_summary=failure,
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        ref=DummyReferenceEnergies({"water": -1.0}),
        molecule="water",
        smiles="O",
        process_molecule_bayesian=lambda *_a, **_k: pytest.fail(
            "sequential BO should not run"
        ),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.process_joint_tuplet_bayesian",
        _fake_joint,
    )
    summaries: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            saturation_molecules_per_step=2,
            bo=BOConfig(initial_random=4, batch_size=2),
        ),
        surface_type="joint_bo_failure",
        skip_existing=False,
        failure_summary_out=summaries,
        bo_enabled=True,
    )
    assert out == []
    assert summaries["water"] == failure


def test_resolve_saturation_activities_none_and_mismatch():
    assert resolve_saturation_activities(["A", "B"], None) == {"A": 1.0, "B": 1.0}
    with pytest.raises(ValueError, match="length 1 does not match"):
        resolve_saturation_activities(["A", "B"], (1.0,))


def test_resolve_saturation_omega_shift_folds_into_activity():
    names = ["A", "B"]
    delta = 0.1
    shifted = resolve_saturation_activities(
        names,
        None,
        omega_shifts=delta,
        temperature=STANDARD_TEMPERATURE_K,
    )
    for name in names:
        assert adsorption_ranking_energy(
            -1.0, shifted[name], STANDARD_TEMPERATURE_K, STANDARD_PRESSURE_BAR
        ) == pytest.approx(
            adsorption_ranking_energy(
                -1.0, 1.0, STANDARD_TEMPERATURE_K, STANDARD_PRESSURE_BAR
            )
            - delta
        )
    per_mol = resolve_saturation_activities(
        names,
        (1.0, 1.0),
        omega_shifts=(0.1, 0.0),
        temperature=STANDARD_TEMPERATURE_K,
    )
    assert adsorption_ranking_energy(
        0.05, per_mol["A"], STANDARD_TEMPERATURE_K, STANDARD_PRESSURE_BAR
    ) == pytest.approx(-0.05)
    assert adsorption_ranking_energy(
        0.05, per_mol["B"], STANDARD_TEMPERATURE_K, STANDARD_PRESSURE_BAR
    ) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="saturation_omega_shift length"):
        resolve_saturation_activities(names, None, omega_shifts=(0.1,))


@pytest.mark.parametrize("bo_enabled", [False, True])
def test_multi_mol_activity_flips_winner(monkeypatch, bo_enabled):
    """High activity can beat a slightly better electronic E_ads (non-BO and BO)."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(
        multi_molecule_saturation=True,
        saturation_activities=(100.0, 1.0),
        saturation_max_steps=1,
        bo=BOConfig(transfer=BOTransferConfig(enabled=False)),
    )
    ref = DummyReferenceEnergies(REF_WATER_CO2)
    schedule = _make_schedule_process({"water": [-0.5], "CO2": [-0.6]})

    def _bo_process(_smi, mol, current_slab, *_args, **_kwargs):
        outcome = schedule(_smi, mol, current_slab)
        e_ads = outcome.results[0].energy_adsorption
        return MoleculeScreenOutcome(
            results=outcome.results,
            bo_memory=BOStepMemory(
                observed_X_rows=[{"x": 0.0}],
                observed_y=[e_ads],
                best_energy=e_ads,
            ),
            transfer_info=BOTransferInfo(),
        )

    patch_kw = {
        "molecules": ["water", "CO2"],
        "smiles_list": ["O", "O=C=O"],
        "ref": ref,
    }
    if bo_enabled:
        patch_kw["process_molecule_bayesian"] = _bo_process
    else:
        patch_kw["process_molecule"] = schedule
    _patch_saturation_mocks(monkeypatch, **patch_kw)

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="multi_mol_activity_flip",
        skip_existing=False,
        bo_enabled=bo_enabled,
    )
    assert out[0].steps[0].winning_molecule == "water"
    assert out[0].steps[0].best_result.energy_adsorption == pytest.approx(-0.5)


def test_multi_mol_pressure_and_activity_stop(monkeypatch):
    """High p can bind endothermic E_ads; tiny a unbinds exothermic E_ads."""
    slab = Substrate(make_slab(), material_type="slab")
    ref = DummyReferenceEnergies(REF_WATER_CO2)

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=ref,
        process_molecule=_make_schedule_process({"water": [0.05], "CO2": [0.02]}),
    )
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_pressure=100.0,
            saturation_max_steps=1,
        ),
        surface_type="multi_mol_pressure_bind",
        skip_existing=False,
    )
    assert out[0].steps[0].winning_molecule == "CO2"
    assert out[0].n_molecules_at_saturation == 1

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["sa", "sb"],
        ref=DummyReferenceEnergies(REF_A_B),
        process_molecule=_make_schedule_process({"A": [-0.05], "B": [-0.04]}),
    )
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_activities=(1.0e-10, 1.0e-10),
        ),
        surface_type="multi_mol_tiny_activity",
        skip_existing=False,
    )
    assert out[0].steps[0].n_added == 0
    assert out[0].n_molecules_at_saturation == 0


def test_saturation_activities_length_mismatch_raises(monkeypatch):
    slab = Substrate(make_slab(), material_type="slab")
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=DummyReferenceEnergies(REF_WATER_CO2),
        process_molecule=_make_schedule_process({"water": [-0.5], "CO2": [-0.6]}),
    )
    with pytest.raises(ValueError, match="saturation_activities length"):
        run_saturation_screening(
            slab,
            molecules="unused.csv",
            config=_mock_saturation_config(
                multi_molecule_saturation=True,
                saturation_activities=(1.0,),
            ),
            surface_type="multi_mol_activity_len",
            skip_existing=False,
        )


def test_saturation_omega_shift_commits_slightly_positive_eads(monkeypatch):
    slab = Substrate(make_slab(), material_type="slab")
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=DummyReferenceEnergies(REF_WATER_CO2),
        process_molecule=_make_schedule_process({"water": [0.05], "CO2": [0.08]}),
    )
    unbound = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_max_steps=1,
        ),
        surface_type="omega_shift_unbound",
        skip_existing=False,
    )
    assert unbound[0].steps[0].n_added == 0

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=DummyReferenceEnergies(REF_WATER_CO2),
        process_molecule=_make_schedule_process({"water": [0.05], "CO2": [0.08]}),
    )
    bound = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_omega_shift=0.1,
            saturation_max_steps=1,
        ),
        surface_type="omega_shift_bound",
        skip_existing=False,
    )
    assert bound[0].steps[0].n_added == 1
    assert bound[0].steps[0].winning_molecule == "water"


def test_multi_mol_saturation_terminates_on_positive_eads(monkeypatch):
    """Multi-mol saturation stops when best E_ads >= 0."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies(REF_A_B)

    fake_process = _make_schedule_process({"A": [0.5], "B": [0.5]})

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["smiles_a", "smiles_b"],
        ref=ref,
        process_molecule=fake_process,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="multi_mol_termination",
        skip_existing=False,
    )

    assert len(out) == 1
    result = out[0]
    # Exactly 1 step before saturation (positive E_ads on step 1)
    assert len(result.steps) == 1
    assert result.steps[0].best_result.energy_adsorption >= 0
    assert result.n_molecules_at_saturation == 0


def test_multi_mol_saturation_step_result_structure(monkeypatch):
    """MultiMolSaturationStepResult contains expected per-molecule fields."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies({"mol1": -5.0, "mol2": -5.0})

    call_count = [0]

    def _fake_process_molecule(smi, mol, current_slab, *_args, **kwargs):
        call_count[0] += 1
        e_ads = -0.3 if call_count[0] <= 2 else 0.2
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=e_ads,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ]
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["mol1", "mol2"],
        smiles_list=["s1", "s2"],
        ref=ref,
        process_molecule=_fake_process_molecule,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="step_result_structure",
        skip_existing=False,
    )

    assert len(out) == 1
    result = out[0]
    assert isinstance(result, MultiMolSaturationRunResult)
    step = result.steps[0]
    assert isinstance(step, MultiMolSaturationStepResult)
    assert step.step == 1
    assert step.winning_molecule in {"mol1", "mol2"}
    assert set(step.per_molecule_results.keys()) == {"mol1", "mol2"}
    assert set(step.per_molecule_budgets.keys()) == {"mol1", "mol2"}
    assert isinstance(result.molecule_counts, dict)


def test_multi_mol_saturation_single_molecule_uses_standard_loop(monkeypatch, caplog):
    """With one molecule, multi_molecule_saturation routes to the single-molecule loop."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies({"water": -5.0})

    call_count = [0]

    def _fake_process_molecule(smi, mol, current_slab, *_args, **kwargs):
        call_count[0] += 1
        e_ads = -0.5 if call_count[0] == 1 else 0.1
        return _result_for_step(mol, current_slab, e_ads)

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=ref,
        process_molecule=_fake_process_molecule,
    )

    with caplog.at_level(logging.WARNING):
        out = run_saturation_screening(
            slab,
            molecules="unused.csv",
            config=config,
            surface_type="single_mol_fallback",
            skip_existing=False,
        )

    assert len(out) == 1
    assert isinstance(out[0], SaturationRunResult)
    assert not any("falling back" in rec.getMessage().lower() for rec in caplog.records)


def test_multi_mol_saturation_molecule_counts_tracked(monkeypatch):
    """molecule_counts tracks how many steps each molecule won."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(
        multi_molecule_saturation=True,
        saturation_max_steps=2,
    )

    ref = DummyReferenceEnergies(REF_A_B)

    call_index = [0]
    energy_table = {
        ("A", 1): -0.8,
        ("B", 2): -0.5,
        ("A", 3): -0.3,
        ("B", 4): -0.7,
    }

    def _fake_process_molecule(smi, mol, current_slab, *_args, **kwargs):
        call_index[0] += 1
        key = (mol, call_index[0])
        assert key in energy_table, f"unexpected saturation call {key}"
        e_ads = energy_table[key]
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=e_ads,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ]
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["sa", "sb"],
        ref=ref,
        process_molecule=_fake_process_molecule,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="molecule_counts_test",
        skip_existing=False,
    )

    assert len(out) == 1
    result = out[0]
    assert len(result.steps) == 2
    assert result.molecule_counts == {"A": 1, "B": 1}


def test_multi_mol_saturation_molecule_counts_omit_unbound_final_step(monkeypatch):
    """Unbound terminal winners must not inflate molecule_counts vs molecules on slab."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(
        multi_molecule_saturation=True,
        saturation_max_steps=3,
    )

    ref = DummyReferenceEnergies(REF_A_B)

    call_index = [0]
    # Step 1: A wins bound. Step 2: B wins unbound → stop. Counts must be A=1 only.
    energy_table = {
        ("A", 1): -0.8,
        ("B", 2): -0.5,
        ("A", 3): 0.2,
        ("B", 4): 0.1,
    }

    def _fake_process_molecule(smi, mol, current_slab, *_args, **kwargs):
        call_index[0] += 1
        key = (mol, call_index[0])
        assert key in energy_table, f"unexpected saturation call {key}"
        e_ads = energy_table[key]
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=e_ads,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ]
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["sa", "sb"],
        ref=ref,
        process_molecule=_fake_process_molecule,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="molecule_counts_unbound",
        skip_existing=False,
    )

    assert len(out) == 1
    result = out[0]
    assert len(result.steps) == 2
    assert result.steps[-1].best_result.energy_adsorption >= 0
    assert result.molecule_counts == {"A": 1, "B": 0}
    assert sum(result.molecule_counts.values()) == result.n_molecules_at_saturation == 1


def test_multi_mol_saturation_bo_uses_independent_memory_per_adsorbate(monkeypatch):
    """Competing BO saturation carries BO state forward independently per molecule."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies(REF_WATER_CO2)

    call_counts: dict[str, int] = {"water": 0, "CO2": 0}
    prior_memory_seen: dict[str, list[BOStepMemory | None]] = {"water": [], "CO2": []}

    def _fake_process_molecule_bayesian(
        _smi,
        mol,
        current_slab,
        *_args,
        bo_step_memory_in=None,
        **_kwargs,
    ):
        call_counts[mol] += 1
        prior_memory_seen[mol].append(bo_step_memory_in)

        step_idx = call_counts[mol]
        if step_idx == 1:
            assert bo_step_memory_in is None
        else:
            assert bo_step_memory_in is not None
            assert bo_step_memory_in.observed_X_rows == [
                {"step": float(step_idx - 1), "mol_len": float(len(mol))}
            ]
            assert bo_step_memory_in.observed_y == [float(step_idx - 1)]
            assert bo_step_memory_in.best_energy == pytest.approx(-0.1 * (step_idx - 1))

        memory = BOStepMemory(
            observed_X_rows=[{"step": float(step_idx), "mol_len": float(len(mol))}],
            observed_y=[float(step_idx)],
            best_energy=-0.1 * step_idx,
        )

        energies = {
            "water": [-0.5, 0.4],
            "CO2": [-1.2, 0.3],
        }
        e_ads = energies[mol][step_idx - 1]
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=step_idx,
                    energy_adsorption=e_ads,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(
                        placement_id=step_idx
                    ),
                )
            ],
            bo_memory=memory,
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=ref,
        process_molecule_bayesian=_fake_process_molecule_bayesian,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="multi_mol_bo_memory",
        skip_existing=False,
        bo_enabled=True,
    )

    assert len(out) == 1
    result = out[0]
    assert len(result.steps) == 2
    assert result.steps[0].winning_molecule == "CO2"
    assert result.steps[1].best_result.energy_adsorption >= 0
    assert prior_memory_seen["water"][0] is None
    assert prior_memory_seen["CO2"][0] is None
    assert prior_memory_seen["water"][1] is not prior_memory_seen["CO2"][1]


def test_multi_mol_saturation_bo_rejects_shared_memory_objects(monkeypatch):
    """Competing BO saturation rejects shared BOStepMemory objects across adsorbates."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies(REF_A_B)

    shared_memory = BOStepMemory(
        observed_X_rows=[{"step": 1.0}],
        observed_y=[1.0],
        best_energy=-0.5,
    )

    def _fake_process_molecule_bayesian(
        _smi,
        mol,
        current_slab,
        *_args,
        **_kwargs,
    ):
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=-0.2,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ],
            bo_memory=shared_memory,
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["sa", "sb"],
        ref=ref,
        process_molecule_bayesian=_fake_process_molecule_bayesian,
    )

    with pytest.raises(RuntimeError, match="independent per adsorbate"):
        run_saturation_screening(
            slab,
            molecules="unused.csv",
            config=config,
            surface_type="multi_mol_bo_shared_memory",
            skip_existing=False,
            bo_enabled=True,
        )


@gpu_mlip_test
def test_run_saturation_screening_multi_mol_bo_real_gpu(workdir):
    """Smoke-level GPU integration test for BO-enabled competing saturation."""
    config = AdsorptionConfig(
        model_name="uma-s-1p1",
        task_name="oc20",
        seed=42,
        num_conformers=1,
        num_placements=2,
        device="cuda",
        slab_relaxation_mode="none",
        multi_molecule_saturation=True,
        bo=BOConfig(initial_random=1, batch_size=1, total_batches=2),
        saturation_max_steps=1,
        skip_topology_check=True,
        skip_desorption_check=False,
        # Short stages leave residual forces ~0.07–0.6 eV/Å on this smoke;
        # open the force gate so BO can still record a competitive step.
        max_force_convergence=0.7,
        relaxation_steps=80,
    )
    slab = prepare_substrate(
        bulk_id="mp-23",
        miller_indices=(1, 1, 1),
        supercell=(2, 2, 1),
        config=config,
        results_dir="results_test_multi_mol_bo_gpu",
        material_type="slab",
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("[H][H],H2\n[C-]#[O+],CO\n")
        smiles_path = f.name

    try:
        results = run_saturation_screening(
            slab,
            molecules=smiles_path,
            config=config,
            surface_type="test_multi_mol_bo_gpu",
            skip_existing=False,
            bo_enabled=True,
        )
    finally:
        os.unlink(smiles_path)

    assert len(results) == 1
    result = results[0]

    assert isinstance(result, MultiMolSaturationRunResult)
    if not result.steps:
        pytest.fail(
            "Multi-molecule BO saturation produced zero steps; expected at least "
            "one competitive placement attempt"
        )
    step0 = result.steps[0]
    # Keys match molecules that got conformers and entered the competitive loop.
    assert set(step0.per_molecule_results) == set(step0.transfer_by_molecule)
    assert any(len(v) >= 1 for v in step0.per_molecule_results.values()), (
        "Expected at least one competitive adsorbate with valid placements; "
        f"got counts: { {k: len(v) for k, v in step0.per_molecule_results.items()} }"
    )


# ---------------------------------------------------------------------------
# Multi-molecule saturation: I/O
# ---------------------------------------------------------------------------


def test_save_multi_mol_saturation_results_writes_csv(workdir):
    """save_multi_mol_saturation_results writes summary, details, and XYZ."""
    slab = make_slab()
    mol_a_atoms = place_molecule_on_slab(slab, make_water())
    best_a = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-0.8,
        atoms=mol_a_atoms,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    second_water = make_screening_result(
        molecule="water",
        placement_id=1,
        energy_adsorption=-0.4,
        atoms=mol_a_atoms.copy(),
        slab_size=len(slab),
        distance=2.6,
        placement_descriptor=make_placement_descriptor(placement_id=1),
    )
    mol_b_atoms = place_molecule_on_slab(slab, make_water())
    best_co2 = make_screening_result(
        molecule="CO2",
        placement_id=0,
        energy_adsorption=-0.3,
        atoms=mol_b_atoms,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="water",
        n_molecules_on_slab=0,
        best_result=best_a,
        per_molecule_results={"water": [best_a, second_water], "CO2": [best_co2]},
        per_molecule_budgets={"water": 75, "CO2": 25},
        bo_transfer_enabled=True,
        transfer_by_molecule={
            "water": BOTransferInfo(
                transfer_used=True,
                transfer_weight_share=0.2,
                transfer_bad_rounds=0,
                transfer_last_mae_delta=-0.01,
            ),
            "CO2": BOTransferInfo(
                transfer_used=False,
                transfer_disabled_reason="insufficient_overlap",
            ),
        },
    )
    result = MultiMolSaturationRunResult(
        molecules=["water", "CO2"],
        steps=[step],
        n_molecules_at_saturation=1,
        final_slab_atoms=mol_a_atoms.copy(),
        molecule_counts={"water": 1, "CO2": 0},
    )

    setup_directories(["multi_mol_io_test"])
    save_multi_mol_saturation_results(
        result,
        surface_type="multi_mol_io_test",
        config=AdsorptionConfig(),
        material_type="slab",
    )

    output_dir = workdir / "results_multi_mol_io_test"
    summary_path = output_dir / "saturation_summary.csv"
    details_path = output_dir / "saturation_details.csv"
    mol_label = saturation_molecule_label(["water", "CO2"])
    assert_paths_exist(
        output_dir,
        [
            "saturation_summary.csv",
            "saturation_details.csv",
            "saturation_placements_detailed.csv",
            f"xyz_structures/{mol_label}_saturation",
            f"xyz_structures/{mol_label}_saturation/step_001_placements/water/conformer_000.xyz",
            f"xyz_structures/{mol_label}_saturation/step_001_placements/water/conformer_001.xyz",
            f"xyz_structures/{mol_label}_saturation/step_001_placements/CO2/conformer_000.xyz",
        ],
    )

    summary_df = pd.read_csv(summary_path)
    assert len(summary_df) == 1
    assert mol_label in str(summary_df.iloc[0]["molecules"])
    assert int(summary_df.iloc[0]["n_molecules_at_saturation"]) == 1

    details_df = pd.read_csv(details_path)
    assert len(details_df) == 1
    assert details_df.iloc[0]["winning_molecule"] == "water"
    assert "water" in str(details_df.iloc[0]["per_molecule_budgets"])
    assert bool(details_df.iloc[0]["bo_transfer_enabled"]) is True
    assert bool(details_df.iloc[0]["bo_transfer_used"]) is True
    assert float(details_df.iloc[0]["bo_transfer_weight_share"]) == pytest.approx(0.2)

    placements_df = pd.read_csv(output_dir / "saturation_placements_detailed.csv")
    assert len(placements_df) == 3
    assert set(placements_df["molecule"]) == {"water", "CO2"}
    water_rows = placements_df[placements_df["molecule"] == "water"]
    co2_rows = placements_df[placements_df["molecule"] == "CO2"]
    assert bool(water_rows.iloc[0]["bo_transfer_used"]) is True
    assert float(water_rows.iloc[0]["bo_transfer_weight_share"]) == pytest.approx(0.2)
    assert bool(co2_rows.iloc[0]["bo_transfer_used"]) is False
    assert (
        str(co2_rows.iloc[0]["bo_transfer_disabled_reason"]) == "insufficient_overlap"
    )

    # Second combo into the same surface_type must preserve the first summary row.
    other_atoms = place_molecule_on_slab(slab, make_water())
    other_best = make_screening_result(
        molecule="ethanol",
        placement_id=0,
        energy_adsorption=-0.5,
        atoms=other_atoms,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    other_step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="ethanol",
        n_molecules_on_slab=0,
        best_result=other_best,
        per_molecule_results={"ethanol": [other_best]},
        per_molecule_budgets={"ethanol": 50, "methanol": 50},
        bo_transfer_enabled=False,
    )
    other = MultiMolSaturationRunResult(
        molecules=["ethanol", "methanol"],
        steps=[other_step],
        n_molecules_at_saturation=1,
        final_slab_atoms=other_atoms.copy(),
        molecule_counts={"ethanol": 1, "methanol": 0},
    )
    save_multi_mol_saturation_results(
        other,
        surface_type="multi_mol_io_test",
        config=AdsorptionConfig(),
        material_type="slab",
    )
    summary_after = pd.read_csv(summary_path)
    labels = set(summary_after["molecules"].astype(str))
    assert mol_label in labels
    assert saturation_molecule_label(["ethanol", "methanol"]) in labels
    assert len(summary_after) == 2


def test_save_saturation_results_dispatches_multi_mol(workdir):
    """save_saturation_results([MultiMolSaturationRunResult]) delegates to multi-mol I/O."""
    slab = make_slab()
    mol_a_atoms = place_molecule_on_slab(slab, make_water())
    best_a = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-0.8,
        atoms=mol_a_atoms,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="water",
        n_molecules_on_slab=0,
        best_result=best_a,
        per_molecule_results={"water": [best_a]},
        per_molecule_budgets={"water": 100},
        bo_transfer_enabled=False,
    )
    result = MultiMolSaturationRunResult(
        molecules=["water"],
        steps=[step],
        n_molecules_at_saturation=1,
        final_slab_atoms=mol_a_atoms.copy(),
        molecule_counts={"water": 1},
    )
    setup_directories(["saturation_dispatch_mm"])
    save_saturation_results(
        [result],
        surface_type="saturation_dispatch_mm",
        config=AdsorptionConfig(),
        material_type="slab",
    )
    out = workdir / "results_saturation_dispatch_mm"
    assert (out / "saturation_summary.csv").exists()
    assert (
        out
        / "xyz_structures/water_saturation/step_001_placements/water/conformer_000.xyz"
    ).exists()


def test_save_saturation_results_persists_mixed_sequence(workdir):
    single = make_saturation_run(molecule="water")
    multi = make_multi_mol_saturation_run(molecules=["ethanol", "methanol"])
    setup_directories(["mixed_sat_save"])
    save_saturation_results(
        [multi, single],
        surface_type="mixed_sat_save",
        config=AdsorptionConfig(),
        material_type="slab",
    )
    summary = pd.read_csv(workdir / "results_mixed_sat_save" / "saturation_summary.csv")
    labels: set[str] = set()
    for col in ("molecule", "molecules"):
        if col in summary.columns:
            labels.update(summary[col].dropna().astype(str))
    assert "water" in labels
    assert saturation_molecule_label(["ethanol", "methanol"]) in labels


# ---------------------------------------------------------------------------
# Saturation topology rearrangement guard
# ---------------------------------------------------------------------------


def _slab_with_two_waters(*, separated: bool) -> tuple[Atoms, Atoms, Atoms]:
    """Return (bare_slab, slab_plus_one_water, two_water_structure)."""
    slab = make_slab()
    first = place_molecule_on_slab(
        slab, make_water(), z_offset=3.0, x_shift=2.0, y_shift=2.0
    )
    w2 = make_water().copy()
    slab_z = float(np.max(slab.get_positions()[:, 2]))
    pos2 = w2.get_positions().copy()
    pos2 -= np.mean(pos2, axis=0)
    ads_pos = first.get_positions()[len(slab) :]
    anchor = np.mean(ads_pos, axis=0)
    if separated:
        pos2[:, 0] += 7.0
        pos2[:, 1] += 2.0
    else:
        pos2[:, 0] = anchor[0] + 1.2
        pos2[:, 1] = anchor[1]
    pos2[:, 2] += slab_z + 3.0
    w2.set_positions(pos2)
    combined = first + w2
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    return slab, first, combined


def test_saturation_topology_guard_validates_separated_waters():
    slab, _first, combined = _slab_with_two_waters(separated=True)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)
    ok, reason = _saturation_adsorbate_topology_ok(
        combined,
        base_slab_len=len(slab),
        reference_unit_smiles=["O", "O"],
        config=config,
        material_type="slab",
    )
    assert ok, reason


def test_saturation_topology_guard_is_connectivity_only():
    slab, _first, separated = _slab_with_two_waters(separated=True)
    # Remove one H from the second adsorbate unit: still two fragments, but
    # per-fragment SMILES checks would reject this against ["O", "O"].
    mismatched_units = separated[:-1]
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)
    ok, reason = _saturation_adsorbate_topology_ok(
        mismatched_units,
        base_slab_len=len(slab),
        reference_unit_smiles=["O", "O"],
        config=config,
        material_type="slab",
    )
    assert ok, reason
    assert reason == ""


def test_saturation_topology_guard_rejects_coupled_waters():
    slab, _first, combined = _slab_with_two_waters(separated=False)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)
    ok, reason = _saturation_adsorbate_topology_ok(
        combined,
        base_slab_len=len(slab),
        reference_unit_smiles=["O", "O"],
        config=config,
        material_type="slab",
    )
    assert not ok
    assert "expected 2 adsorbate units" in reason


def test_filter_saturation_topology_results_keeps_lower_energy_intact():
    slab, slab_plus_one, separated = _slab_with_two_waters(separated=True)
    _, _, coupled = _slab_with_two_waters(separated=False)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)
    bad = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-2.0,
        atoms=coupled,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    good = make_screening_result(
        molecule="water",
        placement_id=1,
        energy_adsorption=-1.0,
        atoms=separated,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=1),
    )
    filtered = _filter_saturation_topology_results(
        [bad, good],
        base_slab_len=len(slab),
        reference_unit_smiles=["O", "O"],
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 1
    assert filtered[0].placement_id == 1


def test_saturation_topology_guard_disabled_preserves_ranking():
    slab, _, coupled = _slab_with_two_waters(separated=False)
    _, _, separated = _slab_with_two_waters(separated=True)
    config = AdsorptionConfig(
        connectivity_multiplier=1.3,
        saturation_discard_topology_rearrangements=False,
    )
    bad = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-2.0,
        atoms=coupled,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    good = make_screening_result(
        molecule="water",
        placement_id=1,
        energy_adsorption=-1.0,
        atoms=separated,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=1),
    )
    filtered = _filter_saturation_topology_results(
        [bad, good],
        base_slab_len=len(slab),
        reference_unit_smiles=["O", "O"],
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 2
    assert min(filtered, key=lambda r: r.energy_adsorption).placement_id == 0


def test_saturation_step2_selects_intact_not_rearranged(monkeypatch):
    """Step-2 best-slab selection skips rearranged low-energy candidates."""
    slab = Substrate(make_slab(), material_type="slab")
    bare, slab_plus_one, _ = _slab_with_two_waters(separated=True)
    _, _, coupled = _slab_with_two_waters(separated=False)
    _, _, separated = _slab_with_two_waters(separated=True)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)

    call_count = [0]

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **_kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return MoleculeScreenOutcome(
                results=[
                    make_screening_result(
                        molecule=mol,
                        placement_id=0,
                        energy_adsorption=-0.5,
                        atoms=slab_plus_one.copy(),
                        slab_size=len(bare),
                        distance=2.5,
                        placement_descriptor=make_placement_descriptor(placement_id=0),
                    )
                ]
            )
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=-2.0,
                    atoms=coupled.copy(),
                    slab_size=len(slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                ),
                make_screening_result(
                    molecule=mol,
                    placement_id=1,
                    energy_adsorption=-1.0,
                    atoms=separated.copy(),
                    slab_size=len(slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=1),
                ),
            ]
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_fake_process_molecule,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="topology_guard_single",
        skip_existing=False,
    )

    assert len(out) == 1
    assert len(out[0].steps) == 2
    assert out[0].steps[1].best_result.placement_id == 1
    assert np.allclose(
        out[0].steps[1].best_result.atoms.get_positions(),
        separated.get_positions(),
    )


def test_multi_mol_saturation_topology_guard_step2(monkeypatch):
    """Multi-molecule step-2 ranking uses topology-valid candidates only."""
    slab = Substrate(make_slab(), material_type="slab")
    _, _, coupled = _slab_with_two_waters(separated=False)
    _, _, separated = _slab_with_two_waters(separated=True)
    config = AdsorptionConfig(
        multi_molecule_saturation=True,
        connectivity_multiplier=1.3,
        num_placements=100,
        saturation_max_steps=2,
    )

    step_idx = [0]

    bare, slab_plus_one, _ = _slab_with_two_waters(separated=True)

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **_kwargs):
        step_idx[0] += 1
        if step_idx[0] <= 2:
            if step_idx[0] == 1 and mol == "water":
                return MoleculeScreenOutcome(
                    results=[
                        make_screening_result(
                            molecule=mol,
                            placement_id=0,
                            energy_adsorption=-0.4,
                            atoms=slab_plus_one.copy(),
                            slab_size=len(bare),
                            distance=2.5,
                            placement_descriptor=make_placement_descriptor(
                                placement_id=0
                            ),
                        )
                    ]
                )
            return _result_for_step(mol, current_slab, -0.4)
        if mol == "water":
            return MoleculeScreenOutcome(
                results=[
                    make_screening_result(
                        molecule=mol,
                        placement_id=0,
                        energy_adsorption=-2.0,
                        atoms=coupled.copy(),
                        slab_size=len(slab.atoms),
                        distance=2.5,
                        placement_descriptor=make_placement_descriptor(placement_id=0),
                    ),
                    make_screening_result(
                        molecule=mol,
                        placement_id=1,
                        energy_adsorption=-1.0,
                        atoms=separated.copy(),
                        slab_size=len(slab.atoms),
                        distance=2.5,
                        placement_descriptor=make_placement_descriptor(placement_id=1),
                    ),
                ]
            )
        return _result_for_step(mol, current_slab, -0.2)

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        ref=DummyReferenceEnergies(REF_WATER_CO2),
        process_molecule=_fake_process_molecule,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=config,
        surface_type="topology_guard_multi",
        skip_existing=False,
    )

    assert len(out) == 1
    result = out[0]
    assert len(result.steps) >= 2
    step2 = result.steps[1]
    assert step2.winning_molecule == "water"
    assert step2.best_result.placement_id == 1


def test_reference_smiles_units_multi_molecule_counts_placing_unit():
    """The screened candidate includes the unit being placed, so +1 it."""
    active_molecules = ["water", "CO2"]
    active_smiles = {"water": "O", "CO2": "O=C=O"}
    units = _reference_smiles_units_multi_molecule(
        active_molecules,
        active_smiles,
        molecule_counts={"water": 2, "CO2": 1},
        placing_molecule="CO2",
    )
    assert units == ["O", "O", "O=C=O", "O=C=O"]


def test_reference_smiles_units_multi_molecule_fresh_slab():
    """Even with nothing yet on the slab, placing a unit yields one entry."""
    units = _reference_smiles_units_multi_molecule(
        ["water", "CO2"],
        {"water": "O", "CO2": "O=C=O"},
        molecule_counts={"water": 0, "CO2": 0},
        placing_molecule="water",
    )
    assert units == ["O"]


def test_reference_smiles_units_multi_molecule_parity_with_single():
    """For one active molecule the length must equal ``step`` (one per unit placed)."""
    step = 3
    for placing in ("water", "CO2"):
        molecule_counts = (
            {"water": step - 1, "CO2": 0}
            if placing == "water"
            else {
                "water": 0,
                "CO2": step - 1,
            }
        )
        units = _reference_smiles_units_multi_molecule(
            ["water", "CO2"],
            {"water": "O", "CO2": "O=C=O"},
            molecule_counts=molecule_counts,
            placing_molecule=placing,
        )
        assert len(units) == step


def test_saturation_topology_guard_all_filtered_stops(monkeypatch, caplog):
    """If every candidate rearranges, saturation stops without advancing."""
    slab = Substrate(make_slab(), material_type="slab")
    bare, slab_plus_one, _ = _slab_with_two_waters(separated=True)
    _, _, coupled = _slab_with_two_waters(separated=False)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)

    call_count = [0]

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **_kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return MoleculeScreenOutcome(
                results=[
                    make_screening_result(
                        molecule=mol,
                        placement_id=0,
                        energy_adsorption=-0.5,
                        atoms=slab_plus_one.copy(),
                        slab_size=len(bare),
                        distance=2.5,
                        placement_descriptor=make_placement_descriptor(placement_id=0),
                    )
                ]
            )
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=-2.0,
                    atoms=coupled.copy(),
                    slab_size=len(slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                ),
            ]
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_fake_process_molecule,
    )

    with caplog.at_level(logging.WARNING):
        out = run_saturation_screening(
            slab,
            molecules="unused.csv",
            config=config,
            surface_type="topology_guard_stop",
            skip_existing=False,
        )

    assert len(out) == 1
    assert len(out[0].steps) == 1
    assert any(
        "topology rearrangement guard" in rec.getMessage() for rec in caplog.records
    )


def test_single_mol_saturation_resolves_workload_config_once(monkeypatch):
    """Unset placement sizes must autotune once, then reuse the written-back config."""
    from dataclasses import replace

    slab = Substrate(make_slab(), material_type="slab")
    bare = slab.atoms.copy()
    resolve_calls: list[int] = []

    def _fake_resolve(config, **_kwargs):
        resolve_calls.append(1)
        return replace(config, num_placements=4)

    def _fake_process(_smi, mol, current_slab, *_args, **kwargs):
        assert kwargs.get("skip_workload_autotune") is True
        assert kwargs["config"].num_placements == 4
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=-0.5,
                    atoms=place_molecule_on_slab(current_slab.atoms, make_water()),
                    slab_size=len(bare),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ]
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_fake_process,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.resolve_saturation_step_workload_config",
        _fake_resolve,
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            num_placements=None,
            saturation_max_steps=2,
            saturation_discard_topology_rearrangements=False,
        ),
        surface_type="autotune_once",
        skip_existing=False,
    )

    assert len(resolve_calls) == 1
    assert len(out) == 1
    assert len(out[0].steps) == 2


# ---------------------------------------------------------------------------
# n-tuplet mode: multiple placements committed per step
# ---------------------------------------------------------------------------


def _make_joint_config(
    slab: Atoms,
    members: list[tuple[str, int, float]],
    *,
    e_ads_per_mol: float = -5.0,
    energy_slab: float = -100.0,
    e_mol_ref: float = -10.0,
):
    """Build one relaxed joint config (``members``: molecule, pid, x_shift)."""
    atoms = slab.copy()
    for _mol, _pid, x_shift in members:
        placed = place_molecule_on_slab(slab, make_water(), x_shift=x_shift)
        if len(atoms) == len(slab):
            atoms = placed
        else:
            atoms += placed[len(slab) :]
    n = len(members)
    e_mol_sum = e_mol_ref * n
    e_adslab = energy_slab + e_mol_sum + e_ads_per_mol * n
    return [
        make_screening_result(
            molecule=mol,
            placement_id=pid,
            energy_adsorption=e_ads_per_mol,
            energy_slab=energy_slab,
            energy_adsorbate=e_mol_sum,
            energy_adslab=e_adslab,
            atoms=atoms.copy(),
            slab_size=len(slab),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(placement_id=pid),
        )
        for mol, pid, _x in members
    ]


def _patch_joint_screen(
    monkeypatch: pytest.MonkeyPatch,
    valid_configs: list[list],
    *,
    homogeneous: bool = False,
    config_probe: list[int] | None = None,
    slots_by_molecule: dict[str, int] | None = None,
) -> None:
    def _fake(**kwargs):
        if config_probe is not None:
            config_probe.append(kwargs["config"].num_placements)
        flat = [row for group in valid_configs for row in group]
        slots = slots_by_molecule
        if slots is None and not homogeneous and flat:
            slots = {}
            for row in flat:
                slots[row.molecule] = slots.get(row.molecule, 0) + 1
        return JointTupletScreenOutcome(
            valid_configs=[list(g) for g in valid_configs],
            flat_results=flat,
            slots_by_molecule=slots,
        )

    name = (
        "screen_joint_tuplet_homogeneous"
        if homogeneous
        else "screen_joint_tuplet_multi"
    )
    monkeypatch.setattr(f"metalsurfer.workflow.saturation.{name}", _fake)


def test_run_saturation_screening_n_tuplet_commits_two_winners_per_step(
    monkeypatch, workdir
):
    """n=2 multi-molecule saturation commits one joint config per step."""
    slab = make_slab()
    base_n = len(slab)
    group = _make_joint_config(
        slab,
        [("A", 0, 2.5), ("B", 0, 7.0)],
    )
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["OA", "OB"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    _patch_joint_screen(monkeypatch, [group])

    out = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("OA", "A"), ("OB", "B")],
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_molecules_per_step=2,
            saturation_max_steps=1,
        ),
        surface_type="tuplet_two_winners",
        skip_existing=False,
    )

    assert len(out) == 1
    run = out[0]
    assert len(run.steps) == 1
    step = run.steps[0]
    assert step.n_added == 2
    assert len(step.committed_results) == 2
    assert {r.molecule for r in step.committed_results} == {"A", "B"}
    assert step.winning_molecule == "A+B"
    assert run.n_molecules_at_saturation == 2
    assert run.molecule_counts == {"A": 1, "B": 1}
    # Max-steps guarantee: final slab holds exactly sum(n_added) adsorbates.
    assert len(run.final_slab_atoms) == base_n + 2 * len(make_water())
    # Per-molecule E_ads with shared composite totals on every row.
    first, second = step.committed_results
    for row in (first, second):
        assert row.energy_adsorption == pytest.approx(-5.0)
        assert row.energy_adslab - row.energy_slab - row.energy_adsorbate == (
            pytest.approx(row.energy_adsorption * 2)
        )
    assert first.distance > 0 and second.distance > 0


def test_run_saturation_screening_n_tuplet_rejects_clashing_second_winner(
    monkeypatch, workdir
):
    """Without an exact n=2 joint config the step commits nothing."""
    slab = make_slab()
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["OA", "OB"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    _patch_joint_screen(monkeypatch, [])

    out = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("OA", "A"), ("OB", "B")],
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_molecules_per_step=2,
            saturation_max_steps=1,
        ),
        surface_type="tuplet_clash",
        skip_existing=False,
    )

    assert out == []


def test_run_saturation_screening_n_tuplet_single_molecule_path(monkeypatch, workdir):
    """The sequential single-molecule loop also commits n>1 copies per step."""
    slab = make_slab()
    base_n = len(slab)
    group = _make_joint_config(
        slab,
        [("water", 0, 2.5), ("water", 1, 7.0)],
    )
    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    _patch_joint_screen(monkeypatch, [group], homogeneous=True)

    out = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("O", "water")],
        config=_mock_saturation_config(
            saturation_molecules_per_step=2,
            saturation_max_steps=1,
        ),
        surface_type="tuplet_single_path",
        skip_existing=False,
    )

    assert len(out) == 1
    step = out[0].steps[0]
    assert step.n_added == 2
    assert len(step.committed_results) == 2
    assert out[0].n_molecules_at_saturation == 2
    assert len(out[0].final_slab_atoms) == base_n + 2 * len(make_water())


def test_n_tuplet_unbound_composite_commits_nothing(monkeypatch, workdir, caplog):
    """Ω_tuplet ≥ 0 after joint relax commits nothing (no single-winner fallback)."""
    import logging

    slab = make_slab()
    base_n = len(slab)
    group = _make_joint_config(
        slab,
        [("A", 0, 2.5), ("B", 0, 7.0)],
        e_ads_per_mol=2.5,
    )
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["OA", "OB"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    _patch_joint_screen(
        monkeypatch,
        [group],
        slots_by_molecule={"A": 2, "B": 2},
    )

    with caplog.at_level(logging.INFO, logger="metalsurfer.workflow.saturation"):
        out = run_saturation_screening(
            Substrate(slab, material_type="slab"),
            molecules=[("OA", "A"), ("OB", "B")],
            config=_mock_saturation_config(
                multi_molecule_saturation=True,
                saturation_molecules_per_step=2,
                saturation_max_steps=1,
            ),
            surface_type="tuplet_unbound_retry",
            skip_existing=False,
        )

    assert len(out) == 1
    run = out[0]
    assert len(run.steps) == 1
    step = run.steps[0]
    assert step.n_added == 0
    assert step.committed_results == []
    assert step.winning_molecule == "A+B"
    assert step.per_molecule_budgets == {"A": 2, "B": 2}
    assert run.n_molecules_at_saturation == 0
    assert len(run.final_slab_atoms) == base_n
    assert any("Ω_tuplet" in rec.message for rec in caplog.records)


def test_n_tuplet_no_binders_stops_despite_negative_pool_best(monkeypatch, workdir):
    """Empty n-tuplet commit is terminal even when the pool still binds.

    Regression: before the stop check used pool-best E_ads alone, so
    ``no_binders`` with a negative screening winner looped until max_steps.
    """
    slab = make_slab()
    base_n = len(slab)
    screen_calls = {"n": 0}
    group = _make_joint_config(
        slab,
        [("water", 0, 2.5), ("water", 1, 7.0)],
        e_ads_per_mol=0.5,
    )

    def _counting_joint(**kwargs):
        screen_calls["n"] += 1
        flat = [row for row in group]
        return JointTupletScreenOutcome(valid_configs=[group], flat_results=flat)

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.screen_joint_tuplet_homogeneous",
        _counting_joint,
    )

    out = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("O", "water")],
        config=_mock_saturation_config(
            saturation_molecules_per_step=2,
            saturation_max_steps=None,
        ),
        surface_type="tuplet_no_binders_stop",
        skip_existing=False,
    )

    assert screen_calls["n"] == 1
    assert len(out) == 1
    run = out[0]
    assert len(run.steps) == 1
    step = run.steps[0]
    assert step.n_added == 0
    assert step.committed_results == []
    assert step.committed() == []
    assert step.best_result.energy_adsorption == pytest.approx(0.5)
    assert run.n_molecules_at_saturation == 0
    assert len(run.final_slab_atoms) == base_n


def test_saturation_bo_n_tuplet_keeps_single_site_memory_labels(monkeypatch, workdir):
    """BO + joint n-tuplet stores Ω/n per site in BO memory."""
    slab = make_slab()
    bo_labels = [-0.3, -0.225]
    call_count = {"n": 0}

    def _fake_joint_bo(*_args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] > 1:
            return JointTupletScreenOutcome(
                valid_configs=[],
                flat_results=[],
                bo_memory=BOStepMemory(
                    observed_X_rows=[{"x": 3.0}],
                    observed_y=[0.5],
                    best_energy=0.5,
                ),
                transfer_info=BOTransferInfo(),
            )
        group = _make_joint_config(
            slab,
            [("water", 0, 2.5), ("water", 1, 7.0)],
            e_ads_per_mol=-0.3,
        )
        return JointTupletScreenOutcome(
            valid_configs=[group],
            flat_results=list(group),
            bo_memory=BOStepMemory(
                observed_X_rows=[{"x": 2.5}, {"x": 7.0}],
                observed_y=list(bo_labels),
                best_energy=min(bo_labels),
            ),
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.process_joint_tuplet_bayesian",
        _fake_joint_bo,
    )

    out = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("O", "water")],
        config=_mock_saturation_config(
            saturation_molecules_per_step=2,
            saturation_max_steps=2,
            bo=BOConfig(
                initial_random=4,
                batch_size=2,
                total_batches=1,
                transfer=BOTransferConfig(enabled=True),
            ),
        ),
        surface_type="tuplet_bo_memory",
        skip_existing=False,
        bo_enabled=True,
    )

    assert len(out) == 1
    step1 = out[0].steps[0]
    assert step1.n_added == 2
    assert step1.best_result.energy_adsorption == pytest.approx(-0.3)
    assert call_count["n"] >= 2


def test_run_saturation_screening_n_tuplet_composite_failure_stops_run(
    monkeypatch, workdir
):
    """When composite validation fails outright the run stops with zero steps."""

    slab = make_slab()
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["OA", "OB"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    _patch_joint_screen(monkeypatch, [])

    out = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("OA", "A"), ("OB", "B")],
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_molecules_per_step=2,
        ),
        surface_type="tuplet_failure",
        skip_existing=False,
    )

    # Step-1 composite failure returns no run so skip_existing=True can retry.
    assert out == []


def test_reference_smiles_units_multi_molecule_pending_additions():
    """pending_additions generalizes the +1 pending unit of legacy steps."""
    units = _reference_smiles_units_multi_molecule(
        ["A", "B"],
        {"A": "OA", "B": "OB"},
        {"A": 2, "B": 1},
        "B",
    )
    assert units == ["OA", "OA", "OB", "OB"]

    tuplet = _reference_smiles_units_multi_molecule(
        ["A", "B"],
        {"A": "OA", "B": "OB"},
        {"A": 2, "B": 1},
        "B",
        pending_additions={"A": 3},
    )
    assert tuplet == ["OA"] * 5 + ["OB"]


def test_save_multi_mol_saturation_details_one_row_per_tuplet_winner(workdir):
    """A 2-winner step writes two detail rows sharing the step number."""
    slab = make_slab()
    composite = place_molecule_on_slab(slab, make_water())
    winner_a = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-10.0,
        energy_adslab=-130.0,
        energy_slab=-100.0,
        energy_adsorbate=-20.0,
        atoms=composite,
        slab_size=len(slab),
        distance=2.8,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    winner_b = make_screening_result(
        molecule="CO2",
        placement_id=3,
        energy_adsorption=-10.0,
        energy_adslab=-130.0,
        energy_slab=-100.0,
        energy_adsorbate=-20.0,
        atoms=composite.copy(),
        slab_size=len(slab),
        distance=3.1,
        placement_descriptor=make_placement_descriptor(placement_id=3),
    )
    step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="water",
        n_molecules_on_slab=0,
        best_result=winner_a,
        per_molecule_results={"water": [winner_a], "CO2": [winner_b]},
        per_molecule_budgets={"water": 50, "CO2": 50},
        n_added=2,
        committed_results=[winner_a, winner_b],
    )
    result = MultiMolSaturationRunResult(
        molecules=["water", "CO2"],
        steps=[step],
        n_molecules_at_saturation=2,
        final_slab_atoms=composite.copy(),
        molecule_counts={"water": 1, "CO2": 1},
    )

    setup_directories(["tuplet_io_test"])
    save_multi_mol_saturation_results(
        result,
        surface_type="tuplet_io_test",
        config=AdsorptionConfig(),
        material_type="slab",
    )

    details_df = pd.read_csv(
        workdir / "results_tuplet_io_test" / "saturation_details.csv"
    )
    assert len(details_df) == 2
    assert set(details_df["step"]) == {1}
    assert set(details_df["committed_molecule"]) == {"water", "CO2"}
    assert sorted(details_df["placement_id"].tolist()) == [0, 3]
    # Shared tuplet energies on every row.
    assert details_df["energy_adsorption"].tolist() == pytest.approx([-10.0, -10.0])
    water_row = details_df[details_df["committed_molecule"] == "water"].iloc[0]
    co2_row = details_df[details_df["committed_molecule"] == "CO2"].iloc[0]
    assert float(water_row["distance"]) == pytest.approx(2.8)
    assert float(co2_row["distance"]) == pytest.approx(3.1)


def test_save_saturation_details_one_row_per_tuplet_winner_single_path(workdir):
    """Single-molecule runs emit one detail row per committed copy too."""
    slab = make_slab()
    combined = place_molecule_on_slab(slab, make_water())
    best = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-10.0,
        energy_adslab=-130.0,
        energy_slab=-100.0,
        energy_adsorbate=-20.0,
        atoms=combined,
        slab_size=len(slab),
        distance=2.8,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    other = make_screening_result(
        molecule="water",
        placement_id=1,
        energy_adsorption=-10.0,
        energy_adslab=-130.0,
        energy_slab=-100.0,
        energy_adsorbate=-20.0,
        atoms=combined.copy(),
        slab_size=len(slab),
        distance=3.0,
        placement_descriptor=make_placement_descriptor(placement_id=1),
    )
    step = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=best,
        all_results=[best, other],
        n_added=2,
        committed_results=[best, other],
    )
    run = SaturationRunResult(
        molecule="water",
        steps=[step],
        n_molecules_at_saturation=2,
        final_slab_atoms=combined.copy(),
    )

    setup_directories(["tuplet_io_single_test"])
    save_saturation_results(
        [run],
        surface_type="tuplet_io_single_test",
        config=AdsorptionConfig(),
        material_type="slab",
    )

    details_df = pd.read_csv(
        workdir / "results_tuplet_io_single_test" / "saturation_details.csv"
    )
    assert len(details_df) == 2
    assert set(details_df["step"]) == {1}
    assert sorted(details_df["placement_id"].tolist()) == [0, 1]


def test_single_mol_n_tuplet_divides_autotuned_budget(monkeypatch):
    """Autotuned pool size is floor-divided by the tuplet size before screening."""
    from dataclasses import replace as dc_replace

    slab = Substrate(make_slab(), material_type="slab")
    bare = slab.atoms.copy()
    received_configs: list[int] = []

    def _fake_resolve(config, **_kwargs):
        return dc_replace(config, num_placements=11)

    group = _make_joint_config(
        bare,
        [("water", 0, 2.5), ("water", 1, 7.0)],
    )
    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.resolve_saturation_step_workload_config",
        _fake_resolve,
    )
    _patch_joint_screen(
        monkeypatch, [group], homogeneous=True, config_probe=received_configs
    )

    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            num_placements=None,
            saturation_molecules_per_step=2,
            saturation_max_steps=1,
            saturation_discard_topology_rearrangements=False,
        ),
        surface_type="tuplet_autotune",
        skip_existing=False,
    )

    assert received_configs == [max(1, 11 // 2)]
    assert out[0].steps[0].n_added == 2


def test_enumerate_tuplet_compositions_two_species_n2():
    from metalsurfer.workflow.joint_tuplet import enumerate_tuplet_compositions

    comps = enumerate_tuplet_compositions(["water", "OH"], 2)
    assert comps == [
        {"water": 0, "OH": 2},
        {"water": 1, "OH": 1},
        {"water": 2, "OH": 0},
    ]


def test_joint_winning_molecule_label_pack_order():
    from metalsurfer.workflow.joint_tuplet import joint_winning_molecule_label

    slab = make_slab()
    group = _make_joint_config(slab, [("OH", 0, 2.5), ("water", 1, 7.0)])
    assert joint_winning_molecule_label(group) == "OH+water"
    assert joint_winning_molecule_label(group[:1]) == "OH"


def test_multi_mol_n_tuplet_rejects_bo_enabled(monkeypatch, workdir):
    """Competitive n-tuplet + BO is unsupported (joint BO is single-species)."""
    slab = make_slab()
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["OA", "OB"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    with pytest.raises(ValueError, match="single-species only"):
        run_saturation_screening(
            Substrate(slab, material_type="slab"),
            molecules=[("OA", "A"), ("OB", "B")],
            config=_mock_saturation_config(
                multi_molecule_saturation=True,
                saturation_molecules_per_step=2,
                saturation_max_steps=1,
            ),
            surface_type="tuplet_multi_bo_error",
            skip_existing=False,
            bo_enabled=True,
        )


def _steps_for_counting():
    """Two bound steps + unbound final step, mirroring a real run."""
    bound_1 = make_saturation_step(step=1, n_molecules_on_slab=0)
    bound_2 = make_saturation_step(step=2, n_molecules_on_slab=1)
    unbound = make_saturation_step(
        step=3,
        n_molecules_on_slab=2,
        energy_adsorption=0.5,
    )
    # Workflow contract: committed placements set n_added; the unbound final
    # step commits nothing.
    return [
        replace(bound_1, n_added=1),
        replace(bound_2, n_added=1),
        replace(unbound, n_added=0),
    ]


def test_n_at_saturation_from_steps_sums_added():
    """Total adsorbates = sum of per-step n_added (unbound final adds zero)."""
    steps = _steps_for_counting()
    assert _n_at_saturation_from_steps(steps) == 2


def test_n_at_saturation_from_steps_matches_legacy_formula():
    """Sum-based counting equals the legacy last-step formula for legacy runs."""
    steps = _steps_for_counting()
    legacy = steps[-1].n_molecules_on_slab + (
        1 if steps[-1].best_result.energy_adsorption < 0 else 0
    )
    assert _n_at_saturation_from_steps(steps) == legacy


def test_n_at_saturation_from_steps_empty():
    assert _n_at_saturation_from_steps([]) == 0


def test_resolve_saturation_activities_validates_bounds_and_overflow():
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite and > 0"):
            resolve_saturation_activities(["A"], (bad,))
    with pytest.raises(ValueError, match="overflows float64"):
        resolve_saturation_activities(
            ["A"], (1.0,), omega_shifts=100.0, temperature=300.0
        )
    with pytest.raises(ValueError, match="underflows"):
        resolve_saturation_activities(
            ["A"], (1e-200,), omega_shifts=-20.0, temperature=300.0
        )
    # Combined log(a) + shift/kT stays finite even if exp(shift/kT) alone would overflow.
    ok = resolve_saturation_activities(
        ["A"], (1e-200,), omega_shifts=20.0, temperature=300.0
    )
    assert np.isfinite(ok["A"]) and ok["A"] > 0.0


def test_saturation_partial_resume_resolves_activities_against_full_list(
    workdir, monkeypatch
):
    """skip_existing=True resume must align saturation_activities with the pre-skip list."""
    surface_type = "partial_resume_act"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecule": ["water"], "n_molecules_at_saturation": [1]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    slab = Substrate(make_slab(), material_type="slab")
    ref = DummyReferenceEnergies(REF_WATER_CO2)
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._bootstrap_screening_run",
        lambda s, *_a, **_k: _make_bootstrap_mock(ref=ref, slab=s),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._compute_slab_energy",
        lambda *_a, **_k: -10.0,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.create_conformers_from_smiles",
        lambda *_a, **_k: ([make_water()], [0.0]),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.process_molecule",
        _make_schedule_process({"CO2": [-0.05]}),
    )

    # CO2 has tiny activity 1e-10 → Ω > 0 → commits 0, proving CO2 got index 1's activity.
    out = run_saturation_screening(
        slab,
        molecules=[("O", "water"), ("O=C=O", "CO2")],
        config=_mock_saturation_config(
            saturation_activities=(1.0, 1e-10),
            saturation_max_steps=1,
        ),
        surface_type=surface_type,
        skip_existing=True,
    )
    assert len(out) == 1
    assert out[0].molecule == "CO2"
    assert out[0].n_molecules_at_saturation == 0


def test_multi_mol_bo_distributes_bo_budget_and_skips_missing_reference(monkeypatch):
    """Multi-mol BO splits initial_random/batch_size by complexity and drops missing refs."""
    from metalsurfer.models import ReferenceEnergies
    from metalsurfer.reporting import ReferenceFailure

    slab = Substrate(make_slab(), material_type="slab")
    ref = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"water": -14.0, "CO2": -22.0}
    )
    seen_bo: dict[str, tuple[int | None, int | None]] = {}

    def _fake_bo(_smi, mol, current_slab, *_a, config, **_kw):
        seen_bo[mol] = (config.bo.initial_random, config.bo.batch_size)
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=0.5,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ],
            bo_memory=BOStepMemory(observed_X_rows=[{"x": 0.0}], observed_y=[0.5]),
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2", "missing"],
        smiles_list=["O", "O=C=O", "N"],
        ref=ref,
        process_molecule_bayesian=_fake_bo,
        budget_fn=distribute_placement_budget,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.create_conformers_from_smiles",
        lambda smi, **_k: (
            [make_water()] * (3 if smi == "O=C=O" else 1),
            [0.0] * (3 if smi == "O=C=O" else 1),
        ),
    )

    failures: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_max_steps=1,
            bo=BOConfig(
                initial_random=8,
                batch_size=4,
                total_batches=1,
                transfer=BOTransferConfig(enabled=False),
            ),
        ),
        surface_type="multi_bo_budget",
        skip_existing=False,
        failure_summary_out=failures,
        bo_enabled=True,
    )
    assert len(out) == 1
    assert "missing" not in seen_bo
    assert isinstance(failures["missing"], ReferenceFailure)
    # CO2 has 3x conformers vs water (1) → larger BO share, summing to total.
    assert seen_bo["CO2"][0] > seen_bo["water"][0]
    assert seen_bo["CO2"][0] + seen_bo["water"][0] == 8
    assert seen_bo["CO2"][1] + seen_bo["water"][1] == 4


def test_single_mol_saturation_debug_write_sites(workdir, monkeypatch):
    """Single-mol saturation writes site debug overlays when debug_write_sites=True."""
    slab = Substrate(make_slab(), material_type="slab")
    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_make_schedule_process({"water": [0.5]}),
    )
    run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            debug_write_sites=True,
            saturation_max_steps=1,
        ),
        surface_type="single_debug_sites",
        skip_existing=False,
    )
    xyz_dir = workdir / "results_single_debug_sites" / "xyz_structures"
    assert (xyz_dir / "sites_final_step001.xyz").exists()
    assert (xyz_dir / "sites_plugin_step001.xyz").exists()


def test_resolve_step_workload_config_only_divides_autotuned_tuplet_fields(monkeypatch):
    from metalsurfer.workflow import saturation as sat_mod

    slab = make_slab()
    monkeypatch.setattr(
        sat_mod,
        "resolve_saturation_step_workload_config",
        lambda cfg, **_k: replace(
            cfg,
            num_placements=cfg.num_placements if cfg.num_placements is not None else 12,
            bo=replace(
                cfg.bo,
                initial_random=(
                    cfg.bo.initial_random if cfg.bo.initial_random is not None else 10
                ),
                batch_size=cfg.bo.batch_size if cfg.bo.batch_size is not None else 8,
            ),
        ),
    )
    # Explicit num_placements=10 and initial_random=6 stay intact; only None batch_size divides.
    cfg = AdsorptionConfig(
        num_placements=10,
        saturation_molecules_per_step=2,
        bo=BOConfig(initial_random=6, batch_size=None),
    )
    resolved = sat_mod._resolve_step_workload_config(
        cfg,
        bo_enabled=True,
        ts_model=None,
        conformers=[make_water()],
        slab_atoms=slab,
        slab_for_sites=slab,
        smiles="O",
        base_slab_for_frozen=slab,
        symmetry_broken=False,
        material_type="slab",
    )
    assert resolved.num_placements == 10
    assert resolved.bo.initial_random == 6
    assert resolved.bo.batch_size == 4


def test_commit_bo_memory_state_modes_and_disabled():
    from metalsurfer.workflow.saturation import _BoMemoryState, _commit_bo_memory_state

    mem1 = BOStepMemory(observed_X_rows=[{"x": 1.0}], observed_y=[-1.0])
    mem2 = BOStepMemory(observed_X_rows=[{"x": 2.0}], observed_y=[-2.0])

    # Transfer disabled: no-op.
    state_off = _BoMemoryState()
    cfg_off = AdsorptionConfig(bo=BOConfig(transfer=BOTransferConfig(enabled=False)))
    _commit_bo_memory_state(state_off, mem1, config=cfg_off)
    assert state_off.prior_step_memories == []
    assert state_off.prior_cumulative_memory is None

    # cumulative_refit: merges cumulative memory, does NOT append to prior_step_memories.
    state_cum = _BoMemoryState()
    cfg_cum = AdsorptionConfig(
        bo=BOConfig(transfer=BOTransferConfig(enabled=True, mode="cumulative_refit"))
    )
    _commit_bo_memory_state(state_cum, mem1, config=cfg_cum)
    assert state_cum.prior_step_memories == []
    assert state_cum.prior_cumulative_memory is not None
    assert state_cum.prior_cumulative_memory.observed_y == [-1.0]

    # weighted: retains None placeholder so step_ages advances across skipped steps.
    state_w = _BoMemoryState()
    cfg_w = AdsorptionConfig(
        bo=BOConfig(
            transfer=BOTransferConfig(
                enabled=True, mode="weighted", prior_step_window=3
            )
        )
    )
    _commit_bo_memory_state(state_w, mem1, config=cfg_w)
    _commit_bo_memory_state(state_w, None, config=cfg_w)
    _commit_bo_memory_state(state_w, mem2, config=cfg_w)
    assert state_w.prior_step_memories == [mem1, None, mem2]


def test_multi_mol_bo_budget_respects_funded_cap_and_initializes_all_molecule_counts(
    monkeypatch,
):
    """Omitted molecules must not inflate BO init/batch totals; molecule_counts covers all."""
    from metalsurfer.models import ReferenceEnergies

    slab = Substrate(make_slab(), material_type="slab")
    ref = ReferenceEnergies(
        slab_energy=-100.0,
        molecule_energies={"A": -10.0, "B": -10.0, "C": -10.0},
    )
    seen_bo: dict[str, tuple[int | None, int | None]] = {}

    def _fake_bo(_smi, mol, current_slab, *_a, config, **_kw):
        seen_bo[mol] = (config.bo.initial_random, config.bo.batch_size)
        return MoleculeScreenOutcome(
            results=[
                make_screening_result(
                    molecule=mol,
                    placement_id=0,
                    energy_adsorption=0.5,
                    atoms=current_slab.atoms.copy(),
                    slab_size=len(current_slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(placement_id=0),
                )
            ],
            bo_memory=BOStepMemory(observed_X_rows=[{"x": 0.0}], observed_y=[0.5]),
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B", "C", "missing"],
        smiles_list=["O", "O=C=O", "C", "N"],
        ref=ref,
        process_molecule_bayesian=_fake_bo,
        budget_fn=distribute_placement_budget,
    )
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            multi_molecule_saturation=True,
            num_placements=2,
            saturation_max_steps=1,
            saturation_discard_topology_rearrangements=False,
            bo=BOConfig(
                initial_random=6,
                batch_size=4,
                total_batches=1,
                transfer=BOTransferConfig(enabled=False),
            ),
        ),
        surface_type="multi_bo_cap",
        skip_existing=False,
        bo_enabled=True,
    )
    assert len(out) == 1
    assert len(seen_bo) == 2
    assert sum(v[0] for v in seen_bo.values() if v[0] is not None) == 6
    assert sum(v[1] for v in seen_bo.values() if v[1] is not None) == 4
    assert set(out[0].molecule_counts) == {"A", "B", "C", "missing"}


def test_saturation_clears_earlier_failure_summary_on_later_success(monkeypatch):
    """A molecule failing on step 1 then succeeding on step 2 clears its failure entry."""
    slab = Substrate(make_slab(), material_type="slab")
    ref = DummyReferenceEnergies(REF_A_B)
    calls = {"A": 0, "B": 0}

    def _fake_process(_smi, mol, current_slab, *_a, **_kw):
        calls[mol] += 1
        if mol == "A" and calls["A"] == 1:
            return MoleculeScreenOutcome(
                results=[],
                failure_summary=ConformerFailure(reason="transient step-1 fail"),
            )
        e_ads = -1.0 if calls[mol] == 1 else 0.5
        return _result_for_step(mol, current_slab, e_ads)

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["O", "O=C=O"],
        ref=ref,
        process_molecule=_fake_process,
    )
    failures: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_max_steps=2,
        ),
        surface_type="clear_failure_later",
        skip_existing=False,
        failure_summary_out=failures,
    )
    assert len(out) == 1
    assert "A" not in failures


def test_saturation_activity_and_multi_mol_joint_bo_preflight(monkeypatch):
    from metalsurfer.workflow.shared import resolve_saturation_activities

    for bad_act in (np.bool_(True), True, None, float("nan")):
        with pytest.raises(ValueError, match="saturation_activities"):
            resolve_saturation_activities(["water"], [bad_act])

    called = False

    def _boom(*_a, **_k):
        nonlocal called
        called = True
        raise AssertionError("bootstrap should not run")

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._bootstrap_screening_run", _boom
    )
    slab = Substrate(make_slab(), material_type="slab")
    cfg = AdsorptionConfig(
        multi_molecule_saturation=True,
        saturation_molecules_per_step=2,
        bo=BOConfig(initial_random=2, batch_size=2, total_batches=1),
    )
    with pytest.raises(ValueError, match="single-species only"):
        run_saturation_screening(
            slab,
            [("O", "water"), ("[H][H]", "h2")],
            cfg,
            bo_enabled=True,
            skip_existing=False,
        )
    assert called is False


def test_joint_topology_check_validates_per_unit_when_rearrange_disabled():
    """Per-unit check_decomposition still runs when discard_rearrangements=False."""
    from metalsurfer.workflow.saturation import _joint_topology_check

    slab = make_slab(nx=3, ny=3, n_layers=2)
    check = _joint_topology_check(
        base_slab=slab,
        reference_unit_smiles=[],
        smiles_by_molecule={"water": "O"},
        config=AdsorptionConfig(
            skip_topology_check=False,
            saturation_discard_topology_rearrangements=False,
        ),
        material_type="slab",
    )
    assert check is not None
    # Two waters, second dissociated (H pulled 5 Å away) -> must fail unit 1.
    w1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5, x_shift=1.0)
    w2 = make_water()
    w2_pos = w2.get_positions()
    w2_pos[2] += np.array([5.0, 0.0, 0.0])
    w2.set_positions(w2_pos)
    combined = place_molecule_on_slab(w1, w2, z_offset=2.5, x_shift=4.0)
    n0 = len(slab)
    ok, reason = check(combined, ["water", "water"], [(n0, n0 + 3), (n0 + 3, n0 + 6)])
    assert not ok
    assert "unit 1" in reason


def test_bare_slab_unfrozen_top_layer_emits_no_permanent_covered_warning(caplog):
    """Standard bare slab with unfrozen top layer must not warn about covered slab."""
    from metalsurfer.surface_prep import apply_surface_constraints
    from metalsurfer.workflow.saturation import resolve_saturation_slab_refs

    bare = apply_surface_constraints(
        make_slab(nx=2, ny=2, n_layers=3), relax_top_layer=True, material_type="slab"
    )
    with caplog.at_level("WARNING", logger="metalsurfer.workflow.saturation"):
        resolve_saturation_slab_refs(bare, None)
    assert not any("permanent covered slab" in r.message for r in caplog.records)
