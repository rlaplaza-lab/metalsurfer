"""Tests for sequential saturation feature."""

import logging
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
    save_saturation_results,
    setup_directories,
)
from metalsurfer.models import (
    BOStepMemory,
    BOTransferInfo,
    MultiMolSaturationRunResult,
    MultiMolSaturationStepResult,
    ReferenceEnergies,
    SaturationRunResult,
    SaturationStepResult,
    _saturation_step_eads_xyz_name,
    saturation_molecule_label,
)
from metalsurfer.placement import (
    distribute_placement_budget,
    get_unified_sites,
)
from metalsurfer.placement.generators import estimate_placement_spec_capacity
from metalsurfer.reporting import (
    BOPlacementFailure,
    ConformerFailure,
    ReferenceFailure,
)
from metalsurfer.surface_prep import (
    Substrate,
    prepare_substrate,
)
from metalsurfer.surface_prep._surfaces import _auto_resize_substrate_for_molecule
from metalsurfer.workflow import run_saturation_screening
from metalsurfer.workflow.joint_tuplet import (
    JointTupletScreenOutcome,
    _build_joint_topology_check,
)
from metalsurfer.workflow.saturation import (
    _reference_smiles_units_multi_molecule,
    _slab_after_saturation_step,
)
from metalsurfer.workflow.shared import (
    MoleculeScreenOutcome,
    ScreeningRunBootstrap,
    _adsorbate_unit_count_ok,
    _filter_adsorbate_unit_count,
    _normalize_molecules_input,
    adsorption_ranking_energy,
    resolve_saturation_activities,
    tuplet_ranking_energy,
)

from .conftest import (
    DummyReferenceEnergies,
    assert_energy_identity,
    assert_paths_exist,
    make_h2,
    make_screening_result,
    make_slab,
    make_slab_with_two_waters,
    make_substrate,
    make_water,
    place_molecule_on_slab,
)
from .factories import (
    make_multi_mol_saturation_run,
    make_saturation_run,
)
from .mlip_marks import gpu_mlip_test

REF_WATER_CO2 = {"water": -5.0, "CO2": -10.0}
REF_A_B = {"A": -5.0, "B": -5.0}
REF_CONSTANT = -1.0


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


def _sat_entry(
    molecule: str,
    atoms: Atoms,
    slab_size: int,
    e_ads: float,
    placement_id: int = 0,
    *,
    distance: float = 2.5,
    **extra,
):
    return make_screening_result(
        molecule=molecule,
        placement_id=placement_id,
        energy_adsorption=e_ads,
        atoms=atoms.copy(),
        slab_size=slab_size,
        distance=distance,
        **extra,
    )


def _result_for_step(
    molecule: str,
    current_slab: Substrate,
    e_ads: float,
    placement_id: int = 0,
    *,
    atoms: Atoms | None = None,
    slab_size: int | None = None,
):
    return MoleculeScreenOutcome(
        results=[
            _sat_entry(
                molecule,
                atoms if atoms is not None else current_slab.atoms,
                len(current_slab.atoms) if slab_size is None else slab_size,
                e_ads,
                placement_id,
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
    ref: DummyReferenceEnergies | ReferenceEnergies,
    molecule: str | None = None,
    smiles: str | None = None,
    molecules: list[str] | None = None,
    smiles_list: list[str] | None = None,
    process_molecule: Callable[..., list] | None = None,
    process_molecule_bayesian: Callable[..., list] | None = None,
    slab_energy: float | None = None,
    budget_fn: Callable[[dict[str, float], int], dict[str, int]] | None = None,
    patch_normalize: bool = True,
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

    if patch_normalize:

        def _fake_normalize(*_a, all_names_out=None, **_kw):
            if all_names_out is not None:
                all_names_out.extend(name for _, name in pairs)
            return pairs, "ok", "<inline-molecules>"

        monkeypatch.setattr(
            "metalsurfer.workflow.saturation._normalize_molecules_input",
            _fake_normalize,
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
        "metalsurfer.workflow.shared.create_conformers_from_smiles",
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


def _make_recording_bo_fn(
    seen_bo: dict[str, tuple[int | None, int | None]],
):
    def _fake_bo(_smi, mol, current_slab, *_a, config, **_kw):
        seen_bo[mol] = (config.bo.initial_random, config.bo.batch_size)
        return MoleculeScreenOutcome(
            results=[_sat_entry(mol, current_slab.atoms, len(current_slab.atoms), 0.5)],
            bo_memory=BOStepMemory(observed_X_rows=[{"x": 0.0}], observed_y=[0.5]),
            transfer_info=BOTransferInfo(),
        )

    return _fake_bo


# ---------------------------------------------------------------------------
# _normalize_molecules_input saturation skip handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "smiles_csv",
        "summary_file",
        "summary_data",
        "skip_existing",
        "is_saturation",
        "expected_mols",
        "expected_smiles",
        "expected_status",
    ),
    [
        pytest.param(
            "O,water\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"molecule": ["water"], "n_molecules_at_saturation": [3]},
            True,
            True,
            ["ethanol"],
            ["CCO"],
            "ok",
            id="singular_column_skips_completed",
        ),
        pytest.param(
            "O,water_CO2\nO,water\nC,CO2\nO,Water_CO2\nO,water_CO2_extra\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"molecules": ["water_CO2"]},
            True,
            True,
            ["water", "CO2", "Water_CO2", "water_CO2_extra", "ethanol"],
            ["O", "C", "O", "O", "CCO"],
            "ok",
            id="plural_opaque_label",
        ),
        pytest.param(
            "O,water_CO2\nO,water\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"molecules": ["water_CO2"], "molecule": ["water"]},
            True,
            True,
            ["ethanol"],
            ["CCO"],
            "ok",
            id="unions_key_columns",
        ),
        pytest.param(
            "O,water\nCCO,ethanol\n",
            "adsorption_energies_detailed.csv",
            {"molecules": ["water"]},
            True,
            False,
            ["water", "ethanol"],
            ["O", "CCO"],
            "ok",
            id="binding_ignores_plural_column",
        ),
        pytest.param(
            "O,water\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"other": ["water"]},
            True,
            True,
            ["water", "ethanol"],
            ["O", "CCO"],
            "ok",
            id="unknown_schema_fails_open",
        ),
        pytest.param(
            "",
            "saturation_summary.csv",
            {"molecules": ["water"]},
            True,
            True,
            [],
            [],
            "empty_file",
            id="empty_input_returns_empty_file",
        ),
        pytest.param(
            "O,water\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"molecules": ["water", "ethanol"]},
            True,
            True,
            [],
            [],
            "all_skipped",
            id="all_skipped",
        ),
        pytest.param(
            "O,water\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"molecules": ["methanol"]},
            True,
            True,
            ["water", "ethanol"],
            ["O", "CCO"],
            "ok",
            id="no_matches_keeps_order",
        ),
        pytest.param(
            "O,water\nCCO,ethanol\n",
            "saturation_summary.csv",
            {"molecules": ["water"]},
            False,
            True,
            ["water", "ethanol"],
            ["O", "CCO"],
            "ok",
            id="skip_existing_disabled_ignores_summary",
        ),
    ],
)
def test_normalize_molecules_input_saturation_skip_cases(
    workdir,
    smiles_csv,
    summary_file,
    summary_data,
    skip_existing,
    is_saturation,
    expected_mols,
    expected_smiles,
    expected_status,
):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text(smiles_csv)
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    pd.DataFrame(summary_data).to_csv(results_dir / summary_file, index=False)

    pairs, status, _ = _normalize_molecules_input(
        str(csv_path),
        skip_existing=skip_existing,
        is_saturation=is_saturation,
        surface_type="manual",
    )

    assert [name for _, name in pairs] == expected_mols
    assert [smi for smi, _ in pairs] == expected_smiles
    assert status == expected_status


@pytest.mark.parametrize(
    "break_summary",
    ["truncated", "directory", "invalid_utf8"],
)
def test_normalize_molecules_input_broken_saturation_summary_raises(
    workdir, break_summary
):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,water\nCCO,ethanol\n")
    results_dir = workdir / "results_manual"
    results_dir.mkdir(exist_ok=True)
    summary = results_dir / "saturation_summary.csv"
    if break_summary == "truncated":
        summary.write_text('a,b\n"unterminated,water\n')
    elif break_summary == "invalid_utf8":
        summary.write_bytes(b"\xff\xfe\x00\x00")
    else:
        summary.mkdir()

    with pytest.raises(OSError, match="unreadable"):
        _normalize_molecules_input(
            str(csv_path),
            skip_existing=True,
            is_saturation=True,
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


def test_save_saturation_results_writes_csv_and_xyz(workdir):
    """save_saturation_results writes saturation_summary, details, and XYZ."""
    slab = make_slab()
    combined = place_molecule_on_slab(slab, make_water())
    best = _sat_entry("water", combined, len(slab), -1.0, 0, distance=2.5)
    other = _sat_entry("water", combined, len(slab), -0.5, 1, distance=2.6)
    sr = make_saturation_run(
        molecule="water",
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


def test_save_saturation_results_vasp_and_all_placements_flags(workdir):
    """VASP bundles write only when enabled; saturation_save_all_placements=False omits placements."""
    sr = make_saturation_run(molecule="water", energy_adsorption=-1.0)
    save_saturation_results(
        [sr],
        surface_type="saturation_vasp_test",
        config=AdsorptionConfig(write_vasp_inputs=True),
        material_type="slab",
    )
    assert_paths_exist(
        workdir / "results_saturation_vasp_test",
        [
            "vasp_inputs/water_saturation/step_001/POSCAR",
            "vasp_inputs/water_saturation/step_001_placements/conformer_000/POSCAR",
        ],
    )

    setup_directories(["saturation_no_placements"])
    save_saturation_results(
        [sr],
        surface_type="saturation_no_placements",
        config=AdsorptionConfig(saturation_save_all_placements=False),
        material_type="slab",
    )
    no_place_dir = workdir / "results_saturation_no_placements"
    assert not (no_place_dir / "saturation_placements_detailed.csv").exists()
    assert not (
        no_place_dir / "xyz_structures/water_saturation/step_001_placements"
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
    resized, was_resized = _auto_resize_substrate_for_molecule(
        slab, [h2], min_separation=min_sep
    )
    assert was_resized, (
        "Slab must be resized for this test; check auto_resize_substrate_for_molecule logic"
    )
    sites_original = get_unified_sites(slab.atoms, material_type="slab")
    sites_resized = get_unified_sites(resized.atoms, material_type="slab")
    assert len(sites_resized) > len(sites_original), (
        "Resized slab should have more adsorption sites than original"
    )


# ---------------------------------------------------------------------------
# run_saturation_screening (real GPU integration test)
# ---------------------------------------------------------------------------


def test_slab_after_saturation_step_restores_material_pbc():
    """Calculator-time [T,T,T] PBC must not leak into the next saturation step."""
    slab = make_slab()
    combined = slab.copy()
    combined.set_pbc([True, True, True])
    combined.info["converged"] = False

    restored = _slab_after_saturation_step(combined, "slab")

    assert list(restored.atoms.get_pbc()) == [True, True, False]
    assert restored.material_type == "slab"
    assert "converged" not in restored.atoms.info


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

    smiles_path = workdir / "smiles.csv"
    smiles_path.write_text("[H][H],H2\n")
    results = run_saturation_screening(
        slab,
        molecules=str(smiles_path),
        config=config,
        surface_type="test_saturation",
        skip_existing=False,
    )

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
    from .conftest import E_ADS_MLIP_TOL, assert_energy_identity

    expected_slab_e: float | None = None
    expected_mol_e: float | None = None
    for step in sr.steps:
        e = step.best_result.energy_adsorption
        assert np.isfinite(e)
        assert -4.0 <= e <= 2.0, f"E_ads {e:.3f} eV out of reasonable range"
        assert_energy_identity(
            step.best_result,
            tol=E_ADS_MLIP_TOL,
            expected_slab=expected_slab_e,
            expected_adsorbate=expected_mol_e,
        )
        expected_mol_e = step.best_result.energy_adsorbate
        if step.n_added > 0:
            expected_slab_e = step.best_result.energy_adslab
        assert len(step.best_result.atoms) == len(slab.atoms) + 2 * (
            step.n_molecules_on_slab + 1
        )


def test_run_saturation_screening_marks_step2_plus_symmetry_broken(monkeypatch):
    """Step 1 keeps bare-slab symmetry; covered steps 2+ skip orbit reduction without spglib."""
    slab = Substrate(make_slab(), material_type="slab")
    config = _mock_saturation_config()

    symmetry_flags: list[bool] = []
    from metalsurfer.symmetry import SymmetryAnalyzer

    real_ensure_dataset = SymmetryAnalyzer._ensure_dataset
    covered_spglib_calls = 0

    def _guarded_ensure_dataset(self):
        nonlocal covered_spglib_calls
        if symmetry_flags:
            covered_spglib_calls += 1
        return real_ensure_dataset(self)

    monkeypatch.setattr(SymmetryAnalyzer, "_ensure_dataset", _guarded_ensure_dataset)

    def _fake_process_molecule(
        _smi,
        mol,
        current_slab,
        *_args,
        symmetry_broken=False,
        **_kwargs,
    ):
        symmetry_flags.append(bool(symmetry_broken))
        e_ads = -0.3 if len(symmetry_flags) == 1 else 0.2
        return _result_for_step(mol, current_slab, e_ads)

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
        surface_type="symmetry_step2",
        skip_existing=False,
    )

    assert len(out) == 1
    assert len(out[0].steps) == 2
    assert symmetry_flags == [False, True]
    assert covered_spglib_calls == 0


# ---------------------------------------------------------------------------
# Multi-molecule saturation: budget distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("complexities", "total", "expected"),
    [
        ({"A": 100.0, "B": 400.0}, 250, {"A": 51, "B": 199}),
        ({"low": 1.0, "mid": 10.0, "high": 100.0}, 2, {"high": 1, "mid": 1}),
        ({"a": 5.0, "b": 50.0, "c": 1.0}, 1, {"b": 1}),
        ({"H2": 50.0}, 100, {"H2": 100}),
    ],
    ids=["proportional", "below_n_two", "below_n_one", "single_mol"],
)
def test_distribute_placement_budget_exact(complexities, total, expected):
    assert distribute_placement_budget(complexities, total_budget=total) == expected


@pytest.mark.parametrize(
    ("complexities", "total"),
    [
        ({"X": 1.0, "Y": 3.0, "Z": 2.0}, 10),
        ({"X": 1.0, "Y": 3.0, "Z": 2.0}, 11),
        ({"X": 1.0, "Y": 3.0, "Z": 2.0}, 13),
        ({"X": 1.0, "Y": 3.0, "Z": 2.0}, 250),
        ({"tiny": 1.0, "huge": 10000.0}, 5),
        ({"A": 1000.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0}, 5),
        ({f"m{i}": (1000.0 if i == 0 else 1.0) for i in range(4)}, 4),
        ({"A": 100.0, "B": 100.0}, 10),
    ],
)
def test_distribute_placement_budget_invariants(complexities, total):
    budgets = distribute_placement_budget(complexities, total_budget=total)
    assert sum(budgets.values()) == total
    assert all(v >= 1 for v in budgets.values())
    if len(set(complexities.values())) == 1:
        assert max(budgets.values()) - min(budgets.values()) <= 1


# ---------------------------------------------------------------------------
# Multi-molecule saturation: estimate_placement_spec_capacity
# ---------------------------------------------------------------------------


def test_estimate_placement_spec_capacity_scales_with_conformers():
    """Capacity is >= 1 for valid molecules and scales linearly with conformer count."""
    slab = make_slab()
    config = AdsorptionConfig(num_conformers=3, num_placements=50)
    linear = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]])
    assert (
        estimate_placement_spec_capacity(
            [linear], slab, config, smiles="[C-]#[O+]", material_type="slab"
        )
        >= 1.0
    )

    mol = make_h2()
    score_one = estimate_placement_spec_capacity(
        [mol], slab, config, smiles="[H][H]", material_type="slab"
    )
    score_three = estimate_placement_spec_capacity(
        [mol, mol, mol], slab, config, smiles="[H][H]", material_type="slab"
    )
    assert score_one >= 1.0
    assert score_three == pytest.approx(3.0 * score_one)


# ---------------------------------------------------------------------------
# Multi-molecule saturation: loop logic (mocked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "molecules",
        "smiles_list",
        "schedules",
        "max_steps",
        "expected_steps",
        "expected_first_winner",
        "expected_counts",
        "expect_unbound_end",
    ),
    [
        pytest.param(
            ["water", "CO2"],
            ["O", "O=C=O"],
            {"water": [-0.5, 0.1], "CO2": [-1.2, 0.1]},
            None,
            2,
            "CO2",
            {"water": 0, "CO2": 1},
            True,
            id="picks_best_winner",
        ),
        pytest.param(
            ["A", "B"],
            ["smiles_a", "smiles_b"],
            {"A": [0.5], "B": [0.5]},
            None,
            1,
            "A",
            {"A": 0, "B": 0},
            True,
            id="terminates_on_positive_eads",
        ),
        pytest.param(
            ["A", "B"],
            ["sa", "sb"],
            {"A": [-0.8, -0.3], "B": [-0.5, -0.7]},
            2,
            2,
            "A",
            {"A": 1, "B": 1},
            False,
            id="counts_bound_steps",
        ),
        pytest.param(
            ["A", "B"],
            ["sa", "sb"],
            {"A": [-0.8, 0.2], "B": [-0.5, 0.1]},
            3,
            2,
            "A",
            {"A": 1, "B": 0},
            True,
            id="omits_unbound_terminal_winner",
        ),
    ],
)
def test_multi_mol_saturation_loop_cases(
    monkeypatch,
    molecules,
    smiles_list,
    schedules,
    max_steps,
    expected_steps,
    expected_first_winner,
    expected_counts,
    expect_unbound_end,
):
    """Multi-mol saturation picks best winner, counts commits, and stops on E_ads >= 0."""
    slab = make_substrate()
    cfg_kw: dict = {"multi_molecule_saturation": True}
    if max_steps is not None:
        cfg_kw["saturation_max_steps"] = max_steps
    _patch_saturation_mocks(
        monkeypatch,
        molecules=molecules,
        smiles_list=smiles_list,
        ref=DummyReferenceEnergies({m: -5.0 for m in molecules}),
        process_molecule=_make_schedule_process(schedules),
    )
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(**cfg_kw),
        surface_type="multi_mol_cases",
        skip_existing=False,
    )
    assert len(out) == 1
    result = out[0]
    assert isinstance(result, MultiMolSaturationRunResult)
    assert len(result.steps) == expected_steps
    step0 = result.steps[0]
    assert isinstance(step0, MultiMolSaturationStepResult)
    assert step0.step == 1
    assert step0.winning_molecule == expected_first_winner
    assert set(step0.per_molecule_results) == set(molecules)
    assert set(step0.per_molecule_budgets) == set(molecules)
    assert result.molecule_counts == expected_counts
    assert sum(result.molecule_counts.values()) == result.n_molecules_at_saturation
    if expect_unbound_end:
        assert result.steps[-1].best_result.energy_adsorption >= 0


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


@pytest.mark.parametrize(
    ("missing_kind", "expected_cls"),
    [("reference", ReferenceFailure), ("conformers", ConformerFailure)],
)
def test_missing_reference_or_conformers_recorded(
    monkeypatch, missing_kind, expected_cls
):
    slab = make_substrate()
    ref = DummyReferenceEnergies({"water": -1.0})
    if missing_kind == "reference":
        ref.get_molecule_energy = lambda _mol: None
    _patch_saturation_mocks(
        monkeypatch,
        ref=ref,
        molecule="water",
        smiles="O",
        process_molecule=lambda *_a, **_k: pytest.fail("screen should not run"),
    )
    if missing_kind == "conformers":
        monkeypatch.setattr(
            "metalsurfer.workflow.shared.create_conformers_from_smiles",
            lambda *_a, **_k: None,
        )
    summaries: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(),
        surface_type=f"missing_{missing_kind}",
        skip_existing=False,
        failure_summary_out=summaries,
    )
    assert out == []
    assert isinstance(summaries["water"], expected_cls)
    if missing_kind == "reference":
        assert "water" in summaries["water"].reason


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


def test_resolve_saturation_omega_shifts_linear():
    from metalsurfer.workflow.shared import resolve_saturation_omega_shifts

    names = ["A", "B"]
    assert resolve_saturation_omega_shifts(names, 0.1) == {"A": 0.1, "B": 0.1}
    assert resolve_saturation_omega_shifts(names, (0.1, 0.0)) == {"A": 0.1, "B": 0.0}
    with pytest.raises(ValueError, match="saturation_omega_shift length"):
        resolve_saturation_omega_shifts(names, (0.1,))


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


def _run_mocked_multi(
    monkeypatch: pytest.MonkeyPatch,
    *,
    molecules: list[str],
    smiles_list: list[str],
    schedules: dict[str, list[float]],
    surface_type: str,
    **cfg_kwargs,
):
    slab = make_substrate()
    _patch_saturation_mocks(
        monkeypatch,
        molecules=molecules,
        smiles_list=smiles_list,
        ref=DummyReferenceEnergies({m: -5.0 for m in molecules}),
        process_molecule=_make_schedule_process(schedules),
    )
    return run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(multi_molecule_saturation=True, **cfg_kwargs),
        surface_type=surface_type,
        skip_existing=False,
    )


def test_multi_mol_pressure_activity_and_omega_shift(monkeypatch):
    """High p binds endothermic E_ads; tiny a unbinds exothermic E_ads; omega_shift shifts threshold."""
    out_p = _run_mocked_multi(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        schedules={"water": [0.05], "CO2": [0.02]},
        surface_type="multi_mol_pressure_bind",
        saturation_pressure=100.0,
        saturation_max_steps=1,
    )
    assert out_p[0].steps[0].winning_molecule == "CO2"
    assert out_p[0].n_molecules_at_saturation == 1

    out_a = _run_mocked_multi(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["sa", "sb"],
        schedules={"A": [-0.05], "B": [-0.04]},
        surface_type="multi_mol_tiny_activity",
        saturation_activities=(1.0e-10, 1.0e-10),
    )
    assert out_a[0].steps[0].n_added == 0 and out_a[0].n_molecules_at_saturation == 0

    with pytest.raises(ValueError, match="saturation_activities length"):
        _run_mocked_multi(
            monkeypatch,
            molecules=["water", "CO2"],
            smiles_list=["O", "O=C=O"],
            schedules={"water": [-0.5], "CO2": [-0.6]},
            surface_type="multi_mol_activity_len",
            saturation_activities=(1.0,),
        )

    unbound = _run_mocked_multi(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        schedules={"water": [0.05], "CO2": [0.08]},
        surface_type="omega_shift_unbound",
        saturation_max_steps=1,
    )
    assert unbound[0].steps[0].n_added == 0

    bound = _run_mocked_multi(
        monkeypatch,
        molecules=["water", "CO2"],
        smiles_list=["O", "O=C=O"],
        schedules={"water": [0.05], "CO2": [0.08]},
        surface_type="omega_shift_bound",
        saturation_omega_shift=0.1,
        saturation_max_steps=1,
    )
    assert (
        bound[0].steps[0].n_added == 1 and bound[0].steps[0].winning_molecule == "water"
    )


def test_multi_mol_saturation_single_molecule_uses_standard_loop(monkeypatch, caplog):
    """With one molecule, multi_molecule_saturation routes to the single-molecule loop."""
    slab = make_substrate()
    config = _mock_saturation_config(multi_molecule_saturation=True)

    ref = DummyReferenceEnergies({"water": -5.0})

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=ref,
        process_molecule=_make_schedule_process({"water": [-0.5, 0.1]}),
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
                _sat_entry(
                    mol, current_slab.atoms, len(current_slab.atoms), e_ads, step_idx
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

    smiles_path = workdir / "smiles.csv"
    smiles_path.write_text("[H][H],H2\n[C-]#[O+],CO\n")
    results = run_saturation_screening(
        slab,
        molecules=str(smiles_path),
        config=config,
        surface_type="test_multi_mol_bo_gpu",
        skip_existing=False,
        bo_enabled=True,
    )

    assert len(results) == 1
    result = results[0]

    assert isinstance(result, MultiMolSaturationRunResult)
    if not result.steps:
        pytest.fail(
            "Multi-molecule BO saturation produced zero steps; expected at least "
            "one competitive placement attempt"
        )
    from .conftest import E_ADS_MLIP_TOL, assert_energy_identity

    step0 = result.steps[0]
    # Keys match molecules that got conformers and entered the competitive loop.
    assert set(step0.per_molecule_results) == set(step0.transfer_by_molecule)
    survivors = [r for v in step0.per_molecule_results.values() for r in v]
    assert survivors, (
        "Expected at least one competitive adsorbate with valid placements; "
        f"got counts: { {k: len(v) for k, v in step0.per_molecule_results.items()} }"
    )
    step0_slab_e = step0.best_result.energy_slab
    mol_ref_by_name: dict[str, float] = {}
    for r in survivors:
        assert np.isfinite(r.energy_adsorption)
        assert -6.0 <= r.energy_adsorption <= 3.0
        mol_ref_by_name.setdefault(r.molecule, r.energy_adsorbate)
        assert_energy_identity(
            r,
            tol=E_ADS_MLIP_TOL,
            expected_slab=step0_slab_e,
            expected_adsorbate=mol_ref_by_name[r.molecule],
        )
    assert np.isfinite(step0.best_result.energy_adsorption)
    assert_energy_identity(
        step0.best_result,
        tol=E_ADS_MLIP_TOL,
        expected_slab=step0_slab_e,
        expected_adsorbate=mol_ref_by_name[step0.best_result.molecule],
    )


# ---------------------------------------------------------------------------
# Multi-molecule saturation: I/O
# ---------------------------------------------------------------------------


def test_save_multi_mol_saturation_results_writes_csv(workdir):
    """save_saturation_results writes multi-molecule summary, details, and XYZ."""
    slab = make_slab()
    mol_a_atoms = place_molecule_on_slab(slab, make_water())
    best_a = _sat_entry("water", mol_a_atoms, len(slab), -0.8, 0)
    second_water = _sat_entry("water", mol_a_atoms, len(slab), -0.4, 1, distance=2.6)
    mol_b_atoms = place_molecule_on_slab(slab, make_water())
    best_co2 = _sat_entry("CO2", mol_b_atoms, len(slab), -0.3, 0)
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
    save_saturation_results(
        [result],
        surface_type="multi_mol_io_test",
        config=AdsorptionConfig(),
        material_type="slab",
        write_settings=True,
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
    other_best = _sat_entry("ethanol", other_atoms, len(slab), -0.5, 0)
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
    save_saturation_results(
        [other],
        surface_type="multi_mol_io_test",
        config=AdsorptionConfig(),
        material_type="slab",
        write_settings=True,
    )
    summary_after = pd.read_csv(summary_path)
    labels = set(summary_after["molecules"].astype(str))
    assert mol_label in labels
    assert saturation_molecule_label(["ethanol", "methanol"]) in labels
    assert len(summary_after) == 2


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


@pytest.mark.parametrize(
    ("separated", "trim_last", "expect_ok", "reason_substr"),
    [
        (True, False, True, ""),
        (True, True, True, ""),
        (False, False, False, "expected 2 adsorbate units"),
    ],
    ids=["separated_valid", "connectivity_only_trimmed_h", "coupled_rejected"],
)
def test_saturation_topology_guard_cases(
    separated, trim_last, expect_ok, reason_substr
):
    slab, _first, combined = make_slab_with_two_waters(separated=separated)
    if trim_last:
        combined = combined[:-1]
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)
    ok, reason = _adsorbate_unit_count_ok(
        combined,
        base_slab_len=len(slab),
        expected_units=2,
        config=config,
        material_type="slab",
    )
    assert ok is expect_ok
    if reason_substr:
        assert reason_substr in reason
    else:
        assert reason == ""


@pytest.mark.parametrize(
    ("discard", "expected_len", "expected_best_pid"),
    [(True, 1, 1), (False, 2, 0)],
    ids=["discard_rearranged", "preserve_rearranged"],
)
def test_filter_saturation_topology_guard_toggle(
    discard, expected_len, expected_best_pid
):
    slab, _, separated = make_slab_with_two_waters(separated=True)
    _, _, coupled = make_slab_with_two_waters(separated=False)
    config = AdsorptionConfig(
        connectivity_multiplier=1.3,
        saturation_max_steps=2,
        saturation_discard_topology_rearrangements=discard,
    )
    bad = _sat_entry("water", coupled, len(slab), -2.0, 0)
    good = _sat_entry("water", separated, len(slab), -1.0, 1)
    filtered = (
        _filter_adsorbate_unit_count(
            [bad, good],
            base_slab_len=len(slab),
            expected_units=2,
            config=config,
            material_type="slab",
        )
        if discard
        else [bad, good]
    )
    assert len(filtered) == expected_len
    assert min(filtered, key=lambda r: r.energy_adsorption).placement_id == (
        expected_best_pid
    )


def _apply_process_unit_count_filter(
    results: list, *, kwargs: dict, config: AdsorptionConfig
) -> MoleculeScreenOutcome:
    expected_units = kwargs.get("expected_adsorbate_units")
    perm_len = kwargs.get("permanent_slab_len")
    if expected_units is not None and perm_len is not None:
        results = _filter_adsorbate_unit_count(
            results,
            base_slab_len=perm_len,
            expected_units=expected_units,
            config=config,
            material_type="slab",
        )
    return MoleculeScreenOutcome(results=results)


def test_saturation_step2_selects_intact_not_rearranged(monkeypatch):
    """Step-2 forwards unit-count topology guard kwargs and selects intact candidates."""
    slab = make_substrate()
    bare, slab_plus_one, _ = make_slab_with_two_waters(separated=True)
    _, _, coupled = make_slab_with_two_waters(separated=False)
    _, _, separated = make_slab_with_two_waters(separated=True)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)

    call_count = [0]
    seen_expected: list[int | None] = []

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **kwargs):
        call_count[0] += 1
        seen_expected.append(kwargs.get("expected_adsorbate_units"))
        if call_count[0] == 1:
            return _result_for_step(
                mol, current_slab, -0.5, atoms=slab_plus_one, slab_size=len(bare)
            )
        return _apply_process_unit_count_filter(
            [
                _sat_entry(mol, coupled, len(slab.atoms), -2.0, 0),
                _sat_entry(mol, separated, len(slab.atoms), -1.0, 1),
            ],
            kwargs=kwargs,
            config=config,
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

    assert seen_expected == [1, 2]
    assert len(out) == 1
    assert np.allclose(
        out[0].steps[1].best_result.atoms.get_positions(),
        separated.get_positions(),
    )


def test_multi_mol_saturation_topology_guard_step2(monkeypatch):
    """Multi-molecule step-2 ranking uses topology-valid candidates only."""
    slab = make_substrate()
    bare, slab_plus_one, separated = make_slab_with_two_waters(separated=True)
    _, _, coupled = make_slab_with_two_waters(separated=False)
    config = AdsorptionConfig(
        multi_molecule_saturation=True,
        connectivity_multiplier=1.3,
        num_placements=100,
        saturation_max_steps=2,
    )

    step_idx = [0]

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **kwargs):
        step_idx[0] += 1
        if step_idx[0] <= 2:
            if step_idx[0] == 1 and mol == "water":
                return _result_for_step(
                    mol, current_slab, -0.4, atoms=slab_plus_one, slab_size=len(bare)
                )
            return _result_for_step(mol, current_slab, -0.4)
        if mol == "water":
            return _apply_process_unit_count_filter(
                [
                    _sat_entry(mol, coupled, len(slab.atoms), -2.0, 0),
                    _sat_entry(mol, separated, len(slab.atoms), -1.0, 1),
                ],
                kwargs=kwargs,
                config=config,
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
    assert len(result.steps) == 2
    step2 = result.steps[1]
    assert step2.winning_molecule == "water"
    assert step2.best_result.placement_id == 1


@pytest.mark.parametrize(
    ("active_molecules", "active_smiles", "molecule_counts", "placing", "expected"),
    [
        (
            ["water", "CO2"],
            {"water": "O", "CO2": "O=C=O"},
            {"water": 2, "CO2": 1},
            "CO2",
            ["O", "O", "O=C=O", "O=C=O"],
        ),
        (
            ["water", "CO2"],
            {"water": "O", "CO2": "O=C=O"},
            {"water": 0, "CO2": 0},
            "water",
            ["O"],
        ),
        (
            ["water", "CO2"],
            {"water": "O", "CO2": "O=C=O"},
            {"water": 2, "CO2": 0},
            "water",
            ["O", "O", "O"],
        ),
        (
            ["water", "CO2"],
            {"water": "O", "CO2": "O=C=O"},
            {"water": 0, "CO2": 2},
            "CO2",
            ["O=C=O", "O=C=O", "O=C=O"],
        ),
        (
            ["A", "B"],
            {"A": "OA", "B": "OB"},
            {"A": 2, "B": 1},
            "B",
            ["OA", "OA", "OB", "OB"],
        ),
    ],
)
def test_reference_smiles_units_multi_molecule(
    active_molecules, active_smiles, molecule_counts, placing, expected
):
    """Reference unit SMILES include committed molecules plus the unit being placed."""
    units = _reference_smiles_units_multi_molecule(
        active_molecules,
        active_smiles,
        molecule_counts=molecule_counts,
        placing_molecule=placing,
    )
    assert units == expected


def test_saturation_topology_guard_all_filtered_stops(monkeypatch, caplog):
    """If every candidate rearranges, saturation stops without advancing."""
    slab = make_substrate()
    bare, slab_plus_one, _ = make_slab_with_two_waters(separated=True)
    _, _, coupled = make_slab_with_two_waters(separated=False)
    config = AdsorptionConfig(connectivity_multiplier=1.3, saturation_max_steps=2)

    call_count = [0]

    def _fake_process_molecule(_smi, mol, current_slab, *_args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return _result_for_step(
                mol, current_slab, -0.5, atoms=slab_plus_one, slab_size=len(bare)
            )
        return _apply_process_unit_count_filter(
            [_sat_entry(mol, coupled, len(slab.atoms), -2.0, 0)],
            kwargs=kwargs,
            config=config,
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
        "metalsurfer.workflow.saturation.resolve_workload_from_geometry",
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
    z_offsets: list[float] | None = None,
):
    """Build one relaxed joint config (``members``: molecule, pid, x_shift)."""
    from metalsurfer.workflow.composite import _per_unit_surface_distances

    atoms = slab.copy()
    unit_sizes: list[int] = []
    for idx, (_mol, _pid, x_shift) in enumerate(members):
        z_off = 3.0 if z_offsets is None else z_offsets[idx]
        water = make_water()
        placed = place_molecule_on_slab(slab, water, x_shift=x_shift, z_offset=z_off)
        unit_sizes.append(len(water))
        if len(atoms) == len(slab):
            atoms = placed
        else:
            atoms += placed[len(slab) :]
    n = len(members)
    e_mol_sum = e_mol_ref * n
    e_adslab = energy_slab + e_mol_sum + e_ads_per_mol * n
    dists = _per_unit_surface_distances(
        atoms,
        n_substrate=len(slab),
        unit_sizes=unit_sizes,
        material_type="slab",
    )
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
            distance=dist,
        )
        for (mol, pid, _x), dist in zip(members, dists, strict=True)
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

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation.screen_joint_tuplet_multi", _fake
    )


def _run_mocked_tuplet(
    monkeypatch: pytest.MonkeyPatch,
    slab: Atoms,
    *,
    valid_configs: list[list],
    surface_type: str,
    multi: bool = True,
    slots_by_molecule: dict[str, int] | None = None,
    **cfg_kwargs,
):
    if multi:
        _patch_saturation_mocks(
            monkeypatch,
            molecules=["A", "B"],
            smiles_list=["OA", "OB"],
            ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
            process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
        )
        mols = [("OA", "A"), ("OB", "B")]
    else:
        _patch_saturation_mocks(
            monkeypatch,
            molecule="water",
            smiles="O",
            ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
            process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
        )
        mols = [("O", "water")]
    _patch_joint_screen(
        monkeypatch,
        valid_configs,
        homogeneous=not multi,
        slots_by_molecule=slots_by_molecule,
    )
    return run_saturation_screening(
        make_substrate(slab),
        molecules=mols,
        config=_mock_saturation_config(
            multi_molecule_saturation=multi,
            saturation_molecules_per_step=2,
            **cfg_kwargs,
        ),
        surface_type=surface_type,
        skip_existing=False,
    )


def test_run_saturation_screening_n_tuplet_commits_two_winners_per_step(
    monkeypatch, workdir
):
    """n=2 multi-molecule saturation commits one joint config per step."""
    from metalsurfer.workflow.composite import _per_unit_surface_distances

    slab = make_slab()
    base_n = len(slab)
    group = _make_joint_config(
        slab, [("A", 0, 2.5), ("B", 0, 7.0)], z_offsets=[3.0, 3.6]
    )
    out = _run_mocked_tuplet(
        monkeypatch,
        slab,
        valid_configs=[group],
        surface_type="tuplet_two_winners",
        saturation_max_steps=1,
    )

    assert len(out) == 1
    run = out[0]
    assert len(run.steps) == 1
    step = run.steps[0]
    assert step.n_added == 2 and len(step.committed_results) == 2
    assert {r.molecule for r in step.committed_results} == {"A", "B"}
    assert step.winning_molecule == "A+B"
    assert run.n_molecules_at_saturation == 2 and run.molecule_counts == {
        "A": 1,
        "B": 1,
    }
    assert len(run.final_slab_atoms) == base_n + 2 * len(make_water())
    first, second = step.committed_results
    for row in (first, second):
        assert row.energy_adsorption == pytest.approx(-5.0, abs=1e-9)
        assert_energy_identity(
            row,
            expected_n=2,
            expected_slab=-100.0,
            expected_adsorbate=-20.0,
        )
    expected_dists = _per_unit_surface_distances(
        first.atoms,
        n_substrate=base_n,
        unit_sizes=[len(make_water()), len(make_water())],
        material_type="slab",
    )
    assert first.distance == pytest.approx(expected_dists[0], abs=1e-9)
    assert second.distance == pytest.approx(expected_dists[1], abs=1e-9)
    assert first.distance != pytest.approx(2.5, abs=1e-3)
    assert second.distance != pytest.approx(first.distance, abs=1e-3)


def test_run_saturation_screening_n_tuplet_rejects_clashing_second_winner():
    """Real overlapping poses fail exact n=2 packing when clash descent is disabled."""
    from metalsurfer.workflow.composite import assemble_quota_joint_configs

    slab = make_slab(nx=4, ny=4)

    def _pose(pid: int, x_shift: float):
        return _sat_entry(
            "water",
            place_molecule_on_slab(slab, make_water(), x_shift=x_shift),
            len(slab),
            -1.0,
            pid,
        )

    cfg = AdsorptionConfig(
        saturation_molecules_per_step=2,
        placement_clash_descent=False,
    )
    assert (
        assemble_quota_joint_configs(
            {"water": [_pose(0, 2.5), _pose(1, 2.5)]},
            quotas={"water": 2},
            n_configs=1,
            slab_atoms=slab,
            config=cfg,
            material_type="slab",
        )
        == []
    )
    packed = assemble_quota_joint_configs(
        {"water": [_pose(0, 2.5), _pose(1, 7.5)]},
        quotas={"water": 2},
        n_configs=1,
        slab_atoms=slab,
        config=cfg,
        material_type="slab",
    )
    assert len(packed) == 1 and len(packed[0]) == 2


def test_run_saturation_screening_n_tuplet_single_molecule_path(monkeypatch, workdir):
    """The sequential single-molecule loop also commits n>1 copies per step."""
    slab = make_slab()
    base_n = len(slab)
    group = _make_joint_config(slab, [("water", 0, 2.5), ("water", 1, 7.0)])
    out = _run_mocked_tuplet(
        monkeypatch,
        slab,
        valid_configs=[group],
        surface_type="tuplet_single_path",
        multi=False,
        saturation_max_steps=1,
    )
    assert len(out) == 1
    step = out[0].steps[0]
    assert step.n_added == 2 and len(step.committed_results) == 2
    assert out[0].n_molecules_at_saturation == 2
    assert len(out[0].final_slab_atoms) == base_n + 2 * len(make_water())


def test_n_tuplet_unbound_composite_commits_nothing(monkeypatch, workdir, caplog):
    """Ω_tuplet ≥ 0 after joint relax commits nothing (no single-winner fallback)."""
    slab = make_slab()
    group = _make_joint_config(slab, [("A", 0, 2.5), ("B", 0, 7.0)], e_ads_per_mol=2.5)
    with caplog.at_level(logging.INFO, logger="metalsurfer.workflow.saturation"):
        out = _run_mocked_tuplet(
            monkeypatch,
            slab,
            valid_configs=[group],
            surface_type="tuplet_unbound_retry",
            slots_by_molecule={"A": 2, "B": 2},
            saturation_max_steps=1,
        )
    assert len(out) == 1 and len(out[0].steps) == 1
    step = out[0].steps[0]
    assert step.n_added == 0 and step.committed_results == []
    assert step.winning_molecule == "A+B"
    assert step.per_molecule_budgets == {"A": 2, "B": 2}
    assert out[0].n_molecules_at_saturation == 0
    assert len(out[0].final_slab_atoms) == len(slab)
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
        "metalsurfer.workflow.saturation.screen_joint_tuplet_multi",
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
    """BO + joint n-tuplet forwards Ω/n per-site BO memory to subsequent steps."""
    slab = make_slab()
    bo_labels = [-0.3, -0.225]
    call_count = {"n": 0}
    captured_memories: list[BOStepMemory | None] = []

    def _fake_joint_bo(*_args, **kwargs):
        call_count["n"] += 1
        captured_memories.append(kwargs.get("bo_step_memory_in"))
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
        make_substrate(slab),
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
    assert call_count["n"] == 2
    assert captured_memories[0] is None
    forwarded = captured_memories[1]
    assert forwarded is not None
    assert forwarded.observed_y == pytest.approx(bo_labels)
    assert forwarded.best_energy == pytest.approx(min(bo_labels))


def test_joint_topology_check_returns_none_when_skip_topology_check_enabled():
    """skip_topology_check=True short-circuits _build_joint_topology_check to None."""
    assert (
        _build_joint_topology_check(
            base_slab=make_slab(),
            reference_unit_smiles=[],
            smiles_by_molecule={"water": "O"},
            config=AdsorptionConfig(
                skip_topology_check=True,
                saturation_discard_topology_rearrangements=True,
            ),
            material_type="slab",
        )
        is None
    )

    tuplet = _reference_smiles_units_multi_molecule(
        ["A", "B"],
        {"A": "OA", "B": "OB"},
        {"A": 2, "B": 1},
        "B",
        pending_additions={"A": 3},
    )
    assert tuplet == ["OA"] * 5 + ["OB"]


@pytest.mark.parametrize("multi", [True, False], ids=["multi_mol", "single_mol"])
def test_save_saturation_details_one_row_per_tuplet_winner(workdir, multi):
    """A 2-winner step emits two detail rows sharing the step number (multi & single paths)."""
    slab = make_slab()
    composite = place_molecule_on_slab(slab, make_water())
    shared_e = dict(energy_adslab=-130.0, energy_slab=-100.0, energy_adsorbate=-20.0)
    if multi:
        winner_a = _sat_entry(
            "water", composite, len(slab), -10.0, 0, distance=2.8, **shared_e
        )
        winner_b = _sat_entry(
            "CO2", composite, len(slab), -10.0, 3, distance=3.1, **shared_e
        )
        run = make_multi_mol_saturation_run(
            molecules=["water", "CO2"],
            steps=[
                MultiMolSaturationStepResult(
                    step=1,
                    winning_molecule="water",
                    n_molecules_on_slab=0,
                    best_result=winner_a,
                    per_molecule_results={"water": [winner_a], "CO2": [winner_b]},
                    per_molecule_budgets={"water": 50, "CO2": 50},
                    n_added=2,
                    committed_results=[winner_a, winner_b],
                )
            ],
            n_molecules_at_saturation=2,
            final_slab_atoms=composite.copy(),
            molecule_counts={"water": 1, "CO2": 1},
        )
        surface_type, expected_pids = "tuplet_io_multi", [0, 3]
    else:
        best = _sat_entry(
            "water", composite, len(slab), -10.0, 0, distance=2.8, **shared_e
        )
        other = _sat_entry(
            "water", composite, len(slab), -10.0, 1, distance=3.0, **shared_e
        )
        run = make_saturation_run(
            molecule="water",
            steps=[
                SaturationStepResult(
                    step=1,
                    molecule="water",
                    n_molecules_on_slab=0,
                    best_result=best,
                    all_results=[best, other],
                    n_added=2,
                    committed_results=[best, other],
                )
            ],
            n_molecules_at_saturation=2,
            final_slab_atoms=composite.copy(),
        )
        surface_type, expected_pids = "tuplet_io_single", [0, 1]

    setup_directories([surface_type])
    save_saturation_results(
        [run],
        surface_type=surface_type,
        config=AdsorptionConfig(),
        material_type="slab",
        write_settings=multi,
    )
    details_df = pd.read_csv(
        workdir / f"results_{surface_type}" / "saturation_details.csv"
    )
    assert len(details_df) == 2 and set(details_df["step"]) == {1}
    assert sorted(details_df["placement_id"].tolist()) == expected_pids
    if multi:
        assert set(details_df["committed_molecule"]) == {"water", "CO2"}
        assert details_df["energy_adsorption"].tolist() == pytest.approx([-10.0, -10.0])
        assert float(
            details_df[details_df["committed_molecule"] == "water"].iloc[0]["distance"]
        ) == pytest.approx(2.8)
        assert float(
            details_df[details_df["committed_molecule"] == "CO2"].iloc[0]["distance"]
        ) == pytest.approx(3.1)


def test_single_mol_n_tuplet_divides_autotuned_budget(monkeypatch):
    """Autotuned pool size is floor-divided by the tuplet size before screening."""
    slab = make_substrate()
    bare = slab.atoms.copy()
    received_configs: list[int] = []

    def _fake_resolve(config, **_kwargs):
        return replace(config, num_placements=11)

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
        "metalsurfer.workflow.saturation.resolve_workload_from_geometry",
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


def test_resolve_saturation_activities_validates_bounds():
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, np.bool_(True), None):
        with pytest.raises(ValueError, match="saturation_activities.*finite and > 0"):
            resolve_saturation_activities(["A"], (bad,))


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

    slab = make_substrate()
    _patch_saturation_mocks(
        monkeypatch,
        ref=DummyReferenceEnergies(REF_WATER_CO2),
        process_molecule=_make_schedule_process({"CO2": [-0.05]}),
        patch_normalize=False,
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
    slab = make_substrate()
    ref = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"water": -14.0, "CO2": -22.0}
    )
    seen_bo: dict[str, tuple[int | None, int | None]] = {}

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "CO2", "missing"],
        smiles_list=["O", "O=C=O", "N"],
        ref=ref,
        process_molecule_bayesian=_make_recording_bo_fn(seen_bo),
        budget_fn=distribute_placement_budget,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.create_conformers_from_smiles",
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
    """Single-mol saturation writes site debug overlays with trailing Z==0 markers."""
    slab = make_substrate()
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
    for fname in ("sites_final_water_step001.xyz", "sites_plugin_water_step001.xyz"):
        path = xyz_dir / fname
        assert path.exists()
        loaded = read(str(path))
        assert isinstance(loaded, Atoms)
        assert len(loaded) > len(slab.atoms)
        assert np.all(loaded.get_atomic_numbers()[len(slab.atoms) :] == 0)


def test_resolve_step_workload_config_only_divides_autotuned_tuplet_fields(monkeypatch):
    from metalsurfer.workflow import saturation as sat_mod

    slab = make_slab()
    monkeypatch.setattr(
        sat_mod,
        "resolve_workload_from_geometry",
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
    from metalsurfer.placement.site_context import site_context_for_sampling

    ctx = site_context_for_sampling(slab, cfg, material_type="slab")
    resolved = sat_mod._resolve_step_workload_config(
        cfg,
        bo_enabled=True,
        ts_model=None,
        conformers=[make_water()],
        slab_atoms=slab,
        slab_for_sites=slab,
        smiles="O",
        base_slab_for_frozen=slab,
        material_type="slab",
        site_context=ctx,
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
    slab = Substrate(make_slab(), material_type="slab")
    ref = ReferenceEnergies(
        slab_energy=-100.0,
        molecule_energies={"A": -10.0, "B": -10.0, "C": -10.0},
    )
    seen_bo: dict[str, tuple[int | None, int | None]] = {}

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B", "C", "missing"],
        smiles_list=["O", "O=C=O", "C", "N"],
        ref=ref,
        process_molecule_bayesian=_make_recording_bo_fn(seen_bo),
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
                initial_random=2,
                batch_size=2,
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
    assert sum(v[0] for v in seen_bo.values() if v[0] is not None) == 2
    assert sum(v[1] for v in seen_bo.values() if v[1] is not None) == 2
    assert set(out[0].molecule_counts) == {"A", "B", "C", "missing"}


def test_multi_mol_bo_funds_all_species_from_bo_budgets_despite_small_num_placements(
    monkeypatch,
):
    """Multi-mol BO funds species from BO budgets, not dropping species when num_placements=1."""
    slab = Substrate(make_slab(), material_type="slab")
    ref = ReferenceEnergies(
        slab_energy=-100.0,
        molecule_energies={"A": -10.0, "B": -10.0, "C": -10.0},
    )
    seen_bo: dict[str, tuple[int | None, int | None]] = {}
    seen_num_placements: dict[str, int | None] = {}

    def _recording_bo(_smi, mol, current_slab, *_args, config, **_kwargs):
        seen_bo[mol] = (config.bo.initial_random, config.bo.batch_size)
        seen_num_placements[mol] = config.num_placements
        res = _result_for_step(mol, current_slab, -0.5)
        return MoleculeScreenOutcome(
            results=res.results,
            bo_memory=BOStepMemory(
                observed_X_rows=[{"x": 0.0}], observed_y=[-0.5], best_energy=-0.5
            ),
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B", "C"],
        smiles_list=["O", "O=C=O", "C"],
        ref=ref,
        process_molecule_bayesian=_recording_bo,
        budget_fn=distribute_placement_budget,
    )
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            multi_molecule_saturation=True,
            num_placements=1,
            saturation_max_steps=1,
            saturation_discard_topology_rearrangements=False,
            bo=BOConfig(
                initial_random=6,
                batch_size=6,
                total_batches=2,
                transfer=BOTransferConfig(enabled=False),
            ),
        ),
        surface_type="multi_bo_small_n",
        skip_existing=False,
        bo_enabled=True,
    )
    assert len(out) == 1
    assert set(seen_bo) == {"A", "B", "C"}
    assert sum(v[0] for v in seen_bo.values() if v[0] is not None) == 6
    assert sum(v[1] for v in seen_bo.values() if v[1] is not None) == 6
    assert all((n or 0) >= 1 for n in seen_num_placements.values())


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


def test_multi_mol_joint_bo_preflight(monkeypatch):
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
    with pytest.raises(ValueError, match="multi_molecule_saturation"):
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
    slab = make_slab(nx=3, ny=3, n_layers=2)
    check = _build_joint_topology_check(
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


def test_step2_steric_stop_does_not_pollute_failure_summary(monkeypatch):
    """A molecule committing on step 1 then halting sterically on step 2 is not a failure."""
    slab = Substrate(make_slab(), material_type="slab")
    ref = DummyReferenceEnergies({"water": -10.0})
    calls = {"n": 0}

    def _fake_process(_smi, mol, current_slab, *_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return _result_for_step(mol, current_slab, -1.0)
        return MoleculeScreenOutcome(
            results=[],
            failure_summary=ConformerFailure(reason="sterically full"),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water"],
        smiles_list=["O"],
        ref=ref,
        process_molecule=_fake_process,
    )
    failures: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(saturation_max_steps=2),
        surface_type="step2_steric_stop",
        skip_existing=False,
        failure_summary_out=failures,
    )
    assert len(out) == 1 and out[0].n_molecules_at_saturation == 1
    assert "water" not in failures


def test_multi_mol_joint_tuplet_does_not_blame_unfunded_species(monkeypatch):
    """Funded species relaxation failure must not be attributed to unfunded species."""
    from metalsurfer.reporting import ValidationFailure
    from metalsurfer.workflow import saturation as sat_mod

    slab = Substrate(make_slab(), material_type="slab")
    ref = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"A": -10.0, "B": -10.0}
    )
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["O", "C"],
        ref=ref,
        process_molecule=lambda *_a, **_k: None,
        budget_fn=distribute_placement_budget,
    )
    monkeypatch.setattr(
        sat_mod,
        "screen_joint_tuplet_multi",
        lambda *_a, **_k: JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=ValidationFailure(
                n_initial_placements=1,
                n_optimized=1,
                n_optimization_failed=0,
                validation_failures={"geometry": 1},
            ),
            slots_by_molecule={"A": 1, "B": 0},
        ),
    )
    failures: dict = {}
    out = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            multi_molecule_saturation=True,
            saturation_molecules_per_step=2,
            saturation_max_steps=1,
            num_placements=1,
            saturation_discard_topology_rearrangements=False,
        ),
        surface_type="joint_unfunded",
        skip_existing=False,
        failure_summary_out=failures,
    )
    assert out == []
    assert isinstance(failures.get("A"), ValidationFailure)
    assert "B" not in failures


def test_joint_tuplet_saturation_passes_debug_sites_step_per_step(monkeypatch, workdir):
    """Multi-step joint saturation forwards debug_sites_step=step to avoid XYZ overwrites."""
    from metalsurfer.workflow import saturation as sat_mod
    from metalsurfer.workflow.joint_tuplet import JointTupletScreenOutcome

    slab = make_slab(nx=2, ny=2)
    seen_steps: list[int | None] = []

    def _fake_homogeneous(**kwargs):
        seen_steps.append(kwargs.get("debug_sites_step"))
        cur = kwargs["current_slab"].atoms
        comb = place_molecule_on_slab(cur, make_water(), z_offset=2.5 + len(seen_steps))
        row = make_screening_result(
            molecule="water",
            placement_id=0,
            energy_adsorption=-1.0,
            atoms=comb,
            slab_size=len(cur),
            distance=2.0,
        )
        return JointTupletScreenOutcome(valid_configs=[[row]], flat_results=[row])

    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=lambda *_a, **_kw: MoleculeScreenOutcome(results=[]),
    )
    monkeypatch.setattr(sat_mod, "screen_joint_tuplet_multi", _fake_homogeneous)

    runs = run_saturation_screening(
        Substrate(slab, material_type="slab"),
        molecules=[("O", "water")],
        config=_mock_saturation_config(
            saturation_molecules_per_step=2,
            saturation_max_steps=2,
        ),
        surface_type="joint_step_dbg",
        skip_existing=False,
    )
    assert len(runs) == 1
    assert seen_steps == [1, 2]


def test_multi_mol_sequential_saturation_passes_debug_sites_step(monkeypatch):
    """Sequential multi-molecule saturation passes debug_sites_step=step each step."""
    slab = Substrate(make_slab(), material_type="slab")
    seen_steps: list[tuple[str, int | None]] = []

    def _recording_process(_smi, mol, current_slab, *_args, **kwargs):
        seen_steps.append((mol, kwargs.get("debug_sites_step")))
        return _result_for_step(mol, current_slab, -0.5)

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B"],
        smiles_list=["O", "O=C=O"],
        ref=DummyReferenceEnergies(REF_A_B),
        process_molecule=_recording_process,
    )
    runs = run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            saturation_max_steps=2,
        ),
        surface_type="multi_seq_dbg_step",
        skip_existing=False,
    )
    assert len(runs) == 1
    assert seen_steps == [("A", 1), ("B", 1), ("A", 2), ("B", 2)]


def test_run_saturation_screening_empty_worklist_populates_zeroed_run_metadata(workdir):
    """Empty worklist early exit populates zeroed run_metadata_out before returning []."""
    surface_type = "empty_meta_test"
    results_dir = workdir / f"results_{surface_type}"
    results_dir.mkdir(parents=True)
    pd.DataFrame({"molecule": ["water"], "n_molecules_at_saturation": [1]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    slab = Substrate(make_slab(), material_type="slab")
    meta: dict = {}
    out = run_saturation_screening(
        slab,
        molecules=[("O", "water")],
        config=_mock_saturation_config(),
        surface_type=surface_type,
        skip_existing=True,
        run_metadata_out=meta,
    )
    assert out == []
    assert meta == {
        "molecules": [],
        "n_molecules": 0,
        "total_configs": 0,
        "t_ref_s": 0.0,
        "t_total_s": 0.0,
    }


@pytest.mark.parametrize(
    ("temperature", "omega_shift", "e_ads", "expected_committed"),
    [
        # T=10 K, δ=0.7 eV: δ / kT ~ 812 (would overflow float64 exp).
        # Ω = 0.5 - 0.7 = -0.2 < 0 -> commits.
        (10.0, 0.7, 0.5, 1),
        # T=20 K, δ=-1.3 eV: δ / kT ~ -754 (would underflow float64 exp).
        # Ω = -1.0 - (-1.3) = +0.3 >= 0 -> does not commit.
        (20.0, -1.3, -1.0, 0),
    ],
)
def test_run_saturation_screening_low_temp_omega_shift_linear_no_overflow(
    monkeypatch,
    temperature: float,
    omega_shift: float,
    e_ads: float,
    expected_committed: int,
):
    """Linear saturation_omega_shift works at cryogenic T without exp overflow/underflow."""
    slab = Substrate(make_slab(), material_type="slab")
    _patch_saturation_mocks(
        monkeypatch,
        molecule="water",
        smiles="O",
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_make_schedule_process({"water": [e_ads]}),
    )
    out = run_saturation_screening(
        slab,
        molecules=[("O", "water")],
        config=_mock_saturation_config(
            saturation_temperature=temperature,
            saturation_pressure=STANDARD_PRESSURE_BAR,
            saturation_omega_shift=omega_shift,
            saturation_max_steps=1,
        ),
        surface_type="cryo_omega_shift",
        skip_existing=False,
    )
    assert len(out) == 1
    assert out[0].n_molecules_at_saturation == expected_committed


def test_multimol_bo_preserves_none_num_placements(monkeypatch):
    """Multi-mol BO saturation with num_placements=None keeps None on per-mol configs."""
    from metalsurfer.config import BOConfig

    slab = Substrate(make_slab(), material_type="slab")
    seen_num_placements: list[int | None] = []

    def _fake_bo(_smi, mol, current_slab, *_a, config, **_k):
        seen_num_placements.append(config.num_placements)
        return MoleculeScreenOutcome(
            results=_result_for_step(mol, current_slab, 0.5).results,
            transfer_info=BOTransferInfo(),
        )

    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "methane"],
        smiles_list=["O", "C"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule_bayesian=_fake_bo,
    )
    run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            num_placements=None,
            multi_molecule_saturation=True,
            saturation_discard_topology_rearrangements=False,
            saturation_max_steps=1,
            bo=BOConfig(initial_random=2, batch_size=2, total_batches=1),
        ),
        surface_type="multimol_bo_budget",
        bo_enabled=True,
        skip_existing=False,
    )
    assert seen_num_placements == [None, None]


def test_multimol_bo_large_num_placements_does_not_inflate_bo_budget(monkeypatch):
    """num_placements > max(bo.initial_random, bo.batch_size) must not fund extra species."""
    from metalsurfer.config import BOConfig

    slab = Substrate(make_slab(), material_type="slab")
    ref = ReferenceEnergies(
        slab_energy=-100.0,
        molecule_energies={"A": -10.0, "B": -10.0, "C": -10.0},
    )
    seen_bo: dict[str, tuple[int | None, int | None]] = {}
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["A", "B", "C"],
        smiles_list=["O", "O=C=O", "C"],
        ref=ref,
        process_molecule_bayesian=_make_recording_bo_fn(seen_bo),
        budget_fn=distribute_placement_budget,
    )
    run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            multi_molecule_saturation=True,
            num_placements=20,
            saturation_max_steps=1,
            saturation_discard_topology_rearrangements=False,
            bo=BOConfig(
                initial_random=2,
                batch_size=2,
                total_batches=1,
                transfer=BOTransferConfig(enabled=False),
            ),
        ),
        surface_type="multi_bo_large_np",
        skip_existing=False,
        bo_enabled=True,
    )
    assert len(seen_bo) == 2
    assert sum(v[0] for v in seen_bo.values() if v[0] is not None) == 2
    assert sum(v[1] for v in seen_bo.values() if v[1] is not None) == 2


def test_singles_saturation_records_per_molecule_json_resolved_configs_and_debug_sites(
    workdir, monkeypatch
):
    """Singles-mode saturation keeps per-molecule resolved_configs (JSON-safe) and non-overlapping debug site files."""
    import json

    from metalsurfer.workflow import saturation as sat_mod

    slab = make_substrate()
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "methane"],
        smiles_list=["O", "C"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_make_schedule_process({"water": [0.5], "methane": [0.5]}),
    )
    budgets_by_smiles = {"O": 8, "C": 14}
    monkeypatch.setattr(
        sat_mod,
        "resolve_workload_from_geometry",
        lambda cfg, *, smiles, **_k: replace(
            cfg, num_placements=budgets_by_smiles[smiles]
        ),
    )

    meta: dict[str, object] = {}
    run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=AdsorptionConfig(
            num_placements=None,
            debug_write_sites=True,
            saturation_max_steps=1,
            saturation_discard_topology_rearrangements=False,
        ),
        surface_type="singles_per_mol_resolved",
        skip_existing=False,
        run_metadata_out=meta,
    )
    # Strictly JSON-serializable with distinct per-molecule entries (no last-mol overwrite).
    serialized = json.loads(json.dumps(meta))
    assert "resolved_config" not in serialized
    assert serialized["resolved_configs"]["water"]["num_placements"] == 8
    assert serialized["resolved_configs"]["methane"]["num_placements"] == 14

    xyz_dir = workdir / "results_singles_per_mol_resolved" / "xyz_structures"
    for mol in ("water", "methane"):
        assert (xyz_dir / f"sites_plugin_{mol}_step001.xyz").exists()
        assert (xyz_dir / f"sites_final_{mol}_step001.xyz").exists()


def test_multi_mol_saturation_debug_write_sites_uses_combo_label(workdir, monkeypatch):
    """Multi-molecule saturation debug site overlays include combo_label to avoid collisions."""
    slab = make_substrate()
    _patch_saturation_mocks(
        monkeypatch,
        molecules=["water", "methane"],
        smiles_list=["O", "C"],
        ref=DummyReferenceEnergies(constant_energy=REF_CONSTANT),
        process_molecule=_make_schedule_process({"water": [0.5], "methane": [0.5]}),
    )
    run_saturation_screening(
        slab,
        molecules="unused.csv",
        config=_mock_saturation_config(
            multi_molecule_saturation=True,
            debug_write_sites=True,
            saturation_max_steps=1,
        ),
        surface_type="multimol_dbg_combo",
        skip_existing=False,
    )
    combo_label = saturation_molecule_label(["water", "methane"])
    xyz_dir = workdir / "results_multimol_dbg_combo" / "xyz_structures"
    assert (xyz_dir / f"sites_plugin_{combo_label}_step001.xyz").exists()
    assert (xyz_dir / f"sites_final_{combo_label}_step001.xyz").exists()


def test_saturation_and_budget_validation_guards():
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow.saturation import (
        _require_bo_transfer_info,
        _resolve_step_workload_config,
    )

    with pytest.raises(ValueError, match="returned no transfer_info"):
        _require_bo_transfer_info(None, "water")

    slab = make_slab()
    with pytest.raises(ValueError, match="conformers required"):
        _resolve_step_workload_config(
            AdsorptionConfig(num_placements=None),
            bo_enabled=False,
            ts_model=None,
            conformers=None,
            slab_atoms=slab,
            slab_for_sites=slab,
            smiles="O",
            base_slab_for_frozen=slab,
            material_type="slab",
            site_context=SiteContext(sites=[], use_sites=False, source="test"),
        )

    for bad_budget in (0, -1):
        with pytest.raises(ValueError, match="total_budget must be positive"):
            distribute_placement_budget({"A": 1.0}, total_budget=bad_budget)
