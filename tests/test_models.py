"""Tests for typed domain models."""

import dataclasses

import pytest

from metalsurfer.models import (
    BindingCampaignResult,
    BOStepMemory,
    MoleculeCampaignSummary,
    MoleculeSummary,
    PlacementDescriptor,
    ReferenceEnergies,
    SaturationCampaignResult,
    SaturationStepResult,
    ScreeningRunResult,
    build_molecule_summary,
    merge_bo_step_memories,
    windowed_bo_step_memories,
)
from metalsurfer.reporting import ConformerFailure

from .conftest import (
    assert_lines_contain,
    make_h2,
    make_placement_descriptor,
    make_screening_result,
)
from .factories import make_multi_mol_saturation_run, make_saturation_run


def test_reference_energies():
    ref = ReferenceEnergies(
        slab_energy=-100.0,
        molecule_energies={"water": -10.0, "ethanol": -20.0},
    )
    assert ref.slab_energy == -100.0
    assert ref.get_molecule_energy("water") == -10.0
    assert ref.get_molecule_energy("missing") is None

    empty = ReferenceEnergies(slab_energy=-50.0)
    assert empty.molecule_energies == {}
    assert empty.get_molecule_energy("any") is None


def test_screening_result():
    sr = make_screening_result(
        molecule="water",
        placement_id=5,
        energy_adsorption=-0.5,
        energy_slab=-100.0,
        atoms=make_h2(),
        slab_size=0,
        distance=2.3,
    )
    assert sr.molecule == "water"
    assert sr.placement_id == 5
    assert sr.energy_adsorption == pytest.approx(-0.5)
    assert len(sr.atoms) == 2
    row = sr.to_row(xyz_path="results/x.xyz", poscar_path="results/POSCAR")
    assert row["molecule"] == "water"
    assert row["placement_id"] == 5
    assert row["xyz_path"] == "results/x.xyz"
    assert row["poscar_path"] == "results/POSCAR"
    assert "orientation_type" not in row
    assert "z_fraction" not in row
    # Absolute pose is populated on test descriptors; lean CSV x_abs uses it.
    assert sr.placement_descriptor.x_abs == pytest.approx(0.0)
    assert row["x_abs"] == pytest.approx(0.0)
    # With an absolute pose present, x_abs must win over relative x.
    abs_desc = make_placement_descriptor(x=1.5, x_abs=-2.25)
    abs_row = dataclasses.replace(sr, placement_descriptor=abs_desc).to_row(
        xyz_path="results/x.xyz", poscar_path="results/POSCAR"
    )
    assert abs_row["x_abs"] == pytest.approx(-2.25)
    for field in ("quat_w", "quat_x", "quat_y", "quat_z"):
        assert field in row
    rich = sr.to_row(include_provenance=True)
    assert rich["initial_orientation_type"] == sr.placement_descriptor.orientation_type
    assert rich["initial_z_fraction"] == sr.placement_descriptor.z_fraction


def test_build_molecule_summary_empty_raises():
    """build_molecule_summary raises ValueError for empty results."""
    with pytest.raises(
        ValueError, match="Cannot build molecule summary from empty results"
    ):
        build_molecule_summary("water", [])


def test_build_molecule_summary():
    """build_molecule_summary computes aggregate statistics from results."""
    results = [
        make_screening_result(
            molecule="water",
            placement_id=i,
            energy_adsorption=-1.5 - i * 0.1,
        )
        for i in range(3)
    ]
    summary = build_molecule_summary("water", results)
    assert summary.molecule == "water"
    assert summary.n_configurations == 3
    assert summary.e_ads_min == pytest.approx(-1.7)
    assert summary.e_ads_max == pytest.approx(-1.5)
    assert summary.e_ads_mean == pytest.approx(-1.6)
    assert summary.e_ads_median == pytest.approx(-1.6)
    assert summary.e_ads_std == pytest.approx((2.0 / 3.0) ** 0.5 * 0.1)
    assert summary.best_placement_id == 2
    assert summary.e_ads_best == pytest.approx(-1.7)


def test_screening_run_result():
    atoms = make_h2()
    atoms.set_cell([10.0, 10.0, 10.0])
    sr = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-0.5,
        energy_slab=-100.0,
        atoms=atoms,
        slab_size=0,
        distance=2.3,
    )
    summary = MoleculeSummary(
        molecule="water",
        n_configurations=1,
        e_ads_min=-0.5,
        e_ads_max=-0.5,
        e_ads_mean=-0.5,
        e_ads_std=0.0,
        e_ads_median=-0.5,
        best_placement_id=0,
        e_ads_best=-0.5,
    )
    rr = ScreeningRunResult(
        molecule="water",
        results=[sr],
        summary=summary,
    )
    assert rr.molecule == "water"
    assert len(rr.results) == 1
    assert rr.summary.e_ads_best == -0.5
    rows = rr.to_rows(results_dir="results_test")
    assert len(rows) == 1
    assert rows[0]["xyz_path"].endswith("water_all/conformer_000.xyz")
    assert "poscar_path" not in rows[0]
    rows_vasp = rr.to_rows(results_dir="results_test", write_vasp_inputs=True)
    assert rows_vasp[0]["poscar_path"].endswith("water_all/conformer_000/POSCAR")
    summary_row = rr.to_summary_row()
    assert summary_row is not None
    assert summary_row["best_placement_id"] == 0


def test_screening_run_result_uses_run_level_molecule_in_to_rows():
    """Flattened exports must use ScreeningRunResult.molecule, not inner placement names."""
    inner = make_screening_result(
        molecule="demo", placement_id=0, energy_adsorption=-1.0
    )
    run = ScreeningRunResult(
        molecule="demo_step_002",
        results=[inner],
        summary=build_molecule_summary("demo_step_002", [inner]),
    )
    rows = run.to_rows()
    assert len(rows) == 1
    assert rows[0]["molecule"] == "demo_step_002"
    assert inner.molecule == "demo"


def test_saturation_step_result():
    """SaturationStepResult holds step metadata and best result."""
    best = make_screening_result(
        molecule="water", placement_id=0, energy_adsorption=-1.0
    )
    step = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=best,
        all_results=[best],
    )
    assert step.step == 1
    assert step.n_molecules_on_slab == 0
    assert step.best_result.energy_adsorption == pytest.approx(-1.0)
    detail_row = step.to_detail_row(
        results_dir="results_test",
        saturation_molecule="water",
    )
    assert detail_row["step"] == 1
    assert detail_row["molecule"] == "water"
    assert detail_row["step_structure_path"].endswith(
        "water_saturation/step_001_best_slab.xyz"
    )
    placement_rows = step.to_rows(
        results_dir="results_test", saturation_molecule="water"
    )
    assert len(placement_rows) == 1
    assert placement_rows[0]["step"] == 1
    assert placement_rows[0]["xyz_path"].endswith(
        "water_saturation/step_001_placements/conformer_000.xyz"
    )


def test_multi_mol_saturation_step_to_detail_row():
    run = make_multi_mol_saturation_run(molecules=["water", "ethanol"])
    row = run.steps[0].to_detail_row(
        results_dir="results_test",
        molecules_label="water_ethanol",
    )
    assert row["molecules"] == "water_ethanol"
    assert row["winning_molecule"] == "water"
    assert row["step"] == 1
    assert row["step_structure_path"].endswith(
        "water_ethanol_saturation/step_001_best_slab.xyz"
    )


def test_saturation_step_result_n_added_defaults_and_committed():
    """Legacy steps default to one committed placement; unbound steps to none."""
    bound = make_screening_result(
        molecule="water", placement_id=0, energy_adsorption=-1.0
    )
    legacy = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=bound,
        all_results=[bound],
    )
    assert legacy.n_added == 1
    assert legacy.committed_results == []
    assert legacy.committed() == [bound]

    unbound_best = make_screening_result(
        molecule="water", placement_id=1, energy_adsorption=1.0
    )
    unbound = dataclasses.replace(
        legacy,
        step=2,
        n_molecules_on_slab=1,
        best_result=unbound_best,
        all_results=[unbound_best],
        n_added=0,
    )
    assert unbound.committed() == []

    # Empty commit must not invent a winner from a still-negative pool best
    # (n-tuplet no_binders / emptied-pack unbound final step).
    empty_commit_negative_pool = dataclasses.replace(
        legacy, step=3, n_molecules_on_slab=1, n_added=0, committed_results=[]
    )
    assert empty_commit_negative_pool.committed() == []

    explicit = [bound, bound]
    multi = dataclasses.replace(
        legacy, step=2, n_molecules_on_slab=1, n_added=2, committed_results=explicit
    )
    assert multi.committed() == explicit

    # Positive-E_ads reservoir-bound step (n_added > 0, empty committed_results)
    # must NOT be dropped by the E_ads < 0 fallback.
    reservoir_bound = make_screening_result(
        molecule="water", placement_id=2, energy_adsorption=0.25
    )
    pos_step = dataclasses.replace(
        legacy,
        step=2,
        n_molecules_on_slab=1,
        best_result=reservoir_bound,
        all_results=[reservoir_bound],
        n_added=1,
        committed_results=[],
    )
    assert pos_step.committed() == [reservoir_bound]


def test_saturation_run_result():
    """SaturationRunResult holds steps and saturation count."""
    sr = make_saturation_run(molecule="water")
    assert sr.molecule == "water"
    assert len(sr.steps) == 1
    assert sr.n_molecules_at_saturation == 1
    flattened = sr.to_flattened_runs()
    assert len(flattened) == 1
    assert flattened[0].molecule == "water_step_001"
    text = sr.format_completion(label="Water saturation", results_dir="results_water")
    assert "Water saturation complete:" in text
    assert "Molecules at saturation: 1" in text
    assert "Results saved to results_water/" in text
    assert "(XYZ, CSV)" in text
    assert "POSCAR" not in text
    assert "POSCAR" in sr.format_completion(
        label="Water saturation",
        results_dir="results_water",
        write_vasp_inputs=True,
    )


def test_saturation_campaign_result_format_completion():
    run = make_saturation_run(molecule="water")
    campaign = SaturationCampaignResult(
        mode="non_bo",
        surface_type="water",
        runs=[run],
    )
    text = campaign.format_completion(
        label="Water saturation",
        results_dir="results_water",
    )
    assert "(XYZ, CSV)" in text
    assert "POSCAR" not in text

    multi = SaturationCampaignResult(
        mode="non_bo",
        surface_type="multi",
        runs=[run, run],
    )
    multi_text = multi.format_completion(
        label="Multi saturation",
        results_dir="results_multi",
        write_vasp_inputs=True,
    )
    assert_lines_contain(
        multi_text,
        [
            "Multi saturation complete:",
            "  Total molecules at saturation (sum across runs): 2",
            "  Total steps (sum across runs): 2",
            "  water: 1 molecule(s) at saturation (1 step(s))",
        ],
    )
    assert "(XYZ, POSCAR, CSV)" in multi_text


def _make_binding_campaign(
    summaries: list[MoleculeCampaignSummary],
    *,
    total_configurations: int = 0,
    failure_summary: dict | None = None,
) -> BindingCampaignResult:
    kwargs: dict = {
        "mode": "non_bo",
        "surface_type": "default",
        "run_results": [],
        "molecule_summaries": summaries,
        "total_configurations": total_configurations,
        "n_molecules": len(summaries),
        "t_ref_s": 0.0,
        "t_total_s": 0.0,
    }
    if failure_summary is not None:
        kwargs["failure_summary"] = failure_summary
    return BindingCampaignResult(**kwargs)


def test_binding_campaign_result_formatters():
    campaign = _make_binding_campaign(
        [
            MoleculeCampaignSummary(
                "water", n_valid_placements=3, best_adsorption_energy=-1.23
            )
        ],
        total_configurations=42,
    )
    summary = campaign.format_summary(
        title="Binding summary", results_dir="results_default"
    )
    assert "Binding summary" in summary and "water" in summary
    assert "(3 unique relaxed structures)" in summary
    assert "Results saved to results_default/" in summary
    assert "(XYZ, CSV)" in summary and "POSCAR" not in summary

    default_summary = _make_binding_campaign(
        [
            MoleculeCampaignSummary(
                "H2", n_valid_placements=1, best_adsorption_energy=-0.5
            )
        ],
        total_configurations=1,
    ).format_summary(results_dir="results_default", write_vasp_inputs=True)
    assert "Binding energy summary" in default_summary and "H2" in default_summary
    assert "POSCAR" in default_summary

    empty_summary = _make_binding_campaign([]).format_summary(
        results_dir="results_default"
    )
    assert "No molecules processed" in empty_summary and "(XYZ, CSV)" in empty_summary


def test_binding_campaign_format_summary_includes_failures():
    campaign = _make_binding_campaign(
        [
            MoleculeCampaignSummary(
                "bad", n_valid_placements=0, best_adsorption_energy=None
            )
        ],
        failure_summary={
            "bad": ConformerFailure(reason="could not generate conformers")
        },
    )
    summary = campaign.format_summary(
        title="Binding summary", results_dir="results_default"
    )
    assert "(no unique relaxed structures)" in summary
    assert "Failures for bad" in summary and "conformers" in summary
    assert "Failures for bad" in campaign.format_failure_summary()


# ---------------------------------------------------------------------------
# PlacementDescriptor row coercion / round-trip
# ---------------------------------------------------------------------------


class TestPlacementDescriptorRow:
    def test_to_row_from_row_preserves_fields(self):
        desc = make_placement_descriptor(
            placement_id=3,
            conformer_index=2,
            tilt_deg=15.0,
            azimuth_deg=45.0,
            x=1.2,
            y=2.3,
            z_offset=2.5,
            surface_ref_z_abs=10.5,
            shape="flat",
            site_type="fcc",
        )
        row = desc.to_row(include_provenance=True)
        assert "initial_surface_ref_z_abs" not in row
        assert row["surface_ref_z_abs"] == pytest.approx(10.5)
        restored = PlacementDescriptor.from_row(row, placement_index=3)
        for attr in (
            "conformer_index",
            "orientation_type",
            "face_flip",
            "en_atom_index",
            "site_index",
            "site_type",
            "tilt_deg",
            "azimuth_deg",
            "azimuth_in_plane_deg",
            "z_fraction",
            "placement_index",
            "x",
            "y",
            "z_offset",
            "surface_ref_z_abs",
            "shape",
        ):
            assert getattr(restored, attr) == getattr(desc, attr), attr

        # Legacy placement_index column alias is rejected when placement_id is absent.
        legacy_row = dict(row)
        legacy_row["placement_index"] = 3
        with pytest.raises(ValueError, match="placement_id"):
            PlacementDescriptor.from_row(legacy_row)

    def test_to_row_from_row_preserves_absolute_pose(self):
        """x_abs/y_abs/z_abs and quat_* must survive lean CSV round-trip."""
        desc = make_placement_descriptor(
            placement_id=5,
            x=1.0,
            y=2.0,
            x_abs=9.1,
            y_abs=8.2,
            z_abs=12.3,
            quat_w=0.6,
            quat_x=0.1,
            quat_y=0.2,
            quat_z=0.3,
        )
        assert desc.x_abs != desc.x
        row = desc.to_row(include_provenance=False)
        restored = PlacementDescriptor.from_row(row, placement_index=5)
        for attr in (
            "x_abs",
            "y_abs",
            "z_abs",
            "quat_w",
            "quat_x",
            "quat_y",
            "quat_z",
        ):
            assert getattr(restored, attr) == pytest.approx(getattr(desc, attr)), attr

    def test_from_row_rejects_incomplete_lean_row(self):
        """Lean rows missing pose columns fail loud instead of inventing values."""
        with pytest.raises(ValueError, match="x_abs"):
            PlacementDescriptor.from_row(
                {"conformer_index": 0, "x": 1.0, "y": 2.0},
                placement_index=0,
            )

    def test_from_row_rejects_missing_conformer_index(self):
        """A missing required conformer_index raises a clear error, not KeyError."""
        with pytest.raises(ValueError, match="conformer_index"):
            PlacementDescriptor.from_row({"x": 1.0}, placement_index=0)

    def test_from_row_handles_nan_string_cells(self):
        # Rich rows may carry "nan"/empty optional provenance cells from CSV.
        desc = make_placement_descriptor(
            placement_id=0,
            en_atom_index=None,
            site_type=None,
            site_xy_frac_a=None,
            site_xy_frac_b=None,
            slab_indices=None,
            fragment_positions=None,
        )
        row = desc.to_row(include_provenance=True)
        row["initial_en_atom_index"] = "nan"
        row["initial_site_type"] = ""
        row["initial_site_xy_frac_a"] = "nan"
        row["initial_site_xy_frac_b"] = ""
        row["initial_slab_indices"] = "nan"
        row["initial_fragment_positions"] = ""
        restored = PlacementDescriptor.from_row(row, placement_index=0)
        assert restored.conformer_index == 0
        assert restored.en_atom_index is None
        assert restored.site_type is None
        assert restored.site_xy_frac_a is None
        assert restored.site_xy_frac_b is None
        assert restored.slab_indices is None
        assert restored.fragment_positions is None

    def test_from_row_pandas_float_coercion_and_tuple_slab_indices(self):
        import io

        import pandas as pd

        row_a = make_placement_descriptor(
            placement_id=0,
            en_atom_index=2,
            site_index=4,
            slab_indices=(5,),
        ).to_row(include_provenance=True)
        row_b = make_placement_descriptor(
            placement_id=1,
            en_atom_index=None,
            site_index=-1,
            slab_indices=None,
        ).to_row(include_provenance=True)
        csv_text = pd.DataFrame([row_a, row_b]).to_csv(index=False)
        df = pd.read_csv(io.StringIO(csv_text))
        restored_a = PlacementDescriptor.from_row(
            df.iloc[0].to_dict(), placement_index=0
        )
        restored_b = PlacementDescriptor.from_row(
            df.iloc[1].to_dict(), placement_index=1
        )
        assert restored_a.en_atom_index == 2
        assert restored_a.site_index == 4
        assert restored_a.slab_indices == (5,)
        assert restored_b.en_atom_index is None
        assert restored_b.site_index == -1
        assert restored_b.slab_indices is None

        row_tuple = dict(row_a)
        row_tuple["initial_slab_indices"] = (3, 7)
        assert PlacementDescriptor.from_row(
            row_tuple, placement_index=0
        ).slab_indices == (3, 7)


def test_windowed_and_merge_bo_step_memories_preserve_raw_step_ages():
    row1 = {"x": 1.0, "y": 2.0}
    row3 = {"x": 3.0, "y": 4.0}
    mem1 = BOStepMemory(
        observed_X_rows=[row1],
        observed_y=[-1.2],
        best_X_row=row1,
        best_energy=-1.2,
        molecule="CO",
        smiles="[C-]#[O+]",
    )
    mem3 = BOStepMemory(
        observed_X_rows=[row3],
        observed_y=[-1.8],
        best_X_row=row3,
        best_energy=-1.8,
        molecule="CO",
        smiles="[C-]#[O+]",
    )
    empty = BOStepMemory(observed_X_rows=[], observed_y=[])
    history = [mem1, None, empty, mem3]

    # Raw offsets from end of history: mem1 is 3 steps older than mem3 (age 0).
    windowed = windowed_bo_step_memories(history, window=2)
    assert windowed is not None
    assert len(windowed.observed_X_rows) == 1
    assert windowed.step_ages == [0]

    merged = merge_bo_step_memories(history)
    assert merged is not None
    assert merged.step_ages == [3, 0]
    assert merged.best_energy == pytest.approx(-1.8)
    assert merged.best_X_row == row3
    assert merged.molecule == "CO"

    bad = BOStepMemory(observed_X_rows=[row1], observed_y=[-1.0, -2.0])
    with pytest.raises(ValueError, match="length mismatch"):
        merge_bo_step_memories([bad])

    mixed_kind = [
        BOStepMemory(observed_X_rows=[row1], observed_y=[-1.0], label_kind="e_ads"),
        BOStepMemory(
            observed_X_rows=[row3], observed_y=[-1.5], label_kind="omega_per_mol"
        ),
    ]
    with pytest.raises(ValueError, match="mixed label_kind"):
        merge_bo_step_memories(mixed_kind)

    bad_pen = BOStepMemory(
        observed_X_rows=[row1], observed_y=[-1.0], observed_is_penalty=[True, False]
    )
    with pytest.raises(ValueError, match="observed_is_penalty"):
        merge_bo_step_memories([bad_pen])


def test_models_hardening_nonfinite_summary_lean_merged_row_and_poscar_cell():
    """Reject non-finite summary energies, parse merged lean rows, gate poscar_path on cell."""
    import numpy as np

    zero_cell = make_h2()
    lh_cell = make_h2()
    lh_cell.set_cell(np.diag([5.0, 5.0, -5.0]))
    sr_nan = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=float("nan"),
        energy_slab=-100.0,
        atoms=zero_cell,
        slab_size=0,
        distance=2.0,
    )
    with pytest.raises(ValueError, match="finite"):
        build_molecule_summary("water", [sr_nan])

    # Zero-volume and left-handed cells omit poscar_path even when write_vasp_inputs=True.
    for bad_atoms in (zero_cell, lh_cell):
        sr_bad = dataclasses.replace(sr_nan, energy_adsorption=-0.5, atoms=bad_atoms)
        rr = ScreeningRunResult(molecule="water", results=[sr_bad])
        rows = rr.to_rows(results_dir="results_test", write_vasp_inputs=True)
        assert "poscar_path" not in rows[0]

    # Lean row inside a merged lean+rich CSV (all initial_* columns NaN/empty).
    lean = make_placement_descriptor(placement_id=2).to_row(include_provenance=False)
    lean["initial_orientation_type"] = float("nan")
    lean["initial_x"] = ""
    restored = PlacementDescriptor.from_row(lean, placement_index=2)
    assert restored.placement_index == 2
    assert restored.conformer_index == 0

    # Unrelated user columns starting with "initial_" must not trigger rich-row parsing.
    lean_extra = make_placement_descriptor(placement_id=3).to_row(
        include_provenance=False
    )
    lean_extra["initial_user_note"] = "custom"
    restored_extra = PlacementDescriptor.from_row(lean_extra, placement_index=3)
    assert restored_extra.placement_index == 3
    assert restored_extra.conformer_index == 0

    # Empty slab_indices=() round-trips cleanly via "[]" without collapsing to None.
    import io

    import pandas as pd

    empty_desc = make_placement_descriptor(placement_id=4, slab_indices=())
    empty_row = empty_desc.to_row(include_provenance=True)
    assert empty_row["initial_slab_indices"] == "[]"
    assert PlacementDescriptor.from_row(empty_row, placement_index=4).slab_indices == ()
    csv_buf = pd.DataFrame([empty_row]).to_csv(index=False)
    df_empty = pd.read_csv(io.StringIO(csv_buf))
    assert (
        PlacementDescriptor.from_row(
            df_empty.iloc[0].to_dict(), placement_index=4
        ).slab_indices
        == ()
    )

    # MoleculeCampaignSummary.from_results counts only finite adsorption energies.
    sr_ok = dataclasses.replace(sr_nan, energy_adsorption=-0.8)
    mcs = MoleculeCampaignSummary.from_results("water", [sr_nan, sr_ok])
    assert mcs.n_valid_placements == 1
    assert mcs.best_adsorption_energy == pytest.approx(-0.8)


def test_multi_mol_to_flattened_runs_preserves_species_and_merge_memory_clones_rows():
    from metalsurfer.models import (
        MultiMolSaturationRunResult,
        MultiMolSaturationStepResult,
    )

    r_a = make_screening_result(molecule="CO", placement_id=0, energy_adsorption=-1.2)
    r_b = make_screening_result(molecule="H2O", placement_id=0, energy_adsorption=-0.6)
    step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="CO",
        n_molecules_on_slab=0,
        best_result=r_a,
        per_molecule_results={"CO": [r_a], "H2O": [r_b]},
        per_molecule_budgets={"CO": 10, "H2O": 10},
    )
    multi = MultiMolSaturationRunResult(
        molecules=["CO", "H2O"],
        steps=[step],
        n_molecules_at_saturation=1,
        final_slab_atoms=r_a.atoms.copy(),
    )
    flattened = multi.to_flattened_runs()
    assert [rr.molecule for rr in flattened] == [
        "CO_H2O_step_001_CO",
        "CO_H2O_step_001_H2O",
    ]
    assert all(len(rr.results) == 1 for rr in flattened)

    src_row = {"x": 1.0}
    mem = BOStepMemory(observed_X_rows=[src_row], observed_y=[-1.0])
    merged = merge_bo_step_memories([mem])
    assert merged is not None
    merged.observed_X_rows[0]["x"] = 99.0
    assert src_row["x"] == 1.0


def test_converged_transfer_cols_orientation_validation_and_label_escaping():
    from metalsurfer.models import (
        BOTransferInfo,
        PlacementDescriptor,
        SaturationStepResult,
        saturation_molecule_label,
    )

    sr = make_screening_result(molecule="water", placement_id=0, energy_adsorption=-1.0)
    sr_unconv = dataclasses.replace(sr, converged=False)
    assert sr.to_row()["converged"] is True
    assert sr_unconv.to_row()["converged"] is False

    # SaturationStepResult.to_rows includes bo_transfer_* columns matching multi-mol.
    step = SaturationStepResult(
        step=1,
        molecule="water",
        n_molecules_on_slab=0,
        best_result=sr,
        all_results=[sr],
        bo_transfer_enabled=True,
        transfer=BOTransferInfo(transfer_used=True, transfer_weight_share=0.25),
    )
    rows = step.to_rows(results_dir="results_test", saturation_molecule="water")
    assert rows[0]["bo_transfer_enabled"] is True
    assert rows[0]["bo_transfer_used"] is True
    assert rows[0]["bo_transfer_weight_share"] == pytest.approx(0.25)

    # CSV replay validates orientation_type instead of blindly casting unknown strings.
    bad_row = sr.to_row(include_provenance=True)
    bad_row["initial_orientation_type"] = "upside_down"
    with pytest.raises(ValueError, match="Unknown orientation_type"):
        PlacementDescriptor.from_row(bad_row)

    # saturation_molecule_label is order-independent and collision-free.
    assert saturation_molecule_label(["water", "CO2"]) == saturation_molecule_label(
        ["CO2", "water"]
    )
    assert saturation_molecule_label(["a_b", "c"]) != saturation_molecule_label(
        ["a", "b_c"]
    )


def test_path_label_length_cap_and_saturation_label_truncation():
    """validate_safe_path_label caps at 200 UTF-8 bytes; saturation_molecule_label hashes over 180."""
    from metalsurfer.models import saturation_molecule_label
    from metalsurfer.result_paths import validate_safe_path_label

    validate_safe_path_label("a" * 200)
    with pytest.raises(ValueError, match="200 bytes"):
        validate_safe_path_label("a" * 201)
    # Multi-byte UTF-8 counts bytes, not characters.
    with pytest.raises(ValueError, match="200 bytes"):
        validate_safe_path_label("é" * 101)

    long_names = [f"mol_{i:02d}_" + ("α" * 12) for i in range(15)]
    label_a = saturation_molecule_label(long_names)
    label_b = saturation_molecule_label(list(reversed(long_names)))
    label_diff = saturation_molecule_label([*long_names[:-1], "different_mol"])
    assert label_a == label_b
    assert label_a != label_diff
    assert len(label_a.encode("utf-8")) <= 180
    assert "~h" in label_a
    assert validate_safe_path_label(label_a) == label_a


def test_pack_size_always_emitted_summary_context_and_committed_step_contradiction():
    """pack_size is always emitted; to_summary_row carries context; contradictory n_added raises."""
    from metalsurfer.models import _committed_step_results

    sr = make_screening_result(molecule="water", placement_id=0, energy_adsorption=-1.0)
    assert sr.to_row()["pack_size"] == 1

    rr = ScreeningRunResult(
        molecule="water",
        results=[sr],
        summary=build_molecule_summary("water", [sr]),
    )
    row = rr.to_summary_row(
        context_row={
            "schema_version": "4.0",
            "context_hash": "deadbeef1234",
            "other": 1,
        }
    )
    assert row is not None
    assert row["schema_version"] == "4.0"
    assert row["context_hash"] == "deadbeef1234"
    assert "other" not in row

    assert _committed_step_results(sr, [], n_added=0) == []
    with pytest.raises(ValueError, match="Contradictory saturation step state"):
        _committed_step_results(sr, [sr], n_added=0)


def test_placement_pose_requires_finite_z_abs_and_single_body_orientation():
    """PlacementPose requires a finite numeric z_abs and rejects dissociative orientation."""
    from metalsurfer.models import PlacementPose

    base = dict(
        conformer_index=0,
        site_index=0,
        site_type="atop",
        placement_index=0,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=1.0,
        y_abs=2.0,
        z_fraction=0.5,
    )
    pose = PlacementPose(**base, z_abs=3)
    assert pose.z_abs == 3.0 and isinstance(pose.z_abs, float)
    for bad in (None, True, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="z_abs"):
            PlacementPose(**base, z_abs=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dissociative"):
        PlacementPose(**base, z_abs=3.0, orientation_type="dissociative")  # type: ignore[arg-type]


def test_multi_mol_step_to_detail_row_uses_best_result_molecule_transfer():
    """MultiMolSaturationStepResult.to_detail_row reads transfer_by_molecule[best_result.molecule] with no winning_molecule fallback."""
    from metalsurfer.models import BOTransferInfo, MultiMolSaturationStepResult

    sr = make_screening_result(molecule="water", placement_id=0, energy_adsorption=-1.2)
    step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="water+water",
        n_molecules_on_slab=0,
        best_result=sr,
        per_molecule_results={"water": [sr]},
        per_molecule_budgets={"water": 4},
        bo_transfer_enabled=True,
        transfer_by_molecule={
            "water": BOTransferInfo(transfer_used=True, transfer_weight_share=0.2)
        },
        n_added=2,
        committed_results=[sr],
    )
    row = step.to_detail_row(results_dir="results_test", molecules_label="water")
    assert row["winning_molecule"] == "water+water"
    assert row["bo_transfer_enabled"] is True
    assert row["bo_transfer_used"] is True
    assert row["bo_transfer_weight_share"] == pytest.approx(0.2)

    missing_best_key = dataclasses.replace(
        step,
        transfer_by_molecule={
            "water+water": BOTransferInfo(transfer_used=True, transfer_weight_share=0.5)
        },
    )
    with pytest.raises(ValueError, match="transfer info is missing"):
        missing_best_key.to_detail_row(
            results_dir="results_test", molecules_label="water"
        )


def test_saturation_molecule_label_strips_dangling_escape_at_truncation_boundary():
    """Truncating saturation_molecule_label on a ~0/~1 escape boundary strips the dangling '~'."""
    from metalsurfer.models import saturation_molecule_label
    from metalsurfer.result_paths import validate_safe_path_label

    # max_prefix = 180 - len("~h" + 16 hex) = 162; byte 161 is '~' for both inputs.
    for sep_char in ("_", "~"):
        label = saturation_molecule_label(["a" * 161 + sep_char + "b" * 30])
        assert "~~h" not in label
        assert label.startswith("a" * 161 + "~h")
        assert len(label.encode("utf-8")) <= 180
        assert validate_safe_path_label(label) == label


def test_step_to_rows_empty_skip_detail_transfer_precedence_and_oof_column():
    """Empty step rows early-return/skip transfer check, detail row uses
    best_result.molecule, and BOTransferInfo exports bo_oof_failed_rounds.
    """
    from metalsurfer.models import BOTransferInfo, MultiMolSaturationStepResult

    assert BOTransferInfo().to_saturation_columns()["bo_oof_failed_rounds"] == 0

    sr_a = make_screening_result(molecule="A", placement_id=0, energy_adsorption=-1.0)
    # SaturationStepResult.to_rows early-returns [] when all_results is empty even
    # if bo_transfer_enabled=True and transfer is None.
    empty_step = SaturationStepResult(
        step=1,
        molecule="A",
        n_molecules_on_slab=0,
        best_result=sr_a,
        all_results=[],
        bo_transfer_enabled=True,
        transfer=None,
    )
    assert empty_step.to_rows(results_dir="results_test", saturation_molecule="A") == []

    # MultiMolSaturationStepResult.to_rows skips empty per-molecule lists before
    # checking transfer, while still validating molecule path labels.
    info_a = BOTransferInfo(transfer_used=True, oof_failed_rounds=2)
    info_ab = BOTransferInfo(transfer_used=False, oof_failed_rounds=9)
    mm_step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="A+B",
        n_molecules_on_slab=0,
        best_result=sr_a,
        per_molecule_results={"A": [sr_a], "B": []},
        per_molecule_budgets={"A": 2, "B": 0},
        bo_transfer_enabled=True,
        transfer_by_molecule={"A": info_a, "A+B": info_ab},
    )
    rows = mm_step.to_rows(results_dir="results_test", molecules_label="A_B")
    assert len(rows) == 1
    assert rows[0]["molecule"] == "A"
    assert rows[0]["bo_oof_failed_rounds"] == 2

    # to_detail_row uses best_result.molecule ("A"), ignoring "A+B".
    detail = mm_step.to_detail_row(results_dir="results_test", molecules_label="A_B")
    assert detail["bo_transfer_used"] is True
    assert detail["bo_oof_failed_rounds"] == 2

    # Unsafe molecule label still fails path validation.
    bad_mm_step = dataclasses.replace(
        mm_step,
        winning_molecule="A",
        per_molecule_results={"../escape": []},
        per_molecule_budgets={"../escape": 0},
        transfer_by_molecule={},
    )
    with pytest.raises(ValueError):
        bad_mm_step.to_rows(results_dir="results_test", molecules_label="A")


def test_placement_descriptor_and_bo_memory_validation_guards():
    incomplete = dataclasses.replace(
        make_placement_descriptor(placement_id=0),
        x_abs=None,
    )
    with pytest.raises(ValueError, match="requires absolute pose"):
        incomplete.to_row()

    rich_row = make_placement_descriptor(placement_id=0).to_row(include_provenance=True)
    rich_row.pop("initial_site_type")
    with pytest.raises(ValueError, match="missing initial_\\* provenance columns"):
        PlacementDescriptor.from_row(rich_row, placement_index=0)

    mem_a = BOStepMemory(
        observed_X_rows=[{"x": 0.0}],
        observed_y=[-1.0],
        molecule="water",
        smiles="O",
    )
    for overrides, match in (
        ({"molecule": "methane"}, "mixed molecule"),
        ({"smiles": "C"}, "mixed smiles"),
    ):
        other = dataclasses.replace(
            mem_a, observed_X_rows=[{"x": 1.0}], observed_y=[-1.1], **overrides
        )
        with pytest.raises(ValueError, match=match):
            merge_bo_step_memories([mem_a, other])
