"""Tests for workflow validators, process_molecule branches, and I/O helpers."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from scipy.spatial.distance import pdist

from metalsurfer.config import AdsorptionConfig, BOConfig
from metalsurfer.io_results import (
    save_molecule_results,
    save_single_molecule_results,
    save_summary_results,
    screening_run_result,
)
from metalsurfer.models import (
    BindingCampaignResult,
    PlacementSpec,
    ReferenceEnergies,
    ScreeningRunResult,
    build_molecule_summary,
)
from metalsurfer.reporting import (
    BOValidationFailure,
    FilterFailure,
    OptimizationFailure,
    PlacementFailure,
    ReferenceFailure,
    ValidationFailure,
    format_failure_summary_text,
)
from metalsurfer.surface_prep import Substrate, apply_surface_constraints
from metalsurfer.workflow import (
    load_molecules,
    process_molecule,
    process_molecule_bayesian,
)
from metalsurfer.workflow.placement_fill import placement_spec_key
from metalsurfer.workflow.shared import (
    PlacementFailureEvent,
    _build_surface_reference_slab,
    _validate_adsorption,
    _validate_geometry,
)

from .conftest import (
    assert_lines_contain,
    make_placement_descriptor,
    make_placement_spec,
    make_screening_result,
    make_slab,
    make_water,
    mic_delta,
    mock_calculator,
    place_molecule_on_slab,
)


def _run_stubbed_bo(
    *,
    specs: list[PlacementSpec],
    config: AdsorptionConfig,
    eval_return: object = None,
    eval_side_effect=None,
    filter_fn=None,
    patch_filter: bool = True,
    conformers: list[Atoms] | None = None,
    capacity: int | None = None,
    features: pd.DataFrame | None = None,
    valid_indices: list[int] | None = None,
):
    """Run ``process_molecule_bayesian`` with standard placement/eval/feature patches."""
    slab = Substrate(make_slab(), material_type="slab")
    refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
    confs = conformers if conformers is not None else [Atoms("H")]
    cap = len(specs) if capacity is None else capacity
    feat_df = (
        features
        if features is not None
        else pd.DataFrame(
            [{"x": float(i), "y": 0.0, "z": 7.0} for i in range(len(specs))]
        )
    )
    valid_idx = list(range(len(specs))) if valid_indices is None else valid_indices
    eval_patch = (
        patch(
            "metalsurfer.workflow.bayesian._evaluate_placement_batch",
            side_effect=eval_side_effect,
        )
        if eval_side_effect is not None
        else patch(
            "metalsurfer.workflow.bayesian._evaluate_placement_batch",
            MagicMock(return_value=eval_return),
        )
    )
    stack = [
        patch(
            "metalsurfer.workflow.shared.create_conformers_from_smiles",
            MagicMock(return_value=(confs, [0.0] * len(confs))),
        ),
        patch(
            "metalsurfer.workflow.placement_fill.estimate_placement_spec_capacity",
            MagicMock(return_value=cap),
        ),
        patch(
            "metalsurfer.workflow.bayesian.enumerate_placement_specs",
            MagicMock(return_value=specs),
        ),
        eval_patch,
        patch(
            "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
            return_value=(feat_df, valid_idx),
        ),
    ]
    if patch_filter:
        stack.append(
            patch(
                "metalsurfer.workflow.shared.filter_results",
                side_effect=(
                    filter_fn
                    if filter_fn is not None
                    else (lambda results, **_: results)
                ),
            )
        )
    from contextlib import ExitStack

    with ExitStack() as cm:
        for p in stack:
            cm.enter_context(p)
        return process_molecule_bayesian(
            "O",
            "water",
            slab,
            MagicMock(),
            refs,
            ts_model=MagicMock(),
            config=config,
        )


# ---------------------------------------------------------------------------
# Placement retry diversity key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "val_a", "val_b"),
    [
        ("azimuth_in_plane_deg", 0.0, 90.0),
        ("site_type", "atop", "bridge"),
    ],
)
def test_placement_spec_key_distinguishes_fields(field, val_a, val_b):
    a = make_placement_spec(**{field: val_a})
    b = make_placement_spec(**{field: val_b})
    assert placement_spec_key(a) != placement_spec_key(b)
    assert placement_spec_key(a) == placement_spec_key(
        make_placement_spec(**{field: val_a})
    )


# ---------------------------------------------------------------------------
# _validate_geometry
# ---------------------------------------------------------------------------


class TestValidateGeometry:
    def _combined(self, energy=None, forces_max=0.01, min_dist_ok=True):
        slab = make_slab()
        mol = make_water()
        combined = place_molecule_on_slab(
            slab, mol, z_offset=3.0 if min_dist_ok else 0.1
        )
        calc = MagicMock()
        calc.get_potential_energy.return_value = (
            energy if energy is not None else -100.0
        )
        # Deterministic force field: only the last adsorbate atom carries |F|.
        forces = np.zeros((len(combined), 3))
        forces[-1, 2] = float(forces_max)
        calc.get_forces.return_value = forces
        combined.calc = calc
        return combined, slab

    @pytest.mark.parametrize(
        ("energy", "forces_max", "cfg_kwargs", "expect_ok", "reason_substr"),
        [
            (-100.0, 0.01, {}, True, ""),
            (float("nan"), 0.01, {}, False, "non-finite"),
            (float("inf"), 0.01, {}, False, "non-finite"),
            (-100.0, 10.0, {"max_force_convergence": 0.05}, False, "10.000"),
        ],
    )
    def test_energy_and_force_gates(
        self, energy, forces_max, cfg_kwargs, expect_ok, reason_substr
    ):
        combined, _ = self._combined(energy=energy, forces_max=forces_max)
        ok, reason = _validate_geometry(
            combined, AdsorptionConfig(**cfg_kwargs), material_type="slab"
        )
        assert ok is expect_ok
        if reason_substr:
            assert reason_substr in reason
        elif expect_ok:
            assert reason == ""

    def test_atoms_too_close_fails(self):
        slab = make_slab()
        combined = place_molecule_on_slab(slab, make_water(), z_offset=3.0)
        pos = combined.get_positions().copy()
        pos[-1] = pos[-2] + 0.01
        combined.set_positions(pos)
        combined.calc = mock_calculator(energy=-100.0, n_atoms=len(combined))
        config = AdsorptionConfig(min_interatomic_distance=0.5)
        ok, reason = _validate_geometry(combined, config, material_type="slab")
        assert not ok and "too close" in reason
        assert (
            float(np.min(pdist(combined.get_positions())))
            < config.min_interatomic_distance
        )

    @pytest.mark.parametrize(
        ("case", "expect_ok"),
        [
            ("pbc_a_wrap", False),
            ("pbc_xy_wrap", False),
            ("above_cutoff", True),
        ],
    )
    def test_atoms_distance_cutoff_with_pbc(self, case, expect_ok):
        """MIC clash across periodic faces fails; separation above cutoff passes."""
        slab = make_slab()
        cell = np.asarray(slab.get_cell(), dtype=float)
        a_len = float(np.linalg.norm(cell[0]))
        b_len = float(np.linalg.norm(cell[1]))
        cutoff = 0.5
        if case == "pbc_a_wrap":
            positions = [[0.1, 2.0, 8.0], [a_len - 0.1, 2.0, 8.0]]
        elif case == "pbc_xy_wrap":
            positions = [[0.1, 0.1, 8.0], [a_len - 0.1, b_len - 0.1, 8.0]]
        else:
            positions = [[0.1, 0.1, 8.0], [0.1 + cutoff + 0.1, 0.1, 8.0]]
        atoms = Atoms("HH", positions=positions, cell=cell, pbc=[True, True, False])
        atoms.calc = mock_calculator(energy=-100.0, n_atoms=2)
        config = AdsorptionConfig(min_interatomic_distance=cutoff)
        ok, reason = _validate_geometry(atoms, config, material_type="slab")
        assert ok is expect_ok
        if expect_ok:
            assert reason == ""
        else:
            assert "too close" in reason
            delta = atoms.get_positions()[1] - atoms.get_positions()[0]
            mic = mic_delta(delta, cell, pbc=atoms.get_pbc())
            assert float(np.linalg.norm(mic)) < cutoff


# ---------------------------------------------------------------------------
# _validate_adsorption
# ---------------------------------------------------------------------------


class TestValidateAdsorption:
    def test_adsorbed_desorbed_no_adsorbate_and_skip_desorption(self):
        slab = make_slab()
        cfg = AdsorptionConfig(binding_distance_threshold=4.0)
        ok, reason, _ = _validate_adsorption(
            place_molecule_on_slab(slab, make_water(), z_offset=2.5),
            slab,
            cfg,
            material_type="slab",
        )
        assert ok and reason == ""

        far = place_molecule_on_slab(slab, make_water(), z_offset=20.0)
        ok_far, reason_far, _ = _validate_adsorption(
            far, slab, cfg, material_type="slab"
        )
        assert not ok_far and "desorbed" in reason_far

        ok_empty, reason_empty, _ = _validate_adsorption(
            slab, slab, cfg, material_type="slab"
        )
        assert not ok_empty and "no adsorbate" in reason_empty

        ok_skip, reason_skip, _ = _validate_adsorption(
            far,
            slab,
            AdsorptionConfig(
                binding_distance_threshold=4.0, skip_desorption_check=True
            ),
            material_type="slab",
        )
        assert ok_skip and reason_skip == ""

    def test_validate_adsorption_forwards_surface_prefix(self):
        """Saturation slabs may include prior adsorbates; surface_prefix_atoms isolates bare slab."""
        slab_metal = make_slab(symbol="Ru")
        slab_z = float(np.max(slab_metal.get_positions()[:, 2]))
        water = make_water().copy()
        pos = water.get_positions() - np.mean(water.get_positions(), axis=0)
        pos += np.array([5.0, 5.0, slab_z + 10.0])
        water.set_positions(pos)

        covered = slab_metal + Atoms("C", positions=[water.get_positions()[0].copy()])
        covered.set_cell(slab_metal.get_cell())
        covered.set_pbc(slab_metal.get_pbc())
        combined = covered + water
        combined.set_cell(covered.get_cell())
        combined.set_pbc(covered.get_pbc())
        cfg = AdsorptionConfig(binding_distance_threshold=4.0)

        assert _validate_adsorption(combined, covered, cfg, material_type="slab")[0]
        ok, reason, _ = _validate_adsorption(
            combined,
            covered,
            cfg,
            surface_prefix_atoms=len(slab_metal),
            material_type="slab",
        )
        assert not ok and "desorbed" in reason


# ---------------------------------------------------------------------------
# _build_surface_reference_slab
# ---------------------------------------------------------------------------


class TestBuildSurfaceReferenceSlab:
    def test_returns_substrate_only_and_preserves_cell_pbc(self):
        slab_metal = make_slab(symbol="Ru")
        slab_z = float(np.max(slab_metal.get_positions()[:, 2]))
        pre_adsorbed = Atoms("C", positions=[[1.0, 2.0, slab_z + 3.0]])
        slab_with_pre_adsorbate = slab_metal + pre_adsorbed
        slab_with_pre_adsorbate.set_cell(slab_metal.get_cell())
        slab_with_pre_adsorbate.set_pbc(slab_metal.get_pbc())

        ref = _build_surface_reference_slab(
            slab_with_pre_adsorbate,
            base_slab_for_frozen=slab_metal,
            material_type="slab",
        )
        assert len(ref) == len(slab_metal)
        assert set(ref.get_chemical_symbols()) == {"Ru"}
        assert np.allclose(ref.get_cell(), slab_with_pre_adsorbate.get_cell())
        assert np.all(ref.get_pbc() == slab_with_pre_adsorbate.get_pbc())


# ---------------------------------------------------------------------------
# process_molecule — branch coverage
# ---------------------------------------------------------------------------


class TestProcessMolecule:
    def _make_refs(self, mol_name="water"):
        return ReferenceEnergies(
            slab_energy=-200.0,
            molecule_energies={mol_name: -10.0},
        )

    @pytest.mark.parametrize(
        ("smiles", "name", "refs", "expected_stage"),
        [
            (
                "O",
                "water",
                ReferenceEnergies(slab_energy=-200.0),
                "reference",
            ),
            (
                "not_valid!!!",
                "bad",
                ReferenceEnergies(
                    slab_energy=-200.0,
                    molecule_energies={"bad": -10.0},
                ),
                "conformers",
            ),
        ],
    )
    def test_early_failure_paths(self, smiles, name, refs, expected_stage):
        slab = Substrate(make_slab(), material_type="slab")
        config = AdsorptionConfig(num_placements=1, num_conformers=1, seed=42)
        outcome = process_molecule(
            smiles,
            name,
            slab,
            MagicMock(),
            reference_energies=refs,
            config=config,
        )
        assert outcome.results == []
        assert outcome.failure_summary is not None
        assert outcome.failure_summary.stage == expected_stage
        assert name in str(outcome.failure_summary.reason)

    def test_no_conformers_populates_failure_summary(self):
        slab = Substrate(make_slab(), material_type="slab")
        refs = self._make_refs()
        config = AdsorptionConfig(num_placements=1, num_conformers=1, seed=42)
        mock_cfs = MagicMock(return_value=None)
        with patch(
            "metalsurfer.workflow.shared.create_conformers_from_smiles", mock_cfs
        ):
            outcome = process_molecule(
                "O",
                "water",
                slab,
                MagicMock(),
                reference_energies=refs,
                config=config,
            )
        assert outcome.results == []
        assert outcome.failure_summary is not None
        assert outcome.failure_summary.stage == "conformers"

    def test_prepare_substrate_validates_image_separation(self):
        from metalsurfer.exceptions import GeometryValidationError
        from metalsurfer.workflow.shared import prepare_substrate_for_screening

        tiny = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
            cell=[3, 3, 20],
            pbc=[True, True, False],
        )
        slab = Substrate(
            apply_surface_constraints(tiny, material_type="slab"), material_type="slab"
        )
        config = AdsorptionConfig(num_placements=2, num_conformers=1, seed=42)
        big_mol = Atoms("C2", positions=[[0, 0, 0], [5, 0, 0]])
        with pytest.raises(
            GeometryValidationError, match="auto_resize_substrate_for_molecule"
        ):
            prepare_substrate_for_screening(
                slab,
                [big_mol],
                None,
                config,
            )

    def test_bo_failure_events_emit_negative_records(self):
        config = AdsorptionConfig(
            bo=BOConfig(initial_random=1, batch_size=1, total_batches=1),
            num_placements=2,
            num_conformers=1,
            seed=7,
        )
        specs = [make_placement_spec(0, site_index=-1, site_type=None)]
        success = make_screening_result(distance=2.0)
        outcome = _run_stubbed_bo(
            specs=specs,
            config=config,
            eval_return=(
                [success],
                [
                    PlacementFailureEvent(
                        placement_id=0,
                        stage="validation",
                        reason="desorbed (6.20 A)",
                        descriptor=make_placement_descriptor(placement_id=0),
                    )
                ],
            ),
        )
        assert outcome.results is not None
        assert len(outcome.results) == 1
        assert outcome.bo_memory is not None
        assert config.bo.failure_penalty_overrides["validation"] in (
            outcome.bo_memory.observed_y
        )
        assert (
            outcome.bo_memory.observed_y.count(
                config.bo.failure_penalty_overrides["validation"]
            )
            == 1
        )

    def test_bo_deduplicated_results_are_filtered_out(self):
        config = AdsorptionConfig(
            bo=BOConfig(initial_random=1, batch_size=1, total_batches=1),
            num_placements=2,
            num_conformers=1,
            seed=7,
        )
        specs = [make_placement_spec(0, site_index=-1, site_type=None)]
        unique = make_screening_result(distance=2.0)
        duplicate = make_screening_result(
            placement_id=1,
            energy_adsorption=-1.01,
            distance=2.0,
        )

        def _mock_filter(results, **kwargs):
            kwargs["duplicate_results_out"].append(results[1])
            return [results[0]]

        outcome = _run_stubbed_bo(
            specs=specs,
            config=config,
            eval_return=([unique, duplicate], []),
            filter_fn=_mock_filter,
        )

        assert outcome.results is not None
        assert len(outcome.results) == 1
        assert outcome.results[0].placement_id == 0


# ---------------------------------------------------------------------------
# format_failure_summary
# ---------------------------------------------------------------------------


class TestFormatFailureSummary:
    def test_reference_stage(self):
        summary = ReferenceFailure(reason="missing reference energy for H2")
        out = format_failure_summary_text(summary)
        assert_lines_contain(
            out,
            [
                "  Stage: reference",
                "  Reason: missing reference energy for H2",
            ],
        )

    @pytest.mark.parametrize(
        ("summary", "expected_lines", "forbidden_lines"),
        [
            (
                PlacementFailure(n_placements_attempted=50, n_initial_placements=0),
                [
                    "  Stage: placement",
                    "  Placements attempted: 50",
                    "  Initial placements: 0",
                ],
                [],
            ),
            (
                ValidationFailure(
                    n_initial_placements=50,
                    n_optimized=48,
                    n_optimization_failed=2,
                    validation_failures={
                        "desorbed (5.23 A)": 35,
                        "high adsorbate forces: 12.34 eV/A": 8,
                        "E_ads too high: 1.50 eV": 5,
                    },
                ),
                [
                    "  Stage: validation",
                    "  Initial placements: 50",
                    "  Optimized: 48 (2 failed)",
                    "  Passed validation: 0",
                    "    desorbed (5.23 A): 35",
                    "    E_ads too high: 1.50 eV: 5",
                ],
                [],
            ),
            (
                BOValidationFailure(
                    n_evaluated=12,
                    n_valid_results=0,
                    n_candidate_specs=40,
                    n_valid_pool=30,
                ),
                [
                    "  Stage: validation",
                    "  Candidate specs: 40",
                    "  Valid pool: 30",
                    "  BO evaluated: 12",
                    "  BO valid results: 0",
                ],
                ["Initial placements", "Optimized:", "?"],
            ),
            (
                FilterFailure(n_before_filter=5, n_after_filter=0),
                ["  Stage: filter", "  Before filter: 5", "  After filter: 0"],
                [],
            ),
            (
                OptimizationFailure(
                    n_placements_attempted=10,
                    n_initial_placements=10,
                    n_optimized=0,
                    n_optimization_failed=10,
                    validation_failures={"optimizer_crash": 10},
                ),
                [
                    "  Stage: optimization",
                    "  Placements attempted: 10",
                    "  Initial placements: 10",
                    "  Optimized: 0 (10 failed)",
                    "    optimizer_crash: 10",
                ],
                [],
            ),
            (
                OptimizationFailure(n_placements_attempted=20, n_initial_placements=20),
                ["  Stage: optimization", "  Placements attempted: 20"],
                ["Optimized:"],
            ),
        ],
    )
    def test_failure_stage_formatting(self, summary, expected_lines, forbidden_lines):
        out = format_failure_summary_text(summary)
        assert_lines_contain(out, expected_lines)
        for forbidden in forbidden_lines:
            assert forbidden not in out

    def test_binding_campaign_instance_format_failure_summary(self):
        campaign = BindingCampaignResult(
            mode="non_bo",
            surface_type="manual",
            run_results=[],
            molecule_summaries=[],
            total_configurations=0,
            n_molecules=1,
            t_ref_s=0.0,
            t_total_s=0.0,
            failure_summary={"H2": ReferenceFailure(reason="missing ref")},
        )
        out = campaign.format_failure_summary()
        assert "Failures for H2" in out
        assert "missing ref" in out


# ---------------------------------------------------------------------------
# load_molecules
# ---------------------------------------------------------------------------


class TestLoadMolecules:
    @pytest.mark.parametrize(
        (
            "csv_text",
            "skip_existing",
            "summary_text",
            "expected_mols",
            "expected_smiles",
            "expected_status",
        ),
        [
            (
                "O,water\nCCO,ethanol\n",
                False,
                None,
                ["water", "ethanol"],
                ["O", "CCO"],
                "ok",
            ),
            ("O,water\n", False, None, ["water"], ["O"], "ok"),
            ("smiles,molecule\nO,water\n", False, None, ["water"], ["O"], "ok"),
            ("", False, None, [], [], "empty_file"),
            (
                "O,water\nCCO,ethanol\n",
                True,
                "molecule,energy_adsorption\nwater,-1.0\n",
                ["ethanol"],
                ["CCO"],
                "ok",
            ),
            (
                "O,water\nCCO,ethanol\n",
                True,
                None,
                ["water", "ethanol"],
                ["O", "CCO"],
                "ok",
            ),
            (
                "O,water\n",
                True,
                "other_col,val\ngarbage,1\n",
                ["water"],
                ["O"],
                "ok",
            ),
        ],
        ids=[
            "two_rows",
            "single_row",
            "with_header",
            "empty_csv",
            "skip_existing",
            "no_summary_file",
            "missing_column_fallback",
        ],
    )
    def test_load_molecules_cases(
        self,
        workdir,
        csv_text,
        skip_existing,
        summary_text,
        expected_mols,
        expected_smiles,
        expected_status,
    ):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text(csv_text)
        if summary_text is not None:
            results_dir = workdir / "results_manual"
            results_dir.mkdir(exist_ok=True)
            (results_dir / "adsorption_energies_detailed.csv").write_text(summary_text)
        molecules, smiles, status = load_molecules(
            str(csv_path), skip_existing=skip_existing, surface_type="manual"
        )
        assert molecules == expected_mols
        assert smiles == expected_smiles
        assert status == expected_status

    def test_duplicate_names_unreadable_summary_and_single_read(
        self, workdir, monkeypatch
    ):
        dup_csv = workdir / "dup.csv"
        dup_csv.write_text("C,methane\nCC,methane\n")
        with pytest.raises(ValueError, match="duplicate name"):
            load_molecules(str(dup_csv), skip_existing=False)

        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\nCCO,ethanol\nCO,methanol\n")
        results_dir = workdir / "results_manual"
        results_dir.mkdir()
        summary_path = results_dir / "adsorption_energies_detailed.csv"
        pd.DataFrame({"molecule": ["water"], "energy_adsorption": [-1.0]}).to_csv(
            summary_path, index=False
        )
        read_calls = 0
        orig_read_csv = pd.read_csv

        def _counting_read_csv(*args, **kwargs):
            nonlocal read_calls
            read_calls += 1
            return orig_read_csv(*args, **kwargs)

        monkeypatch.setattr(pd, "read_csv", _counting_read_csv)
        molecules, smiles, _ = load_molecules(
            str(csv_path), skip_existing=True, surface_type="manual"
        )
        assert read_calls == 1
        assert set(molecules) == {"ethanol", "methanol"}
        assert len(smiles) == 2

        # Genuinely unreadable (malformed) summary CSV fails loudly with OSError.
        monkeypatch.setattr(pd, "read_csv", orig_read_csv)
        summary_path.write_text('a,b\n"unterminated,water\n')
        with pytest.raises(OSError, match="unreadable"):
            load_molecules(str(csv_path), skip_existing=True, surface_type="manual")


# ---------------------------------------------------------------------------
# save_summary_results
# ---------------------------------------------------------------------------


class TestSaveSummaryResults:
    def test_writes_detailed_and_summary_csv(self, workdir):
        results = [
            make_screening_result(
                molecule="water", placement_id=0, energy_adsorption=-1.5
            ),
            make_screening_result(
                molecule="water", placement_id=1, energy_adsorption=-2.0
            ),
        ]
        rr = ScreeningRunResult(
            molecule="water",
            results=results,
            summary=build_molecule_summary("water", results),
        )
        save_summary_results(
            [rr],
            surface_type="test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        detailed = workdir / "results_test" / "adsorption_energies_detailed.csv"
        summary_path = workdir / "results_test" / "adsorption_energy_summary.csv"
        assert detailed.exists() and summary_path.exists()
        df = pd.read_csv(summary_path)
        assert list(df["molecule"]) == ["water"]
        detail_df = pd.read_csv(detailed)
        assert (
            "xyz_path" in detail_df.columns and "poscar_path" not in detail_df.columns
        )
        assert "conformer_000.xyz" in detail_df.iloc[0]["xyz_path"]

    def test_empty_results_no_crash(self, workdir):
        cfg = AdsorptionConfig()
        save_summary_results([], surface_type="empty", config=cfg, material_type="slab")
        save_single_molecule_results(
            "water", [], surface_type="empty", config=cfg, material_type="slab"
        )
        assert not (
            workdir / "results_empty" / "adsorption_energies_detailed.csv"
        ).exists()

    def test_detailed_csv_includes_placement_descriptor_columns(self, workdir):
        """Lean detailed CSV keeps pose features; provenance needs the knob."""
        descriptor = make_placement_descriptor(
            orientation_type="vertical",
            x=1.0,
            y=2.0,
            shape="linear",
        )
        results = [
            make_screening_result(
                energy_adsorption=-1.5,
                placement_descriptor=descriptor,
            ),
        ]
        rr = ScreeningRunResult(
            molecule="water",
            results=results,
            summary=build_molecule_summary("water", results),
        )
        save_summary_results(
            [rr],
            surface_type="test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        detail_df = pd.read_csv(
            workdir / "results_test" / "adsorption_energies_detailed.csv"
        )
        assert "conformer_index" in detail_df.columns
        assert "x_abs" in detail_df.columns
        assert "quat_w" in detail_df.columns
        assert "orientation_type" not in detail_df.columns
        assert "site_type" not in detail_df.columns
        assert "shape" not in detail_df.columns
        assert "initial_orientation_type" not in detail_df.columns

        save_summary_results(
            [rr],
            surface_type="test_rich",
            config=AdsorptionConfig(export_placement_provenance=True),
            material_type="slab",
        )
        rich_df = pd.read_csv(
            workdir / "results_test_rich" / "adsorption_energies_detailed.csv"
        )
        assert "initial_orientation_type" in rich_df.columns
        assert "initial_site_type" in rich_df.columns
        assert "initial_shape" in rich_df.columns
        assert rich_df.iloc[0]["initial_orientation_type"] == "vertical"
        assert rich_df.iloc[0]["initial_shape"] == "linear"


# ---------------------------------------------------------------------------
# save_single_molecule_results
# ---------------------------------------------------------------------------


class TestSaveSingleMoleculeResults:
    @pytest.mark.parametrize(
        ("surface_type", "write_vasp", "write_csv", "expect_poscar", "expect_csv"),
        [
            ("single_test", False, True, False, True),
            ("vasp_test", True, True, True, True),
            ("no_csv_test", False, False, False, False),
        ],
    )
    def test_save_single_molecule_outputs(
        self, workdir, surface_type, write_vasp, write_csv, expect_poscar, expect_csv
    ):
        results = [make_screening_result(energy_adsorption=-1.5, distance=2.5)]
        save_single_molecule_results(
            "water",
            results,
            surface_type=surface_type,
            write_csv=write_csv,
            config=AdsorptionConfig(write_vasp_inputs=write_vasp),
            material_type="slab",
        )
        base = workdir / f"results_{surface_type}"
        assert (base / "xyz_structures/water_all/conformer_000.xyz").exists()
        assert (
            base / "vasp_inputs/water_all/conformer_000/POSCAR"
        ).exists() is expect_poscar
        assert (base / "adsorption_energies_detailed.csv").exists() is expect_csv
        assert (base / "adsorption_energy_summary.csv").exists() is expect_csv

    def test_campaign_two_molecules_combined_csv(self, workdir):
        water_results = [make_screening_result(energy_adsorption=-1.5)]
        other_results = [
            make_screening_result(
                molecule="other", energy_adsorption=-1.0, distance=2.6
            )
        ]
        st = "campaign_test"
        config = AdsorptionConfig()
        save_single_molecule_results(
            "water",
            water_results,
            surface_type=st,
            write_csv=False,
            config=config,
            material_type="slab",
        )
        save_single_molecule_results(
            "other",
            other_results,
            surface_type=st,
            write_csv=False,
            config=config,
            material_type="slab",
        )
        combined = [
            screening_run_result("water", water_results),
            screening_run_result("other", other_results),
        ]
        save_summary_results(
            combined, surface_type=st, config=config, material_type="slab"
        )
        detailed_csv = workdir / f"results_{st}" / "adsorption_energies_detailed.csv"
        summary_csv = workdir / f"results_{st}" / "adsorption_energy_summary.csv"
        df = pd.read_csv(detailed_csv)
        sdf = pd.read_csv(summary_csv)
        assert set(df["molecule"].unique()) == {"water", "other"}
        assert len(sdf) == 2
        assert set(sdf["molecule"]) == {"water", "other"}


# ---------------------------------------------------------------------------
# save_molecule_results
# ---------------------------------------------------------------------------


class TestSaveMoleculeResults:
    @pytest.mark.parametrize(
        ("surface_type", "write_vasp"),
        [("test", False), ("vasp_test", True)],
    )
    def test_writes_xyz_and_optional_vasp(self, workdir, surface_type, write_vasp):
        entry = make_screening_result(energy_adsorption=-1.5)
        save_molecule_results(
            "water",
            [entry],
            surface_type=surface_type,
            config=AdsorptionConfig(write_vasp_inputs=write_vasp),
        )
        base = workdir / f"results_{surface_type}"
        assert (base / "xyz_structures/water_all/conformer_000.xyz").exists()
        vasp_dir = base / "vasp_inputs/water_all/conformer_000"
        if write_vasp:
            assert (vasp_dir / "POSCAR").exists()
            assert (vasp_dir / "INCAR").exists()
            assert (vasp_dir / "KPOINTS").exists()
        else:
            assert not vasp_dir.exists()


# ---------------------------------------------------------------------------
# Hardening regressions: NaN gates, molecule normalization/skip, BO post-filter
# ---------------------------------------------------------------------------


def test_nan_validation_gates_reject_non_finite_positions_forces_distance_and_eads():
    from metalsurfer.workflow.shared import _evaluate_optimized_candidate

    slab = make_slab()
    config = AdsorptionConfig()

    # NaN position
    bad_pos = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    pos = bad_pos.get_positions().copy()
    pos[-1, 0] = float("nan")
    bad_pos.set_positions(pos)
    bad_pos.calc = mock_calculator(energy=-100.0, n_atoms=len(bad_pos))
    ok, reason = _validate_geometry(bad_pos, config, material_type="slab")
    assert not ok and "non-finite" in reason

    # NaN adsorbate force
    bad_force = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    f_arr = np.zeros((len(bad_force), 3))
    f_arr[-1, 2] = float("nan")
    calc_f = MagicMock()
    calc_f.get_potential_energy.return_value = -100.0
    calc_f.get_forces.return_value = f_arr
    bad_force.calc = calc_f
    ok, reason = _validate_geometry(bad_force, config, material_type="slab")
    assert not ok and "non-finite" in reason

    # NaN distance in _validate_adsorption
    ok, reason, dist = _validate_adsorption(bad_pos, slab, config, material_type="slab")
    assert not ok and "non-finite" in reason and dist is None

    # NaN E_ads in _evaluate_optimized_candidate
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    good.calc = mock_calculator(energy=-100.0, n_atoms=len(good))
    res, fail = _evaluate_optimized_candidate(
        opt_atoms=good,
        placement_id=0,
        descriptor=make_placement_descriptor(placement_id=0),
        molecule_name="water",
        slab_atoms=slab,
        config=config,
        E_slab=float("nan"),
        E_mol=-10.0,
        material_type="slab",
    )
    assert res is None and fail is not None and "non-finite" in fail.reason


def test_normalize_molecule_pairs_handles_tuple_of_pairs_and_validates():
    from metalsurfer.workflow.shared import _normalize_molecule_pairs

    assert _normalize_molecule_pairs((" O ", " water ")) == [("O", "water")]
    assert _normalize_molecule_pairs((("O", "water"), ("C", "methane"))) == [
        ("O", "water"),
        ("C", "methane"),
    ]
    with pytest.raises(ValueError, match="non-empty string"):
        _normalize_molecule_pairs(("   ", "water"))
    with pytest.raises(ValueError, match="molecule_name"):
        _normalize_molecule_pairs(("O", "../escape"))


def test_select_molecules_skips_nan_avoids_zero_warning_and_checks_multi_mol_combo(
    workdir, caplog
):
    import logging

    from metalsurfer.models import saturation_molecule_label
    from metalsurfer.workflow.shared import (
        _normalize_molecules_input,
        _select_molecules_for_processing,
    )

    results_dir = workdir / "results_sel_test"
    results_dir.mkdir()
    combo = saturation_molecule_label(["water", "CO2"])
    pd.DataFrame({"molecules": [combo, np.nan], "molecule": [np.nan, "other"]}).to_csv(
        results_dir / "saturation_summary.csv", index=False
    )

    # No match → must NOT emit "Skipped 0" warning.
    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.shared"):
        mols, _, status = _select_molecules_for_processing(
            all_molecules=["ethanol"],
            all_smiles=["CCO"],
            skip_existing=True,
            skip_saturation_file=True,
            results_dir=results_dir,
        )
    assert mols == ["ethanol"] and status == "ok"
    assert not any("Skipped 0" in r.getMessage() for r in caplog.records)

    # Multi-molecule combo label is skipped when present.
    pairs, status, _ = _normalize_molecules_input(
        [("O", "water"), ("O=C=O", "CO2")],
        skip_existing=False,
        surface_type="sel_test",
        skip_saturation_file=True,
        multi_molecule_saturation=True,
    )
    assert pairs == [] and status == "all_skipped"


def test_load_molecules_rejects_path_traversal_name(workdir):
    csv_path = workdir / "smiles.csv"
    csv_path.write_text("O,../escape\n")
    with pytest.raises(ValueError, match="molecule_name"):
        load_molecules(str(csv_path), skip_existing=False)


def test_compute_slab_energy_does_not_reuse_torchsim_cache_for_ase_calc():
    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.workflow.shared import _compute_slab_energy

    slab = make_slab()
    ts_calc = MagicMock(spec=TorchSimCalculator)
    ts_calc._model = None
    ts_calc.results = {"energy": -999.0}
    ts_calc.check_state.return_value = False
    slab.calc = ts_calc

    ase_calc = MagicMock()
    ase_calc.get_potential_energy.return_value = -42.5
    energy = _compute_slab_energy(slab, ase_calc, label="test")
    assert energy == pytest.approx(-42.5)


def test_validate_geometry_checks_unfrozen_substrate_and_prior_adsorbate_forces():
    bare = make_slab()
    covered = place_molecule_on_slab(bare, make_water(), z_offset=2.5, x_shift=2.5)
    combined = place_molecule_on_slab(covered, make_water(), z_offset=2.5, x_shift=7.0)
    forces = np.zeros((len(combined), 3))
    # High force on earlier committed saturation adsorbate (index len(bare)).
    forces[len(bare), 2] = 5.0
    calc = MagicMock()
    calc.get_potential_energy.return_value = -100.0
    calc.get_forces.return_value = forces
    combined.calc = calc
    config = AdsorptionConfig(max_force_convergence=0.05)

    ok, reason = _validate_geometry(
        combined,
        config,
        material_type="slab",
        frozen_indices=range(len(bare)),
    )
    assert not ok
    assert "forces" in reason

    # High force on a frozen bottom-layer atom is ignored.
    forces_frozen = np.zeros((len(combined), 3))
    forces_frozen[0, 2] = 50.0
    calc.get_forces.return_value = forces_frozen
    ok_frozen, reason_frozen = _validate_geometry(
        combined,
        config,
        material_type="slab",
        frozen_indices=range(len(bare)),
    )
    assert ok_frozen and reason_frozen == ""


def test_resolve_saturation_omega_shifts_rejects_bad_types_and_accepts_numpy_reals():
    from metalsurfer.workflow.shared import resolve_saturation_omega_shifts

    assert resolve_saturation_omega_shifts(["A", "B"], np.float32(0.25)) == {
        "A": pytest.approx(0.25),
        "B": pytest.approx(0.25),
    }
    assert resolve_saturation_omega_shifts(
        ["A", "B"], [np.int64(1), np.float32(-0.5)]
    ) == {
        "A": pytest.approx(1.0),
        "B": pytest.approx(-0.5),
    }
    for bad in (True, np.bool_(False), "0.5", b"0.5", [True, 0.0]):
        with pytest.raises(ValueError, match="saturation_omega_shift"):
            resolve_saturation_omega_shifts(["A", "B"], bad)


def test_prepare_molecule_screening_empty_conformers_returns_conformer_failure():
    from metalsurfer.reporting import ConformerFailure
    from metalsurfer.workflow.shared import (
        ScreeningPrepareRequest,
        _prepare_molecule_screening,
    )

    slab = Substrate(make_slab(), material_type="slab")
    refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
    ctx, failure, resolved_ref = _prepare_molecule_screening(
        ScreeningPrepareRequest(
            smiles="O",
            molecule_name="water",
            slab=slab,
            calculator=MagicMock(),
            reference_energies=refs,
            ts_model=None,
            config=AdsorptionConfig(num_placements=2),
            conformers=[],
        )
    )
    assert ctx is None
    assert isinstance(failure, ConformerFailure)
    assert "water" in failure.reason
    assert resolved_ref == "O"


@pytest.mark.parametrize("include_negatives", [True, False])
def test_bo_run_batch_penalizes_or_drops_decomposed_before_subsequent_batches(
    include_negatives: bool,
):
    """Decomposed batch poses must not poison best_energy or observed_y before next batch."""
    config = AdsorptionConfig(
        bo=BOConfig(
            initial_random=1,
            batch_size=1,
            total_batches=1,
            include_failure_negatives=include_negatives,
        ),
        num_placements=2,
        num_conformers=1,
        seed=7,
    )
    specs = [
        make_placement_spec(i, site_index=-1, site_type=None, tilt_deg=float(i * 15.0))
        for i in range(2)
    ]
    # Pose 0: decomposed water (H pulled 6 A away from O) with super-low bogus E_ads.
    bare = make_slab()
    broken_water = make_water().copy()
    pos = broken_water.get_positions().copy()
    pos[1, 0] += 6.0
    broken_water.set_positions(pos)
    decomposed = make_screening_result(
        placement_id=0,
        energy_adsorption=-9.9,
        atoms=place_molecule_on_slab(bare, broken_water, z_offset=2.5),
        slab_size=len(bare),
        distance=2.0,
    )
    intact = make_screening_result(
        placement_id=1,
        energy_adsorption=-0.8,
        atoms=place_molecule_on_slab(bare, make_water(), z_offset=2.5, x_shift=6.0),
        slab_size=len(bare),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=1, tilt_deg=15.0),
    )
    by_pid = {0: decomposed, 1: intact}

    outcome = _run_stubbed_bo(
        specs=specs,
        config=config,
        conformers=[make_water()],
        eval_side_effect=lambda batch_specs, *_a, **_k: (
            [by_pid[s.placement_index] for s in batch_specs],
            [],
        ),
        patch_filter=False,
    )

    assert len(outcome.results) == 1
    assert outcome.results[0].placement_id == 1
    assert outcome.bo_memory is not None
    assert outcome.bo_memory.best_energy == pytest.approx(-0.8)
    assert -9.9 not in outcome.bo_memory.observed_y
    assert outcome.bo_memory.molecule == "water"
    assert outcome.bo_memory.smiles == "O"
    filter_pen = float(config.bo.failure_penalty_overrides["filter"])
    if include_negatives:
        assert filter_pen in outcome.bo_memory.observed_y
        assert outcome.bo_memory.observed_is_penalty is not None
        assert any(outcome.bo_memory.observed_is_penalty)
    else:
        assert outcome.bo_memory.observed_y == [pytest.approx(-0.8)]


def test_charge_spin_forwarding_and_unconstrained_substrate_forces():
    from ase.calculators.singlepoint import SinglePointCalculator

    from metalsurfer.workflow import composite as comp_mod
    from metalsurfer.workflow.shared import _combine_slab_adsorbate

    # Non-PBC nanoparticle: tracks charge and spin multiplicities accurately.
    np_cluster = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], pbc=False)
    np_cluster.info["charge"] = 1
    np_cluster.info["spin"] = 2
    o2 = Atoms("O2", positions=[[0.0, 0.0, 2.5], [0.0, 0.0, 3.71]])
    o2.info["charge"], o2.info["spin"] = -1, 3
    combined = _combine_slab_adsorbate(np_cluster, o2)
    assert combined.info["charge"] == 0 and combined.info["spin"] == 4

    oh1 = Atoms("OH", positions=[[0.0, 0.0, 2.5], [0.0, 0.0, 3.47]])
    oh1.info["charge"], oh1.info["spin"] = 0, 2
    oh2 = Atoms("OH", positions=[[2.0, 0.0, 2.5], [2.0, 0.0, 3.47]])
    oh2.info["charge"], oh2.info["spin"] = 1, 2
    comp = comp_mod.build_composite_candidate(np_cluster, [oh1, oh2])
    assert comp.info["charge"] == 2 and comp.info["spin"] == 4

    # Sliced stubs from _combine_slab_adsorbate must NOT multiply cluster charge/spin by (n+1).
    stub1 = make_screening_result(
        atoms=_combine_slab_adsorbate(np_cluster, oh1), slab_size=len(np_cluster)
    )
    stub2 = make_screening_result(
        atoms=_combine_slab_adsorbate(np_cluster, oh2), slab_size=len(np_cluster)
    )
    comp_from_stubs = comp_mod.build_composite_candidate(
        np_cluster,
        [
            comp_mod._extract_adsorbate_for_composite(stub1, np_cluster),
            comp_mod._extract_adsorbate_for_composite(stub2, np_cluster),
        ],
    )
    assert comp_from_stubs.info["charge"] == 2 and comp_from_stubs.info["spin"] == 4

    # Periodic (PBC) slabs must always remain neutral without charge/spin metadata.
    slab = make_slab(nx=2, ny=2)
    slab.info["charge"] = 1
    slab.info["spin"] = 2
    pbc_comb = _combine_slab_adsorbate(slab, o2)
    assert "charge" not in pbc_comb.info and "spin" not in pbc_comb.info
    pbc_comp = comp_mod.build_composite_candidate(slab, [oh1, oh2])
    assert "charge" not in pbc_comp.info and "spin" not in pbc_comp.info

    # Un-annotated nanoparticle also stays un-annotated.
    bare_np = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], pbc=False)
    ethene = Atoms("C2", positions=[[0.0, 0.0, 2.5], [1.33, 0.0, 2.5]])
    ethene.info["charge"], ethene.info["spin"] = 0, 1
    bare_comb = _combine_slab_adsorbate(bare_np, ethene)
    assert "charge" not in bare_comb.info and "spin" not in bare_comb.info

    # Unconstrained substrates enforce max_force_convergence on substrate atoms too.
    slab.set_constraint([])
    unc = slab + Atoms(
        "H", positions=[[1.0, 1.0, float(np.max(slab.positions[:, 2])) + 1.8]]
    )
    unc.set_constraint([])
    forces = np.zeros((len(unc), 3), dtype=float)
    forces[0, 2] = 0.50
    unc.calc = SinglePointCalculator(unc, energy=-10.0, forces=forces)
    ok, reason = _validate_geometry(
        unc, AdsorptionConfig(max_force_convergence=0.05), material_type="slab"
    )
    assert not ok and "high unfrozen forces" in reason

    # Unconstrained frozen_reference must not fall back to stale FixAtoms on opt_atoms.
    from ase.constraints import FixAtoms

    from metalsurfer.workflow.shared import _validate_relaxed_structure_common

    constrained_opt = unc.copy()
    constrained_opt.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    constrained_opt.calc = SinglePointCalculator(
        constrained_opt, energy=-10.0, forces=forces
    )
    ok_common, stage_common, reason_common = _validate_relaxed_structure_common(
        constrained_opt,
        slab,
        AdsorptionConfig(max_force_convergence=0.05),
        material_type="slab",
    )
    assert not ok_common and stage_common == "geometry"
    assert "high unfrozen forces" in reason_common


def test_read_molecules_csv_strips_utf8_bom_header(tmp_path):
    """Excel UTF-8-with-BOM CSV header must be stripped and recognized cleanly."""
    from metalsurfer.workflow.shared import _read_molecules_csv

    csv_path = tmp_path / "mols.csv"
    csv_path.write_bytes("\ufeffsmiles,name\nO,water\n".encode())
    smiles, names = _read_molecules_csv(str(csv_path))
    assert smiles == ["O"]
    assert names == ["water"]


def test_compute_slab_energy_strips_periodic_charge_spin_and_skips_stale_cache():
    """Periodic slab energy strips charge/spin and avoids reusing stale cached energy."""
    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.workflow.shared import _compute_slab_energy

    class _FakeTSCalc(TorchSimCalculator):
        def __init__(self, model, *, energy: float):
            self._model = model
            self.results = {"energy": energy}
            self.seen_info: list[dict] = []

        def check_state(self, atoms, tol=1e-15):
            del atoms, tol
            return []

        def get_potential_energy(self, atoms=None, **_kwargs):
            assert atoms is not None
            self.seen_info.append(dict(atoms.info))
            return -123.4

    model = object()
    slab = make_slab(nx=2, ny=2)
    slab.info["charge"] = 1
    slab.info["spin"] = 2
    stale_calc = _FakeTSCalc(model, energy=-999.0)
    slab.calc = stale_calc
    fresh_calc = _FakeTSCalc(model, energy=-123.4)

    energy = _compute_slab_energy(slab, fresh_calc, label="periodic_slab")
    assert energy == pytest.approx(-123.4)
    assert len(fresh_calc.seen_info) == 1
    assert "charge" not in fresh_calc.seen_info[0]
    assert "spin" not in fresh_calc.seen_info[0]
    # Clean periodic slab without charge/spin still reuses cached TorchSim energy.
    clean_slab = make_slab(nx=2, ny=2)
    clean_slab.calc = _FakeTSCalc(model, energy=-250.0)
    cached_energy = _compute_slab_energy(clean_slab, fresh_calc, label="clean_slab")
    assert cached_energy == pytest.approx(-250.0)


def test_propagate_charge_and_spin_on_unannotated_cluster():
    """Un-annotated non-PBC cluster propagates nonzero charge / open-shell adsorbate spin."""
    from metalsurfer.workflow import composite as comp_mod
    from metalsurfer.workflow.shared import _combine_slab_adsorbate

    bare_np = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], pbc=False)

    anion = Atoms("OH", positions=[[0.0, 0.0, 2.5], [0.0, 0.0, 3.47]])
    anion.info["charge"], anion.info["spin"] = -1, 1
    comb_anion = _combine_slab_adsorbate(bare_np, anion)
    assert comb_anion.info["charge"] == -1
    assert "spin" not in comb_anion.info

    radical = Atoms("OH", positions=[[0.0, 0.0, 2.5], [0.0, 0.0, 3.47]])
    radical.info["charge"], radical.info["spin"] = 0, 2
    comb_rad = _combine_slab_adsorbate(bare_np, radical)
    assert "charge" not in comb_rad.info
    assert comb_rad.info["spin"] == 2

    charged_rad = Atoms("O2", positions=[[0.0, 0.0, 2.5], [0.0, 0.0, 3.71]])
    charged_rad.info["charge"], charged_rad.info["spin"] = -1, 2
    comb_both = _combine_slab_adsorbate(bare_np, charged_rad)
    assert comb_both.info["charge"] == -1
    assert comb_both.info["spin"] == 2

    # Multi-adsorbate composite on un-annotated cluster sums charges and unpaired spins.
    comp = comp_mod.build_composite_candidate(bare_np, [radical, charged_rad])
    assert comp.info["charge"] == -1
    assert comp.info["spin"] == 3


def test_maybe_write_initial_placements_step_prefix_and_shared_polish(workdir, caplog):
    """Verify step/batch debug XYZ naming, Sequence normalization, and corrupted CSV log."""
    import logging
    from collections import UserList

    from metalsurfer.workflow.shared import (
        _maybe_write_initial_placements,
        _normalize_molecule_pairs,
        _select_molecules_for_processing,
    )

    cfg = AdsorptionConfig(debug_write_initial_placements=True)
    atoms = make_slab(nx=2, ny=2)
    _maybe_write_initial_placements(
        [atoms], [0], config=cfg, surface_type="step_dbg", molecule_name="water"
    )
    _maybe_write_initial_placements(
        [atoms],
        [0],
        config=cfg,
        surface_type="step_dbg",
        molecule_name="water",
        step=1,
    )
    _maybe_write_initial_placements(
        [atoms],
        [0],
        config=cfg,
        surface_type="step_dbg",
        molecule_name="water",
        step=2,
        batch_prefix="batch01",
    )
    xyz_dir = workdir / "results_step_dbg" / "xyz_structures" / "water_all"
    assert (xyz_dir / "initial_000.xyz").exists()
    assert (xyz_dir / "step01_initial_000.xyz").exists()
    assert (xyz_dir / "step02_batch01_initial_000.xyz").exists()

    # Custom Sequence accepted; str/bytes rejected.
    assert _normalize_molecule_pairs(UserList([("O", "water")])) == [("O", "water")]
    with pytest.raises(TypeError, match="must be a.*pair or sequence"):
        _normalize_molecule_pairs("O")  # type: ignore[arg-type]

    # Corrupted existing summary must not log misleading "No existing summary at".
    res_dir = workdir / "corrupt_res"
    res_dir.mkdir()
    summary = res_dir / "adsorption_energies_detailed.csv"
    summary.write_text("", encoding="utf-8")
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.workflow.shared"):
        mols, _, status = _select_molecules_for_processing(
            all_molecules=["water"],
            all_smiles=["O"],
            skip_existing=True,
            skip_saturation_file=False,
            results_dir=res_dir,
        )
    assert mols == ["water"] and status == "ok"
    assert not any("No existing summary at" in r.message for r in caplog.records)


def test_linear_omega_shift_ranking_cryogenic_temperatures_exact_finite():
    """Linear omega_shift avoids exp(δ/kT) overflow/underflow at T=10 K and T=20 K."""
    from metalsurfer._numeric_defaults import STANDARD_PRESSURE_BAR
    from metalsurfer.workflow.shared import (
        adsorption_ranking_energy,
        joint_config_ranking_energy,
        omega_sort_key,
        resolve_saturation_omega_shifts,
        result_ranking_energy,
        tuplet_ranking_energy,
    )

    acts = {"A": 1.0, "B": 1.0}
    shifts_pos = resolve_saturation_omega_shifts(["A", "B"], 0.7)
    assert shifts_pos == {"A": 0.7, "B": 0.7}

    # T = 10 K, δ = 0.7 eV -> δ / kT ~ 812 (exp overflows float64).
    omega_pos = adsorption_ranking_energy(
        -0.5, 1.0, 10.0, STANDARD_PRESSURE_BAR, omega_shift=0.7
    )
    assert np.isfinite(omega_pos)
    assert omega_pos == pytest.approx(-1.2)
    assert tuplet_ranking_energy(
        -1.0,
        ["A", "B"],
        acts,
        10.0,
        STANDARD_PRESSURE_BAR,
        omega_shift_by_molecule=shifts_pos,
    ) == pytest.approx(-2.4)

    # T = 20 K, δ = -1.3 eV -> δ / kT ~ -754 (exp underflows float64).
    shifts_neg = resolve_saturation_omega_shifts(["A", "B"], (-1.3, 0.0))
    omega_neg = adsorption_ranking_energy(
        -0.5, 1.0, 20.0, STANDARD_PRESSURE_BAR, omega_shift=-1.3
    )
    assert np.isfinite(omega_neg)
    assert omega_neg == pytest.approx(0.8)

    slab = make_slab(nx=2, ny=2)
    res_a = make_screening_result(
        molecule="A",
        placement_id=0,
        energy_adsorption=-0.5,
        atoms=slab,
        slab_size=len(slab),
    )
    res_b = make_screening_result(
        molecule="B",
        placement_id=1,
        energy_adsorption=-0.2,
        atoms=slab,
        slab_size=len(slab),
    )
    assert result_ranking_energy(
        res_a, acts, 20.0, STANDARD_PRESSURE_BAR, omega_shift_by_molecule=shifts_neg
    ) == pytest.approx(0.8)
    assert joint_config_ranking_energy(
        [res_a, res_b],
        activity_by_molecule=acts,
        temperature=20.0,
        pressure=STANDARD_PRESSURE_BAR,
        omega_shift_by_molecule=shifts_neg,
    ) == pytest.approx(-0.7 - (-1.3))
    ordered = sorted(
        [res_a, res_b],
        key=omega_sort_key(
            acts, 20.0, STANDARD_PRESSURE_BAR, omega_shift_by_molecule=shifts_neg
        ),
    )
    assert [r.molecule for r in ordered] == ["B", "A"]


@pytest.mark.parametrize("transfer_mode", ["weighted", "cumulative_refit"])
def test_bo_acquisition_state_tracks_observed_trial_ids_and_passes_groups(
    monkeypatch, transfer_mode: str
):
    """_BOAcquisitionState records one trial_id per pack and forwards groups to transfer."""
    from metalsurfer.config import BOTransferConfig
    from metalsurfer.ml.bayesian.transfer import TransferSurrogateResult
    from metalsurfer.models import BOStepMemory
    from metalsurfer.workflow import bayesian as bayes_mod
    from metalsurfer.workflow.bayesian import (
        _BOAcquisitionState,
        _build_round_surrogate,
        _TransferRoundState,
    )

    state = _BOAcquisitionState()
    assert state.trial_groups() is None
    # Two joint packs of size 2 + one single-row trial -> trial ids [0, 0, 1, 1, 2].
    state.record_trial([{"x": 0.0}, {"x": 1.0}], -1.0)
    state.record_trial([{"x": 2.0}, {"x": 3.0}], -0.8)
    state.record_trial([{"x": 4.0}], -0.5)
    assert state.n_independent_trials == 3
    assert state.observed_trial_ids == [0, 0, 1, 1, 2]
    assert state.trial_groups() == [0, 0, 1, 1, 2]

    captured_groups: list[object] = []

    def _fake_transfer(*_args, **kwargs):
        captured_groups.append(kwargs.get("groups"))
        return TransferSurrogateResult(
            surrogate=MagicMock(),
            transfer_used_this_round=True,
            transfer_disabled=False,
            transfer_disabled_reason=None,
            transfer_bad_rounds=0,
            transfer_mae_delta=0.0,
            transfer_weight_share=0.2,
        )

    target_name = (
        "build_cumulative_refit_surrogate"
        if transfer_mode == "cumulative_refit"
        else "build_transfer_surrogate"
    )
    monkeypatch.setattr(bayes_mod, target_name, _fake_transfer)

    # Add enough independent trials to satisfy RESIDUAL_OOF_MIN_SAMPLES.
    for i in range(6):
        state.record_trial([{"x": float(10 + i)}, {"x": float(20 + i)}], -0.2 * i)

    cfg = AdsorptionConfig(
        bo=BOConfig(
            transfer=BOTransferConfig(
                enabled=True,
                mode=transfer_mode,
                min_step_observations=3,
            )
        )
    )
    prior_mem = BOStepMemory(
        observed_X_rows=[{"x": 0.5}, {"x": 1.5}],
        observed_y=[-0.9, -0.4],
    )
    _build_round_surrogate(
        X_current=pd.DataFrame(state.observed_X_rows),
        y_current=np.asarray(state.observed_y, dtype=float),
        transfer_memory=prior_mem,
        state=_TransferRoundState(),
        config=cfg,
        current_is_penalty=state.penalty_flags(),
        n_independent_trials=state.n_independent_trials,
        current_groups=state.trial_groups(),
    )
    assert captured_groups == [state.observed_trial_ids]


def test_optimize_isolated_conformers_ase_error_and_fallback_paths():
    """Cover non-finite coords, missing-forces fallback, NaN energy, and RuntimeError."""
    from ase import Atoms
    from ase.calculators.calculator import PropertyNotImplementedError

    from metalsurfer.workflow.reference import _optimize_isolated_conformers_ase
    from tests.conftest import StubCalculator

    bad_pos = Atoms("H", positions=[[float("nan"), 0.0, 0.0]])
    good = Atoms("H", positions=[[0.0, 0.0, 0.0]])

    class _NoForcesCalc(StubCalculator):
        def get_forces(self, atoms=None):
            raise PropertyNotImplementedError("no forces")

    res_noforce = _optimize_isolated_conformers_ase(
        [bad_pos, good], [0.0, 0.0], _NoForcesCalc(energy=-1.5), fmax=0.05, steps=2
    )
    assert res_noforce[0] is None
    assert res_noforce[1] is not None and res_noforce[1][1] == pytest.approx(-1.5)

    assert _optimize_isolated_conformers_ase(
        [good], [0.0], StubCalculator(energy=float("nan")), fmax=0.05, steps=1
    ) == [None]

    assert _optimize_isolated_conformers_ase(
        [good],
        [0.0],
        StubCalculator(fail_exc=RuntimeError("isolated boom")),
        fmax=0.05,
        steps=1,
    ) == [None]


def test_fit_round_surrogate_forwards_groups_without_transfer(monkeypatch):
    """Non-transfer surrogate fit forwards current_groups to train_surrogate (#20)."""
    import metalsurfer.workflow.bayesian as bo_mod
    from metalsurfer.config import BOTransferConfig

    captured: dict[str, object] = {}

    def _spy_train(X, y, **kwargs):
        captured["groups"] = kwargs.get("groups")
        return object()

    monkeypatch.setattr(bo_mod, "train_surrogate", _spy_train)
    cfg = AdsorptionConfig(bo=BOConfig(transfer=BOTransferConfig(enabled=False)))
    state = bo_mod._TransferRoundState()
    groups = [0, 0, 1, 1]
    _surr, transfer_active = bo_mod._build_round_surrogate(
        X_current=pd.DataFrame([{"x": float(i)} for i in range(4)]),
        y_current=np.array([-1.0, -1.0, -0.5, -0.5]),
        config=cfg,
        transfer_memory=None,
        state=state,
        current_groups=groups,
    )
    assert transfer_active is False
    assert captured["groups"] == groups


def test_screening_entry_points_preserve_prepare_request_parameter_parity():
    """process_molecule, process_molecule_bayesian, and process_joint_tuplet_bayesian share all ScreeningPrepareRequest params (#108)."""
    import inspect
    from dataclasses import fields

    from metalsurfer.workflow.bayesian import process_molecule_bayesian
    from metalsurfer.workflow.core import process_molecule
    from metalsurfer.workflow.joint_tuplet import process_joint_tuplet_bayesian
    from metalsurfer.workflow.shared import ScreeningPrepareRequest

    shared_fields = {
        f.name for f in fields(ScreeningPrepareRequest) if f.name != "bo_enabled"
    }
    for fn in (
        process_molecule,
        process_molecule_bayesian,
        process_joint_tuplet_bayesian,
    ):
        params = set(inspect.signature(fn).parameters)
        missing = shared_fields - params
        assert not missing, (
            f"{fn.__name__} missing ScreeningPrepareRequest params: {missing}"
        )
