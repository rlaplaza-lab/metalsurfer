"""Tests for workflow validators, process_molecule branches, and I/O helpers."""

import os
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
    setup_directories,
)
from metalsurfer.models import (
    BindingCampaignResult,
    MoleculeSummary,
    PlacementSpec,
    ReferenceEnergies,
    ScreeningRunResult,
    build_molecule_summary,
)
from metalsurfer.placement._material import calculator_pbc_for_atoms
from metalsurfer.placement.geometry import calculate_min_distance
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
    make_screening_result,
    make_slab,
    make_water,
    mic_delta,
    place_molecule_on_slab,
)

# ---------------------------------------------------------------------------
# Placement retry diversity key
# ---------------------------------------------------------------------------


def test_placement_spec_key_distinguishes_azimuth_in_plane():
    base = dict(
        conformer_index=0,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=0,
        site_type="atop",
        tilt_deg=0.0,
        azimuth_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    a = PlacementSpec(**base, azimuth_in_plane_deg=0.0)
    b = PlacementSpec(**base, azimuth_in_plane_deg=90.0)
    assert placement_spec_key(a) != placement_spec_key(b)
    assert placement_spec_key(a) == placement_spec_key(
        PlacementSpec(**base, azimuth_in_plane_deg=0.0)
    )


def test_placement_spec_key_distinguishes_site_type():
    base = dict(
        conformer_index=0,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=0,
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    atop = PlacementSpec(**base, site_type="atop")
    bridge = PlacementSpec(**base, site_type="bridge")
    assert placement_spec_key(atop) != placement_spec_key(bridge)
    assert placement_spec_key(atop) == placement_spec_key(
        PlacementSpec(**base, site_type="atop")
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

    def test_valid_geometry_passes(self):
        combined, slab = self._combined(energy=-100.0, forces_max=0.01)
        config = AdsorptionConfig()
        ok, reason = _validate_geometry(combined, slab, config, material_type="slab")
        assert ok
        assert reason == ""

    @pytest.mark.parametrize("bad_energy", [float("nan"), float("inf")])
    def test_non_finite_energy_fails(self, bad_energy):
        combined, slab = self._combined(energy=bad_energy)
        config = AdsorptionConfig()
        ok, reason = _validate_geometry(combined, slab, config, material_type="slab")
        assert not ok
        assert "non-finite" in reason

    def test_atoms_too_close_fails(self):
        slab = make_slab()
        mol = make_water()
        combined = place_molecule_on_slab(slab, mol, z_offset=3.0)
        # force two atoms to overlap
        pos = combined.get_positions().copy()
        pos[-1] = pos[-2] + 0.01
        combined.set_positions(pos)
        calc = MagicMock()
        calc.get_potential_energy.return_value = -100.0
        calc.get_forces.return_value = np.zeros((len(combined), 3))
        combined.calc = calc
        config = AdsorptionConfig(min_interatomic_distance=0.5)
        ok, reason = _validate_geometry(combined, slab, config, material_type="slab")
        assert not ok
        assert "too close" in reason
        clash = float(np.min(pdist(combined.get_positions())))
        assert clash < config.min_interatomic_distance

    def test_atoms_too_close_across_periodic_boundary_fails(self):
        """MIC clash across opposite a-faces must fail (Cartesian NN misses it)."""
        slab = make_slab()
        cell = np.asarray(slab.get_cell(), dtype=float)
        a_len = float(np.linalg.norm(cell[0]))
        # Two atoms near opposite a-faces: Cartesian distance ≈ a_len, MIC ≈ 0.2 Å.
        atoms = Atoms(
            "HH",
            positions=[[0.1, 2.0, 8.0], [a_len - 0.1, 2.0, 8.0]],
            cell=cell,
            pbc=[True, True, False],
        )
        calc = MagicMock()
        calc.get_potential_energy.return_value = -100.0
        calc.get_forces.return_value = np.zeros((2, 3))
        atoms.calc = calc
        config = AdsorptionConfig(
            min_interatomic_distance=0.5,
        )
        ok, reason = _validate_geometry(atoms, slab[:0], config, material_type="slab")
        assert not ok
        assert "too close" in reason
        # Cartesian NN would see ~a_len and pass; MIC must sit under the cutoff.
        delta = atoms.get_positions()[1] - atoms.get_positions()[0]
        mic = mic_delta(delta, cell, pbc=atoms.get_pbc())
        assert float(np.linalg.norm(mic)) < config.min_interatomic_distance

    def test_atoms_too_close_across_xy_wrap_fails(self):
        """Two atoms closer than cutoff across an xy wrap on a slab cell fail."""
        slab = make_slab()
        cell = np.asarray(slab.get_cell(), dtype=float)
        a_len = float(np.linalg.norm(cell[0]))
        b_len = float(np.linalg.norm(cell[1]))
        atoms = Atoms(
            "HH",
            positions=[[0.1, 0.1, 8.0], [a_len - 0.1, b_len - 0.1, 8.0]],
            cell=cell,
            pbc=[True, True, False],
        )
        calc = MagicMock()
        calc.get_potential_energy.return_value = -100.0
        calc.get_forces.return_value = np.zeros((2, 3))
        atoms.calc = calc
        config = AdsorptionConfig(min_interatomic_distance=0.5)
        ok, reason = _validate_geometry(atoms, slab[:0], config, material_type="slab")
        assert not ok
        assert "too close" in reason
        delta = atoms.get_positions()[1] - atoms.get_positions()[0]
        mic = mic_delta(delta, cell, pbc=atoms.get_pbc())
        assert float(np.linalg.norm(mic)) < config.min_interatomic_distance

    def test_atoms_just_above_cutoff_passes(self):
        """A pair just above the cutoff (no MIC wrap-clash) is accepted."""
        slab = make_slab()
        cell = np.asarray(slab.get_cell(), dtype=float)
        cutoff = 0.5
        atoms = Atoms(
            "HH",
            positions=[[0.1, 0.1, 8.0], [0.1 + cutoff + 0.1, 0.1, 8.0]],
            cell=cell,
            pbc=[True, True, False],
        )
        calc = MagicMock()
        calc.get_potential_energy.return_value = -100.0
        calc.get_forces.return_value = np.zeros((2, 3))
        atoms.calc = calc
        config = AdsorptionConfig(min_interatomic_distance=cutoff)
        ok, reason = _validate_geometry(atoms, slab[:0], config, material_type="slab")
        assert ok
        assert reason == ""

    def test_high_forces_fails(self):
        injected = 10.0
        combined, slab = self._combined(energy=-100.0, forces_max=injected)
        config = AdsorptionConfig(max_force_convergence=0.05)
        ok, reason = _validate_geometry(combined, slab, config, material_type="slab")
        assert not ok
        assert "forces" in reason
        assert f"{injected:.3f}" in reason


# ---------------------------------------------------------------------------
# _validate_adsorption
# ---------------------------------------------------------------------------


class TestValidateAdsorption:
    def test_adsorbed_passes(self):
        slab = make_slab()
        combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
        config = AdsorptionConfig(binding_distance_threshold=4.0)
        ok, reason, _ = _validate_adsorption(
            combined, slab, config, material_type="slab"
        )
        assert ok
        assert reason == ""

    def test_desorbed_fails(self):
        slab = make_slab()
        combined = place_molecule_on_slab(slab, make_water(), z_offset=20.0)
        config = AdsorptionConfig(binding_distance_threshold=4.0)
        ok, reason, _ = _validate_adsorption(
            combined, slab, config, material_type="slab"
        )
        assert not ok
        assert "desorbed" in reason

    def test_desorbed_fails_without_wrapping_through_vacuum(self):
        """Regression: material PBC must not MIC-wrap a lifted adsorbate to the image slab."""
        slab = make_slab(n_layers=3)
        cell = slab.get_cell()
        cell[2, 2] = 18.0
        slab.set_cell(cell)

        combined = place_molecule_on_slab(slab, make_water(), z_offset=12.0)
        combined.set_cell(cell)

        wrapped_d = calculate_min_distance(
            combined[len(slab) :].get_positions(),
            slab.get_positions(),
            cell,
            use_pbc=True,
            pbc=calculator_pbc_for_atoms(combined),
        )
        assert wrapped_d < 4.0, "3D PBC would falsely score this as bound"

        config = AdsorptionConfig(binding_distance_threshold=4.0)
        ok, reason, min_d = _validate_adsorption(
            combined, slab, config, material_type="slab"
        )
        assert not ok, f"lifted adsorbate should be desorbed, got: {reason}"
        assert "desorbed" in reason
        assert min_d is not None and min_d > 4.0

    def test_no_adsorbate_fails(self):
        slab = make_slab()
        config = AdsorptionConfig()
        ok, reason, _ = _validate_adsorption(slab, slab, config, material_type="slab")
        assert not ok
        assert "no adsorbate" in reason

    def test_threshold_boundary(self):
        slab = make_slab()
        mol = make_water()
        combined = place_molecule_on_slab(slab, mol, z_offset=3.9)
        config = AdsorptionConfig(binding_distance_threshold=4.0)
        ok, _, _ = _validate_adsorption(combined, slab, config, material_type="slab")
        assert ok

    def test_skip_desorption_check_passes_desorbed(self):
        """When skip_desorption_check=True, desorbed structures pass validation."""
        slab = make_slab()
        combined = place_molecule_on_slab(slab, make_water(), z_offset=20.0)
        config = AdsorptionConfig(
            binding_distance_threshold=4.0,
            skip_desorption_check=True,
        )
        ok, reason, _ = _validate_adsorption(
            combined, slab, config, material_type="slab"
        )
        assert ok
        assert reason == ""

    def test_validate_adsorption_ignores_pre_adsorbed_atoms_with_surface_prefix(self):
        """Saturation slabs may include prior adsorbates; use bare prefix."""
        slab_metal = make_slab(symbol="Ru")
        x_shift = 5.0
        y_shift = 5.0
        z_offset = 10.0
        slab_metal_z = float(np.max(slab_metal.get_positions()[:, 2]))

        water = make_water().copy()
        pos = water.get_positions().copy()
        pos -= np.mean(pos, axis=0)
        pos[:, 0] += x_shift
        pos[:, 1] += y_shift
        pos[:, 2] += slab_metal_z + z_offset
        water.set_positions(pos)

        o_pos = water.get_positions()[0].copy()
        pre_adsorbed = Atoms("C", positions=[o_pos])
        slab_with_pre_adsorbate = slab_metal + pre_adsorbed
        slab_with_pre_adsorbate.set_cell(slab_metal.get_cell())
        slab_with_pre_adsorbate.set_pbc(slab_metal.get_pbc())

        combined = slab_with_pre_adsorbate + water
        combined.set_cell(slab_with_pre_adsorbate.get_cell())
        combined.set_pbc(slab_with_pre_adsorbate.get_pbc())
        config = AdsorptionConfig(binding_distance_threshold=4.0)

        ok, _, _ = _validate_adsorption(
            combined, slab_with_pre_adsorbate, config, material_type="slab"
        )
        assert ok, "Without surface_prefix_atoms, prior adsorbates can mask desorption"

        ok, reason, _ = _validate_adsorption(
            combined,
            slab_with_pre_adsorbate,
            config,
            surface_prefix_atoms=len(slab_metal),
            material_type="slab",
        )
        assert not ok
        assert "desorbed" in reason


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
        slab = Substrate(make_slab(), material_type="slab")
        refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
        config = AdsorptionConfig(
            bo=BOConfig(initial_random=1, batch_size=1, total_batches=1),
            num_placements=2,
            num_conformers=1,
            seed=7,
        )
        specs = [
            PlacementSpec(
                conformer_index=0,
                orientation_type="round",
                face_flip=False,
                en_atom_index=None,
                site_index=-1,
                site_type=None,
                tilt_deg=0.0,
                azimuth_deg=0.0,
                azimuth_in_plane_deg=0.0,
                z_fraction=0.5,
                placement_index=0,
            )
        ]
        success = make_screening_result(distance=2.0)
        mock_conformers = MagicMock(return_value=([Atoms("H")], [0.0]))
        mock_capacity = MagicMock(return_value=1)
        mock_specs = MagicMock(return_value=specs)
        mock_eval = MagicMock(
            return_value=(
                [success],
                [
                    PlacementFailureEvent(
                        placement_id=0,
                        stage="validation",
                        reason="desorbed (6.20 A)",
                        descriptor=make_placement_descriptor(placement_id=0),
                    )
                ],
            )
        )
        with (
            patch(
                "metalsurfer.workflow.shared.create_conformers_from_smiles",
                mock_conformers,
            ),
            patch(
                "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
                mock_capacity,
            ),
            patch(
                "metalsurfer.workflow.bayesian.enumerate_placement_specs", mock_specs
            ),
            patch("metalsurfer.workflow.bayesian._evaluate_placement_batch", mock_eval),
            patch(
                "metalsurfer.workflow.shared.filter_results",
                side_effect=lambda results, **_: results,
            ),
            patch(
                "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
                return_value=(
                    pd.DataFrame([{"x": 0.0, "y": 0.0, "z": 7.0}]),
                    [0],
                ),
            ),
        ):
            outcome = process_molecule_bayesian(
                "O",
                "water",
                slab,
                MagicMock(),
                refs,
                ts_model=MagicMock(),
                config=config,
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
        slab = Substrate(make_slab(), material_type="slab")
        refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
        config = AdsorptionConfig(
            bo=BOConfig(initial_random=1, batch_size=1, total_batches=1),
            num_placements=2,
            num_conformers=1,
            seed=7,
        )
        specs = [
            PlacementSpec(
                conformer_index=0,
                orientation_type="round",
                face_flip=False,
                en_atom_index=None,
                site_index=-1,
                site_type=None,
                tilt_deg=0.0,
                azimuth_deg=0.0,
                azimuth_in_plane_deg=0.0,
                z_fraction=0.5,
                placement_index=0,
            )
        ]
        unique = make_screening_result(distance=2.0)
        duplicate = make_screening_result(
            placement_id=1,
            energy_adsorption=-1.01,
            distance=2.0,
        )

        mock_conformers = MagicMock(return_value=([Atoms("H")], [0.0]))
        mock_capacity = MagicMock(return_value=1)
        mock_specs = MagicMock(return_value=specs)
        mock_eval = MagicMock(return_value=([unique, duplicate], []))

        def _mock_filter(results, **kwargs):
            kwargs["duplicate_results_out"].append(results[1])
            return [results[0]]

        with (
            patch(
                "metalsurfer.workflow.shared.create_conformers_from_smiles",
                mock_conformers,
            ),
            patch(
                "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
                mock_capacity,
            ),
            patch(
                "metalsurfer.workflow.bayesian.enumerate_placement_specs", mock_specs
            ),
            patch("metalsurfer.workflow.bayesian._evaluate_placement_batch", mock_eval),
            patch(
                "metalsurfer.workflow.shared.filter_results", side_effect=_mock_filter
            ),
            patch(
                "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
                return_value=(
                    pd.DataFrame([{"x": 0.0, "y": 0.0, "z": 7.0}]),
                    [0],
                ),
            ),
        ):
            outcome = process_molecule_bayesian(
                "O",
                "water",
                slab,
                MagicMock(),
                refs,
                ts_model=MagicMock(),
                config=config,
            )

        assert outcome.results is not None
        assert len(outcome.results) == 1
        assert outcome.results[0].placement_id == 0

    def test_bo_filter_reject_replaces_prior_observation_not_double_label(self):
        """Post-filter rejects must replace the valid y, not append a second label.

        Saturation BO transfer trains on ``bo_memory.observed_y``; a pose that
        was first recorded as a real E_ads and then rejected as a non-duplicate
        must contribute exactly one (penalty) observation.
        """
        slab = Substrate(make_slab(), material_type="slab")
        refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
        config = AdsorptionConfig(
            bo=BOConfig(initial_random=2, batch_size=2, total_batches=1),
            num_placements=2,
            num_conformers=1,
            seed=7,
        )
        specs = [
            PlacementSpec(
                conformer_index=0,
                orientation_type="round",
                face_flip=False,
                en_atom_index=None,
                site_index=-1,
                site_type=None,
                tilt_deg=0.0,
                azimuth_deg=0.0,
                azimuth_in_plane_deg=0.0,
                z_fraction=0.5,
                placement_index=0,
            ),
            PlacementSpec(
                conformer_index=0,
                orientation_type="round",
                face_flip=False,
                en_atom_index=None,
                site_index=-1,
                site_type=None,
                tilt_deg=15.0,
                azimuth_deg=0.0,
                azimuth_in_plane_deg=0.0,
                z_fraction=0.5,
                placement_index=1,
            ),
        ]
        kept = make_screening_result(distance=2.0)
        bare = make_slab()
        rejected = make_screening_result(
            placement_id=1,
            energy_adsorption=-0.8,
            atoms=place_molecule_on_slab(bare, make_water(), x_shift=7.0),
            slab_size=len(bare),
            distance=2.0,
            placement_descriptor=make_placement_descriptor(
                placement_id=1, tilt_deg=15.0
            ),
        )
        filter_penalty = float(config.bo.failure_penalty_overrides["filter"])

        def _mock_filter(results, **kwargs):
            # Non-duplicate reject of placement 1 (no entry in duplicate_results_out).
            return [results[0]]

        with (
            patch(
                "metalsurfer.workflow.shared.create_conformers_from_smiles",
                MagicMock(return_value=([Atoms("H")], [0.0])),
            ),
            patch(
                "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
                MagicMock(return_value=2),
            ),
            patch(
                "metalsurfer.workflow.bayesian.enumerate_placement_specs",
                MagicMock(return_value=specs),
            ),
            patch(
                "metalsurfer.workflow.bayesian._evaluate_placement_batch",
                MagicMock(return_value=([kept, rejected], [])),
            ),
            patch(
                "metalsurfer.workflow.shared.filter_results",
                side_effect=_mock_filter,
            ),
            patch(
                "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
                return_value=(
                    pd.DataFrame(
                        [
                            {"x": 0.0, "y": 0.0, "z": 7.0},
                            {"x": 1.0, "y": 0.0, "z": 7.0},
                        ]
                    ),
                    [0, 1],
                ),
            ),
        ):
            outcome = process_molecule_bayesian(
                "O",
                "water",
                slab,
                MagicMock(),
                refs,
                ts_model=MagicMock(),
                config=config,
            )

        assert outcome.results is not None
        assert len(outcome.results) == 1
        assert outcome.bo_memory is not None
        # One row for kept (-1.0) + one replaced penalty for rejected — not three.
        assert len(outcome.bo_memory.observed_y) == 2
        assert outcome.bo_memory.observed_y.count(-0.8) == 0
        assert filter_penalty in outcome.bo_memory.observed_y
        assert -1.0 in outcome.bo_memory.observed_y


@pytest.mark.parametrize("clamp_enabled", [True, False])
def test_bo_batches_reuse_upfront_capacity_for_clamping(monkeypatch, clamp_enabled):
    from metalsurfer.workflow import bayesian as bayesian_mod

    slab = Substrate(make_slab(), material_type="slab")
    refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
    config = AdsorptionConfig(
        bo=BOConfig(initial_random=1, batch_size=1, total_batches=1),
        num_placements=2,
        num_conformers=1,
        seed=7,
        placement_fill_clamp_to_capacity=clamp_enabled,
    )
    specs = [
        PlacementSpec(
            conformer_index=0,
            orientation_type="round",
            face_flip=False,
            en_atom_index=None,
            site_index=0,
            site_type="atop",
            tilt_deg=0.0,
            azimuth_deg=0.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=0.5,
            placement_index=0,
        ),
        PlacementSpec(
            conformer_index=0,
            orientation_type="round",
            face_flip=False,
            en_atom_index=None,
            site_index=1,
            site_type="atop",
            tilt_deg=0.0,
            azimuth_deg=90.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=0.5,
            placement_index=1,
        ),
    ]
    bo_capacity_calls = []
    batch_capacity_calls = []
    materialize_capacities = []

    def estimate_bo_capacity(*_args, **_kwargs):
        bo_capacity_calls.append(1)
        return 2

    def estimate_batch_capacity(*_args, **_kwargs):
        batch_capacity_calls.append(1)
        return 99

    def materialize_all(*, specs, **_kwargs):
        combined = []
        placement_ids = []
        descriptors = []
        for spec in specs:
            w = make_water().copy()
            w.set_cell(slab.atoms.get_cell())
            w.set_pbc(slab.atoms.get_pbc())
            combined.append(w)
            placement_ids.append(spec.placement_index)
            descriptors.append(
                make_placement_descriptor(placement_id=spec.placement_index)
            )
        return combined, placement_ids, descriptors, []

    def optimize_all(all_combined, placement_ids, placement_descriptors, **_kwargs):
        return (
            [
                make_screening_result(
                    placement_id=placement_id,
                    atoms=atoms,
                    slab_size=0,
                    placement_descriptor=descriptor,
                )
                for atoms, placement_id, descriptor in zip(
                    all_combined, placement_ids, placement_descriptors, strict=True
                )
            ],
            [],
            0,
        )

    original_materialize = bayesian_mod.materialize_specs

    def record_materialize(*args, **kwargs):
        materialize_capacities.append(kwargs.get("capacity"))
        return original_materialize(*args, **kwargs)

    monkeypatch.setattr(
        "metalsurfer.workflow.shared.create_conformers_from_smiles",
        MagicMock(return_value=([Atoms("H")], [0.0])),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
        estimate_bo_capacity,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.placement_fill.estimate_placement_spec_capacity",
        estimate_batch_capacity,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian.enumerate_placement_specs",
        lambda *_args, **_kwargs: specs,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
        lambda *_args, **_kwargs: (
            pd.DataFrame(
                [
                    {"x": 0.0, "y": 0.0, "z": 1.0},
                    {"x": 1.0, "y": 0.0, "z": 1.0},
                ]
            ),
            [0, 1],
        ),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.placement_fill._materialize_spec_placements",
        materialize_all,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian._optimize_and_evaluate_placements",
        optimize_all,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.shared.filter_results",
        lambda results, **_kwargs: results,
    )
    monkeypatch.setattr(bayesian_mod, "materialize_specs", record_materialize)

    outcome = process_molecule_bayesian(
        "O",
        "water",
        slab,
        MagicMock(),
        refs,
        ts_model=MagicMock(),
        config=config,
        skip_workload_autotune=True,
    )

    assert outcome.results is not None
    assert len(outcome.results) == 2
    assert bo_capacity_calls == [1]
    assert batch_capacity_calls == []
    assert materialize_capacities == [2, 2]


def test_fill_materialized_placements_estimates_capacity_once(monkeypatch):
    from metalsurfer.workflow import placement_fill as fill_mod

    slab = make_slab()
    water = make_water()
    calls = []

    def estimate_capacity(*_args, **_kwargs):
        calls.append(1)
        return 2

    def enumerate_one(*_args, **_kwargs):
        return [
            PlacementSpec(
                conformer_index=0,
                orientation_type="round",
                face_flip=False,
                en_atom_index=None,
                site_index=0,
                site_type="atop",
                tilt_deg=0.0,
                azimuth_deg=0.0,
                azimuth_in_plane_deg=0.0,
                z_fraction=0.5,
                placement_index=0,
            )
        ]

    def materialize_one(**_kwargs):
        return [water.copy()], [0], [], []

    monkeypatch.setattr(fill_mod, "estimate_placement_spec_capacity", estimate_capacity)
    monkeypatch.setattr(fill_mod, "enumerate_placement_specs", enumerate_one)
    monkeypatch.setattr(fill_mod, "_materialize_spec_placements", materialize_one)

    result = fill_mod.fill_materialized_placements(
        conformers=[water],
        slab_for_sites=slab,
        config=AdsorptionConfig(
            num_placements=10,
            placement_retry_enabled=False,
        ),
        smiles="O",
        site_context=None,
        slab_atoms=slab,
        calculator=None,
        material_type="slab",
    )

    assert calls == [1]
    assert len(result.combined) == 1
    assert result.n_attempts == 1


def test_fill_computes_spec_grid_info_once(monkeypatch):
    """Estimate + enumerate share one _spec_grid_info within a fill (no retry)."""
    from metalsurfer.workflow import placement_fill as fill_mod

    slab = make_slab()
    water = make_water()
    grid_calls = {"n": 0}
    real_grid = fill_mod._spec_grid_info

    def counting_grid(*args, **kwargs):
        grid_calls["n"] += 1
        return real_grid(*args, **kwargs)

    def materialize_one(**_kwargs):
        return [water.copy()], [0], [], []

    monkeypatch.setattr(fill_mod, "_spec_grid_info", counting_grid)
    monkeypatch.setattr(fill_mod, "_materialize_spec_placements", materialize_one)

    result = fill_mod.fill_materialized_placements(
        conformers=[water],
        slab_for_sites=slab,
        config=AdsorptionConfig(
            num_placements=2,
            placement_retry_enabled=False,
            placement_fill_clamp_to_capacity=False,
        ),
        smiles="O",
        site_context=None,
        slab_atoms=slab,
        calculator=None,
        material_type="slab",
    )

    assert grid_calls["n"] == 1
    assert result.n_attempts == 1
    assert len(result.combined) == 2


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

    def test_placement_stage(self):
        summary = PlacementFailure(
            n_placements_attempted=50,
            n_initial_placements=0,
        )
        out = format_failure_summary_text(summary)
        assert_lines_contain(
            out,
            [
                "  Stage: placement",
                "  Placements attempted: 50",
                "  Initial placements: 0",
            ],
        )

    def test_validation_stage(self):
        summary = ValidationFailure(
            n_initial_placements=50,
            n_optimized=48,
            n_optimization_failed=2,
            validation_failures={
                "desorbed (5.23 A)": 35,
                "high adsorbate forces: 12.34 eV/A": 8,
                "E_ads too high: 1.50 eV": 5,
            },
        )
        out = format_failure_summary_text(summary)
        assert_lines_contain(
            out,
            [
                "  Stage: validation",
                "  Initial placements: 50",
                "  Optimized: 48 (2 failed)",
                "  Passed validation: 0",
                "    desorbed (5.23 A): 35",
            ],
        )
        assert "E_ads too high" in out

    def test_validation_stage_bo(self):
        summary = BOValidationFailure(
            n_evaluated=12,
            n_valid_results=0,
            n_candidate_specs=40,
            n_valid_pool=30,
        )
        out = format_failure_summary_text(summary)
        assert_lines_contain(
            out,
            [
                "  Stage: validation",
                "  Candidate specs: 40",
                "  Valid pool: 30",
                "  BO evaluated: 12",
                "  BO valid results: 0",
            ],
        )
        assert "Initial placements" not in out
        assert "Optimized:" not in out
        assert "?" not in out

    def test_filter_stage(self):
        summary = FilterFailure(
            n_before_filter=5,
            n_after_filter=0,
        )
        out = format_failure_summary_text(summary)
        assert_lines_contain(
            out,
            [
                "  Stage: filter",
                "  Before filter: 5",
                "  After filter: 0",
            ],
        )

    def test_optimization_stage(self):
        failed = OptimizationFailure(
            n_placements_attempted=10,
            n_initial_placements=10,
            n_optimized=0,
            n_optimization_failed=10,
            validation_failures={"optimizer_crash": 10},
        )
        out = format_failure_summary_text(failed)
        assert_lines_contain(
            out,
            [
                "  Stage: optimization",
                "  Placements attempted: 10",
                "  Initial placements: 10",
                "  Optimized: 0 (10 failed)",
                "    optimizer_crash: 10",
            ],
        )
        empty = OptimizationFailure(
            n_placements_attempted=20,
            n_initial_placements=20,
        )
        assert "Optimized:" not in format_failure_summary_text(empty)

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
    def test_loads_csv(self, workdir):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\nCCO,ethanol\n")
        molecules, smiles, status = load_molecules(str(csv_path), skip_existing=False)
        assert molecules == ["water", "ethanol"]
        assert smiles == ["O", "CCO"]
        assert status == "ok"

    def test_skip_existing(self, workdir):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\nCCO,ethanol\n")
        results_dir = workdir / "results_manual"
        results_dir.mkdir(exist_ok=True)
        summary = pd.DataFrame({"molecule": ["water"], "energy_adsorption": [-1.0]})
        summary.to_csv(results_dir / "adsorption_energies_detailed.csv", index=False)
        molecules, smiles, status = load_molecules(
            str(csv_path), skip_existing=True, surface_type="manual"
        )
        assert "water" not in molecules
        assert status == "ok"
        assert "ethanol" in molecules

    def test_single_row_csv_returns_one_molecule(self, workdir):
        """Single-row CSV returns one molecule and one SMILES."""
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\n")
        molecules, smiles, status = load_molecules(str(csv_path), skip_existing=False)
        assert len(molecules) == 1
        assert molecules[0] == "water"
        assert len(smiles) == 1
        assert status == "ok"
        assert smiles[0] == "O"

    def test_loads_csv_with_header(self, workdir):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("smiles,molecule\nO,water\n")
        molecules, smiles, status = load_molecules(str(csv_path), skip_existing=False)
        assert molecules == ["water"]
        assert smiles == ["O"]
        assert status == "ok"

    def test_empty_csv_returns_empty(self, workdir):
        """Empty or header-only CSV returns empty lists."""
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("")
        molecules, smiles, status = load_molecules(str(csv_path), skip_existing=False)
        assert molecules == []
        assert smiles == []
        assert status == "empty_file"

    def test_duplicate_names_raise(self, workdir):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("C,methane\nCC,methane\n")
        with pytest.raises(ValueError, match="duplicate name"):
            load_molecules(str(csv_path), skip_existing=False)


# ---------------------------------------------------------------------------
# save_summary_results
# ---------------------------------------------------------------------------


class TestSaveSummaryResults:
    def _make_result(self, mol_name, e_ads, pid=0):
        atoms = place_molecule_on_slab(make_slab(), make_water())
        return make_screening_result(
            molecule=mol_name,
            placement_id=pid,
            energy_adsorption=e_ads,
            atoms=atoms,
            slab_size=len(make_slab()),
            distance=2.5,
        )

    def test_writes_detailed_and_summary_csv(self, workdir):
        results = [
            self._make_result("water", -1.5, pid=0),
            self._make_result("water", -2.0, pid=1),
        ]
        summary = MoleculeSummary(
            molecule="water",
            n_configurations=2,
            e_ads_min=-2.0,
            e_ads_max=-1.5,
            e_ads_mean=-1.75,
            e_ads_std=0.25,
            e_ads_median=-1.75,
            best_placement_id=1,
            e_ads_best=-2.0,
        )
        rr = ScreeningRunResult(molecule="water", results=results, summary=summary)
        save_summary_results(
            [rr],
            surface_type="test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        detailed = workdir / "results_test" / "adsorption_energies_detailed.csv"
        summary_path = workdir / "results_test" / "adsorption_energy_summary.csv"
        assert detailed.exists()
        assert summary_path.exists()
        df = pd.read_csv(summary_path)
        assert "molecule" in df.columns
        assert len(df) == 1
        assert df.iloc[0]["molecule"] == "water"
        detail_df = pd.read_csv(detailed)
        assert "xyz_path" in detail_df.columns
        assert "poscar_path" not in detail_df.columns
        assert "conformer_000.xyz" in detail_df.iloc[0]["xyz_path"]

    def test_empty_results_no_crash(self, workdir):
        save_summary_results(
            [],
            surface_type="empty",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        assert not (
            workdir / "results_empty" / "adsorption_energies_detailed.csv"
        ).exists()

    def test_detailed_csv_includes_placement_descriptor_columns(self, workdir):
        """Lean detailed CSV keeps pose features; provenance needs the knob."""
        atoms = place_molecule_on_slab(make_slab(), make_water())
        descriptor = make_placement_descriptor(
            placement_id=0,
            orientation_type="vertical",
            site_type="atop",
            x=1.0,
            y=2.0,
            z_offset=2.5,
            shape="linear",
        )
        results = [
            make_screening_result(
                molecule="water",
                placement_id=0,
                energy_adsorption=-1.5,
                atoms=atoms,
                slab_size=len(make_slab()),
                distance=2.5,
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
    def test_writes_xyz_and_csv_by_default(self, workdir):
        atoms = place_molecule_on_slab(make_slab(), make_water())
        results = [
            make_screening_result(
                molecule="water",
                placement_id=0,
                energy_adsorption=-1.5,
                atoms=atoms,
                slab_size=len(make_slab()),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(placement_id=0),
            ),
        ]
        save_single_molecule_results(
            "water",
            results,
            surface_type="single_test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        xyz_path = (
            workdir / "results_single_test/xyz_structures/water_all/conformer_000.xyz"
        )
        poscar_path = (
            workdir / "results_single_test/vasp_inputs/water_all/conformer_000/POSCAR"
        )
        detailed_csv = workdir / "results_single_test/adsorption_energies_detailed.csv"
        summary_csv = workdir / "results_single_test/adsorption_energy_summary.csv"
        assert xyz_path.exists()
        assert not poscar_path.exists()
        assert detailed_csv.exists()
        assert summary_csv.exists()

    def test_writes_vasp_when_enabled(self, workdir):
        atoms = place_molecule_on_slab(make_slab(), make_water())
        results = [
            make_screening_result(
                molecule="water",
                placement_id=0,
                energy_adsorption=-1.5,
                atoms=atoms,
                slab_size=len(make_slab()),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(placement_id=0),
            ),
        ]
        config = AdsorptionConfig(write_vasp_inputs=True)
        save_single_molecule_results(
            "water",
            results,
            surface_type="vasp_test",
            config=config,
            material_type="slab",
        )
        poscar_path = (
            workdir / "results_vasp_test/vasp_inputs/water_all/conformer_000/POSCAR"
        )
        assert poscar_path.exists()

    def test_write_csv_false_writes_structures_not_csv(self, workdir):
        atoms = place_molecule_on_slab(make_slab(), make_water())
        results = [
            make_screening_result(
                molecule="water",
                placement_id=0,
                energy_adsorption=-1.5,
                atoms=atoms,
                slab_size=len(make_slab()),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(placement_id=0),
            ),
        ]
        save_single_molecule_results(
            "water",
            results,
            surface_type="no_csv_test",
            write_csv=False,
            config=AdsorptionConfig(),
            material_type="slab",
        )
        xyz_path = (
            workdir / "results_no_csv_test/xyz_structures/water_all/conformer_000.xyz"
        )
        detailed_csv = workdir / "results_no_csv_test/adsorption_energies_detailed.csv"
        assert xyz_path.exists()
        assert not detailed_csv.exists()

    def test_campaign_two_molecules_combined_csv(self, workdir):
        slab = make_slab()
        water_atoms = place_molecule_on_slab(slab, make_water())
        other_atoms = place_molecule_on_slab(slab, make_water())
        water_results = [
            make_screening_result(
                molecule="water",
                placement_id=0,
                energy_adsorption=-1.5,
                atoms=water_atoms,
                slab_size=len(slab),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(placement_id=0),
            ),
        ]
        other_results = [
            make_screening_result(
                molecule="other",
                placement_id=0,
                energy_adsorption=-1.0,
                atoms=other_atoms,
                slab_size=len(slab),
                distance=2.6,
                placement_descriptor=make_placement_descriptor(placement_id=0),
            ),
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

    def test_empty_results_no_crash(self, workdir):
        save_single_molecule_results(
            "water",
            [],
            surface_type="empty",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        assert not (workdir / "results_empty/adsorption_energies_detailed.csv").exists()


# ---------------------------------------------------------------------------
# save_molecule_results
# ---------------------------------------------------------------------------


class TestSaveMoleculeResults:
    def test_writes_xyz_by_default(self, workdir):
        atoms = place_molecule_on_slab(make_slab(), make_water())
        entry = make_screening_result(
            molecule="water",
            placement_id=0,
            energy_adsorption=-1.5,
            atoms=atoms,
            slab_size=len(make_slab()),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(placement_id=0),
        )
        save_molecule_results(
            "water",
            [entry],
            surface_type="test",
            config=AdsorptionConfig(),
        )
        xyz_path = workdir / "results_test/xyz_structures/water_all/conformer_000.xyz"
        vasp_path = workdir / "results_test/vasp_inputs/water_all/conformer_000"
        assert xyz_path.exists()
        assert not vasp_path.exists()

    def test_writes_vasp_when_enabled(self, workdir):
        atoms = place_molecule_on_slab(make_slab(), make_water())
        entry = make_screening_result(
            molecule="water",
            placement_id=0,
            energy_adsorption=-1.5,
            atoms=atoms,
            slab_size=len(make_slab()),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(placement_id=0),
        )
        config = AdsorptionConfig(write_vasp_inputs=True)
        save_molecule_results("water", [entry], surface_type="vasp_test", config=config)
        vasp_dir = workdir / "results_vasp_test/vasp_inputs/water_all/conformer_000"
        assert (vasp_dir / "POSCAR").exists()
        assert (vasp_dir / "INCAR").exists()
        assert (vasp_dir / "KPOINTS").exists()


# ---------------------------------------------------------------------------
# setup_directories
# ---------------------------------------------------------------------------


class TestSetupDirectories:
    def test_creates_directories(self, workdir):
        setup_directories(["test_surface"])
        assert os.path.isdir("results_test_surface")
        assert not os.path.isdir("results_test_surface/vasp_inputs")
        assert os.path.isdir("results_test_surface/xyz_structures")

    def test_creates_vasp_directories_when_enabled(self, workdir):
        setup_directories(["test_surface"], write_vasp_inputs=True)
        assert os.path.isdir("results_test_surface/vasp_inputs")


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
    calc = MagicMock()
    calc.get_potential_energy.return_value = -100.0
    calc.get_forces.return_value = np.zeros((len(bad_pos), 3))
    bad_pos.calc = calc
    ok, reason = _validate_geometry(bad_pos, slab, config, material_type="slab")
    assert not ok and "non-finite" in reason

    # NaN adsorbate force
    bad_force = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    f_arr = np.zeros((len(bad_force), 3))
    f_arr[-1, 2] = float("nan")
    calc_f = MagicMock()
    calc_f.get_potential_energy.return_value = -100.0
    calc_f.get_forces.return_value = f_arr
    bad_force.calc = calc_f
    ok, reason = _validate_geometry(bad_force, slab, config, material_type="slab")
    assert not ok and "non-finite" in reason

    # NaN distance in _validate_adsorption
    ok, reason, dist = _validate_adsorption(bad_pos, slab, config, material_type="slab")
    assert not ok and "non-finite" in reason and dist is None

    # NaN E_ads in _evaluate_optimized_candidate
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    calc_ok = MagicMock()
    calc_ok.get_potential_energy.return_value = -100.0
    calc_ok.get_forces.return_value = np.zeros((len(good), 3))
    good.calc = calc_ok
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

    from metalsurfer.workflow.shared import (
        _normalize_molecules_input,
        _select_molecules_for_processing,
    )

    results_dir = workdir / "results_sel_test"
    results_dir.mkdir()
    pd.DataFrame(
        {"molecules": ["water_CO2", np.nan], "molecule": [np.nan, "other"]}
    ).to_csv(results_dir / "saturation_summary.csv", index=False)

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


def test_bo_include_failure_negatives_false_removes_post_filter_rejects():
    """Post-filter rejects must be removed from bo_memory when include_failure_negatives=False."""
    slab = Substrate(make_slab(), material_type="slab")
    refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
    config = AdsorptionConfig(
        bo=BOConfig(
            initial_random=2,
            batch_size=2,
            total_batches=1,
            include_failure_negatives=False,
        ),
        num_placements=2,
        num_conformers=1,
        seed=7,
    )
    specs = [
        PlacementSpec(
            conformer_index=0,
            orientation_type="round",
            face_flip=False,
            en_atom_index=None,
            site_index=-1,
            site_type=None,
            tilt_deg=float(i * 15.0),
            azimuth_deg=0.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=0.5,
            placement_index=i,
        )
        for i in range(2)
    ]
    kept = make_screening_result(placement_id=0, energy_adsorption=-0.5, distance=2.0)
    rejected = make_screening_result(
        placement_id=1,
        energy_adsorption=-3.0,
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=1, tilt_deg=15.0),
    )

    with (
        patch(
            "metalsurfer.workflow.shared.create_conformers_from_smiles",
            MagicMock(return_value=([Atoms("H")], [0.0])),
        ),
        patch(
            "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
            MagicMock(return_value=2),
        ),
        patch(
            "metalsurfer.workflow.bayesian.enumerate_placement_specs",
            MagicMock(return_value=specs),
        ),
        patch(
            "metalsurfer.workflow.bayesian._evaluate_placement_batch",
            MagicMock(return_value=([kept, rejected], [])),
        ),
        patch(
            "metalsurfer.workflow.shared.filter_results",
            side_effect=lambda results, **_: [results[0]],
        ),
        patch(
            "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
            return_value=(
                pd.DataFrame(
                    [
                        {"x": 0.0, "y": 0.0, "z": 7.0},
                        {"x": 1.0, "y": 0.0, "z": 7.0},
                    ]
                ),
                [0, 1],
            ),
        ),
    ):
        outcome = process_molecule_bayesian(
            "O",
            "water",
            slab,
            MagicMock(),
            refs,
            ts_model=MagicMock(),
            config=config,
        )

    assert outcome.bo_memory is not None
    assert outcome.bo_memory.observed_y == [-0.5]
    assert outcome.bo_memory.best_energy == pytest.approx(-0.5)
    assert len(outcome.bo_memory.observed_X_rows) == 1
    assert outcome.bo_memory.molecule == "water"
    assert outcome.bo_memory.smiles == "O"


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
        covered,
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
        covered,
        config,
        material_type="slab",
        frozen_indices=range(len(bare)),
    )
    assert ok_frozen and reason_frozen == ""


def test_broadcast_omega_shifts_rejects_bad_types_and_accepts_numpy_reals():
    from metalsurfer.workflow.shared import _broadcast_omega_shifts

    assert _broadcast_omega_shifts(["A", "B"], np.float32(0.25)) == {
        "A": pytest.approx(0.25),
        "B": pytest.approx(0.25),
    }
    assert _broadcast_omega_shifts(["A", "B"], [np.int64(1), np.float32(-0.5)]) == {
        "A": pytest.approx(1.0),
        "B": pytest.approx(-0.5),
    }
    for bad in (True, np.bool_(False), "0.5", b"0.5", [True, 0.0]):
        with pytest.raises(ValueError, match="saturation_omega_shift"):
            _broadcast_omega_shifts(["A", "B"], bad)


def test_prepare_molecule_screening_empty_conformers_returns_conformer_failure():
    from metalsurfer.reporting import ConformerFailure
    from metalsurfer.workflow.shared import (
        ScreeningPrepareRequest,
        _prepare_molecule_screening,
    )

    slab = Substrate(make_slab(), material_type="slab")
    refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
    ctx, failure, _ = _prepare_molecule_screening(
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


@pytest.mark.parametrize("include_negatives", [True, False])
def test_bo_run_batch_penalizes_or_drops_decomposed_before_subsequent_batches(
    include_negatives: bool,
):
    """Decomposed batch poses must not poison best_energy or observed_y before next batch."""
    slab = Substrate(make_slab(), material_type="slab")
    refs = ReferenceEnergies(slab_energy=-200.0, molecule_energies={"water": -10.0})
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
        PlacementSpec(
            conformer_index=0,
            orientation_type="round",
            face_flip=False,
            en_atom_index=None,
            site_index=-1,
            site_type=None,
            tilt_deg=float(i * 15.0),
            azimuth_deg=0.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=0.5,
            placement_index=i,
        )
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
        placement_descriptor=make_placement_descriptor(placement_id=0),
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

    def _fake_eval(batch_specs, *_a, **_k):
        return [by_pid[s.placement_index] for s in batch_specs], []

    with (
        patch(
            "metalsurfer.workflow.shared.create_conformers_from_smiles",
            MagicMock(return_value=([make_water()], [0.0])),
        ),
        patch(
            "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
            MagicMock(return_value=2),
        ),
        patch(
            "metalsurfer.workflow.bayesian.enumerate_placement_specs",
            MagicMock(return_value=specs),
        ),
        patch(
            "metalsurfer.workflow.bayesian._evaluate_placement_batch",
            side_effect=_fake_eval,
        ),
        patch(
            "metalsurfer.workflow.bayesian.build_spec_features_geometry_aware",
            return_value=(
                pd.DataFrame(
                    [
                        {"x": 0.0, "y": 0.0, "z": 7.0},
                        {"x": 1.0, "y": 0.0, "z": 7.0},
                    ]
                ),
                [0, 1],
            ),
        ),
    ):
        outcome = process_molecule_bayesian(
            "O",
            "water",
            slab,
            MagicMock(),
            refs,
            ts_model=MagicMock(),
            config=config,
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

    slab = make_slab(nx=2, ny=2)
    slab.info["charge"] = 0
    slab.info["spin"] = 1
    o2 = Atoms("O2", positions=[[0.0, 0.0, 12.0], [0.0, 0.0, 13.21]])
    o2.info["charge"], o2.info["spin"] = -1, 3
    combined = _combine_slab_adsorbate(slab, o2)
    assert combined.info["charge"] == -1 and combined.info["spin"] == 3

    oh1 = Atoms("OH", positions=[[0.0, 0.0, 12.0], [0.0, 0.0, 12.97]])
    oh1.info["charge"], oh1.info["spin"] = 0, 2
    oh2 = Atoms("OH", positions=[[2.0, 0.0, 12.0], [2.0, 0.0, 12.97]])
    oh2.info["charge"], oh2.info["spin"] = 1, 2
    comp = comp_mod.build_composite_candidate(slab, [oh1, oh2])
    assert comp.info["charge"] == 1 and comp.info["spin"] == 3

    bare = make_slab(nx=2, ny=2)
    bare.info.pop("charge", None)
    bare.info.pop("spin", None)
    ethene = Atoms("C2", positions=[[0.0, 0.0, 12.0], [1.33, 0.0, 12.0]])
    ethene.info["charge"], ethene.info["spin"] = 0, 1
    bare_comb = _combine_slab_adsorbate(bare, ethene)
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
        unc, slab, AdsorptionConfig(max_force_convergence=0.05), material_type="slab"
    )
    assert not ok and "high unfrozen forces" in reason
