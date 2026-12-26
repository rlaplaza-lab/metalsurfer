"""Unit tests for n-tuplet composite construction, selection, and commit."""

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import adsorbates_mutually_disconnected
from metalsurfer.models import PlacementDescriptor, ScreeningResult
from metalsurfer.placement.site_coords import _slab_normal
from metalsurfer.workflow.composite import (
    _apply_suffix_to_result,
    _per_unit_surface_distances,
    build_composite_candidate,
    evaluate_composite_batch,
    pack_exact_tuplet,
)

from .conftest import (
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_water,
    mock_calculator,
    place_molecule_on_slab,
)


def _winner(
    slab: Atoms,
    *,
    pid: int = 0,
    e_ads: float = -1.0,
    x_shift: float = 5.0,
    y_shift: float = 5.0,
    z_offset: float = 3.0,
    molecule: str = "water",
) -> ScreeningResult:
    """Single-adsorbate screening result for one water above *slab*."""
    combined = place_molecule_on_slab(
        slab, make_water(), z_offset=z_offset, x_shift=x_shift, y_shift=y_shift
    )
    return make_screening_result(
        molecule=molecule,
        placement_id=pid,
        energy_adsorption=e_ads,
        atoms=combined,
        slab_size=len(slab),
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=pid),
    )


def _identity_relaxation(monkeypatch: pytest.MonkeyPatch, energy: float):
    """Patch the batched optimizer to a no-op relaxation with fixed energy."""

    def _fake_optimize(combined_atoms_list, _slab, _ts_model, **_kwargs):
        relaxed = []
        for atoms in combined_atoms_list:
            copy = atoms.copy()
            copy.calc = mock_calculator(energy=energy, n_atoms=len(atoms))
            relaxed.append(copy)
        return relaxed

    monkeypatch.setattr(
        "metalsurfer.workflow.composite.optimize_adsorbate_slab_batched",
        _fake_optimize,
    )


# ---------------------------------------------------------------------------
# build_composite_candidate
# ---------------------------------------------------------------------------


class TestBuildCompositeCandidate:
    def test_prefix_preserved_and_suffixes_appended_in_order(self):
        slab = make_slab()
        first = place_molecule_on_slab(slab, make_water(), x_shift=3.5)
        second = place_molecule_on_slab(slab, make_water(), x_shift=7.0)
        composite = build_composite_candidate(
            slab, [first[len(slab) :], second[len(slab) :]]
        )

        assert list(composite.get_chemical_symbols()) == list(
            slab.get_chemical_symbols()
        ) + list(first.get_chemical_symbols()[len(slab) :]) + list(
            second.get_chemical_symbols()[len(slab) :]
        )
        np.testing.assert_allclose(
            composite.get_positions()[: len(slab)],
            slab.get_positions(),
            atol=0.0,
        )
        suffix = composite.get_positions()[len(slab) :]
        np.testing.assert_allclose(
            suffix[: len(first) - len(slab)],
            first.get_positions()[len(slab) :],
            atol=0.0,
        )
        np.testing.assert_allclose(
            suffix[len(first) - len(slab) :],
            second.get_positions()[len(slab) :],
            atol=0.0,
        )

    def test_cell_inherited_and_pbc_promoted_for_calculator(self):
        slab = make_slab()
        adsorbate = place_molecule_on_slab(slab, make_water())
        composite = build_composite_candidate(slab, [adsorbate[len(slab) :]])

        np.testing.assert_allclose(
            np.asarray(composite.get_cell()), np.asarray(slab.get_cell()), atol=0.0
        )
        # Slab-style [T, T, F] promotes to calculator-safe [T, T, True].
        assert list(composite.get_pbc()) == [True, True, True]

    def test_fixatoms_constraints_reference_prefix_only(self):
        slab = make_slab()
        frozen_before = sorted(slab.constraints[0].get_indices().tolist())
        adsorbate = place_molecule_on_slab(slab, make_water())
        composite = build_composite_candidate(slab, [adsorbate[len(slab) :]])

        assert len(composite.constraints) == 1
        frozen_after = sorted(composite.constraints[0].get_indices().tolist())
        assert frozen_after == frozen_before
        assert max(frozen_after) < len(slab)


# ---------------------------------------------------------------------------
# pack_exact_tuplet
# ---------------------------------------------------------------------------


class TestPackExactTuplet:
    def test_clear_pair_kept_unchanged(self):
        slab = make_slab()
        winners = [
            _winner(slab, pid=0, e_ads=-1.0, x_shift=2.5),
            _winner(slab, pid=1, e_ads=-0.9, x_shift=6.5),
        ]
        config = AdsorptionConfig(
            placement_clash_descent=True,
            min_adsorbate_separation=1.5,
        )
        packed = pack_exact_tuplet(winners, slab, config, material_type="slab")
        assert packed is not None
        assert [w.placement_id for w in packed] == [0, 1]
        for orig, out in zip(winners, packed, strict=True):
            np.testing.assert_allclose(
                out.atoms.positions[out.slab_size :],
                orig.atoms.positions[orig.slab_size :],
                atol=1e-9,
            )
        assert adsorbates_mutually_disconnected(
            packed[0].atoms[packed[0].slab_size :],
            packed[1].atoms[packed[1].slab_size :],
            float(config.connectivity_multiplier),
            cell=slab.get_cell(),
            material_type="slab",
        )

    def test_overlapping_pair_rejected_when_clash_descent_off(self):
        slab = make_slab()
        winners = [
            _winner(slab, pid=0, e_ads=-1.0, x_shift=5.0),
            _winner(slab, pid=1, e_ads=-0.9, x_shift=5.1),
        ]
        config = AdsorptionConfig(
            placement_clash_descent=False,
            min_adsorbate_separation=1.5,
        )
        assert pack_exact_tuplet(winners, slab, config, material_type="slab") is None

    def test_near_miss_rescued_when_clash_descent_on(self):
        slab = make_slab()
        # COM Δx=1.55 Å violates min_adsorbate_separation=1.5 Å so clash
        # descent=False rejects it while clash descent=True rescues it.
        winners = [
            _winner(slab, pid=0, e_ads=-1.0, x_shift=5.0),
            _winner(slab, pid=1, e_ads=-0.9, x_shift=6.55),
        ]
        config = AdsorptionConfig(
            placement_clash_descent=True,
            placement_x_range=(-1.5, 1.5),
            placement_y_range=(-1.5, 1.5),
            min_adsorbate_separation=1.5,
        )
        assert (
            pack_exact_tuplet(
                winners,
                slab,
                AdsorptionConfig(
                    placement_clash_descent=False,
                    min_adsorbate_separation=1.5,
                ),
                material_type="slab",
            )
            is None
        )
        packed = pack_exact_tuplet(winners, slab, config, material_type="slab")
        assert packed is not None
        assert [w.placement_id for w in packed] == [0, 1]
        assert not np.allclose(
            packed[1].atoms.positions[packed[1].slab_size :],
            winners[1].atoms.positions[winners[1].slab_size :],
            atol=1e-4,
        )
        assert adsorbates_mutually_disconnected(
            packed[0].atoms[packed[0].slab_size :],
            packed[1].atoms[packed[1].slab_size :],
            float(config.connectivity_multiplier),
            cell=slab.get_cell(),
            material_type="slab",
        )

    def test_anchor_pose_unchanged_on_clear_or_rescue(self):
        slab = make_slab()
        w1 = _winner(slab, pid=0, e_ads=-1.0, x_shift=5.0)
        w2 = _winner(slab, pid=1, e_ads=-0.9, x_shift=6.55)
        config = AdsorptionConfig(
            placement_clash_descent=True,
            placement_x_range=(-1.5, 1.5),
            placement_y_range=(-1.5, 1.5),
            min_adsorbate_separation=1.5,
        )
        com1_before = w1.atoms.get_positions()[w1.slab_size :].copy()
        packed = pack_exact_tuplet([w1, w2], slab, config, material_type="slab")
        assert packed is not None
        assert packed[0].placement_id == 0
        com1_after = packed[0].atoms.get_positions()[packed[0].slab_size :]
        np.testing.assert_allclose(com1_after, com1_before, atol=1e-6)

    def test_single_winner_returned_unchanged(self):
        slab = make_slab()
        w = _winner(slab, pid=0, e_ads=-1.0)
        packed = pack_exact_tuplet([w], slab, AdsorptionConfig(), material_type="slab")
        assert packed is not None
        assert packed[0] is w

    def test_empty_winners_returns_none(self):
        assert (
            pack_exact_tuplet([], make_slab(), AdsorptionConfig(), material_type="slab")
            is None
        )


def test_apply_suffix_to_result_recomputes_z_offset():
    """Suffix rewrite must keep z_offset consistent with COM and surface_ref."""
    from dataclasses import replace

    slab = make_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_hat = _slab_normal(cell)
    surface_ref = 5.0
    original_z_offset = 2.5
    winner = _winner(slab, pid=0, e_ads=-1.0, x_shift=5.0, z_offset=3.0)
    stale_desc = make_placement_descriptor(
        placement_id=0,
        z_offset=original_z_offset,
        surface_ref_z_abs=surface_ref,
        z_abs=surface_ref + original_z_offset,
    )
    winner = replace(winner, placement_descriptor=stale_desc)
    suffix = np.asarray(winner.atoms.get_positions()[winner.slab_size :], dtype=float)
    new_suffix = suffix + 1.5 * n_hat
    updated = _apply_suffix_to_result(winner, new_suffix, slab_atoms=slab)
    desc = updated.placement_descriptor
    com = np.mean(new_suffix, axis=0)
    expected_z_offset = float(np.dot(com, n_hat) - surface_ref)
    assert desc.surface_ref_z_abs == pytest.approx(surface_ref)
    assert desc.z_offset == pytest.approx(expected_z_offset)
    assert abs(desc.z_offset - original_z_offset) > 0.5
    assert float(np.dot(com, n_hat)) == pytest.approx(surface_ref + desc.z_offset)

    row = desc.to_row(include_provenance=True)
    assert row["initial_z_offset"] == pytest.approx(expected_z_offset)
    restored = PlacementDescriptor.from_row(row, placement_index=0)
    assert restored.z_offset == pytest.approx(expected_z_offset)
    assert restored.surface_ref_z_abs == pytest.approx(surface_ref)


# ---------------------------------------------------------------------------
# evaluate_composite_batch
# ---------------------------------------------------------------------------

E_SLAB = -200.0


def _evaluate_two_clear_winners(
    monkeypatch, *, energy: float | None = -230.0, **kwargs
):
    """Evaluate a 2-water tuplet with the identity relaxation patched in.

    ``energy=None`` leaves optimizer patching to the caller (used by tests
    that install a custom fake optimizer first).
    """
    slab = make_slab()
    winners = [
        _winner(slab, pid=0, e_ads=-1.0, x_shift=3.5),
        _winner(slab, pid=1, e_ads=-0.8, x_shift=7.0),
    ]
    if energy is not None:
        _identity_relaxation(monkeypatch, energy=energy)
    batch = evaluate_composite_batch(
        [winners],
        slab_atoms=slab,
        base_slab=slab.copy(),
        ts_model=None,
        config=AdsorptionConfig(**{**kwargs.pop("config_overrides", {})}),
        E_slab=E_SLAB,
        **kwargs,
        material_type="slab",
    )
    return slab, winners, batch


class TestEvaluateCompositeBatch:
    def test_success_shares_composite_and_full_tuplet_energies(self, monkeypatch):
        # E(tuplet) = -230; sum(E_mol) = -20 -> E_ads total = -10, per mol = -5.
        slab, winners, batch = _evaluate_two_clear_winners(monkeypatch, energy=-230.0)
        assert batch.failures == []
        valid = batch.valid
        assert len(valid) == 1
        rewritten = valid[0]
        assert len(rewritten) == 2

        first, second = rewritten
        for row in (first, second):
            assert row.energy_adslab == pytest.approx(-230.0)
            assert row.energy_slab == pytest.approx(E_SLAB)
            assert row.energy_adsorbate == pytest.approx(-20.0)
            assert row.energy_adsorption == pytest.approx(-5.0)
            assert row.energy_adslab - row.energy_slab - row.energy_adsorbate == (
                pytest.approx(row.energy_adsorption * 2)
            )
            assert row.slab_size == len(slab)
            assert len(row.atoms) == len(slab) + 2 * len(make_water())
            assert list(row.atoms.get_pbc()) == [True, True, False]
            assert row.atoms.get_potential_energy() == pytest.approx(-230.0)

        # Per-unit identity survives the rewrite.
        assert (first.molecule, first.placement_id) == (
            winners[0].molecule,
            winners[0].placement_id,
        )
        assert first.placement_descriptor is winners[0].placement_descriptor
        assert first.distance > 0 and second.distance > 0

        # Composite atoms are shared (same positions) across committed rows.
        np.testing.assert_allclose(
            first.atoms.get_positions(), second.atoms.get_positions(), atol=0.0
        )

    def test_optimizer_none_fails_cleanly(self, monkeypatch):
        monkeypatch.setattr(
            "metalsurfer.workflow.composite.optimize_adsorbate_slab_batched",
            lambda *_a, **_kw: [None],
        )
        _, _, batch = _evaluate_two_clear_winners(monkeypatch, energy=None)
        assert batch.valid == []
        assert batch.failures == ["optimizer_none"]

    def test_desorbed_unit_rejects_whole_composite(self, monkeypatch):
        slab = make_slab()
        winners = [
            _winner(slab, pid=0, e_ads=-1.0, x_shift=3.5),
            _winner(slab, pid=1, e_ads=-0.8, x_shift=7.0, z_offset=50.0),
        ]
        _identity_relaxation(monkeypatch, energy=-230.0)
        batch = evaluate_composite_batch(
            [winners],
            slab_atoms=slab,
            base_slab=slab.copy(),
            ts_model=None,
            config=AdsorptionConfig(),
            E_slab=E_SLAB,
            material_type="slab",
        )
        assert batch.valid == []
        assert batch.failures
        assert batch.failures[0].startswith("desorbed")

    def test_frozen_substrate_drift_rejects_composite(self, monkeypatch):
        n_substrate = len(make_slab())

        def _drifting_optimize(combined_atoms_list, _slab, _ts_model, **_kw):
            out = []
            for atoms in combined_atoms_list:
                copy = atoms.copy()
                # Drop constraints first: FixAtoms.adjust_positions would
                # otherwise pin the frozen atoms and mask the simulated drift.
                copy.set_constraint()
                pos = copy.get_positions().copy()
                pos[:n_substrate] += 5.0
                copy.set_positions(pos)
                copy.calc = mock_calculator(energy=-230.0, n_atoms=len(copy))
                out.append(copy)
            return out

        monkeypatch.setattr(
            "metalsurfer.workflow.composite.optimize_adsorbate_slab_batched",
            _drifting_optimize,
        )
        _, _, batch = _evaluate_two_clear_winners(monkeypatch, energy=None)
        assert batch.valid == []
        assert batch.failures
        assert batch.failures[0].startswith("frozen_drift")

    def test_topology_guard_failure_is_reported(self, monkeypatch):
        _, _, batch = _evaluate_two_clear_winners(
            monkeypatch,
            energy=-230.0,
            topology_check=lambda _atoms, names, _ranges: (
                False,
                f"expected {len(names)} units, found 1",
            ),
        )
        assert batch.valid == []
        assert batch.failures
        assert batch.failures[0].startswith("topology")

    def test_energy_cap_applies_per_molecule(self, monkeypatch):
        # Per-molecule E_ads = (1000 + 220) / 2 >> default cap of 5 eV.
        _, _, batch = _evaluate_two_clear_winners(monkeypatch, energy=1000.0)
        assert batch.valid == []
        assert batch.failures
        assert batch.failures[0].startswith("energy_cap")

    def test_empty_groups_short_circuits(self):
        batch = evaluate_composite_batch(
            [],
            slab_atoms=make_slab(),
            base_slab=make_slab(),
            ts_model=None,
            config=AdsorptionConfig(),
            E_slab=E_SLAB,
            material_type="slab",
        )
        assert batch.valid == []
        assert batch.failures == []

    def test_desorption_ignores_prior_adsorbates_in_coverage_prefix(self, monkeypatch):
        """A unit far from metal but near a prior organic must still fail desorption."""
        bare = make_slab()
        # Prior water bound near the surface; coverage prefix includes it.
        coverage = place_molecule_on_slab(
            bare, make_water(), z_offset=2.0, x_shift=5.0, y_shift=5.0
        )
        # New unit sits a few Å above the prior water: close to organics, far from Ru.
        desorbed = place_molecule_on_slab(
            coverage, make_water(), z_offset=3.0, x_shift=5.0, y_shift=5.0
        )
        winner = make_screening_result(
            molecule="water",
            placement_id=0,
            energy_adsorption=-1.0,
            atoms=desorbed,
            slab_size=len(coverage),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(placement_id=0),
        )

        # Sanity: without a bare prefix, min distance to the coverage slab looks
        # bound (near prior water); with bare prefix the new unit is desorbed.
        unit_size = len(desorbed) - len(coverage)
        dist_all = _per_unit_surface_distances(
            desorbed,
            n_substrate=len(coverage),
            unit_sizes=[unit_size],
            material_type="slab",
        )[0]
        dist_prefix = _per_unit_surface_distances(
            desorbed,
            n_substrate=len(coverage),
            unit_sizes=[unit_size],
            surface_prefix_atoms=len(bare),
            material_type="slab",
        )[0]
        assert dist_all < 4.0
        assert dist_prefix > 4.0

        def _fake_optimize(combined_atoms_list, _slab, _ts_model, **_kwargs):
            out = []
            for atoms in combined_atoms_list:
                copy = atoms.copy()
                copy.calc = mock_calculator(energy=-230.0, n_atoms=len(copy))
                out.append(copy)
            return out

        monkeypatch.setattr(
            "metalsurfer.workflow.composite.optimize_adsorbate_slab_batched",
            _fake_optimize,
        )
        batch = evaluate_composite_batch(
            [[winner]],
            slab_atoms=coverage,
            base_slab=bare,
            ts_model=None,
            config=AdsorptionConfig(binding_distance_threshold=4.0),
            E_slab=E_SLAB,
            material_type="slab",
        )
        assert batch.valid == []
        assert batch.failures
        assert batch.failures[0].startswith("desorbed")

    def test_nan_energy_rejected(self, monkeypatch):
        """NaN E_ads/mol must not bypass max_adsorption_energy."""
        slab = make_slab()
        winners = [
            _winner(slab, pid=0, e_ads=-1.0, x_shift=3.5),
            _winner(slab, pid=1, e_ads=-0.8, x_shift=7.0),
        ]
        _identity_relaxation(monkeypatch, energy=-230.0)
        batch = evaluate_composite_batch(
            [winners],
            slab_atoms=slab,
            base_slab=slab.copy(),
            ts_model=None,
            config=AdsorptionConfig(),
            E_slab=float("nan"),
            material_type="slab",
        )
        assert batch.valid == []
        assert batch.failures
        assert "non-finite" in batch.failures[0]

    def test_debug_write_initial_placements_writes_composite(
        self, monkeypatch, workdir
    ):
        """evaluate_composite_batch dumps full composite geometries when enabled."""
        from ase.io import read as ase_read

        slab, _, batch = _evaluate_two_clear_winners(
            monkeypatch,
            energy=-230.0,
            surface_type="debug_comp",
            molecule_name="water",
            config_overrides={"debug_write_initial_placements": True},
        )
        assert len(batch.valid) == 1
        xyz_path = (
            workdir
            / "results_debug_comp"
            / "xyz_structures"
            / "water_all"
            / "initial_000.xyz"
        )
        assert xyz_path.exists()
        dumped = ase_read(str(xyz_path))
        assert len(dumped) == len(slab) + 2 * len(make_water())


def test_assemblers_try_all_seeds_past_halfway_misses(monkeypatch):
    """Regression: misses counter must not stop assembly after half the queue fails."""
    from metalsurfer.workflow import composite as composite_mod
    from metalsurfer.workflow.composite import (
        assemble_joint_config_groups,
        assemble_quota_joint_configs,
    )

    slab = make_slab(nx=8)
    config = AdsorptionConfig(placement_clash_descent=False)
    # 6 poses: only seeds 4 and 5 can pair with each other (4 leading misses > half of 6).
    poses_a = [
        _winner(slab, pid=i, x_shift=2.0 + i * 2.5, molecule="A") for i in range(6)
    ]
    poses_b = [
        _winner(slab, pid=10 + i, x_shift=2.0 + i * 2.5, molecule="B") for i in range(3)
    ]
    real_accept = composite_mod._accept_packed_pose

    def _accept(group, index, **kwargs):
        seed_pid = group[0].placement_id if group else None
        if seed_pid in {0, 1, 2, 3}:
            return None
        return real_accept(group, index, **kwargs)

    monkeypatch.setattr(composite_mod, "_accept_packed_pose", _accept)

    exact = assemble_joint_config_groups(
        poses_a,
        n_per_config=2,
        n_configs=1,
        slab_atoms=slab,
        config=config,
        material_type="slab",
        n_substrate=len(slab),
    )
    assert len(exact) == 1
    assert {r.placement_id for r in exact[0]} == {4, 5}

    quota = assemble_quota_joint_configs(
        {"A": poses_a, "B": poses_b},
        quotas={"A": 1, "B": 1},
        n_configs=1,
        slab_atoms=slab,
        config=config,
        material_type="slab",
        n_substrate=len(slab),
    )
    assert len(quota) == 1
    assert quota[0][0].placement_id == 4
    # Failed picks must restore B in original order, so B's first pose (pid=10) wins.
    assert quota[0][1].placement_id == 10


def test_apply_suffix_to_result_uses_site_normal_and_updates_slab_xy_frac():
    from dataclasses import replace

    from metalsurfer.placement.site_coords import _wrapped_slab_fractional

    slab = make_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    winner = _winner(slab, pid=0, e_ads=-1.0, x_shift=3.0, y_shift=4.0, z_offset=3.0)
    desc = make_placement_descriptor(
        placement_id=0,
        surface_ref_z_abs=0.0,
        site_xy_frac_a=0.0,
        site_xy_frac_b=0.0,
    )
    winner = replace(winner, placement_descriptor=desc)
    suffix = np.asarray(winner.atoms.get_positions()[winner.slab_size :], dtype=float)
    shifted = suffix + np.array([2.5, 1.5, 0.0])

    # On slabs: wrapped fractional (a, b) updates after XY shift.
    updated_slab = _apply_suffix_to_result(
        winner, shifted, slab_atoms=slab, material_type="slab"
    )
    expected_frac = _wrapped_slab_fractional(np.mean(shifted, axis=0), cell)[:2]
    assert updated_slab.placement_descriptor.site_xy_frac_a == pytest.approx(
        float(expected_frac[0])
    )
    assert updated_slab.placement_descriptor.site_xy_frac_b == pytest.approx(
        float(expected_frac[1])
    )

    # On nanoparticles: uses local outward site_normal for z_offset and keeps xy_frac.
    side_normal = np.array([1.0, 0.0, 0.0])
    updated_np = _apply_suffix_to_result(
        winner,
        shifted,
        slab_atoms=slab,
        site_normal=side_normal,
        material_type="nanoparticle",
    )
    assert updated_np.placement_descriptor.z_offset == pytest.approx(
        float(np.dot(np.mean(shifted, axis=0), side_normal))
    )
    assert updated_np.placement_descriptor.site_xy_frac_a == pytest.approx(0.0)


def test_composite_skip_desorption_check_emits_warning(monkeypatch, caplog):
    import logging

    from metalsurfer._logging import reset_warned_once

    reset_warned_once()
    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.shared"):
        _, _, batch = _evaluate_two_clear_winners(
            monkeypatch,
            energy=-230.0,
            config_overrides={"skip_desorption_check": True},
        )
    assert len(batch.valid) == 1
    assert any("skip_desorption_check" in r.getMessage() for r in caplog.records)


def test_lateral_packing_helpers_none_quat_pbc_com_isotropic_species_and_rollback(
    monkeypatch,
):
    """Unit tests for lateral-contact frame, species-keyed motifs, and quota rollback."""
    from metalsurfer.workflow import composite as comp

    cell = np.diag([10.0, 10.0, 15.0])
    pbc = np.array([True, True, False], dtype=bool)
    desc_none = make_placement_descriptor(
        placement_id=0, quat_w=None, quat_x=None, quat_y=None, quat_z=None
    )
    # 1) None quaternions do not crash and mark frame isotropic.
    frag_split = Atoms(
        "CO", positions=[[0.2, 5.0, 5.0], [9.1, 5.0, 5.0]], cell=cell, pbc=pbc
    )
    f_cache: comp._FrameCache = {}
    fr_none = comp._pose_lateral_frame(
        frag_split, desc_none, f_cache, cell=cell, pbc=pbc
    )
    assert fr_none.isotropic is True
    # 2) PBC-split CO (0.2 and 9.1 across 10 A cell -> 1.1 A bond) has radius ~0.55 A, not ~4.5 A.
    assert fr_none.radius == pytest.approx(0.55, abs=1e-6)

    # 3) Ephemeral Atoms slices cannot alias cache entries.
    desc_rot = make_placement_descriptor(
        placement_id=1, quat_w=1.0, quat_x=0.0, quat_y=0.0, quat_z=0.0
    )
    fr_a = comp._pose_lateral_frame(
        Atoms("CO", positions=[[1.0, 1.0, 5.0], [2.1, 1.0, 5.0]]),
        desc_rot,
        f_cache,
        cell=cell,
        pbc=pbc,
    )
    fr_b = comp._pose_lateral_frame(
        Atoms("CO", positions=[[7.0, 7.0, 5.0], [8.1, 7.0, 5.0]]),
        desc_rot,
        f_cache,
        cell=cell,
        pbc=pbc,
    )
    assert not np.allclose(fr_a.com, fr_b.com)

    # 4) Single-atom adsorbates emit zero spurious orientation novelty.
    o1 = Atoms("O", positions=[[2.0, 5.0, 5.0]], cell=cell, pbc=pbc)
    o2 = Atoms("O", positions=[[4.4, 5.0, 5.0]], cell=cell, pbc=pbc)
    n_lat, nov, _, motifs = comp._lateral_contact_geometry(
        comp._pose_lateral_frame(o2, desc_rot, f_cache, cell=cell, pbc=pbc),
        [comp._pose_lateral_frame(o1, desc_rot, f_cache, cell=cell, pbc=pbc)],
        cand_mol="O",
        group_mols=["O"],
        cell=cell,
        pbc=pbc,
        ratio_pbc=[True, True, False],
        inner=1.3,
        outer=2.6,
        seen_motifs={},
    )
    assert n_lat == 1 and nov == 0.0 and motifs == []

    # 5) Heterogeneous species pairs do not swap body frames (symmetric=False).
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0])
    assert comp._motif_dist_sq((u, v), (v, u), symmetric=True) == pytest.approx(0.0)
    assert comp._motif_dist_sq((u, v), (v, u), symmetric=False) == pytest.approx(4.0)

    # 6) Failed multi-species pack in assemble_quota_joint_configs does not mutate seen_motifs.
    slab = make_slab(nx=4, ny=4)
    seen_snapshots: list[int] = []
    orig_grow = comp._grow_packed_group

    def _spy_grow(*args, **kwargs):
        seen_snapshots.append(
            sum(len(v) for v in (kwargs.get("seen_motifs") or {}).values())
        )
        return orig_grow(*args, **kwargs)

    monkeypatch.setattr(comp, "_grow_packed_group", _spy_grow)
    co_a = make_screening_result(
        molecule="A",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=place_molecule_on_slab(
            slab,
            Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.13]]),
            x_shift=2.0,
            y_shift=2.0,
        ),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=0, site_index=0),
    )
    co_b = make_screening_result(
        molecule="B",
        placement_id=1,
        energy_adsorption=-1.0,
        atoms=place_molecule_on_slab(
            slab,
            Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.13]]),
            x_shift=4.6,
            y_shift=2.0,
        ),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=1, site_index=1),
    )
    # 3-member quota (A=1, B=1, C=1) fails on C (same occupied site 0) after A+B succeeded.
    co_c_blocked = make_screening_result(
        molecule="C",
        placement_id=2,
        energy_adsorption=-1.0,
        atoms=co_a.atoms.copy(),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=2, site_index=0),
    )
    groups = comp.assemble_quota_joint_configs(
        {"A": [co_a], "B": [co_b], "C": [co_c_blocked]},
        quotas={"A": 1, "B": 1, "C": 1},
        n_configs=1,
        slab_atoms=slab,
        config=AdsorptionConfig(),
        material_type="slab",
        n_substrate=len(slab),
        site_positions={0: np.array([2.0, 2.0, 5.0]), 1: np.array([4.6, 2.0, 5.0])},
    )
    assert groups == []
    assert all(count == 0 for count in seen_snapshots)


def test_unwrapped_com_frag_cache_identity_and_incomplete_pack_phase(monkeypatch):
    from metalsurfer.workflow import composite as comp

    cell = np.diag([10.0, 10.0, 20.0])
    _, com = comp._unwrapped_positions_and_com(
        np.array([[0.2, 5.0, 10.0], [9.8, 5.0, 10.0]]),
        cell=cell,
        pbc=np.array([True, True, False]),
    )
    assert np.allclose(com, [0.0, 5.0, 10.0], atol=1e-6) or np.allclose(
        com, [10.0, 5.0, 10.0], atol=1e-6
    )

    slab = make_slab(nx=2, ny=2)
    r1 = make_screening_result(
        molecule="H",
        placement_id=0,
        energy_adsorption=-0.5,
        atoms=slab + Atoms("H", positions=[[0.0, 0.0, 10.0]]),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=0, site_index=0),
    )
    r2 = make_screening_result(
        molecule="O",
        placement_id=1,
        energy_adsorption=-0.5,
        atoms=slab + Atoms("O", positions=[[1.0, 1.0, 10.0]]),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=1, site_index=1),
    )
    # Forced id() collision with a different ScreeningResult must not return stale fragment.
    fcache: comp._FragCache = {id(r2): (r1, r1.atoms[r1.slab_size :])}
    assert comp._fragment_of(r2, fcache).get_chemical_symbols() == ["O"]

    # Incomplete pack must not advance count_phase before retrying.
    poses = [
        r1,
        r2,
        make_screening_result(
            molecule="H",
            placement_id=2,
            energy_adsorption=-0.5,
            atoms=slab + Atoms("H", positions=[[2.0, 2.0, 10.0]]),
            slab_size=len(slab),
            distance=2.0,
            placement_descriptor=make_placement_descriptor(
                placement_id=2, site_index=2
            ),
        ),
    ]
    seen_phases: list[int] = []

    def _fake_grow(group, _candidates, **kwargs):
        seen_phases.append(kwargs["count_phase"])
        call_n = len(seen_phases)
        if call_n == 1:
            return [poses[0]], [0], kwargs["count_phase"] + 5
        if call_n == 2:
            return list(group), [], kwargs["count_phase"] + 5
        if call_n == 3:
            return [poses[1]], [0], kwargs["count_phase"] + 1
        return [*group, poses[2]], [0], kwargs["count_phase"] + 1

    monkeypatch.setattr(comp, "_grow_packed_group", _fake_grow)
    groups = comp.assemble_joint_config_groups(
        poses,
        n_per_config=2,
        n_configs=1,
        slab_atoms=slab,
        config=AdsorptionConfig(),
        material_type="slab",
    )
    assert len(groups) == 1 and seen_phases == [0, 0, 0, 0]


@pytest.mark.parametrize("with_nonempty", [False, True])
def test_evaluate_composite_batch_rejects_empty_group(with_nonempty: bool):
    """evaluate_composite_batch raises ValueError when config_groups contains []."""
    slab = make_slab(nx=2, ny=2)
    groups: list[list[ScreeningResult]] = (
        [[_winner(slab)], []] if with_nonempty else [[]]
    )
    with pytest.raises(ValueError, match="empty groups"):
        evaluate_composite_batch(
            groups,
            slab_atoms=slab,
            base_slab=slab,
            ts_model=object(),
            config=AdsorptionConfig(),
            material_type="slab",
            E_slab=-10.0,
        )
