"""Unit tests for n-tuplet composite construction, selection, and commit."""

import numpy as np
import pytest
from ase import Atoms

from metalsurfer._geom_pbc import slab_normal
from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import _min_covalent_ratio_from_arrays, _pbc_for_cell
from metalsurfer.models import PlacementDescriptor, ScreeningResult
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.workflow.composite import (
    _apply_suffix_to_result,
    _per_unit_surface_distances,
    assemble_quota_joint_configs,
    build_composite_candidate,
    evaluate_composite_batch,
)

from .conftest import (
    assert_energy_identity,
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
    def test_prefix_suffix_order_cell_pbc_and_fixatoms_preserved(self):
        slab = make_slab()
        frozen_before = sorted(slab.constraints[0].get_indices().tolist())
        first = place_molecule_on_slab(slab, make_water(), x_shift=3.5)
        second = place_molecule_on_slab(slab, make_water(), x_shift=7.0)
        n = len(slab)
        composite = build_composite_candidate(slab, [first[n:], second[n:]])

        assert list(composite.get_chemical_symbols()) == (
            list(slab.get_chemical_symbols())
            + list(first.get_chemical_symbols()[n:])
            + list(second.get_chemical_symbols()[n:])
        )
        np.testing.assert_allclose(
            composite.get_positions()[:n], slab.get_positions(), atol=0.0
        )
        suffix = composite.get_positions()[n:]
        np.testing.assert_allclose(
            suffix[: len(first) - n], first.get_positions()[n:], atol=0.0
        )
        np.testing.assert_allclose(
            suffix[len(first) - n :], second.get_positions()[n:], atol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(composite.get_cell()), np.asarray(slab.get_cell()), atol=0.0
        )
        # Slab-style [T, T, F] promotes to calculator-safe [T, T, True].
        assert list(composite.get_pbc()) == [True, True, True]
        assert len(composite.constraints) == 1
        frozen_after = sorted(composite.constraints[0].get_indices().tolist())
        assert frozen_after == frozen_before and max(frozen_after) < n


# ---------------------------------------------------------------------------
# assemble_quota_joint_configs
# ---------------------------------------------------------------------------


def _pack_single_water_group(
    winners: list[ScreeningResult],
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    n_substrate: int | None = None,
) -> list[ScreeningResult] | None:
    if not winners:
        return None
    groups = assemble_quota_joint_configs(
        {"water": winners},
        quotas={"water": len(winners)},
        n_configs=1,
        slab_atoms=slab,
        config=config,
        material_type="slab",
        n_substrate=n_substrate,
    )
    return groups[0] if groups else None


class TestAssembleQuotaJointConfigs:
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
        packed = _pack_single_water_group(winners, slab, config)
        assert packed is not None
        assert [w.placement_id for w in packed] == [0, 1]
        for orig, out in zip(winners, packed, strict=True):
            np.testing.assert_allclose(
                out.atoms.positions[out.slab_size :],
                orig.atoms.positions[orig.slab_size :],
                atol=1e-9,
            )
        cell_arr = np.asarray(slab.get_cell(), dtype=float)
        pbc = _pbc_for_cell("slab", cell_arr)
        a0 = packed[0].atoms[packed[0].slab_size :]
        a1 = packed[1].atoms[packed[1].slab_size :]
        assert _min_covalent_ratio_from_arrays(
            np.asarray(a0.positions, dtype=float),
            tabulated_radii(a0.get_chemical_symbols(), kind="covalent"),
            np.asarray(a1.positions, dtype=float),
            tabulated_radii(a1.get_chemical_symbols(), kind="covalent"),
            cell=cell_arr,
            pbc=pbc,
        ) > float(config.connectivity_multiplier)

    def test_edge_cases_empty_single_and_overlapping_no_descent(self):
        slab = make_slab()
        assert (
            assemble_quota_joint_configs(
                {"water": []},
                quotas={"water": 0},
                n_configs=1,
                slab_atoms=slab,
                config=AdsorptionConfig(),
                material_type="slab",
            )
            == []
        )
        w = _winner(slab, pid=0, e_ads=-1.0)
        packed = _pack_single_water_group([w], slab, AdsorptionConfig())
        assert packed is not None and packed[0] is w
        overlap = [
            _winner(slab, pid=0, e_ads=-1.0, x_shift=5.0),
            _winner(slab, pid=1, e_ads=-0.9, x_shift=5.1),
        ]
        assert (
            _pack_single_water_group(
                overlap,
                slab,
                AdsorptionConfig(
                    placement_clash_descent=False, min_adsorbate_separation=1.5
                ),
            )
            is None
        )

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
            _pack_single_water_group(
                winners,
                slab,
                AdsorptionConfig(
                    placement_clash_descent=False,
                    min_adsorbate_separation=1.5,
                ),
            )
            is None
        )
        com1_before = winners[0].atoms.get_positions()[winners[0].slab_size :].copy()
        packed = _pack_single_water_group(winners, slab, config)
        assert packed is not None
        assert [w.placement_id for w in packed] == [0, 1]
        np.testing.assert_allclose(
            packed[0].atoms.get_positions()[packed[0].slab_size :],
            com1_before,
            atol=1e-6,
        )
        assert not np.allclose(
            packed[1].atoms.positions[packed[1].slab_size :],
            winners[1].atoms.positions[winners[1].slab_size :],
            atol=1e-4,
        )
        cell_arr = np.asarray(slab.get_cell(), dtype=float)
        pbc = _pbc_for_cell("slab", cell_arr)
        a0 = packed[0].atoms[packed[0].slab_size :]
        a1 = packed[1].atoms[packed[1].slab_size :]
        assert _min_covalent_ratio_from_arrays(
            np.asarray(a0.positions, dtype=float),
            tabulated_radii(a0.get_chemical_symbols(), kind="covalent"),
            np.asarray(a1.positions, dtype=float),
            tabulated_radii(a1.get_chemical_symbols(), kind="covalent"),
            cell=cell_arr,
            pbc=pbc,
        ) > float(config.connectivity_multiplier)


def test_apply_suffix_to_result_recomputes_z_offset():
    """Suffix rewrite must keep z_offset consistent with COM and surface_ref."""
    from dataclasses import replace

    slab = make_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_hat = slab_normal(cell)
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
        _winner(slab, pid=0, e_ads=-1.0, x_shift=3.5, z_offset=3.0),
        _winner(slab, pid=1, e_ads=-0.8, x_shift=7.0, z_offset=3.5),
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
        assert winners[0].to_row()["pack_size"] == 1
        for row in (first, second):
            assert row.pack_size == 2
            assert row.to_row()["pack_size"] == 2
            assert row.energy_adslab == pytest.approx(-230.0, abs=1e-9)
            assert row.energy_adsorption == pytest.approx(-5.0, abs=1e-9)
            assert_energy_identity(
                row,
                expected_n=2,
                expected_slab=E_SLAB,
                expected_adsorbate=-20.0,
            )
            assert row.slab_size == len(slab)
            assert len(row.atoms) == len(slab) + 2 * len(make_water())
            assert list(row.atoms.get_pbc()) == [True, True, False]

        # Per-unit identity survives the rewrite.
        assert (first.molecule, first.placement_id) == (
            winners[0].molecule,
            winners[0].placement_id,
        )
        assert first.placement_descriptor is winners[0].placement_descriptor
        expected_dists = _per_unit_surface_distances(
            first.atoms,
            n_substrate=len(slab),
            unit_sizes=[len(make_water()), len(make_water())],
            material_type="slab",
        )
        assert first.distance == pytest.approx(expected_dists[0], abs=1e-9)
        assert second.distance == pytest.approx(expected_dists[1], abs=1e-9)
        assert first.distance != pytest.approx(2.5, abs=1e-3)
        assert second.distance != pytest.approx(first.distance, abs=1e-3)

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
        assert batch.failures == ["optimizer_returned_none"]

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

    def test_energy_cap_checked_before_topology_check(self, monkeypatch):
        """High-energy decomposed composites fail as energy_cap rather than topology/filter."""
        topo_called = False

        def _failing_topo(_atoms, _names, _ranges):
            nonlocal topo_called
            topo_called = True
            return False, "decomposed"

        _, _, batch = _evaluate_two_clear_winners(
            monkeypatch,
            energy=1000.0,
            topology_check=_failing_topo,
        )
        assert batch.valid == []
        assert batch.failures
        assert batch.failures[0].startswith("energy_cap:")
        assert not topo_called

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

        _identity_relaxation(monkeypatch, energy=-230.0)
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

    homogeneous = assemble_quota_joint_configs(
        {"A": poses_a},
        quotas={"A": 2},
        n_configs=1,
        slab_atoms=slab,
        config=config,
        material_type="slab",
        n_substrate=len(slab),
    )
    assert len(homogeneous) == 1
    assert {r.placement_id for r in homogeneous[0]} == {4, 5}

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

    import metalsurfer._logging as _ms_logging

    with _ms_logging._warned_once_lock:
        _ms_logging._warned_once.clear()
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
            sum(len(v) for v in kwargs["pack_ctx"].seen_motifs.values())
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
    )
    r2 = make_screening_result(
        molecule="O",
        placement_id=1,
        energy_adsorption=-0.5,
        atoms=slab + Atoms("O", positions=[[1.0, 1.0, 10.0]]),
        slab_size=len(slab),
        distance=2.0,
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
    groups = comp.assemble_quota_joint_configs(
        {"H": poses},
        quotas={"H": 2},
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


def test_per_unit_surface_distances_and_negative_quota_guards():
    """_per_unit_surface_distances rejects zero prefix/degenerate cell; quotas reject negative."""
    from metalsurfer.exceptions import GeometryValidationError
    from metalsurfer.workflow.composite import assemble_quota_joint_configs

    slab = make_slab(nx=2, ny=2)
    combined = place_molecule_on_slab(slab, make_water())
    with pytest.raises(ValueError, match="surface_prefix_atoms"):
        _per_unit_surface_distances(
            combined,
            n_substrate=len(slab),
            unit_sizes=[3],
            material_type="slab",
            surface_prefix_atoms=0,
        )

    degenerate = combined.copy()
    degenerate.set_cell(np.zeros((3, 3)))
    with pytest.raises(GeometryValidationError, match="degenerate"):
        _per_unit_surface_distances(
            degenerate,
            n_substrate=len(slab),
            unit_sizes=[3],
            material_type="slab",
        )

    with pytest.raises(ValueError, match="non-negative"):
        assemble_quota_joint_configs(
            {"A": [_winner(slab, molecule="A")]},
            quotas={"A": -1},
            n_configs=1,
            slab_atoms=slab,
            config=AdsorptionConfig(),
            material_type="slab",
        )


def test_rewritten_composite_rows_have_independent_atoms_copies(monkeypatch):
    """Each ScreeningResult in a relaxed composite gets its own mutable Atoms copy."""
    _slab, _winners, batch = _evaluate_two_clear_winners(monkeypatch, energy=-230.0)
    first, second = batch.valid[0]
    assert first.atoms is not second.atoms
    before = second.atoms.get_positions().copy()
    first.atoms.positions[0, 0] += 99.0
    np.testing.assert_allclose(second.atoms.get_positions(), before, atol=0.0)
    assert second.atoms.get_potential_energy() == pytest.approx(-230.0)


def test_apply_suffix_to_result_uses_radial_z_offset_on_site_free_zero_cell_nanoparticle():
    """Site-free zero-cell nanoparticle computes radial z_offset matching pose/build.py."""
    cluster = Atoms(
        "Pt4",
        positions=[
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        pbc=False,
    )
    radial_origin = np.mean(cluster.get_positions(), axis=0)
    surface_ref = 1.0
    water = make_water()
    water.translate([3.5, 4.0, 0.0])
    combined = cluster + water
    desc = make_placement_descriptor(
        placement_id=0,
        site_index=-1,
        surface_ref_z_abs=surface_ref,
        z_offset=2.0,
    )
    winner = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=combined,
        slab_size=len(cluster),
        distance=2.5,
        placement_descriptor=desc,
    )
    new_suffix = water.get_positions() + np.array([1.0, 0.5, 0.0])
    updated = _apply_suffix_to_result(
        winner,
        new_suffix,
        slab_atoms=cluster,
        material_type="nanoparticle",
        n_substrate=len(cluster),
    )
    expected_com = np.mean(new_suffix, axis=0)
    expected_radial = float(np.linalg.norm(expected_com - radial_origin) - surface_ref)
    assert updated.placement_descriptor.z_offset == pytest.approx(expected_radial)


def test_clash_rescued_pose_recomputes_post_rescue_lateral_motifs():
    """Clash-rescued candidate computes non-empty motifs on its post-rescue geometry."""
    from dataclasses import replace

    from metalsurfer.workflow import composite as comp

    slab = make_slab(nx=6, ny=4)
    cell = np.asarray(slab.get_cell(), dtype=float)
    z_top = float(np.max(slab.get_positions()[:, 2]))

    def _co_pose(pid: int, x: float, site_idx: int) -> ScreeningResult:
        co = Atoms("CO", positions=[[x, 4.0, z_top + 2.2], [x, 4.0, z_top + 3.33]])
        combined = slab + co
        desc = make_placement_descriptor(
            placement_id=pid,
            site_index=site_idx,
            quat_w=1.0,
            quat_x=0.0,
            quat_y=0.0,
            quat_z=0.0,
        )
        return make_screening_result(
            molecule="CO",
            placement_id=pid,
            energy_adsorption=-1.0,
            atoms=combined,
            slab_size=len(slab),
            distance=2.2,
            placement_descriptor=desc,
        )

    anchor = _co_pose(0, 4.0, 0)
    # Clashing partner (Δx = 1.65 Å < inner shell) that clash descent pushes into lateral shell.
    clashing = _co_pose(1, 5.65, 1)
    # Build a rescued copy positioned cleanly in the lateral contact shell (Δx = 2.6 Å).
    rescued = replace(
        clashing,
        atoms=slab
        + Atoms("CO", positions=[[6.6, 4.0, z_top + 2.2], [6.6, 4.0, z_top + 3.33]]),
        placement_descriptor=replace(clashing.placement_descriptor, x=6.6, x_abs=6.6),
    )

    pool = [anchor, clashing]
    frag_cache: comp._FragCache = {}
    site_at, peek_adsorbate, mol_at = comp._make_pool_accessors(pool, frag_cache)

    orig_rescue = comp._try_rescue_suffix
    try:
        comp._try_rescue_suffix = lambda *_a, **_k: rescued  # type: ignore[assignment]
        pack_ctx = comp._make_packing_context(
            slab,
            AdsorptionConfig(placement_clash_descent=True),
            material_type="slab",
            n_substrate=len(slab),
            frag_cache=frag_cache,
        )
        picked = comp._select_packing_partner(
            [anchor],
            [1],
            pose_at=lambda i: pool[i],
            site_at=site_at,
            pack_ctx=pack_ctx,
            count_phase=0,
            peek_adsorbate=peek_adsorbate,
            mol_at=mol_at,
        )
    finally:
        comp._try_rescue_suffix = orig_rescue  # type: ignore[assignment]

    assert picked is not None
    packed, chosen, _phase, motifs = picked
    assert chosen == 1
    assert packed[-1] is rescued
    # Pre-rescue pose was clashing (empty motifs), post-rescue pose is in lateral shell -> non-empty motifs!
    assert len(motifs) == 1
    assert motifs[0][0] == ("CO", "CO")
    assert cell.shape == (3, 3)


def test_evaluate_composite_batch_debug_batch_prefix_avoids_overwrites(
    monkeypatch, workdir
):
    """Successive BO composite batches with debug_batch_index write distinct files."""
    slab = make_slab()
    winners = [
        _winner(slab, pid=0, e_ads=-1.0, x_shift=3.5, z_offset=3.0),
        _winner(slab, pid=1, e_ads=-0.8, x_shift=7.0, z_offset=3.5),
    ]
    _identity_relaxation(monkeypatch, energy=-230.0)
    cfg = AdsorptionConfig(debug_write_initial_placements=True)
    for b_idx in (0, 1):
        evaluate_composite_batch(
            [winners],
            slab_atoms=slab,
            base_slab=slab.copy(),
            ts_model=None,
            config=cfg,
            E_slab=E_SLAB,
            material_type="slab",
            surface_type="bo_batch_dbg",
            molecule_name="water",
            debug_sites_step=2,
            debug_batch_index=b_idx,
        )
    xyz_dir = workdir / "results_bo_batch_dbg" / "xyz_structures" / "water_all"
    assert (xyz_dir / "step02_batch00_initial_000.xyz").exists()
    assert (xyz_dir / "step02_batch01_initial_000.xyz").exists()


def test_assemble_quota_joint_configs_threads_count_phase_state(monkeypatch):
    """Passing count_phase_state rotates count_phase across successive n_configs=1 calls."""
    from metalsurfer.workflow import composite as comp_mod

    slab = make_slab(nx=6, ny=4)
    poses_a = [
        _winner(slab, pid=i, e_ads=-1.0, x_shift=1.5 + i * 3.0) for i in range(4)
    ]
    seen_phases: list[int] = []
    orig_grow = comp_mod._grow_packed_group

    def _spy_grow(group, candidates, **kwargs):
        if len(group) == 1:
            seen_phases.append(int(kwargs["count_phase"]))
        return orig_grow(group, candidates, **kwargs)

    monkeypatch.setattr(comp_mod, "_grow_packed_group", _spy_grow)
    cfg = AdsorptionConfig(placement_clash_descent=False)
    phase_state = [0]

    g1 = comp_mod.assemble_quota_joint_configs(
        {"A": poses_a[:2]},
        quotas={"A": 2},
        n_configs=1,
        slab_atoms=slab,
        config=cfg,
        material_type="slab",
        count_phase_state=phase_state,
    )
    assert len(g1) == 1
    assert phase_state[0] > 0
    phase_after_first = phase_state[0]

    g2 = comp_mod.assemble_quota_joint_configs(
        {"A": poses_a[2:4]},
        quotas={"A": 2},
        n_configs=1,
        slab_atoms=slab,
        config=cfg,
        material_type="slab",
        count_phase_state=phase_state,
    )
    assert len(g2) == 1
    assert seen_phases == [0, phase_after_first]
    assert phase_state[0] > phase_after_first


def test_grow_packed_group_advances_phase_between_members(monkeypatch):
    """_grow_packed_group must write back next_phase so n>=3 rotates every member."""
    from metalsurfer.workflow import composite as comp_mod

    slab = make_slab(nx=6, ny=4)
    poses = [_winner(slab, pid=i, e_ads=-1.0, x_shift=1.5 + i * 2.5) for i in range(4)]
    seen_phases: list[int] = []

    def _fake_select(packed, live, *, count_phase, **_kwargs):
        seen_phases.append(int(count_phase))
        nxt = live[0]
        return [*packed, poses[nxt]], nxt, int(count_phase) + 1, []

    monkeypatch.setattr(comp_mod, "_select_packing_partner", _fake_select)
    packed, chosen, final_phase = comp_mod._grow_packed_group(
        [poses[0]],
        [1, 2, 3],
        pose_at=lambda i: poses[i],
        site_at=lambda i: i,
        pack_ctx=None,  # type: ignore[arg-type]
        count_phase=5,
        n_target=4,
        peek_adsorbate=lambda _i: None,
    )
    assert len(packed) == 4
    assert chosen == [1, 2, 3]
    assert seen_phases == [5, 6, 7]
    assert final_phase == 8


def test_assemble_quota_joint_configs_enforces_reject_vdw_overlaps_on_copacked_and_preads():
    """_is_clear rejects co-packed and pre-adsorbate pairs inside vdw_overlap_scale."""
    slab = make_slab(nx=5, ny=5)
    # Two waters separated by Δx = 2.6 Å: O-O covalent threshold ~1.58 Å (covalently
    # clear!), while O-O vdW sum is ~3.04 Å (at scale=1.0 -> 3.04 Å > 2.6 Å -> overlap!).
    w1 = _winner(slab, pid=0, e_ads=-1.0, x_shift=3.0, y_shift=3.0, z_offset=3.0)
    w2 = _winner(slab, pid=1, e_ads=-0.9, x_shift=5.6, y_shift=3.0, z_offset=3.0)

    cfg_no_vdw = AdsorptionConfig(
        placement_clash_descent=False,
        reject_vdw_overlaps=False,
    )
    cfg_vdw = AdsorptionConfig(
        placement_clash_descent=False,
        reject_vdw_overlaps=True,
        vdw_overlap_scale=1.0,
    )
    assert _pack_single_water_group([w1, w2], slab, cfg_no_vdw) is not None
    assert _pack_single_water_group([w1, w2], slab, cfg_vdw) is None

    # Pre-adsorbate vdW overlap is also rejected consistently when n_substrate < len(slab).
    pre_slab = w1.atoms.copy()
    far_atoms = (
        pre_slab
        + place_molecule_on_slab(
            slab, make_water(), z_offset=3.0, x_shift=9.0, y_shift=9.0
        )[len(slab) :]
    )
    near_pre_atoms = pre_slab + w2.atoms[len(slab) :]
    w_far = make_screening_result(
        molecule="water",
        placement_id=2,
        energy_adsorption=-0.8,
        atoms=far_atoms,
        slab_size=len(pre_slab),
        distance=2.5,
    )
    w_near_pre = make_screening_result(
        molecule="water",
        placement_id=3,
        energy_adsorption=-0.7,
        atoms=near_pre_atoms,
        slab_size=len(pre_slab),
        distance=2.5,
    )
    assert (
        _pack_single_water_group(
            [w_far, w_near_pre],
            pre_slab,
            cfg_no_vdw,
            n_substrate=len(slab),
        )
        is not None
    )
    assert (
        _pack_single_water_group(
            [w_far, w_near_pre],
            pre_slab,
            cfg_vdw,
            n_substrate=len(slab),
        )
        is None
    )


def test_cull_fixed_cloud_within_radius_updates_n_substrate():
    """Shared MIC neighbor culling filters distant atoms and updates n_substrate."""
    from metalsurfer.placement.pose.recovery import cull_fixed_cloud_within_radius

    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    cov = np.array([1.0, 1.1, 1.2, 0.7, 0.8], dtype=float)
    vdw = np.array([2.0, 2.1, 2.2, 1.5, 1.6], dtype=float)
    c_pos, c_cov, c_nsub, c_vdw = cull_fixed_cloud_within_radius(
        np.array([0.0, 0.0, 0.0]),
        pos,
        cov,
        n_substrate=3,
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[True, True, False],
        cutoff=2.0,
        fixed_vdw_radii=vdw,
    )
    assert c_nsub == 2
    assert c_pos.shape == (3, 3)
    np.testing.assert_allclose(c_cov, [1.0, 1.1, 0.7])
    assert c_vdw is not None
    np.testing.assert_allclose(c_vdw, [2.0, 2.1, 1.5])


def test_packing_context_and_per_unit_distance_validation_guards():
    from metalsurfer.workflow.composite import _make_packing_context

    slab = make_slab()
    cfg = AdsorptionConfig()

    for bad_nsub in (-1, len(slab) + 1):
        with pytest.raises(ValueError, match="n_substrate"):
            _make_packing_context(
                slab,
                cfg,
                material_type="slab",
                n_substrate=bad_nsub,
            )

    combined = place_molecule_on_slab(slab, make_water(), z_offset=3.0)
    for n_substrate, unit_sizes, match in (
        (0, [3], "n_substrate"),
        (len(slab), [0], "unit_sizes must all be positive"),
        (len(slab), [len(make_water()) + 5], "fewer than"),
    ):
        with pytest.raises(ValueError, match=match):
            _per_unit_surface_distances(
                combined,
                n_substrate=n_substrate,
                unit_sizes=unit_sizes,
                material_type="slab",
            )
