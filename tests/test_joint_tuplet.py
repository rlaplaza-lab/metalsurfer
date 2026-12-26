"""Unit tests for joint n-tuplet screening helpers."""

import math
from collections.abc import Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig, BOConfig
from metalsurfer.filters import min_interadsorbate_covalent_ratio
from metalsurfer.models import BOTransferInfo, ReferenceEnergies, ScreeningResult
from metalsurfer.placement.geometry import occupied_neighbor_counts
from metalsurfer.placement.occupancy import lateral_contact_shell
from metalsurfer.reporting import ConformerFailure, PlacementFailure
from metalsurfer.surface_prep import Substrate
from metalsurfer.workflow import composite as composite_mod
from metalsurfer.workflow import joint_tuplet as joint_tuplet_mod
from metalsurfer.workflow.composite import (
    _site_positions,
    assemble_joint_config_groups,
    assemble_quota_joint_configs,
)
from metalsurfer.workflow.joint_tuplet import (
    JointTupletScreenOutcome,
    _assemble_bo_joint_groups_from_specs,
    _composition_budgets,
    _composition_funding_order,
    commit_best_joint_config,
    enumerate_tuplet_compositions,
    process_joint_tuplet_bayesian,
    screen_joint_tuplet_homogeneous,
)
from metalsurfer.workflow.shared import MoleculeScreeningContext

from .conftest import (
    make_h2,
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_water,
    place_molecule_on_slab,
)


def test_homogeneous_pool_size_uses_slot_oversample(monkeypatch):
    """One-species multi path sizes the pose pool as ceil(n * configs * oversample)."""
    slab = make_slab()
    config = AdsorptionConfig(
        seed=1,
        num_placements=4,
        saturation_molecules_per_step=2,
        placement_retry_oversample_max=2.0,
    )
    ref = ReferenceEnergies(slab_energy=0.0, molecule_energies={"water": -14.0})
    captured: dict = {}

    def _fake_materialize(**kwargs):
        captured["pool_size"] = kwargs["pool_size"]
        return []

    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.site_context_for_sampling",
        lambda *_a, **_k: object(),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._materialize_pose_pool",
        _fake_materialize,
    )

    screen_joint_tuplet_homogeneous(
        smiles="O",
        molecule_name="water",
        current_slab=Substrate(slab, material_type="slab"),
        calculator=None,
        ref_step=ref,
        ts_model=None,
        config=config,
        base_slab=slab,
        E_slab=0.0,
        symmetry_broken=False,
        conformers=[make_water()],
        conformer_energies=None,
        site_context=None,
    )
    assert captured["pool_size"] == max(1, int(math.ceil(4 * 2 * 2.0)))


def test_composition_funding_order_pures_before_mixtures():
    molecules = ["A", "B", "C"]
    compositions = enumerate_tuplet_compositions(molecules, 2)
    order = _composition_funding_order(compositions, molecules)
    ordered = [compositions[i] for i in order]
    pures = ordered[:3]
    assert pures == [
        {"A": 2, "B": 0, "C": 0},
        {"A": 0, "B": 2, "C": 0},
        {"A": 0, "B": 0, "C": 2},
    ]
    assert all(sum(1 for v in c.values() if int(v) > 0) > 1 for c in ordered[3:])


def test_composition_budgets_short_funds_pures_first():
    molecules = ["A", "B", "C"]
    compositions = enumerate_tuplet_compositions(molecules, 2)
    budgets = _composition_budgets(compositions, molecules, n_configs=3)
    funded = [compositions[i] for i, share in enumerate(budgets) if share > 0]
    assert len(funded) == 3
    assert all(sum(1 for v in c.values() if int(v) > 0) == 1 for c in funded)
    assert sum(budgets) == 3


def test_composition_budgets_equal_when_enough_slots():
    molecules = ["water", "OH"]
    compositions = enumerate_tuplet_compositions(molecules, 2)
    budgets = _composition_budgets(compositions, molecules, n_configs=6)
    assert budgets == [2, 2, 2]
    assert sum(budgets) == 6


def test_homogeneous_delegates_flags(monkeypatch):
    slab = make_slab()
    config = AdsorptionConfig(
        seed=17,
        num_placements=3,
        saturation_molecules_per_step=2,
    )
    ref = ReferenceEnergies(
        slab_energy=0.0,
        molecule_energies={"water": -14.0},
    )
    captured: dict = {}

    def _fake_multi(**kwargs):
        captured.update(kwargs)
        return JointTupletScreenOutcome(valid_configs=[], flat_results=[])

    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.screen_joint_tuplet_multi",
        _fake_multi,
    )

    screen_joint_tuplet_homogeneous(
        smiles="O",
        molecule_name="water",
        current_slab=Substrate(slab, material_type="slab"),
        calculator=None,
        ref_step=ref,
        ts_model=None,
        config=config,
        base_slab=slab,
        E_slab=0.0,
        symmetry_broken=False,
        conformers=[make_water()],
        conformer_energies=None,
        site_context=None,
    )
    assert captured["empty_pool_failure"] is True
    assert captured["assemble"] == "exact"
    assert captured["symmetry_broken"] is False
    assert captured["site_context"] is None


def test_homogeneous_empty_pool_returns_placement_failure(monkeypatch):
    slab = make_slab()
    config = AdsorptionConfig(
        seed=1,
        num_placements=5,
        saturation_molecules_per_step=2,
    )
    ref = ReferenceEnergies(
        slab_energy=0.0,
        molecule_energies={"water": -14.0},
    )
    relax_calls: list[object] = []

    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.site_context_for_sampling",
        lambda *_a, **_k: object(),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._materialize_pose_pool",
        lambda **_k: [],
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._relax_groups",
        lambda **_k: relax_calls.append(True),
    )

    out = screen_joint_tuplet_homogeneous(
        smiles="O",
        molecule_name="water",
        current_slab=Substrate(slab, material_type="slab"),
        calculator=None,
        ref_step=ref,
        ts_model=None,
        config=config,
        base_slab=slab,
        E_slab=0.0,
        symmetry_broken=False,
        conformers=[make_water()],
        conformer_energies=None,
        site_context=None,
    )
    assert out.valid_configs == []
    assert isinstance(out.failure_summary, PlacementFailure)
    assert out.failure_summary.n_placements_attempted == 5
    assert out.failure_summary.n_initial_placements == 0
    assert relax_calls == []


def test_trimer_assembly_continues_after_a_short_seed(monkeypatch) -> None:
    """A seed that can take only one partner does not abandon the queue."""
    slab = make_slab(nx=8)
    cell = np.asarray(slab.get_cell(), dtype=float)
    config = AdsorptionConfig(placement_clash_descent=False)
    y_shift = float(cell[1, 1]) / 2.0
    step = 4.0
    poses = []
    for placement_id in range(6):
        poses.append(
            make_screening_result(
                molecule="h2",
                placement_id=placement_id,
                energy_adsorption=-1.0,
                atoms=place_molecule_on_slab(
                    slab,
                    make_h2(),
                    x_shift=2.0 + placement_id * step,
                    y_shift=y_shift,
                ),
                slab_size=len(slab),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(
                    placement_id=placement_id
                ),
            )
        )
    real_accept = composite_mod._accept_packed_pose

    def _accept(group, index, **kwargs):
        seed = group[0].placement_id if group else None
        pose = kwargs["pose_at"](index)
        if pose is None:
            return None
        if seed == 0 and (len(group) >= 2 or pose.placement_id != 1):
            return None
        if seed == 1:
            return None
        return real_accept(group, index, **kwargs)

    monkeypatch.setattr(composite_mod, "_accept_packed_pose", _accept)
    groups = assemble_joint_config_groups(
        poses,
        n_per_config=3,
        n_configs=1,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )
    assert len(groups) == 1
    assert len(groups[0]) == 3
    assert groups[0][0].placement_id not in {0, 1}

    quota_groups = assemble_quota_joint_configs(
        {"h2": poses},
        quotas={"h2": 3},
        n_configs=1,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )
    assert len(quota_groups) == 1
    assert [pose.placement_id for pose in quota_groups[0]][0] not in {0, 1}


def test_assemblers_do_not_replace_a_clashing_neighbor() -> None:
    """A clashing neighbor is skipped. A non-neighbor partner stays legal."""
    slab = make_slab(nx=8)
    config = AdsorptionConfig(placement_clash_descent=False)
    cell, _half_extent, clash = _h2_contact_layout(slab, config, mode="clash")
    step = 4.0
    y_shift = float(cell[1, 1]) / 2.0
    x0 = 2.0
    poses = []
    for placement_id, x_shift in enumerate(
        (x0, x0 + clash, x0 + clash + step, x0 + clash + 2.0 * step)
    ):
        poses.append(
            make_screening_result(
                molecule="h2",
                placement_id=placement_id,
                energy_adsorption=-1.0,
                atoms=place_molecule_on_slab(
                    slab, make_h2(), x_shift=x_shift, y_shift=y_shift
                ),
                slab_size=len(slab),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(
                    placement_id=placement_id
                ),
            )
        )

    exact_groups = assemble_joint_config_groups(
        poses,
        n_per_config=2,
        n_configs=1,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )
    quota_groups = assemble_quota_joint_configs(
        {"h2": poses},
        quotas={"h2": 2},
        n_configs=1,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )
    exact_ids = [[r.placement_id for r in group] for group in exact_groups]
    quota_ids = [[r.placement_id for r in group] for group in quota_groups]
    assert exact_ids == quota_ids
    assert exact_ids == [[0, 3]]


def test_full_catalog_draws_the_open_shell_before_a_neighbor():
    """Two graph steps stay two steps only while the intermediate site exists.

    Poses sit on a line of hollows at the outer lateral shell, so packing
    does not reject them. The far site is the open bin when the waypoint
    between it and the anchor is in the catalog, and a neighbor when it is not.
    """
    slab = make_slab(nx=8)
    config = AdsorptionConfig(placement_clash_descent=False)
    cell, half_extent, gap = _h2_contact_layout(slab, config, mode="outer")
    y_shift = float(cell[1, 1]) / 2.0
    hops = (0, 1, 3)
    poses = [
        make_screening_result(
            molecule="h2",
            placement_id=placement_id,
            energy_adsorption=-1.0,
            atoms=place_molecule_on_slab(
                slab,
                make_h2(),
                x_shift=half_extent + placement_id * gap,
                y_shift=y_shift,
            ),
            slab_size=len(slab),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(
                placement_id=placement_id,
                site_index=hops[placement_id],
                site_type="hollow",
            ),
        )
        for placement_id in range(len(hops))
    ]
    n_line = hops[-1] + 1
    positions = {index: np.array([float(index), 0.0, 0.0]) for index in range(n_line)}

    def _sites(site_positions: dict[int, np.ndarray]) -> list[int]:
        groups = assemble_joint_config_groups(
            poses,
            n_per_config=len(hops) - 1,
            n_configs=1,
            slab_atoms=slab,
            config=config,
            n_substrate=len(slab),
            site_positions=site_positions,
            site_types={index: "hollow" for index in site_positions},
            material_type="slab",
        )
        assert len(groups) == 1
        return [int(pose.placement_descriptor.site_index) for pose in groups[0]]

    assert _sites(positions) == [hops[0], hops[-1]]
    assert _sites({index: positions[index] for index in hops}) == [hops[0], hops[1]]


def _h2_contact_layout(slab: Atoms, config: AdsorptionConfig, *, mode: str = "mid"):
    cell = np.asarray(slab.get_cell(), dtype=float)
    probe = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=slab.get_pbc())
    other = Atoms("H", positions=[[1.0, 0.0, 0.0]], cell=cell, pbc=slab.get_pbc())
    r_sum = 1.0 / min_interadsorbate_covalent_ratio(
        probe, other, material_type="slab", cell=cell
    )
    centered = make_h2().get_positions()
    half_extent = float(np.max(centered[:, 0] - centered[:, 0].mean()))
    inner, outer = lateral_contact_shell(config.connectivity_multiplier)
    target = (
        inner / 2.0
        if mode == "clash"
        else outer
        if mode == "outer"
        else (inner + outer) / 2.0
    )
    gap = _h2_com_gap(target, r_sum=r_sum, half_extent=half_extent)
    return cell, half_extent, gap


def _h2_com_gap(target_ratio: float, *, r_sum: float, half_extent: float) -> float:
    """COM separation whose facing H–H gap has intermolecular ratio *target_ratio*."""
    return target_ratio * r_sum + 2.0 * half_extent


def _partner_occupancy_count(
    group: list,
    positions: dict[int, np.ndarray],
    *,
    cell: np.ndarray,
    pbc: list[bool],
) -> int:
    """Occupied-neighbor count of the second member on the full site graph."""
    origin = int(group[0].placement_descriptor.site_index)
    other = int(group[1].placement_descriptor.site_index)
    return int(occupied_neighbor_counts(positions, {origin}, cell, pbc).get(other, 0))


def test_assemblers_span_close_and_far_partners() -> None:
    """Screened groups include a zero count and a positive count."""
    slab = make_slab(nx=8)
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = list(slab.get_pbc())
    config = AdsorptionConfig(placement_clash_descent=False)
    y_shift = float(cell[1, 1]) / 2.0
    step = 3.0
    x0 = 2.0
    poses = []
    for placement_id in range(5):
        poses.append(
            make_screening_result(
                molecule="h2",
                placement_id=placement_id,
                energy_adsorption=-1.0,
                atoms=place_molecule_on_slab(
                    slab,
                    make_h2(),
                    x_shift=x0 + placement_id * step,
                    y_shift=y_shift,
                ),
                slab_size=len(slab),
                distance=2.5,
                placement_descriptor=make_placement_descriptor(
                    placement_id=placement_id
                ),
            )
        )

    exact_groups = assemble_joint_config_groups(
        poses,
        n_per_config=2,
        n_configs=2,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )
    quota_groups = assemble_quota_joint_configs(
        {"h2": poses},
        quotas={"h2": 2},
        n_configs=2,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )
    exact_ids = [[r.placement_id for r in group] for group in exact_groups]
    quota_ids = [[r.placement_id for r in group] for group in quota_groups]
    assert exact_ids == quota_ids
    assert len(exact_groups) == 2
    positions = _site_positions(poses, material_type="slab")
    counts = [
        _partner_occupancy_count(group, positions, cell=cell, pbc=pbc)
        for group in exact_groups
    ]
    assert 0 in counts
    assert any(count > 0 for count in counts)


def _make_h2_stubs(
    slab: Atoms,
    x_shifts: Sequence[float],
    *,
    y_shift: float,
    energy: float = 0.0,
    with_site_index: bool = False,
) -> dict[int, ScreeningResult]:
    return {
        i: make_screening_result(
            molecule="h2",
            placement_id=i,
            energy_adsorption=energy,
            atoms=place_molecule_on_slab(
                slab, make_h2(), x_shift=float(x), y_shift=y_shift
            ),
            slab_size=len(slab),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(
                placement_id=i, **({"site_index": i} if with_site_index else {})
            ),
        )
        for i, x in enumerate(x_shifts)
    }


def _assemble_bo_stubs(
    monkeypatch,
    slab: Atoms,
    stubs: dict[int, ScreeningResult],
    anchors: list[int],
    *,
    config: AdsorptionConfig,
    molecule_name: str = "h2",
    smiles: str = "O",
    conformers: list[Atoms] | None = None,
    E_mol: float = -1.0,
    pack_fn=None,
    blocked: set[int] | None = None,
    packing_state=None,
    pass_stubs_directly: bool = False,
):
    del smiles, conformers
    if pack_fn is not None:
        monkeypatch.setattr(
            "metalsurfer.workflow.composite.pack_exact_tuplet",
            pack_fn,
        )
    specs = [MagicMock(placement_index=i, site_index=i) for i in range(len(stubs))]
    mat_cache = (
        {}
        if pass_stubs_directly
        else {
            i: (stub.atoms[len(slab) :].copy(), stub.placement_descriptor)
            for i, stub in stubs.items()
        }
    )
    return _assemble_bo_joint_groups_from_specs(
        anchors,
        all_specs=specs,
        valid_spec_indices=list(range(len(stubs))),
        materialization_cache=mat_cache,
        slab=Substrate(slab, material_type="slab"),
        calculator=None,
        config=config,
        molecule_name=molecule_name,
        site_context=None,
        E_slab=0.0,
        E_mol=E_mol,
        n_per_config=2,
        n_substrate=len(slab),
        blocked=blocked,
        stubs=dict(stubs) if pass_stubs_directly else None,
        packing_state=packing_state,
    )


def test_bo_assemble_second_group_takes_a_separated_site(monkeypatch):
    """Bayesian groups continue the occupancy-count round-robin."""
    slab = make_slab(nx=8)
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = list(slab.get_pbc())
    config = AdsorptionConfig(
        placement_clash_descent=False,
        saturation_molecules_per_step=2,
    )
    stubs = _make_h2_stubs(
        slab,
        [2.0 + i * 3.0 for i in range(5)],
        y_shift=float(cell[1, 1]) / 2.0,
        energy=-1.0,
    )
    groups, _pool_sets = _assemble_bo_stubs(
        monkeypatch, slab, stubs, [0, 2], config=config
    )
    assert len(groups) == 2
    positions = _site_positions(list(stubs.values()), material_type="slab")
    counts = [
        _partner_occupancy_count(group, positions, cell=cell, pbc=pbc)
        for group in groups
    ]
    assert 0 in counts
    assert any(count > 0 for count in counts)


def test_homogeneous_missing_molecule_energy_raises_before_multi(monkeypatch):
    slab = make_slab()
    config = AdsorptionConfig(num_placements=2, saturation_molecules_per_step=2)
    ref = ReferenceEnergies(slab_energy=0.0, molecule_energies={})
    called = {"multi": False}

    def _fake_multi(**_k):
        called["multi"] = True
        raise AssertionError("multi must not run when E_mol is missing")

    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.screen_joint_tuplet_multi",
        _fake_multi,
    )
    out = screen_joint_tuplet_homogeneous(
        smiles="O",
        molecule_name="water",
        current_slab=Substrate(slab, material_type="slab"),
        calculator=None,
        ref_step=ref,
        ts_model=None,
        config=config,
        base_slab=slab,
        E_slab=0.0,
        symmetry_broken=False,
        conformers=[make_water()],
        conformer_energies=None,
        site_context=None,
    )
    assert out.valid_configs == []
    assert out.flat_results == []
    assert out.failure_summary is not None
    assert out.failure_summary.stage == "reference"
    assert called["multi"] is False

    hard_cfg = AdsorptionConfig(
        num_placements=2,
        saturation_molecules_per_step=2,
        fail_on_missing_reference=True,
    )
    with pytest.raises(ValueError, match="missing reference energy"):
        screen_joint_tuplet_homogeneous(
            smiles="O",
            molecule_name="water",
            current_slab=Substrate(slab, material_type="slab"),
            calculator=None,
            ref_step=ref,
            ts_model=None,
            config=hard_cfg,
            base_slab=slab,
            E_slab=0.0,
            symmetry_broken=False,
            conformers=[make_water()],
            conformer_energies=None,
            site_context=None,
        )


def test_bo_assemble_releases_incomplete_companions(monkeypatch):
    """Failed packs must not swallow later anchors from the same batch."""
    slab = make_slab(nx=8)
    config = AdsorptionConfig(saturation_molecules_per_step=2)
    cell, half_extent, gap = _h2_contact_layout(slab, config)
    stubs = _make_h2_stubs(
        slab,
        [half_extent + i * gap for i in range(4)],
        y_shift=float(cell[1, 1]) / 2.0,
    )

    def _fake_pack(winners, _slab, _config, *, material_type="slab", n_substrate=None):
        del material_type, n_substrate
        ids = tuple(w.placement_id for w in winners)
        if len(ids) == 1 or ids == (1, 2):
            return list(winners)
        # Anchor 0 cannot pair with anyone; anchor 1 pairs with 2.
        return None

    groups, pool_sets = _assemble_bo_stubs(
        monkeypatch,
        slab,
        stubs,
        [0, 1],
        config=config,
        molecule_name="water",
        E_mol=-14.0,
        pack_fn=_fake_pack,
    )
    assert len(groups) == 1
    assert [r.placement_id for r in groups[0]] == [1, 2]
    assert pool_sets == [{1, 2}]


def test_bo_assemble_respects_blocked_companions(monkeypatch):
    slab = make_slab(nx=8)
    config = AdsorptionConfig(saturation_molecules_per_step=2)
    cell, half_extent, gap = _h2_contact_layout(slab, config)
    x0 = float(cell[0, 0]) / 2.0
    stubs = _make_h2_stubs(
        slab,
        [half_extent + x for x in (x0, x0 + gap, x0 - gap)],
        y_shift=float(cell[1, 1]) / 2.0,
    )
    groups, pool_sets = _assemble_bo_stubs(
        monkeypatch,
        slab,
        stubs,
        [0],
        config=config,
        molecule_name="water",
        E_mol=-14.0,
        pack_fn=lambda winners, *_a, **_k: list(winners),
        blocked={1},
    )
    assert len(groups) == 1
    assert [r.placement_id for r in groups[0]] == [0, 2]
    assert pool_sets == [{0, 2}]


def test_process_joint_tuplet_bayesian_uses_ctx_conformer_energies(monkeypatch):
    """Prep-resolved conformer energies must reach enumeration."""
    slab = make_slab()
    config = AdsorptionConfig(
        num_placements=2,
        saturation_molecules_per_step=2,
        bo=BOConfig(initial_random=1, batch_size=1, total_batches=1),
    )
    captured: dict = {}

    ctx = MoleculeScreeningContext(
        slab=Substrate(slab, material_type="slab"),
        slab_for_sites=slab,
        effective_base_slab_for_frozen=slab,
        conformers=[make_water()],
        site_context=MagicMock(),
        config=config,
        E_slab=0.0,
        E_mol=-14.0,
        t_conformers=0.0,
        conformer_energies=[0.12],
    )

    monkeypatch.setattr(
        joint_tuplet_mod,
        "_prepare_molecule_screening",
        lambda request: (ctx, None, getattr(request, "smiles", "O")),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian.estimate_placement_spec_capacity",
        lambda *_a, **_k: 4,
    )

    def _fake_enumerate(*_a, **kwargs):
        captured["conformer_energies"] = kwargs.get("conformer_energies")
        return []

    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian.enumerate_placement_specs",
        _fake_enumerate,
    )

    out = process_joint_tuplet_bayesian(
        "O",
        "water",
        Substrate(slab, material_type="slab"),
        calculator=None,
        reference_energies=ReferenceEnergies(
            slab_energy=0.0, molecule_energies={"water": -14.0}
        ),
        config=config,
        conformers=[make_water()],
        conformer_energies=None,
    )
    assert captured["conformer_energies"] == [0.12]
    assert out.valid_configs == []


def test_joint_bo_early_failure_includes_transfer_info(monkeypatch):
    failure = ConformerFailure(reason="could not generate conformers for water")
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._prepare_molecule_screening",
        lambda _request: (None, failure, "O"),
    )
    out = process_joint_tuplet_bayesian(
        "O",
        "water",
        Substrate(make_slab(), material_type="slab"),
        calculator=None,
        reference_energies=ReferenceEnergies(
            slab_energy=0.0, molecule_energies={"water": -1.0}
        ),
        config=AdsorptionConfig(saturation_molecules_per_step=2),
    )
    assert out.failure_summary is failure
    assert isinstance(out.transfer_info, BOTransferInfo)
    assert out.valid_configs == []


def test_commit_best_joint_config_missing_activity_names_the_molecule():
    row = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=make_slab(),
        slab_size=1,
        distance=2.5,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    best, committed, ranked = commit_best_joint_config(
        [[row]],
        activity_by_molecule={"water": 1.0},
        temperature=298.15,
        pressure=1.0,
    )
    assert best is row
    assert committed == [row]
    assert ranked == [row]
    with pytest.raises(KeyError, match="missing saturation activity"):
        commit_best_joint_config(
            [[row]],
            activity_by_molecule={},
            temperature=298.15,
            pressure=1.0,
        )


def _setup_joint_bo_failure_pool(
    monkeypatch,
    *,
    slab_atoms: Atoms,
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    x_shifts: tuple[float, float] = (4.0, 8.0),
):
    """Patch joint BO screening & pool stages with a 2-spec cached pool that fails validation."""
    import pandas as pd

    from metalsurfer.workflow.composite import CompositeBatchResult

    ctx = MoleculeScreeningContext(
        slab=Substrate(slab_atoms, material_type="slab"),
        slab_for_sites=slab_for_sites,
        effective_base_slab_for_frozen=slab_atoms,
        conformers=[make_water()],
        site_context=MagicMock(sites=[]),
        config=config,
        E_slab=-100.0,
        E_mol=-14.0,
        t_conformers=0.0,
        conformer_energies=[0.0],
    )
    d0 = make_placement_descriptor(placement_id=0, site_index=0)
    d1 = make_placement_descriptor(placement_id=1, site_index=1)
    w0 = place_molecule_on_slab(slab_atoms, make_water(), x_shift=x_shifts[0])[
        len(slab_atoms) :
    ]
    w1 = place_molecule_on_slab(slab_atoms, make_water(), x_shift=x_shifts[1])[
        len(slab_atoms) :
    ]
    specs = [
        MagicMock(placement_index=0, site_index=0),
        MagicMock(placement_index=1, site_index=1),
    ]
    pool = MagicMock(
        all_specs=specs,
        candidate_features=pd.DataFrame([{"x": x_shifts[0]}, {"x": x_shifts[1]}]),
        valid_spec_indices=[0, 1],
        scaled_candidate_features=np.array([[0.0], [1.0]]),
        materialization_cache={0: (w0, d0), 1: (w1, d1)},
        sigma_scale=np.ones(2),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_prepare_molecule_screening",
        lambda req: (ctx, None, getattr(req, "smiles", "O")),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_prepare_bo_pool_stage",
        lambda **_k: MagicMock(
            pool=pool,
            max_enumerated_specs=2,
            n_candidate_specs=2,
            grid_info=None,
            failure=None,
        ),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: CompositeBatchResult(
            valid=[],
            failures=["desorbed: unit 0 (water) (6.00 A)"],
            failed_groups=[(list(groups[0]), "desorbed: unit 0 (water) (6.00 A)")],
        ),
    )


def test_joint_bo_uses_site_ref_sets_omega_label_and_records_failure_penalties(
    monkeypatch,
):
    """Joint BO passes len(site_ref), sets omega_per_mol, and logs/penalizes failures."""
    from metalsurfer.reporting import BOValidationFailure

    bare = make_slab(nx=6)
    covered = place_molecule_on_slab(bare, make_water(), x_shift=1.5, y_shift=1.5)
    config = AdsorptionConfig(
        num_placements=2,
        saturation_molecules_per_step=2,
        bo=BOConfig(
            initial_random=1,
            batch_size=1,
            total_batches=1,
            include_failure_negatives=True,
        ),
    )
    _setup_joint_bo_failure_pool(
        monkeypatch, slab_atoms=covered, slab_for_sites=bare, config=config
    )
    captured_n_sub: list[int] = []
    real_assemble = joint_tuplet_mod._assemble_bo_joint_groups_from_specs

    def _spy_assemble(*args, **kwargs):
        captured_n_sub.append(kwargs["n_substrate"])
        return real_assemble(*args, **kwargs)

    monkeypatch.setattr(
        joint_tuplet_mod, "_assemble_bo_joint_groups_from_specs", _spy_assemble
    )

    out = process_joint_tuplet_bayesian(
        "O",
        "water",
        Substrate(covered, material_type="slab"),
        calculator=None,
        reference_energies=ReferenceEnergies(
            slab_energy=-100.0, molecule_energies={"water": -14.0}
        ),
        config=config,
        base_slab_for_frozen=covered,
        base_slab_for_sites=bare,
    )
    assert captured_n_sub == [len(bare)]
    assert isinstance(out.failure_summary, BOValidationFailure)
    assert out.bo_memory is not None
    assert out.bo_memory.label_kind == "omega_per_mol"
    assert len(out.bo_memory.observed_y) == 2
    assert out.bo_memory.observed_is_penalty == [True, True]


def test_relax_groups_populates_placement_and_validation_failures(monkeypatch):
    """Empty groups yield PlacementFailure; all-failed relaxation yields ValidationFailure."""
    from metalsurfer.reporting import ValidationFailure
    from metalsurfer.workflow.composite import CompositeBatchResult
    from metalsurfer.workflow.joint_tuplet import _relax_groups

    slab = make_slab()
    config = AdsorptionConfig(num_placements=3, saturation_molecules_per_step=2)

    empty_out = _relax_groups(
        [],
        slab_atoms=slab,
        base_slab=slab,
        ts_model=None,
        config=config,
        material_type="slab",
        E_slab=-100.0,
        topology_check=None,
        log_prefix="",
    )
    assert isinstance(empty_out.failure_summary, PlacementFailure)

    row = make_screening_result(
        molecule="water",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=place_molecule_on_slab(slab, make_water()),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda *_a, **_k: CompositeBatchResult(
            valid=[],
            failures=["desorbed: unit 0 (water) (6.00 A)"],
            failed_groups=[([row], "desorbed: unit 0 (water) (6.00 A)")],
        ),
    )
    fail_out = _relax_groups(
        [[row]],
        slab_atoms=slab,
        base_slab=slab,
        ts_model=None,
        config=config,
        material_type="slab",
        E_slab=-100.0,
        topology_check=None,
        log_prefix="",
    )
    assert isinstance(fail_out.failure_summary, ValidationFailure)
    assert fail_out.failure_summary.validation_failures == {
        "desorbed: unit 0 (water) (6.00 A)": 1
    }


def test_commit_best_joint_config_tiebreaks_deterministically():
    slab = make_slab()
    r1 = make_screening_result(
        molecule="B",
        placement_id=5,
        energy_adsorption=-1.0,
        atoms=slab,
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=5),
    )
    r2 = make_screening_result(
        molecule="A",
        placement_id=2,
        energy_adsorption=-1.0,
        atoms=slab,
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=2),
    )
    _best, committed, _ranked = commit_best_joint_config(
        [[r1], [r2]],
        activity_by_molecule={"A": 1.0, "B": 1.0},
        temperature=298.15,
        pressure=1.0,
    )
    assert committed == [r2]


def test_bo_assemble_protects_pending_anchors_from_earlier_steal(monkeypatch):
    """Earlier anchors prefer non-anchor companions over stealing pending anchors."""
    slab = make_slab(nx=8)
    cell = np.asarray(slab.get_cell(), dtype=float)
    config = AdsorptionConfig(
        placement_clash_descent=False,
        saturation_molecules_per_step=2,
    )
    stubs = _make_h2_stubs(
        slab, [2.0 + i * 3.0 for i in range(4)], y_shift=float(cell[1, 1]) / 2.0
    )
    groups, _sets = _assemble_bo_stubs(monkeypatch, slab, stubs, [0, 1], config=config)
    assert len(groups) == 2
    assert [g[0].placement_id for g in groups] == [0, 1]


def test_joint_bo_failure_penalty_uses_omega_ranking_shift_and_sets_mol_smiles(
    monkeypatch,
):
    """Joint BO failure penalties shift by -k_B T ln(a * p / p°) like valid Ω/n labels."""
    from metalsurfer.workflow.shared import adsorption_ranking_energy

    bare = make_slab(nx=6)
    config = AdsorptionConfig(
        num_placements=2,
        saturation_molecules_per_step=2,
        saturation_temperature=500.0,
        saturation_pressure=1e-3,
        bo=BOConfig(
            initial_random=1,
            batch_size=1,
            total_batches=1,
            include_failure_negatives=True,
        ),
    )
    _setup_joint_bo_failure_pool(
        monkeypatch,
        slab_atoms=bare,
        slab_for_sites=bare,
        config=config,
        x_shifts=(3.0, 7.0),
    )
    out = process_joint_tuplet_bayesian(
        "O",
        "water",
        Substrate(bare, material_type="slab"),
        calculator=None,
        reference_energies=ReferenceEnergies(
            slab_energy=-100.0, molecule_energies={"water": -14.0}
        ),
        config=config,
        activity_by_molecule={"water": 0.1},
    )
    expected_pen = adsorption_ranking_energy(
        float(config.bo.failure_penalty_overrides["validation"]),
        0.1,
        500.0,
        1e-3,
    )
    assert out.bo_memory is not None
    assert out.bo_memory.molecule == "water"
    assert out.bo_memory.smiles == "O"
    assert out.bo_memory.observed_y == [
        pytest.approx(expected_pen),
        pytest.approx(expected_pen),
    ]


def test_screen_joint_tuplet_multi_redistributes_unspent_budget_on_empty_pool(
    monkeypatch,
):
    """When one species has an empty pose pool, its unspent budget moves to viable packs."""
    from metalsurfer.workflow.joint_tuplet import screen_joint_tuplet_multi

    slab = make_slab(nx=8)
    cell = np.asarray(slab.get_cell(), dtype=float)
    y_shift = float(cell[1, 1]) / 2.0
    poses_a = [
        make_screening_result(
            molecule="A",
            placement_id=i,
            energy_adsorption=-1.0,
            atoms=place_molecule_on_slab(
                slab, make_h2(), x_shift=1.5 + i * 2.5, y_shift=y_shift
            ),
            slab_size=len(slab),
            distance=2.5,
            placement_descriptor=make_placement_descriptor(placement_id=i),
        )
        for i in range(12)
    ]
    seen_groups: list[list] = []

    monkeypatch.setattr(
        joint_tuplet_mod,
        "site_context_for_sampling",
        lambda *_a, **_k: MagicMock(sites=[]),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *, molecule_name, **_k: list(poses_a) if molecule_name == "A" else [],
    )

    captured_slots: list[dict[str, int] | None] = []
    captured_per_mol: list[dict] = []

    def _fake_relax(groups, **kwargs):
        seen_groups.extend(groups)
        captured_slots.append(kwargs.get("slots_by_molecule"))
        captured_per_mol.append(dict(kwargs.get("per_molecule_failures") or {}))
        return JointTupletScreenOutcome(
            valid_configs=list(groups),
            flat_results=[],
            slots_by_molecule=kwargs.get("slots_by_molecule"),
            per_molecule_failures=dict(kwargs.get("per_molecule_failures") or {}),
        )

    monkeypatch.setattr(joint_tuplet_mod, "_relax_groups", _fake_relax)

    config = AdsorptionConfig(
        num_placements=6,
        saturation_molecules_per_step=2,
        placement_clash_descent=False,
    )
    out = screen_joint_tuplet_multi(
        active_molecules=["A", "B"],
        active_smiles={"A": "[H][H]", "B": "O"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_water()], [0.0])},
        current_slab=Substrate(slab, material_type="slab"),
        calculator=None,
        ref_step=ReferenceEnergies(
            slab_energy=0.0, molecule_energies={"A": -1.0, "B": -1.0}
        ),
        ts_model=None,
        config=config,
        base_slab=slab,
        E_slab=0.0,
        site_context=None,
    )
    # Without redistribution A2 only gets 2 configs; with redistribution all 6 go to A2.
    assert len(seen_groups) == 6
    assert all(all(r.molecule == "A" for r in g) for g in seen_groups)
    # slots_by_molecule reflects post-redistribution budgets (12 for A, 0 for B).
    assert captured_slots == [{"A": 12, "B": 0}]
    assert "B" in captured_per_mol[0] and "A" not in captured_per_mol[0]
    assert out.slots_by_molecule == {"A": 12, "B": 0}


def test_bo_joint_packing_state_persists_count_phase_across_batch_size_one(monkeypatch):
    """Joint BO with batch_size=1 advances count_phase across batches instead of resetting."""
    from metalsurfer.workflow.joint_tuplet import _JointBOPackingState

    slab = make_slab(nx=8)
    config = AdsorptionConfig(saturation_molecules_per_step=2)
    stubs = _make_h2_stubs(
        slab, [1.5 + 3.0 * i for i in range(4)], y_shift=2.0, with_site_index=True
    )
    p_state = _JointBOPackingState()
    g1, s1 = _assemble_bo_stubs(
        monkeypatch,
        slab,
        stubs,
        [0],
        config=config,
        smiles="[H][H]",
        conformers=[make_h2()],
        pack_fn=lambda winners, *_a, **_k: list(winners),
        packing_state=p_state,
        pass_stubs_directly=True,
    )
    assert len(g1) == 1
    assert p_state.count_phase >= 1
    phase_after_1 = p_state.count_phase
    g2, _ = _assemble_bo_stubs(
        monkeypatch,
        slab,
        stubs,
        [2],
        config=config,
        smiles="[H][H]",
        conformers=[make_h2()],
        blocked=s1[0],
        packing_state=p_state,
        pass_stubs_directly=True,
    )
    assert len(g2) == 1
    assert p_state.count_phase > phase_after_1


def test_resolve_joint_tuplet_step_preserves_failure_for_failed_species(monkeypatch):
    """Multi-mol joint step clears failures only for species present in valid_configs."""
    from types import SimpleNamespace

    from metalsurfer.workflow import saturation as sat_mod

    slab = make_slab(nx=2, ny=2)
    row_a = make_screening_result(
        molecule="A",
        placement_id=0,
        energy_adsorption=-1.0,
        atoms=slab.copy(),
        slab_size=len(slab),
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    fail_b = PlacementFailure(n_placements_attempted=4, n_initial_placements=0)
    monkeypatch.setattr(
        sat_mod,
        "screen_joint_tuplet_multi",
        lambda **_k: JointTupletScreenOutcome(
            valid_configs=[[row_a, row_a]],
            flat_results=[row_a, row_a],
            failure_summary=None,
            per_molecule_failures={"B": fail_b},
        ),
    )
    failures_out = {
        "A": PlacementFailure(n_placements_attempted=1, n_initial_placements=0)
    }
    ctx = SimpleNamespace(
        initial_slab=slab,
        calculator=None,
        ts_model=None,
        freeze_ref=slab,
        site_base=slab,
        surface_type="slab",
        failure_summary_out=failures_out,
        activity_by_molecule={"A": 1.0, "B": 1.0},
        bo_enabled=False,
    )
    preamble = SimpleNamespace(ref_step=None, E_slab=0.0, symmetry_broken=False)
    res = sat_mod._resolve_joint_tuplet_step(
        ctx,  # type: ignore[arg-type]
        step=1,
        slab=Substrate(slab, material_type="slab"),
        preamble=preamble,  # type: ignore[arg-type]
        config=AdsorptionConfig(saturation_molecules_per_step=2),
        step_site_context=MagicMock(),
        active_molecules=["A", "B"],
        active_smiles={"A": "[H][H]", "B": "O"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_water()], [0.0])},
        reference_unit_smiles=[],
        multi=True,
    )
    assert res is not None
    assert "A" not in failures_out
    assert failures_out.get("B") == fail_b


def test_relax_groups_classifies_all_topology_failures_as_filter_failure(monkeypatch):
    """Non-BO joint relaxation reports FilterFailure when every config fails topology."""
    from metalsurfer.reporting import FilterFailure
    from metalsurfer.workflow.composite import CompositeBatchResult

    slab = make_slab()
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda *_a, **_k: CompositeBatchResult(
            valid=[], failures=["topology: unit 0 rearranged", "topology: unit 1 split"]
        ),
    )
    out = joint_tuplet_mod._relax_groups(
        [[MagicMock()], [MagicMock()]],
        slab_atoms=slab,
        base_slab=slab,
        ts_model=object(),
        config=AdsorptionConfig(num_placements=2),
        material_type="slab",
        E_slab=-10.0,
        topology_check=None,
        log_prefix="test",
    )
    assert isinstance(out.failure_summary, FilterFailure)
    assert out.failure_summary.n_before_filter == 2
    assert out.failure_summary.n_after_filter == 0


def test_bo_joint_groups_tries_fallback_cands_when_non_anchor_cands_empty():
    """Empty non_anchor_cands must continue to fallback_cands instead of breaking."""
    from .conftest import make_placement_spec

    slab = make_slab()
    water = make_water()
    s0 = make_placement_spec(0, site_index=0)
    s1 = make_placement_spec(1, site_index=1)
    a0 = water.copy()
    a0.translate([0.0, 0.0, 8.0])
    a1 = water.copy()
    a1.translate([4.0, 0.0, 8.0])
    mat_cache = {
        0: (
            a0,
            make_placement_descriptor(
                placement_index=0, site_index=0, site_type="atop"
            ),
        ),
        1: (
            a1,
            make_placement_descriptor(
                placement_index=1, site_index=1, site_type="atop"
            ),
        ),
    }
    groups, _committed = _assemble_bo_joint_groups_from_specs(
        [0, 1],
        all_specs=[s0, s1],
        valid_spec_indices=[0, 1],
        materialization_cache=mat_cache,
        slab=Substrate(slab, material_type="slab"),
        calculator=None,
        config=AdsorptionConfig(placement_clash_descent=False),
        molecule_name="water",
        site_context=None,
        E_slab=-10.0,
        E_mol=-5.0,
        n_per_config=2,
        n_substrate=len(slab),
    )
    assert len(groups) == 1 and len(groups[0]) == 2

    # Unindexed sentinel site_index=-1 must not collide with itself during packing.

    r0 = make_screening_result(
        placement_id=0,
        atoms=place_molecule_on_slab(slab, water, x_shift=1.0),
        slab_size=len(slab),
        placement_descriptor=make_placement_descriptor(placement_id=0, site_index=-1),
    )
    r1 = make_screening_result(
        placement_id=1,
        atoms=place_molecule_on_slab(slab, water, x_shift=6.0),
        slab_size=len(slab),
        placement_descriptor=make_placement_descriptor(placement_id=1, site_index=-1),
    )
    packed = assemble_joint_config_groups(
        [r0, r1],
        n_per_config=2,
        n_configs=1,
        slab_atoms=slab,
        config=AdsorptionConfig(placement_clash_descent=False),
        material_type="slab",
        n_substrate=len(slab),
    )
    assert len(packed) == 1 and len(packed[0]) == 2


def test_joint_tuplet_missing_ref_untried_fallback_and_exact_guard(monkeypatch):
    """Cover missing molecule ref, untried-species fallback, unspent reallocation, and exact guard."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.reporting import ReferenceFailure

    from .conftest import DummyReferenceEnergies

    slab = Substrate(make_slab(), material_type="slab")
    water = make_water()
    config = AdsorptionConfig(
        saturation_molecules_per_step=2,
        num_placements=1,
        saturation_discard_topology_rearrangements=False,
    )
    ctx = SiteContext(sites=[], use_sites=False, source="test")

    # 1. assemble="exact" rejects multiple active molecules.
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: [
            make_screening_result(
                molecule=kw.get("molecule_name", "A"),
                placement_id=i,
                atoms=place_molecule_on_slab(slab.atoms, water, x_shift=1.0 + 4.0 * i),
                slab_size=len(slab.atoms),
                placement_descriptor=make_placement_descriptor(
                    placement_id=i, site_index=i
                ),
            )
            for i in range(2)
        ],
    )
    with pytest.raises(ValueError, match='assemble="exact" requires exactly one'):
        joint_tuplet_mod.screen_joint_tuplet_multi(
            active_molecules=["A", "B"],
            active_smiles={"A": "O", "B": "O"},
            conformer_cache={"A": ([water], [0.0]), "B": ([water], [0.0])},
            current_slab=slab,
            calculator=None,
            ref_step=DummyReferenceEnergies({"A": -5.0, "B": -5.0}),
            ts_model=None,
            config=AdsorptionConfig(
                saturation_molecules_per_step=2,
                num_placements=2,
                saturation_discard_topology_rearrangements=False,
            ),
            base_slab=slab.atoms,
            E_slab=-100.0,
            site_context=ctx,
            assemble="exact",
            empty_pool_failure=True,
        )

    # 2. Missing molecule reference returns ReferenceFailure when all pools empty.
    outcome_ref = joint_tuplet_mod.screen_joint_tuplet_multi(
        active_molecules=["A"],
        active_smiles={"A": "O"},
        conformer_cache={"A": ([water], [0.0])},
        current_slab=slab,
        calculator=None,
        ref_step=ReferenceEnergies(slab_energy=0.0, molecule_energies={}),
        ts_model=None,
        config=config,
        base_slab=slab.atoms,
        E_slab=-100.0,
        site_context=ctx,
        assemble="quota",
        empty_pool_failure=True,
    )
    assert isinstance(outcome_ref.failure_summary, ReferenceFailure)
    assert "A" in outcome_ref.per_molecule_failures

    # 3. Funded species A yields empty pool -> untried species B is materialized and budget reallocated.
    pool_requests: list[tuple[str, int]] = []

    def _selective_pool(*args, **kwargs):
        mol = kwargs["molecule_name"]
        pool_size = kwargs["pool_size"]
        pool_requests.append((mol, pool_size))
        if mol == "A":
            return []
        return [
            make_screening_result(
                molecule=mol,
                placement_id=i,
                atoms=place_molecule_on_slab(slab.atoms, water, x_shift=1.0 + 4.0 * i),
                slab_size=len(slab.atoms),
                placement_descriptor=make_placement_descriptor(
                    placement_id=i, site_index=i
                ),
            )
            for i in range(max(2, pool_size))
        ]

    from types import SimpleNamespace

    monkeypatch.setattr(joint_tuplet_mod, "_materialize_pose_pool", _selective_pool)
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: SimpleNamespace(valid=groups, failures=[]),
    )
    outcome_fb = joint_tuplet_mod.screen_joint_tuplet_multi(
        active_molecules=["A", "B"],
        active_smiles={"A": "O", "B": "O"},
        conformer_cache={"A": ([water], [0.0]), "B": ([water], [0.0])},
        current_slab=slab,
        calculator=None,
        ref_step=DummyReferenceEnergies({"A": -5.0, "B": -5.0}),
        ts_model=None,
        config=config,
        base_slab=slab.atoms,
        E_slab=-100.0,
        site_context=ctx,
        assemble="quota",
        empty_pool_failure=True,
    )
    assert any(m == "B" for m, _ in pool_requests)
    assert isinstance(outcome_fb.per_molecule_failures.get("A"), PlacementFailure)
    assert len(outcome_fb.valid_configs) == 1


def test_sub_viable_multi_mol_pools_preserve_slots_and_record_placement_failure(
    monkeypatch,
):
    """Sub-viable non-empty pools (n=3, 1 pose each) keep non-zero slots and record PlacementFailure."""
    from types import SimpleNamespace

    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow import saturation as sat_mod

    slab = Substrate(make_slab(), material_type="slab")
    water = make_water()
    ctx_sites = SiteContext(sites=[], use_sites=False, source="test")
    config = AdsorptionConfig(
        saturation_molecules_per_step=3,
        num_placements=4,
        saturation_discard_topology_rearrangements=False,
    )
    refs = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}
    )

    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: [
            make_screening_result(
                molecule=kw["molecule_name"],
                placement_id=0,
                atoms=place_molecule_on_slab(slab.atoms, water, x_shift=2.0),
                slab_size=len(slab.atoms),
                placement_descriptor=make_placement_descriptor(
                    placement_id=0, site_index=0
                ),
            )
        ],
    )

    outcome = joint_tuplet_mod.screen_joint_tuplet_multi(
        active_molecules=["A", "B"],
        active_smiles={"A": "O", "B": "O"},
        conformer_cache={"A": ([water], [0.0]), "B": ([water], [0.0])},
        current_slab=slab,
        calculator=None,
        ref_step=refs,
        ts_model=None,
        config=config,
        base_slab=slab.atoms,
        E_slab=-100.0,
        site_context=ctx_sites,
        assemble="quota",
    )
    assert outcome.valid_configs == []
    assert isinstance(outcome.failure_summary, PlacementFailure)
    assert outcome.slots_by_molecule is not None
    assert outcome.slots_by_molecule["A"] > 0 and outcome.slots_by_molecule["B"] > 0

    failures_out: dict = {}
    sat_ctx = SimpleNamespace(
        initial_slab=slab.atoms,
        calculator=None,
        ts_model=None,
        freeze_ref=slab.atoms,
        site_base=slab.atoms,
        surface_type="slab",
        failure_summary_out=failures_out,
        activity_by_molecule={"A": 1.0, "B": 1.0},
        bo_enabled=False,
    )
    preamble = SimpleNamespace(ref_step=refs, E_slab=-100.0, symmetry_broken=False)
    resolved = sat_mod._resolve_joint_tuplet_step(
        sat_ctx,  # type: ignore[arg-type]
        step=1,
        slab=slab,
        preamble=preamble,  # type: ignore[arg-type]
        config=config,
        step_site_context=ctx_sites,
        active_molecules=["A", "B"],
        active_smiles={"A": "O", "B": "O"},
        conformer_cache={"A": ([water], [0.0]), "B": ([water], [0.0])},
        reference_unit_smiles=[],
        multi=True,
    )
    assert resolved is None
    assert isinstance(failures_out.get("A"), PlacementFailure)
    assert isinstance(failures_out.get("B"), PlacementFailure)


def test_multi_mol_joint_tuplet_records_per_molecule_failure_when_other_species_wins(
    monkeypatch,
):
    """Funded species whose configs all fail relaxation gets per_molecule_failures[mol]."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.reporting import ValidationFailure
    from metalsurfer.workflow.composite import CompositeBatchResult

    slab = Substrate(make_slab(nx=6), material_type="slab")
    water = make_water()
    ctx_sites = SiteContext(sites=[], use_sites=False, source="test")
    config = AdsorptionConfig(
        saturation_molecules_per_step=2,
        num_placements=2,
        saturation_discard_topology_rearrangements=False,
    )
    refs = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}
    )

    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: [
            make_screening_result(
                molecule=kw["molecule_name"],
                placement_id=i,
                atoms=place_molecule_on_slab(slab.atoms, water, x_shift=1.0 + 4.0 * i),
                slab_size=len(slab.atoms),
                placement_descriptor=make_placement_descriptor(
                    placement_id=i, site_index=i
                ),
            )
            for i in range(max(4, kw["pool_size"]))
        ],
    )

    def _fake_eval(groups, **_k):
        valid = [list(g) for g in groups if all(r.molecule == "A" for r in g)]
        failed = [
            (list(g), "geometry: bad forces")
            for g in groups
            if any(r.molecule == "B" for r in g)
        ]
        return CompositeBatchResult(
            valid=valid,
            failures=[reason for _, reason in failed],
            failed_groups=failed,
        )

    monkeypatch.setattr(joint_tuplet_mod, "evaluate_composite_batch", _fake_eval)
    outcome = joint_tuplet_mod.screen_joint_tuplet_multi(
        active_molecules=["A", "B"],
        active_smiles={"A": "O", "B": "O"},
        conformer_cache={"A": ([water], [0.0]), "B": ([water], [0.0])},
        current_slab=slab,
        calculator=None,
        ref_step=refs,
        ts_model=None,
        config=config,
        base_slab=slab.atoms,
        E_slab=-100.0,
        site_context=ctx_sites,
        assemble="quota",
    )
    assert len(outcome.valid_configs) == 1
    assert all(r.molecule == "A" for r in outcome.valid_configs[0])
    assert "A" not in outcome.per_molecule_failures
    assert isinstance(outcome.per_molecule_failures.get("B"), ValidationFailure)


def test_process_joint_tuplet_bayesian_auto_pool_cap_scales_with_poses_per_eval(
    monkeypatch,
):
    """Auto BO pool cap scales with poses_per_eval (= n) when n >= 4."""
    from metalsurfer._numeric_defaults import (
        DEFAULT_BO_AUTO_POOL_CAP,
        DEFAULT_BO_POOL_EVAL_OVERSAMPLE,
    )
    from metalsurfer.workflow import bayesian as bayesian_mod

    slab = Substrate(make_slab(), material_type="slab")
    water = make_water()
    n = 4
    config = AdsorptionConfig(
        saturation_molecules_per_step=n,
        num_placements=300,
        bo=BOConfig(
            initial_random=100,
            batch_size=100,
            total_batches=2,
            candidate_pool_size=None,
        ),
    )
    refs = ReferenceEnergies(slab_energy=-100.0, molecule_energies={"water": -5.0})

    seen_pool_sizes: list[int] = []
    monkeypatch.setattr(
        bayesian_mod, "estimate_placement_spec_capacity", lambda *_a, **_k: 10_000
    )

    def _capture_enum(_confs, _slab, _cfg, _smi, max_specs, **_k):
        seen_pool_sizes.append(int(max_specs))
        return []

    monkeypatch.setattr(bayesian_mod, "enumerate_placement_specs", _capture_enum)
    process_joint_tuplet_bayesian(
        "O",
        "water",
        slab,
        None,
        refs,
        ts_model=None,
        config=config,
        conformers=[water],
        conformer_energies=[0.0],
        skip_workload_autotune=True,
    )
    expected = DEFAULT_BO_POOL_EVAL_OVERSAMPLE * 300 * n
    assert expected > DEFAULT_BO_AUTO_POOL_CAP
    assert seen_pool_sizes == [expected]
