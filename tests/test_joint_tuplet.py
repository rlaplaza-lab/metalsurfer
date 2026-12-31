"""Unit tests for joint n-tuplet screening helpers."""

import logging
import math
from collections.abc import Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig, BOConfig
from metalsurfer.filters import _min_covalent_ratio_from_arrays
from metalsurfer.models import BOTransferInfo, ReferenceEnergies, ScreeningResult
from metalsurfer.placement._material import material_aware_pbc
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.placement.geometry import occupied_neighbor_counts
from metalsurfer.placement.occupancy import lateral_contact_shell
from metalsurfer.reporting import ConformerFailure, PlacementFailure
from metalsurfer.surface_prep import Substrate
from metalsurfer.workflow import composite as composite_mod
from metalsurfer.workflow import joint_tuplet as joint_tuplet_mod
from metalsurfer.workflow.composite import (
    _unwrapped_positions_and_com,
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
)
from metalsurfer.workflow.shared import MoleculeScreeningContext

from .conftest import (
    make_h2,
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_substrate,
    make_water,
    place_molecule_on_slab,
)


def _make_pose_list(
    slab: Atoms,
    x_shifts: Sequence[float],
    *,
    molecule: str = "h2",
    mol_fn=make_h2,
    y_shift: float | None = None,
    energy: float = -1.0,
    site_indices: Sequence[int] | None = None,
    site_type: str = "atop",
) -> list[ScreeningResult]:
    y = (
        float(np.asarray(slab.get_cell(), dtype=float)[1, 1]) / 2.0
        if y_shift is None
        else y_shift
    )
    out: list[ScreeningResult] = []
    for i, x in enumerate(x_shifts):
        extra = (
            {
                "placement_descriptor": make_placement_descriptor(
                    placement_id=i,
                    site_index=site_indices[i] if site_indices is not None else i,
                    site_type=site_type,
                )
            }
            if (site_indices is not None or site_type != "atop")
            else {}
        )
        out.append(
            make_screening_result(
                molecule=molecule,
                placement_id=i,
                energy_adsorption=energy,
                atoms=place_molecule_on_slab(
                    slab, mol_fn(), x_shift=float(x), y_shift=y
                ),
                slab_size=len(slab),
                distance=2.5,
                **extra,
            )
        )
    return out


def _call_multi(
    slab: Atoms | Substrate,
    config: AdsorptionConfig,
    ref: ReferenceEnergies,
    active_molecules: Sequence[str],
    *,
    active_smiles: dict[str, str] | None = None,
    conformer_cache: dict[str, tuple[list[Atoms], list[float]]] | None = None,
    site_context=None,
    **overrides,
) -> JointTupletScreenOutcome:
    sub = slab if isinstance(slab, Substrate) else make_substrate(slab)
    smiles_map = active_smiles or {m: "O" for m in active_molecules}
    conf_map = conformer_cache or {m: ([make_water()], [0.0]) for m in active_molecules}
    params = dict(
        active_molecules=list(active_molecules),
        active_smiles=smiles_map,
        conformer_cache=conf_map,
        current_slab=sub,
        ref_step=ref,
        ts_model=None,
        config=config,
        base_slab=sub.atoms,
        E_slab=0.0,
        site_context=site_context,
    )
    params.update(overrides)
    return joint_tuplet_mod.screen_joint_tuplet_multi(**params)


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
        return [], kwargs.get("site_context"), (kwargs["pool_size"], {})

    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.site_context_for_sampling",
        lambda *_a, **_k: object(),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._materialize_pose_pool",
        _fake_materialize,
    )

    _call_multi(slab, config, ref, ["water"])
    assert captured["pool_size"] == max(1, int(math.ceil(4 * 2 * 2.0)))


def test_composition_funding_order_and_budgets():
    molecules = ["A", "B", "C"]
    compositions = enumerate_tuplet_compositions(molecules, 2)
    ordered = [
        compositions[i] for i in _composition_funding_order(compositions, molecules)
    ]
    assert ordered[:3] == [
        {"A": 2, "B": 0, "C": 0},
        {"A": 0, "B": 2, "C": 0},
        {"A": 0, "B": 0, "C": 2},
    ]
    assert all(sum(1 for v in c.values() if int(v) > 0) > 1 for c in ordered[3:])

    short_budgets = _composition_budgets(compositions, molecules, n_configs=3)
    funded = [compositions[i] for i, share in enumerate(short_budgets) if share > 0]
    assert len(funded) == 3 and sum(short_budgets) == 3
    assert all(sum(1 for v in c.values() if int(v) > 0) == 1 for c in funded)

    two_mols = ["water", "OH"]
    two_budgets = _composition_budgets(
        enumerate_tuplet_compositions(two_mols, 2), two_mols, n_configs=6
    )
    assert two_budgets == [2, 2, 2]


def test_homogeneous_empty_pool_returns_placement_failure(monkeypatch):
    slab = make_slab()
    config = AdsorptionConfig(
        seed=1,
        num_placements=5,
        saturation_molecules_per_step=2,
    )
    ref = ReferenceEnergies(slab_energy=0.0, molecule_energies={"water": -14.0})
    relax_calls: list[object] = []

    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.site_context_for_sampling",
        lambda *_a, **_k: object(),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._materialize_pose_pool",
        lambda **kw: ([], kw.get("site_context"), (kw["pool_size"], {})),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet._relax_groups",
        lambda **_k: relax_calls.append(True),
    )

    out = _call_multi(slab, config, ref, ["water"])
    assert out.valid_configs == []
    assert isinstance(out.failure_summary, PlacementFailure)
    assert out.failure_summary.n_placements_attempted == 20
    assert out.failure_summary.n_initial_placements == 0
    assert relax_calls == []


def _assemble_quota(
    poses: list[ScreeningResult],
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    n_per_config: int,
    n_configs: int,
) -> list[list[ScreeningResult]]:
    return assemble_quota_joint_configs(
        {"h2": poses},
        quotas={"h2": n_per_config},
        n_configs=n_configs,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        material_type="slab",
    )


def test_trimer_assembly_continues_after_a_short_seed(monkeypatch) -> None:
    """A seed that can take only one partner does not abandon the queue."""
    slab = make_slab(nx=8)
    config = AdsorptionConfig(placement_clash_descent=False)
    poses = _make_pose_list(slab, [2.0 + i * 4.0 for i in range(6)])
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
    quota_groups = _assemble_quota(poses, slab, config, n_per_config=3, n_configs=1)
    assert len(quota_groups) == 1 and len(quota_groups[0]) == 3
    assert quota_groups[0][0].placement_id not in {0, 1}


def test_assemblers_do_not_replace_a_clashing_neighbor() -> None:
    """A clashing neighbor is skipped. A non-neighbor partner stays legal."""
    slab = make_slab(nx=8)
    config = AdsorptionConfig(placement_clash_descent=False)
    _cell, _half_extent, clash = _h2_contact_layout(slab, config, mode="clash")
    step = 4.0
    x0 = 2.0
    poses = _make_pose_list(
        slab, (x0, x0 + clash, x0 + clash + step, x0 + clash + 2.0 * step)
    )
    quota_groups = _assemble_quota(poses, slab, config, n_per_config=2, n_configs=1)
    quota_ids = [[r.placement_id for r in group] for group in quota_groups]
    assert quota_ids == [[0, 3]]


def test_full_catalog_draws_the_open_shell_before_a_neighbor():
    """Two graph steps stay two steps only while the intermediate site exists.

    Poses sit on a line of hollows at the outer lateral shell, so packing
    does not reject them. The far site is the open bin when the waypoint
    between it and the anchor is in the catalog, and a neighbor when it is not.
    """
    slab = make_slab(nx=8)
    config = AdsorptionConfig(placement_clash_descent=False)
    _cell, half_extent, gap = _h2_contact_layout(slab, config, mode="outer")
    hops = (0, 1, 3)
    poses = _make_pose_list(
        slab,
        [half_extent + i * gap for i in range(len(hops))],
        site_indices=hops,
        site_type="hollow",
    )
    n_line = hops[-1] + 1
    positions = {index: np.array([float(index), 0.0, 0.0]) for index in range(n_line)}

    def _sites(site_positions: dict[int, np.ndarray]) -> list[int]:
        groups = assemble_quota_joint_configs(
            {"h2": poses},
            quotas={"h2": len(hops) - 1},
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
    r_h = tabulated_radii(["H"], kind="covalent")
    r_sum = 1.0 / _min_covalent_ratio_from_arrays(
        np.asarray(probe.positions, dtype=float),
        r_h,
        np.asarray(other.positions, dtype=float),
        r_h,
        cell=cell,
        pbc=material_aware_pbc("slab"),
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


def _site_positions(
    poses: Sequence[ScreeningResult], *, material_type: str
) -> dict[int, np.ndarray]:
    acc: dict[int, list[np.ndarray]] = {}
    pbc = material_aware_pbc(material_type)
    for pose in poses:
        frag = pose.atoms[pose.slab_size :]
        _, com = _unwrapped_positions_and_com(
            np.asarray(frag.get_positions(), dtype=float),
            cell=np.asarray(pose.atoms.get_cell(), dtype=float),
            pbc=pbc,
        )
        acc.setdefault(int(pose.placement_descriptor.site_index), []).append(com)
    return {sid: np.mean(np.stack(rows), axis=0) for sid, rows in acc.items()}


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
    poses = _make_pose_list(slab, [2.0 + i * 3.0 for i in range(5)])

    quota_groups = _assemble_quota(poses, slab, config, n_per_config=2, n_configs=2)
    assert len(quota_groups) == 2
    positions = _site_positions(poses, material_type="slab")
    counts = [
        _partner_occupancy_count(group, positions, cell=cell, pbc=pbc)
        for group in quota_groups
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
    del with_site_index
    return {
        i: p
        for i, p in enumerate(
            _make_pose_list(slab, x_shifts, y_shift=y_shift, energy=energy)
        )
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
            "metalsurfer.workflow.composite._append_to_packed_tuplet",
            lambda packed, winner, pack_ctx, **_k: (
                res[-1]
                if (
                    res := pack_fn(
                        [*packed, winner],
                        pack_ctx.slab_atoms,
                        pack_ctx.config,
                        material_type=pack_ctx.material_type,
                        n_substrate=pack_ctx.n_substrate,
                        site_context=pack_ctx.site_context,
                    )
                )
                is not None
                else None
            ),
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


def test_single_species_missing_molecule_energy_fails_cleanly(monkeypatch):
    slab = make_slab()
    config = AdsorptionConfig(num_placements=2, saturation_molecules_per_step=2)
    ref = ReferenceEnergies(slab_energy=0.0, molecule_energies={})
    monkeypatch.setattr(
        "metalsurfer.workflow.joint_tuplet.site_context_for_sampling",
        lambda *_a, **_k: MagicMock(sites=[]),
    )
    out = _call_multi(slab, config, ref, ["water"])
    assert out.valid_configs == []
    assert out.flat_results == []
    assert out.failure_summary is not None
    assert out.failure_summary.stage == "reference"

    hard_cfg = AdsorptionConfig(
        num_placements=2,
        saturation_molecules_per_step=2,
        fail_on_missing_reference=True,
    )
    with pytest.raises(ValueError, match="missing reference energy"):
        _call_multi(slab, hard_cfg, ref, ["water"])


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

    def _fake_pack(
        winners,
        _slab,
        _config,
        *,
        material_type="slab",
        n_substrate=None,
        site_context=None,
    ):
        del material_type, n_substrate, site_context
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

    from metalsurfer.placement.site_context import SiteContext

    ctx = MoleculeScreeningContext(
        slab=Substrate(slab, material_type="slab"),
        slab_for_sites=slab,
        effective_base_slab_for_frozen=slab,
        conformers=[make_water()],
        site_context=SiteContext(sites=[], use_sites=False, source="test"),
        config=config,
        E_slab=0.0,
        E_mol=-14.0,
        t_conformers=0.0,
        conformer_energies=[0.12],
    )

    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian._prepare_molecule_screening",
        lambda request: (ctx, None, getattr(request, "smiles", "O")),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.placement_fill.estimate_placement_spec_capacity",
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
        make_substrate(slab),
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
        "metalsurfer.workflow.bayesian._prepare_molecule_screening",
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
        "metalsurfer.workflow.bayesian._prepare_molecule_screening",
        lambda req: (ctx, None, getattr(req, "smiles", "O")),
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian._prepare_bo_pool_stage",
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
    )
    r2 = make_screening_result(
        molecule="A",
        placement_id=2,
        energy_adsorption=-1.0,
        atoms=slab,
        slab_size=len(slab),
        distance=2.0,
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


@pytest.mark.parametrize(
    ("temp", "pressure", "activity", "omega_shift", "config_activities"),
    [
        (500.0, 1e-3, 0.1, 0.0, (0.1,)),
        (10.0, 1.0, 1.0, 0.7, None),
    ],
    ids=["activity_from_config", "cryogenic_linear_omega_shift"],
)
def test_joint_bo_failure_penalty_uses_omega_ranking_shift_and_sets_mol_smiles(
    monkeypatch,
    temp: float,
    pressure: float,
    activity: float,
    omega_shift: float,
    config_activities: tuple[float, ...] | None,
):
    """Joint BO failure penalties apply config activities and linear omega shifts cleanly."""
    from metalsurfer.workflow.shared import adsorption_ranking_energy

    bare = make_slab(nx=6)
    config = AdsorptionConfig(
        num_placements=None,
        saturation_molecules_per_step=2,
        saturation_temperature=temp,
        saturation_pressure=pressure,
        saturation_activities=config_activities,
        saturation_omega_shift=omega_shift if omega_shift != 0.0 else None,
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
        skip_workload_autotune=True,
    )
    expected_pen = adsorption_ranking_energy(
        float(config.bo.failure_penalty_overrides["validation"]),
        activity,
        temp,
        pressure,
        omega_shift=omega_shift,
    )
    assert out.bo_memory is not None
    assert out.bo_memory.molecule == "water"
    assert out.bo_memory.smiles == "O"
    assert np.all(np.isfinite(out.bo_memory.observed_y))
    assert out.bo_memory.observed_y == [
        pytest.approx(expected_pen),
        pytest.approx(expected_pen),
    ]


def test_screen_joint_tuplet_multi_redistributes_unspent_budget_on_empty_pool(
    monkeypatch,
):
    """When one species has an empty pose pool, its unspent budget moves to viable packs."""
    slab = make_slab(nx=8)
    poses_a = _make_pose_list(slab, [1.5 + i * 2.5 for i in range(12)], molecule="A")
    seen_groups: list[list] = []

    monkeypatch.setattr(
        joint_tuplet_mod,
        "site_context_for_sampling",
        lambda *_a, **_k: MagicMock(sites=[]),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *, molecule_name, site_context, pool_size, **_k: (
            list(poses_a) if molecule_name == "A" else [],
            site_context,
            (pool_size, {}),
        ),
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
    out = _call_multi(
        slab,
        config,
        ReferenceEnergies(slab_energy=0.0, molecule_energies={"A": -1.0, "B": -1.0}),
        ["A", "B"],
        active_smiles={"A": "[H][H]", "B": "O"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_water()], [0.0])},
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
        omega_shift_by_molecule=None,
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
    packed = assemble_quota_joint_configs(
        {"water": [r0, r1]},
        quotas={"water": 2},
        n_configs=1,
        slab_atoms=slab,
        config=AdsorptionConfig(placement_clash_descent=False),
        material_type="slab",
        n_substrate=len(slab),
    )
    assert len(packed) == 1 and len(packed[0]) == 2


def test_joint_tuplet_missing_ref_and_untried_fallback(monkeypatch):
    """Cover missing molecule ref, untried-species fallback, and unspent reallocation."""
    from types import SimpleNamespace

    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.reporting import ReferenceFailure

    from .conftest import DummyReferenceEnergies

    slab = make_substrate()
    config = AdsorptionConfig(
        saturation_molecules_per_step=2,
        num_placements=1,
        saturation_discard_topology_rearrangements=False,
    )
    ctx = SiteContext(sites=[], use_sites=False, source="test")

    # 1. Missing molecule reference returns ReferenceFailure when all pools empty.
    outcome_ref = _call_multi(
        slab,
        config,
        ReferenceEnergies(slab_energy=0.0, molecule_energies={}),
        ["A"],
        E_slab=-100.0,
        site_context=ctx,
    )
    assert isinstance(outcome_ref.failure_summary, ReferenceFailure)
    assert "A" in outcome_ref.per_molecule_failures

    # 2. Funded species A yields empty pool -> untried species B is materialized and budget reallocated.
    pool_requests: list[tuple[str, int]] = []

    def _selective_pool(*_args, **kwargs):
        mol, pool_size = kwargs["molecule_name"], kwargs["pool_size"]
        pool_requests.append((mol, pool_size))
        if mol == "A":
            return [], kwargs.get("site_context"), (pool_size, {})
        return (
            _make_pose_list(
                slab.atoms,
                [1.0 + 4.0 * i for i in range(max(2, pool_size))],
                molecule=mol,
                mol_fn=make_water,
            ),
            kwargs.get("site_context"),
            (pool_size, {}),
        )

    monkeypatch.setattr(joint_tuplet_mod, "_materialize_pose_pool", _selective_pool)
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: SimpleNamespace(
            valid=groups, failures=[], failed_groups=[]
        ),
    )
    outcome_fb = _call_multi(
        slab,
        config,
        DummyReferenceEnergies({"A": -5.0, "B": -5.0}),
        ["A", "B"],
        E_slab=-100.0,
        site_context=ctx,
    )
    assert any(m == "B" for m, _ in pool_requests)
    assert outcome_fb.slots_by_molecule["B"] == 2
    assert isinstance(outcome_fb.per_molecule_failures.get("A"), PlacementFailure)
    assert len(outcome_fb.valid_configs) == 1


def test_sub_viable_multi_mol_pools_preserve_slots_and_record_placement_failure(
    monkeypatch,
):
    """Sub-viable non-empty pools (n=3, 1 pose each) keep non-zero slots and record PlacementFailure."""
    from types import SimpleNamespace

    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow import saturation as sat_mod

    slab = make_substrate()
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
        lambda *_a, **kw: (
            _make_pose_list(
                slab.atoms, [2.0], molecule=kw["molecule_name"], mol_fn=make_water
            ),
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
    )

    outcome = _call_multi(
        slab,
        config,
        refs,
        ["A", "B"],
        E_slab=-100.0,
        site_context=ctx_sites,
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
        omega_shift_by_molecule=None,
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

    slab = make_substrate(make_slab(nx=6))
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
        lambda *_a, **kw: (
            _make_pose_list(
                slab.atoms,
                [1.0 + 4.0 * i for i in range(max(4, kw["pool_size"]))],
                molecule=kw["molecule_name"],
                mol_fn=make_water,
            ),
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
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
    outcome = _call_multi(
        slab,
        config,
        refs,
        ["A", "B"],
        E_slab=-100.0,
        site_context=ctx_sites,
    )
    assert len(outcome.valid_configs) == 1
    assert all(r.molecule == "A" for r in outcome.valid_configs[0])
    assert "A" not in outcome.per_molecule_failures
    assert isinstance(outcome.per_molecule_failures.get("B"), ValidationFailure)


def test_funded_nonempty_pool_packing_failure_and_tight_working_pools_no_starvation(
    monkeypatch,
):
    """Packing failure on a funded species is recorded; tight pools still fund mixed {A:1,B:1}."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow.composite import CompositeBatchResult

    slab = make_substrate(make_slab(nx=8))
    ctx_sites = SiteContext(sites=[], use_sites=False, source="test")
    refs = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}
    )

    # 1. Funded species B has non-empty pool of identical (clashing) poses -> fails packing,
    # while A packs cleanly; B must be recorded in per_molecule_failures (not dropped).
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: (
            _make_pose_list(
                slab.atoms,
                [2.0, 2.0] if kw["molecule_name"] == "B" else [2.0, 7.0, 12.0, 17.0],
                molecule=kw["molecule_name"],
                mol_fn=make_water,
            ),
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: CompositeBatchResult(valid=list(groups), failures=[]),
    )
    out_pack = _call_multi(
        slab,
        AdsorptionConfig(
            saturation_molecules_per_step=2,
            num_placements=2,
            placement_clash_descent=False,
            saturation_discard_topology_rearrangements=False,
        ),
        refs,
        ["A", "B"],
        E_slab=-100.0,
        site_context=ctx_sites,
    )
    assert len(out_pack.valid_configs) == 1
    assert all(r.molecule == "A" for r in out_pack.valid_configs[0])
    assert isinstance(out_pack.per_molecule_failures.get("B"), PlacementFailure)

    # 2. Tight pools (len == 2 each, n=2, num_placements=3): pure {A:2} and {B:2} must not
    # starve mixed {A:1, B:1} when working_pools is depleted.
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: (
            _make_pose_list(
                slab.atoms,
                [2.0, 10.0] if kw["molecule_name"] == "A" else [6.0, 14.0],
                molecule=kw["molecule_name"],
                mol_fn=make_h2,
            ),
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
    )
    out_tight = _call_multi(
        slab,
        AdsorptionConfig(
            saturation_molecules_per_step=2,
            num_placements=3,
            placement_clash_descent=False,
            saturation_discard_topology_rearrangements=False,
        ),
        refs,
        ["A", "B"],
        active_smiles={"A": "[H][H]", "B": "[H][H]"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_h2()], [0.0])},
        E_slab=-100.0,
        site_context=ctx_sites,
    )
    comp_sets = [tuple(sorted(r.molecule for r in g)) for g in out_tight.valid_configs]
    assert len(comp_sets) == 3
    assert ("A", "B") in comp_sets
    assert ("A", "A") in comp_sets and ("B", "B") in comp_sets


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
        "metalsurfer.workflow.placement_fill.estimate_placement_spec_capacity",
        lambda *_a, **_k: 10_000,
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


@pytest.mark.parametrize("species_order", [["A", "B"], ["B", "A"]])
def test_multi_species_distinct_site_contexts_isolated_and_merged(
    monkeypatch, species_order
):
    """Per-species SiteContexts do not leak narrow-pore voids and merge cleanly."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow.composite import CompositeBatchResult

    from .placement._helpers import _make_site

    slab = make_substrate(make_slab(nx=6, ny=4))
    wall0 = _make_site(
        [2.0, 2.0, 5.0], site_type="atop", source="wall", slab_indices=(0,)
    )
    wall1 = _make_site(
        [8.0, 2.0, 5.0], site_type="atop", source="wall", slab_indices=(1,)
    )
    void0 = _make_site(
        [5.0, 2.0, 6.0], site_type="pore", source="void", slab_indices=()
    )

    base_ctx = SiteContext(sites=[wall0, wall1], use_sites=True, source="wall")
    # Species B adds a void site at index 0, shifting wall0->1 and wall1->2.
    ctx_b = SiteContext(sites=[void0, wall0, wall1], use_sites=True, source="void")

    seen_input_ctx: dict[str, SiteContext] = {}

    def _fake_pool(
        *,
        molecule_name: str,
        site_context: SiteContext,
        **_kwargs,
    ):
        seen_input_ctx[molecule_name] = site_context
        if molecule_name == "A":
            # A sits on wall0 (index 0 in base_ctx) and wall1 (index 1).
            return (
                _make_pose_list(
                    slab.atoms, [2.0, 8.0], molecule="A", site_indices=[0, 1]
                ),
                base_ctx,
                (2, {}),
            )
        # B sits on void0 (index 0 in ctx_b) and wall0 (index 1 in ctx_b).
        return (
            [
                make_screening_result(
                    molecule="B",
                    placement_id=10,
                    energy_adsorption=-1.0,
                    atoms=place_molecule_on_slab(
                        slab.atoms, make_h2(), x_shift=5.0, y_shift=2.0
                    ),
                    slab_size=len(slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(
                        placement_id=10, site_index=0, site_type="pore"
                    ),
                ),
                make_screening_result(
                    molecule="B",
                    placement_id=11,
                    energy_adsorption=-1.0,
                    atoms=place_molecule_on_slab(
                        slab.atoms, make_h2(), x_shift=2.0, y_shift=2.0
                    ),
                    slab_size=len(slab.atoms),
                    distance=2.5,
                    placement_descriptor=make_placement_descriptor(
                        placement_id=11, site_index=1, site_type="atop"
                    ),
                ),
            ],
            ctx_b,
            (2, {}),
        )

    monkeypatch.setattr(joint_tuplet_mod, "_materialize_pose_pool", _fake_pool)
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: CompositeBatchResult(valid=list(groups), failures=[]),
    )

    out = _call_multi(
        slab,
        AdsorptionConfig(
            saturation_molecules_per_step=2,
            num_placements=3,
            placement_clash_descent=False,
            saturation_discard_topology_rearrangements=False,
        ),
        ReferenceEnergies(slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}),
        species_order,
        active_smiles={"A": "[H][H]", "B": "[H][H]"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_h2()], [0.0])},
        E_slab=-100.0,
        site_context=base_ctx,
    )

    # Regardless of species order, A always received the unmodified wall-only base_ctx.
    assert seen_input_ctx["A"] is base_ctx
    assert seen_input_ctx["B"] is base_ctx
    mixed_groups = [
        g for g in out.valid_configs if {r.molecule for r in g} == {"A", "B"}
    ]
    assert len(mixed_groups) == 1
    # In the merged catalog, the two poses in the mixed group must occupy distinct site indices.
    assert (
        mixed_groups[0][0].placement_descriptor.site_index
        != mixed_groups[0][1].placement_descriptor.site_index
    )


def test_joint_failure_classification_mixed_topology_penalty_key_and_subviable_gen_failures(
    monkeypatch,
):
    """Mixed validation+topology -> ValidationFailure; optimizer_returned_none -> OptimizationFailure; subviable keeps gen failures."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.reporting import OptimizationFailure, ValidationFailure
    from metalsurfer.workflow.composite import CompositeBatchResult

    slab = make_slab()

    # 1. Mixed validation + topology classifies as ValidationFailure preserving all reasons.
    assert (
        joint_tuplet_mod._composite_failure_stage("optimizer_returned_none")
        == "optimization"
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda *_a, **_k: CompositeBatchResult(
            valid=[],
            failures=["desorbed: unit 0 (water)", "topology: unit 1 rearranged"],
        ),
    )
    out_mixed = joint_tuplet_mod._relax_groups(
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
    assert isinstance(out_mixed.failure_summary, ValidationFailure)
    assert out_mixed.failure_summary.validation_failures == {
        "desorbed: unit 0 (water)": 1,
        "topology: unit 1 rearranged": 1,
    }

    # 2. All optimizer_returned_none classifies as OptimizationFailure.
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda *_a, **_k: CompositeBatchResult(
            valid=[],
            failures=["optimizer_returned_none", "optimizer_returned_none"],
        ),
    )
    out_opt = joint_tuplet_mod._relax_groups(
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
    assert isinstance(out_opt.failure_summary, OptimizationFailure)

    # 3. Sub-viable pools preserve generation_failures and populate per_molecule_failures.
    sub = make_substrate(slab)
    ctx_sites = SiteContext(sites=[], use_sites=False, source="test")

    def _subviable_pool(*_a, **kw):
        return (
            _make_pose_list(
                sub.atoms, [2.0], molecule=kw["molecule_name"], mol_fn=make_water
            ),
            kw.get("site_context"),
            (5, {"too_close": 4}),
        )

    monkeypatch.setattr(joint_tuplet_mod, "_materialize_pose_pool", _subviable_pool)
    out_sub = _call_multi(
        sub,
        AdsorptionConfig(
            saturation_molecules_per_step=3,
            num_placements=4,
            saturation_discard_topology_rearrangements=False,
        ),
        ReferenceEnergies(slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}),
        ["A", "B"],
        E_slab=-100.0,
        site_context=ctx_sites,
    )
    assert isinstance(out_sub.failure_summary, PlacementFailure)
    assert out_sub.failure_summary.generation_failures == {"too_close": 8}
    assert isinstance(out_sub.per_molecule_failures.get("A"), PlacementFailure)
    assert isinstance(out_sub.per_molecule_failures.get("B"), PlacementFailure)
    assert out_sub.per_molecule_failures["A"].generation_failures == {"too_close": 4}


def test_screen_joint_tuplet_multi_assigns_unique_placement_ids_on_cross_composition_reuse(
    monkeypatch,
):
    """Cross-composition pose recycling re-assigns unique per-species placement_ids."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow.composite import CompositeBatchResult

    slab = make_substrate(make_slab(nx=8, ny=4))
    ctx_sites = SiteContext(sites=[], use_sites=False, source="test")
    refs = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}
    )

    # num_placements=6, n=2 -> {A:2}=2, {B:2}=2, {A:1,B:1}=2.
    # Each pool has 5 poses; pure packs consume 4 poses, so mixed packs must recycle
    # base poses from pools[mol]. Reassigned placement_ids must be strictly unique per species.
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: (
            _make_pose_list(
                slab.atoms,
                [1.0 + i * 3.5 for i in range(5)]
                if kw["molecule_name"] == "A"
                else [2.75 + i * 3.5 for i in range(5)],
                molecule=kw["molecule_name"],
                mol_fn=make_h2,
            ),
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: CompositeBatchResult(valid=list(groups), failures=[]),
    )
    out = _call_multi(
        slab,
        AdsorptionConfig(
            saturation_molecules_per_step=2,
            num_placements=6,
            placement_clash_descent=False,
            saturation_discard_topology_rearrangements=False,
        ),
        refs,
        ["A", "B"],
        active_smiles={"A": "[H][H]", "B": "[H][H]"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_h2()], [0.0])},
        E_slab=-100.0,
        site_context=ctx_sites,
    )
    assert len(out.valid_configs) == 6
    assert (
        len([g for g in out.valid_configs if {r.molecule for r in g} == {"A", "B"}])
        == 2
    )
    for mol in ("A", "B"):
        mol_rows = [r for r in out.flat_results if r.molecule == mol]
        ids = [r.placement_id for r in mol_rows]
        assert ids == list(range(len(mol_rows)))
        for row in mol_rows:
            assert row.placement_descriptor is not None
            assert row.placement_descriptor.placement_index == row.placement_id


def test_screen_joint_tuplet_multi_rotates_count_phase_across_compositions_when_n_share_is_one(
    monkeypatch,
):
    """When n_share == 1 per composition, count_phase threads across compositions."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow import composite as comp_mod
    from metalsurfer.workflow.composite import CompositeBatchResult

    slab = make_substrate(make_slab(nx=8, ny=4))
    ctx_sites = SiteContext(sites=[], use_sites=False, source="test")
    refs = ReferenceEnergies(
        slab_energy=-100.0, molecule_energies={"A": -5.0, "B": -5.0}
    )

    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda *_a, **kw: (
            _make_pose_list(
                slab.atoms,
                [1.0 + i * 3.5 for i in range(6)]
                if kw["molecule_name"] == "A"
                else [2.75 + i * 3.5 for i in range(6)],
                molecule=kw["molecule_name"],
                mol_fn=make_h2,
            ),
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda groups, **_k: CompositeBatchResult(valid=list(groups), failures=[]),
    )

    observed_phases: list[int] = []
    orig_grow = comp_mod._grow_packed_group

    def _spy_grow(group, candidates, **kwargs):
        # Record count_phase on partner selection (when len(group) == 1).
        if len(group) == 1:
            observed_phases.append(int(kwargs["count_phase"]))
        return orig_grow(group, candidates, **kwargs)

    monkeypatch.setattr(comp_mod, "_grow_packed_group", _spy_grow)

    # num_placements=3, n=2 -> 3 compositions each get n_share=1.
    out = _call_multi(
        slab,
        AdsorptionConfig(
            saturation_molecules_per_step=2,
            num_placements=3,
            placement_clash_descent=False,
            saturation_discard_topology_rearrangements=False,
        ),
        refs,
        ["A", "B"],
        active_smiles={"A": "[H][H]", "B": "[H][H]"},
        conformer_cache={"A": ([make_h2()], [0.0]), "B": ([make_h2()], [0.0])},
        E_slab=-100.0,
        site_context=ctx_sites,
    )
    assert len(out.valid_configs) == 3
    assert len(observed_phases) == 3
    assert observed_phases[0] == 0
    assert observed_phases[1] > observed_phases[0]
    assert observed_phases[2] > observed_phases[1]


def test_classify_composite_failure_mixed_vs_all_topology():
    from metalsurfer.reporting import (
        FilterFailure,
        OptimizationFailure,
        ValidationFailure,
    )

    mixed = joint_tuplet_mod._classify_composite_failure(
        ["topology: broken", "too_close", "optimizer_returned_none"],
        n_configs=3,
    )
    assert isinstance(mixed, ValidationFailure)
    assert mixed.validation_failures["topology: broken"] == 1
    assert mixed.validation_failures["too_close"] == 1

    all_topo = joint_tuplet_mod._classify_composite_failure(
        ["topology: broken", "topology: broken", "optimizer_returned_none"],
        n_configs=3,
    )
    assert isinstance(all_topo, FilterFailure)
    assert all_topo.n_before_filter == 2
    assert all_topo.n_after_filter == 0

    opt_fail = joint_tuplet_mod._classify_composite_failure(
        [
            "optimizer_returned_none",
            "optimizer_returned_none",
            "optimizer_returned_none",
        ],
        n_configs=3,
        n_attempted=6,
    )
    assert isinstance(opt_fail, OptimizationFailure)
    assert opt_fail.n_placements_attempted == 6
    assert opt_fail.n_initial_placements == 3


def test_materialize_pose_pool_unmocked_populates_stubs_and_outputs():
    """Direct unmocked coverage of _materialize_pose_pool and out-params."""
    from metalsurfer.placement.site_context import site_context_for_sampling

    slab_atoms = make_slab()
    sub = make_substrate(slab_atoms)
    cfg = AdsorptionConfig(seed=0, num_placements=2)
    ctx = site_context_for_sampling(slab_atoms, cfg, material_type="slab")
    stubs, resolved_ctx, gen_fail = joint_tuplet_mod._materialize_pose_pool(
        smiles="O",
        molecule_name="water",
        slab=sub,
        slab_for_sites=slab_atoms,
        conformers=[make_water()],
        conformer_energies=[0.0],
        config=cfg,
        site_context=ctx,
        E_slab=-10.0,
        E_mol=-1.0,
        pool_size=2,
    )
    assert len(stubs) >= 1
    assert all(r.molecule == "water" and r.slab_size == len(slab_atoms) for r in stubs)
    assert resolved_ctx is not None
    assert gen_fail is not None and gen_fail[0] >= len(stubs)


def test_assemble_bo_joint_groups_threads_next_phase_into_fallback_slice(monkeypatch):
    """Spilling from non-anchor to fallback candidates forwards the updated count_phase."""
    from metalsurfer.models import PlacementSpec
    from metalsurfer.placement.site_context import SiteContext

    slab = make_slab(nx=4)
    specs = [
        PlacementSpec(
            conformer_index=0,
            orientation_type="round",
            face_flip=False,
            en_atom_index=None,
            site_index=i,
            site_type="atop",
            tilt_deg=0.0,
            azimuth_deg=0.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=0.5,
            placement_index=i,
        )
        for i in range(4)
    ]
    poses = _make_pose_list(slab, [1.0, 4.0, 7.0, 10.0], molecule="water")
    seen_phases: list[int] = []

    def _fake_grow(group, candidates, *, count_phase, **_kwargs):
        seen_phases.append(count_phase)
        pick = candidates[0]
        return [*group, poses[pick]], [pick], count_phase + 1

    monkeypatch.setattr(joint_tuplet_mod, "_grow_packed_group", _fake_grow)

    p_state = joint_tuplet_mod._JointBOPackingState()
    groups, _ = joint_tuplet_mod._assemble_bo_joint_groups_from_specs(
        [0, 1, 2],
        all_specs=specs,
        valid_spec_indices=[0, 1, 2, 3],
        materialization_cache={},
        slab=make_substrate(slab),
        config=AdsorptionConfig(seed=0),
        molecule_name="water",
        site_context=SiteContext(sites=[], use_sites=False, source="test"),
        E_slab=-10.0,
        E_mol=-1.0,
        n_per_config=3,
        n_substrate=len(slab),
        stubs={i: poses[i] for i in range(4)},
        packing_state=p_state,
    )
    assert len(groups) == 1
    assert seen_phases == [0, 1]
    assert p_state.count_phase == 2


def test_joint_tuplet_winning_label_empty_compositions_and_exact_ids(monkeypatch):
    """Verify winning-label grammar, empty compositions, exact placement_ids, BO failure, and topology check."""
    from metalsurfer.reporting import BOPlacementFailure
    from metalsurfer.workflow.bayesian import _resolve_bo_empty_failure
    from metalsurfer.workflow.joint_tuplet import (
        joint_winning_molecule_label,
        screen_joint_tuplet_multi,
    )

    slab = make_slab(nx=4)
    poses_a = _make_pose_list(slab, [1.0, 4.0], molecule="A")
    poses_b = _make_pose_list(slab, [7.0], molecule="B")

    # Exact "+"-joined grammar preserving duplicates.
    assert joint_winning_molecule_label([poses_a[0]]) == "A"
    assert joint_winning_molecule_label([poses_a[0], poses_a[1]]) == "A+A"
    assert joint_winning_molecule_label([poses_a[0], poses_a[1], poses_b[0]]) == "A+A+B"

    # Empty active_molecules returns PlacementFailure and empty slots_by_molecule.
    empty_out = screen_joint_tuplet_multi(
        active_molecules=[],
        active_smiles={},
        conformer_cache={},
        current_slab=make_substrate(slab),
        ref_step=ReferenceEnergies(slab_energy=-10.0, molecule_energies={}),
        ts_model=None,
        config=AdsorptionConfig(num_placements=2, saturation_molecules_per_step=2),
        base_slab=slab,
        E_slab=-10.0,
        site_context=None,
    )
    assert isinstance(empty_out.failure_summary, PlacementFailure)
    assert empty_out.failure_summary.n_placements_attempted == 0
    assert empty_out.failure_summary.n_initial_placements == 0
    assert empty_out.slots_by_molecule == {}

    # Single-species joint screening enforces unique dense per-species placement_ids.
    seen_groups: list[list[ScreeningResult]] = []
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_materialize_pose_pool",
        lambda **kw: (
            [poses_a[0], poses_a[1]],
            kw.get("site_context"),
            (kw["pool_size"], {}),
        ),
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "assemble_quota_joint_configs",
        lambda *_a, **_k: [
            [poses_a[0], poses_a[1]],
            [poses_a[0], poses_a[1]],
        ],
    )

    def _spy_relax(groups, **_kwargs):
        seen_groups.extend(groups)
        return joint_tuplet_mod.JointTupletScreenOutcome(
            valid_configs=list(groups),
            flat_results=[r for g in groups for r in g],
        )

    monkeypatch.setattr(joint_tuplet_mod, "_relax_groups", _spy_relax)
    screen_joint_tuplet_multi(
        active_molecules=["A"],
        active_smiles={"A": "O"},
        conformer_cache={"A": ([make_water()], [0.0])},
        current_slab=make_substrate(slab),
        ref_step=ReferenceEnergies(slab_energy=-10.0, molecule_energies={"A": -1.0}),
        ts_model=None,
        config=AdsorptionConfig(num_placements=2, saturation_molecules_per_step=2),
        base_slab=slab,
        E_slab=-10.0,
        site_context=None,
    )
    flat_ids = [r.placement_id for g in seen_groups for r in g]
    assert flat_ids == [0, 1, 2, 3]

    # _resolve_bo_empty_failure unconditionally returns BOPlacementFailure on n_evaluated == 0.
    fail = _resolve_bo_empty_failure(
        n_candidate_specs=10,
        n_valid_pool=5,
        n_evaluated=0,
    )
    assert isinstance(fail, BOPlacementFailure)

    # Default unit decomposition check rejects broken water when reference_smiles is provided.
    check_fn = joint_tuplet_mod._build_joint_topology_check(
        smiles_by_molecule={"water": "O"},
        config=AdsorptionConfig(),
        material_type="slab",
    )
    assert check_fn is not None
    broken = make_water()
    broken.cell = slab.cell
    broken.pbc = slab.pbc
    broken.positions[2] += [5.0, 0.0, 0.0]
    ok, reason = check_fn(broken, ["water"], [(0, len(broken))])
    assert ok is False
    assert "unit 0 (water)" in reason


def test_joint_tuplet_validation_guards_and_optimizer_failure_exclusion():
    from metalsurfer.reporting import OptimizationFailure, ValidationFailure
    from metalsurfer.workflow.joint_tuplet import (
        _classify_composite_failure,
        _equal_split_budget,
        joint_winning_molecule_label,
    )

    with pytest.raises(ValueError, match="non-empty group"):
        joint_winning_molecule_label([])
    with pytest.raises(ValueError, match="non-negative"):
        enumerate_tuplet_compositions(["A"], -1)
    with pytest.raises(ValueError, match="n_parts must be positive"):
        _equal_split_budget(4, 0)
    with pytest.raises(ValueError, match="total must be non-negative"):
        _equal_split_budget(-1, 2)

    all_opt = _classify_composite_failure(
        ["optimizer_returned_none", "optimizer_returned_none"], n_configs=2
    )
    assert isinstance(all_opt, OptimizationFailure)
    assert all_opt.n_optimization_failed == 2
    assert all_opt.validation_failures == {}

    mixed = _classify_composite_failure(
        ["optimizer_returned_none", "desorbed: unit 0"], n_configs=2
    )
    assert isinstance(mixed, ValidationFailure)
    assert mixed.n_optimization_failed == 1
    assert mixed.validation_failures == {"desorbed: unit 0": 1}


def test_joint_bo_warns_on_missing_cache_entry_and_penalizes_unpacked_anchors(
    monkeypatch, caplog
):
    """Missing cached anchor logs warning; unpacked fresh anchors record BO failure penalties."""
    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.reporting import BOPlacementFailure

    slab = make_slab(nx=6)
    specs = [MagicMock(placement_index=0, site_index=0)]
    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.joint_tuplet"):
        groups, pool_sets = _assemble_bo_joint_groups_from_specs(
            [0],
            all_specs=specs,
            valid_spec_indices=[0],
            materialization_cache={},
            slab=make_substrate(slab),
            config=AdsorptionConfig(seed=0),
            molecule_name="water",
            site_context=SiteContext(sites=[], use_sites=False, source="test"),
            E_slab=-10.0,
            E_mol=-1.0,
            n_per_config=2,
            n_substrate=len(slab),
        )
    assert groups == [] and pool_sets == []
    assert any(
        "missing from materialization cache" in r.message for r in caplog.records
    )

    # When fresh anchors fail to pack, include_failure_negatives records a penalty
    # without incrementing total_evaluated.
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
        monkeypatch, slab_atoms=slab, slab_for_sites=slab, config=config
    )
    monkeypatch.setattr(
        joint_tuplet_mod,
        "_assemble_bo_joint_groups_from_specs",
        lambda *_a, **_k: ([], []),
    )
    eval_calls: list[int] = []
    monkeypatch.setattr(
        joint_tuplet_mod,
        "evaluate_composite_batch",
        lambda *_a, **_k: eval_calls.append(1),
    )

    out = process_joint_tuplet_bayesian(
        "O",
        "water",
        make_substrate(slab),
        calculator=None,
        reference_energies=ReferenceEnergies(
            slab_energy=-100.0, molecule_energies={"water": -14.0}
        ),
        config=config,
    )
    assert eval_calls == []
    assert isinstance(out.failure_summary, BOPlacementFailure)
    assert out.bo_memory is not None
    assert len(out.bo_memory.observed_y) == 2
    assert out.bo_memory.observed_is_penalty == [True, True]
