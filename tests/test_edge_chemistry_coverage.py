"""Edge motifs, read from materialized placement snapshots.

Regenerate the snapshots from the repository root with
``PYTHONPATH=. python tests/edge_placement_snapshots.py``.
These tests do not build conformers or place molecules. Pair and trimer
checks assemble the joint configs that budget would screen.
"""

from __future__ import annotations

import numpy as np
import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import min_interadsorbate_covalent_ratio
from metalsurfer.models import ScreeningResult
from metalsurfer.placement.geometry import occupied_neighbor_counts
from metalsurfer.placement.occupancy import lateral_contact_shell
from metalsurfer.workflow.composite import assemble_joint_config_groups
from tests.edge_chemistry_helpers import (
    carboxyl_down,
    edge_adsorption_config,
    has_hbond_contact,
    p_nearer_au_than_carbons,
)
from tests.edge_placement_snapshots import (
    frame_atoms,
    joint_pose_pool_size,
    load_snapshot,
    pose_atoms,
    screening_result,
)
from tests.edge_placement_snapshots import (
    snapshot_placements as _placements,
)


def test_pme3_au4_first_placements_point_phosphorus_at_gold() -> None:
    """Among the stored Au4 placements, some put P nearer Au than C."""
    snapshot = load_snapshot("pme3_au4_100")
    slab = frame_atoms(snapshot["slab"])
    au_pos = np.asarray(slab.get_positions(), dtype=float)
    hits = sum(
        p_nearer_au_than_carbons(pose_atoms(snapshot, pose), au_pos)
        for pose in _placements(snapshot)
    )
    assert hits == 95


def test_pyridone_sequential_first_placements_can_hbond() -> None:
    """Stored step-2 pyridone poses include an NH···O contact and a neighbor site."""
    snapshot = load_snapshot("pyridone_step2_100")
    anchor = frame_atoms(snapshot["anchor"])
    cell = np.asarray(anchor.get_cell(), dtype=float)
    placements = _placements(snapshot)
    hits = sum(
        has_hbond_contact(anchor, pose_atoms(snapshot, pose), cell=cell)
        for pose in placements
    )
    assert hits == 4
    catalog = snapshot["catalog"]
    assert isinstance(catalog, dict)
    explored = {int(pose["descriptor"]["site_index"]) for pose in placements}
    assert len(explored & set(catalog["positive_sites"])) == 55
    assert len(explored & set(catalog["open_atops"])) == 23


def _catalog_positions(snapshot: dict[str, object]) -> dict[int, np.ndarray]:
    raw = snapshot["catalog_positions"]
    assert isinstance(raw, list)
    return {index: np.asarray(xyz, dtype=float) for index, xyz in enumerate(raw)}


def _joint_groups(snapshot: dict[str, object]) -> list[list[ScreeningResult]]:
    """Groups ``assemble_joint_config_groups`` would hand to relaxation."""
    n_per = int(snapshot["n_per_config"])
    n_configs = int(snapshot["n_configs"])
    placements = _placements(snapshot)
    assert len(placements) == joint_pose_pool_size(n_per, n_configs)
    poses = [screening_result(snapshot, pose) for pose in placements]
    slab = frame_atoms(snapshot["slab"])
    config = edge_adsorption_config(
        num_conformers=4,
        num_placements=len(placements),
        saturation_molecules_per_step=n_per,
    )
    groups = assemble_joint_config_groups(
        poses,
        n_per_config=n_per,
        n_configs=n_configs,
        slab_atoms=slab,
        config=config,
        n_substrate=len(slab),
        site_positions=_catalog_positions(snapshot),
        material_type="slab",
    )
    assert len(groups) == n_configs
    return groups


def _shell_hbond_edges(
    group: list[ScreeningResult],
    cell: np.ndarray,
    inner: float,
    outer: float,
) -> int:
    mols = [pose.atoms[pose.slab_size :] for pose in group]
    hits = 0
    for index, left in enumerate(mols):
        for right in mols[index + 1 :]:
            ratio = min_interadsorbate_covalent_ratio(
                left, right, material_type="slab", cell=cell
            )
            if inner < ratio <= outer and has_hbond_contact(left, right, cell=cell):
                hits += 1
    return hits


def _later_member_counts(
    group: list[ScreeningResult],
    positions: dict[int, np.ndarray],
    cell: np.ndarray,
    pbc: list[bool],
) -> list[int]:
    sites = [int(pose.placement_descriptor.site_index) for pose in group]
    counts = occupied_neighbor_counts(positions, {sites[0]}, cell, pbc)
    return [int(counts.get(site, 0)) for site in sites[1:]]


def _screened_hbond_edges(snapshot: dict[str, object]) -> list[int]:
    """In-shell NH···O contacts in the groups this snapshot's budget screens."""
    slab = frame_atoms(snapshot["slab"])
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = [bool(flag) for flag in slab.get_pbc()]
    positions = _catalog_positions(snapshot)
    groups = _joint_groups(snapshot)
    counts = [
        count
        for group in groups
        for count in _later_member_counts(group, positions, cell, pbc)
    ]
    assert 0 in counts
    assert any(count > 0 for count in counts)
    inner, outer = lateral_contact_shell(AdsorptionConfig().connectivity_multiplier)
    return [_shell_hbond_edges(group, cell, inner, outer) for group in groups]


@pytest.mark.slow
def test_pyridone_pair_budget_assembles_an_hbond() -> None:
    """Pair configs from the full-lattice pool include NH···O contacts."""
    edges = _screened_hbond_edges(load_snapshot("pyridone_pair"))
    assert edges.count(1) == 3


@pytest.mark.slow
def test_pyridone_trimer_budget_assembles_a_connected_hbond() -> None:
    """Trimer configs include packs with NH···O contacts."""
    edges = _screened_hbond_edges(load_snapshot("pyridone_trimer"))
    assert edges.count(1) == 6


def test_oleic_first_placements_point_carboxyl_down() -> None:
    """Some stored oleic placements point a carboxyl oxygen at the metal."""
    snapshot = load_snapshot("oleic_100")
    slab = frame_atoms(snapshot["slab"])
    slab_pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    hits = sum(
        carboxyl_down(pose_atoms(snapshot, pose), slab_pos, cell)
        for pose in _placements(snapshot)
    )
    assert hits == 88


def _snapshots_equivalent(
    expected: object, actual: object, *, atol: float = 1e-5
) -> bool:
    """Compare parsed snapshot JSON: exact on metadata, ``atol`` on float arrays."""
    if type(expected) is not type(actual):
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return bool(np.isclose(float(expected), float(actual), atol=atol, rtol=0.0))
        return False
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            return False
        return all(
            _snapshots_equivalent(expected[k], actual[k], atol=atol) for k in expected
        )
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return False
        return all(
            _snapshots_equivalent(a, b, atol=atol)
            for a, b in zip(expected, actual, strict=True)
        )
    if isinstance(expected, float):
        return bool(np.isclose(expected, actual, atol=atol, rtol=0.0))
    return bool(expected == actual)


@pytest.mark.slow
def test_committed_edge_snapshots_match_current_code(tmp_path, monkeypatch) -> None:
    """Regenerate every edge snapshot and fail if any committed fixture is stale."""
    import json
    from pathlib import Path

    import tests.edge_placement_snapshots as snapshots
    from tests.edge_placement_write import write_all

    committed = sorted(Path(snapshots.SNAPSHOT_DIR).glob("*.json"))
    assert committed
    monkeypatch.setattr(snapshots, "SNAPSHOT_DIR", tmp_path)
    write_all()
    regenerated = {path.name for path in tmp_path.glob("*.json")}
    assert regenerated == {path.name for path in committed}
    stale = [
        path.name
        for path in committed
        if not _snapshots_equivalent(
            json.loads(path.read_text(encoding="utf-8")),
            json.loads((tmp_path / path.name).read_text(encoding="utf-8")),
        )
    ]
    assert not stale, f"Regenerate edge snapshots; stale fixtures: {stale}"
