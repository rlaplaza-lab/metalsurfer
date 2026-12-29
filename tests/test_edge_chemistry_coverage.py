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
    assert hits == 5
    catalog = snapshot["catalog"]
    assert isinstance(catalog, dict)
    explored = {int(pose["descriptor"]["site_index"]) for pose in placements}
    assert len(explored & set(catalog["positive_sites"])) == 51
    assert len(explored & set(catalog["open_atops"])) == 18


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
def test_pyridone_trimer_budget_assembles_hbond_packs() -> None:
    """Trimer configs include packs with NH···O contacts."""
    edges = _screened_hbond_edges(load_snapshot("pyridone_trimer"))
    assert edges.count(1) == 7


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


def _snapshot_structural_summary(snapshot: dict[str, object]) -> dict[str, object]:
    """Extract dependency-version-invariant structural summary of a snapshot.

    Upstream RDKit conformer coordinates and SciPy L-BFGS-B clash-descent
    trajectories can differ slightly (>1e-5 A) across supported dependency
    releases (e.g. SciPy 1.15 Fortran vs 1.16+ C L-BFGS-B, RDKit 2025 vs 2026),
    which can also shift a borderline step-2 site count by +-1. Comparing
    schema, slab geometry, catalog site-types, placement counts, and covered
    site-type sets catches genuine staleness without coupling to a single
    upstream solver build.
    """
    placements = _placements(snapshot)
    catalog = snapshot.get("catalog")
    slab = snapshot["slab"]
    assert isinstance(slab, dict)
    summary: dict[str, object] = {
        "schema_version": snapshot.get("schema_version"),
        "slab_symbols": slab["symbols"],
        "slab_pbc": slab["pbc"],
        "slab_cell": slab["cell"],
        "n_placements": len(placements),
        "placement_symbols": [p["symbols"] for p in placements],
        "site_types": sorted({str(p["descriptor"]["site_type"]) for p in placements}),
        "has_anchor": snapshot.get("anchor") is not None,
    }
    if isinstance(catalog, dict):
        summary["catalog_site_types"] = list(catalog.get("site_types", []))
        summary["has_positive_sites"] = bool(catalog.get("positive_sites"))
        summary["has_open_atops"] = bool(catalog.get("open_atops"))
    return summary


def _verify_regenerated_edge_physics() -> None:
    """Verify every physical edge-chemistry invariant on freshly written snapshots."""
    pme3_100 = load_snapshot("pme3_au4_100")
    au_pos = np.asarray(frame_atoms(pme3_100["slab"]).get_positions(), dtype=float)
    pme3_hits = sum(
        p_nearer_au_than_carbons(pose_atoms(pme3_100, pose), au_pos)
        for pose in _placements(pme3_100)
    )
    assert pme3_hits >= 95, f"pme3_au4_100 P-nearer-Au hits dropped to {pme3_hits}"

    pme3_8 = load_snapshot("pme3_au4_8")
    pme3_8_types = {str(p["descriptor"]["site_type"]) for p in _placements(pme3_8)}
    assert {"atop", "bridge", "hollow"} <= pme3_8_types

    pyr_100 = load_snapshot("pyridone_step2_100")
    pyr_anchor = frame_atoms(pyr_100["anchor"])
    pyr_cell = np.asarray(pyr_anchor.get_cell(), dtype=float)
    pyr_hits = sum(
        has_hbond_contact(pyr_anchor, pose_atoms(pyr_100, pose), cell=pyr_cell)
        for pose in _placements(pyr_100)
    )
    assert pyr_hits >= 1, "pyridone_step2_100 produced no NH...O H-bond contacts"

    pair_edges = _screened_hbond_edges(load_snapshot("pyridone_pair"))
    assert sum(e >= 1 for e in pair_edges) >= 1, "pyridone_pair has no H-bond pack"

    trimer_edges = _screened_hbond_edges(load_snapshot("pyridone_trimer"))
    assert sum(e >= 1 for e in trimer_edges) >= 1, "pyridone_trimer has no H-bond pack"

    oleic_100 = load_snapshot("oleic_100")
    oleic_slab = frame_atoms(oleic_100["slab"])
    oleic_hits = sum(
        carboxyl_down(
            pose_atoms(oleic_100, pose),
            np.asarray(oleic_slab.get_positions(), dtype=float),
            np.asarray(oleic_slab.get_cell(), dtype=float),
        )
        for pose in _placements(oleic_100)
    )
    assert oleic_hits >= 80, f"oleic_100 carboxyl-down hits dropped to {oleic_hits}"

    for short_name in ("pyridone_step2_16", "pyridone_pool_16", "oleic_step2_16"):
        snap = load_snapshot(short_name)
        assert _placements(snap), f"{short_name} regenerated with zero placements"
    assert 0.5 in {
        round(float(p["descriptor"]["z_fraction"]), 6)
        for p in _placements(load_snapshot("pyridone_pool_16"))
    }


@pytest.mark.slow
def test_committed_edge_snapshots_match_current_code(tmp_path, monkeypatch) -> None:
    """Regenerate every edge snapshot and verify structural & physical parity."""
    import json
    from pathlib import Path

    import tests.edge_placement_snapshots as snapshots
    from tests.edge_placement_write import write_all

    committed = sorted(Path(snapshots.SNAPSHOT_DIR).glob("*.json"))
    assert committed
    committed_summaries = {
        path.name: _snapshot_structural_summary(
            json.loads(path.read_text(encoding="utf-8"))
        )
        for path in committed
    }
    monkeypatch.setattr(snapshots, "SNAPSHOT_DIR", tmp_path)
    write_all()
    regenerated = {path.name for path in tmp_path.glob("*.json")}
    assert regenerated == {path.name for path in committed}

    stale: list[str] = []
    for path in committed:
        expected = committed_summaries[path.name]
        actual = _snapshot_structural_summary(
            json.loads((tmp_path / path.name).read_text(encoding="utf-8"))
        )
        # Compare slab_cell with float tolerance and all discrete metadata exactly.
        cell_ok = bool(
            np.allclose(
                np.asarray(expected["slab_cell"], dtype=float),
                np.asarray(actual["slab_cell"], dtype=float),
                atol=1e-5,
                rtol=0.0,
            )
        )
        exp_meta = {k: v for k, v in expected.items() if k != "slab_cell"}
        act_meta = {k: v for k, v in actual.items() if k != "slab_cell"}
        if not cell_ok or exp_meta != act_meta:
            diff_keys = [
                k for k in sorted(exp_meta) if exp_meta.get(k) != act_meta.get(k)
            ]
            if not cell_ok:
                diff_keys.append("slab_cell")
            stale.append(f"{path.name} ({', '.join(diff_keys)})")
    assert not stale, f"Regenerate edge snapshots; stale fixtures: {stale}"
    _verify_regenerated_edge_physics()


def test_edge_pme3_au4_live_quick_placement_smoke() -> None:
    """Fast quick-suite smoke exercising live placement on PMe3/Au4 (not just static JSON)."""
    from metalsurfer.config import AdsorptionConfig
    from metalsurfer.conformers import create_conformers_from_smiles
    from metalsurfer.placement import (
        enumerate_placement_specs,
        generate_placement_from_spec,
    )

    snapshot = load_snapshot("pme3_au4_100")
    au4 = frame_atoms(snapshot["slab"])
    cfg = AdsorptionConfig(seed=0, num_conformers=1, num_placements=4)
    res = create_conformers_from_smiles("CP(C)C", config=cfg)
    assert res is not None
    confs, _ = res
    specs = enumerate_placement_specs(
        confs, au4, cfg, "CP(C)C", n_desired=4, material_type="nanoparticle"
    )
    assert specs
    placed = [
        p
        for s in specs
        if (
            p := generate_placement_from_spec(
                s, confs, au4, cfg, material_type="nanoparticle"
            )
        )
        is not None
    ]
    assert placed
    au_pos = np.asarray(au4.get_positions(), dtype=float)
    assert any(p_nearer_au_than_carbons(atoms, au_pos) for atoms, _ in placed)
