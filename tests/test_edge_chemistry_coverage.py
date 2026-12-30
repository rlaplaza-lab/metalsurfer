"""Edge motifs, read from materialized placement snapshots.

Regenerate the snapshots from the repository root with
``PYTHONPATH=. python tests/edge_placement_snapshots.py``.
These tests do not build conformers or place molecules. Pair and trimer
checks assemble the joint configs that budget would screen.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import _min_covalent_ratio_from_arrays, _pbc_for_cell
from metalsurfer.models import ScreeningResult
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.placement.geometry import occupied_neighbor_counts
from metalsurfer.placement.occupancy import lateral_contact_shell
from metalsurfer.workflow.composite import assemble_quota_joint_configs
from tests.edge_chemistry_helpers import (
    _OLEIC_FORMULA,
    _PME3_FORMULA,
    _PYRIDONE_FORMULA,
    assert_intact,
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


def _catalog_positions(snapshot: dict[str, Any]) -> dict[int, np.ndarray]:
    raw = snapshot["catalog_positions"]
    assert isinstance(raw, list)
    return {index: np.asarray(xyz, dtype=float) for index, xyz in enumerate(raw)}


def _joint_groups(snapshot: dict[str, Any]) -> list[list[ScreeningResult]]:
    """Groups ``assemble_quota_joint_configs`` would hand to relaxation."""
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
    groups = assemble_quota_joint_configs(
        {"_single": poses},
        quotas={"_single": n_per},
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
    pbc = _pbc_for_cell("slab", cell)
    for index, left in enumerate(mols):
        left_r = tabulated_radii(left.get_chemical_symbols(), kind="covalent")
        for right in mols[index + 1 :]:
            right_r = tabulated_radii(right.get_chemical_symbols(), kind="covalent")
            ratio = _min_covalent_ratio_from_arrays(
                left.get_positions(),
                left_r,
                right.get_positions(),
                right_r,
                cell=cell,
                pbc=pbc,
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


def _screened_hbond_edges(snapshot: dict[str, Any]) -> list[int]:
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


def _assert_neighbor_sites(
    snapshot: dict[str, Any], *, min_positive: int = 1, min_open: int = 1
) -> None:
    catalog = snapshot["catalog"]
    assert isinstance(catalog, dict)
    explored = {int(pose["descriptor"]["site_index"]) for pose in _placements(snapshot)}
    assert len(explored & set(catalog["positive_sites"])) >= min_positive
    assert len(explored & set(catalog["open_atops"])) >= min_open


def _assert_pme3_au4_100() -> None:
    snapshot = load_snapshot("pme3_au4_100")
    au_pos = np.asarray(frame_atoms(snapshot["slab"]).get_positions(), dtype=float)
    hits = sum(
        p_nearer_au_than_carbons(pose_atoms(snapshot, pose), au_pos)
        for pose in _placements(snapshot)
    )
    assert hits >= 90, f"pme3_au4_100 P-nearer-Au hits dropped to {hits}"


def _assert_pme3_au4_8() -> None:
    snapshot = load_snapshot("pme3_au4_8")
    slab = frame_atoms(snapshot["slab"])
    config = edge_adsorption_config()
    poses = _placements(snapshot)
    assert {"atop", "bridge", "hollow"} <= {
        str(pose["descriptor"]["site_type"]) for pose in poses
    }
    au_pos = np.asarray(slab.get_positions(), dtype=float)
    assert sum(
        p_nearer_au_than_carbons(pose_atoms(snapshot, p), au_pos) for p in poses
    ) == len(poses)
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _PME3_FORMULA, config)


def _assert_pyridone_step2_100() -> None:
    snapshot = load_snapshot("pyridone_step2_100")
    anchor = frame_atoms(snapshot["anchor"])
    cell = np.asarray(anchor.get_cell(), dtype=float)
    hits = sum(
        has_hbond_contact(anchor, pose_atoms(snapshot, pose), cell=cell)
        for pose in _placements(snapshot)
    )
    assert hits >= 1, "pyridone_step2_100 produced no NH...O H-bond contacts"
    _assert_neighbor_sites(snapshot, min_positive=20, min_open=5)


def _assert_pyridone_step2_16() -> None:
    snapshot = load_snapshot("pyridone_step2_16")
    config = edge_adsorption_config()
    poses = _placements(snapshot)
    assert poses
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _PYRIDONE_FORMULA, config)
    _assert_neighbor_sites(snapshot, min_positive=5, min_open=1)


def _assert_pyridone_pool_16() -> None:
    snapshot = load_snapshot("pyridone_pool_16")
    config = edge_adsorption_config()
    poses = _placements(snapshot)
    assert poses
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _PYRIDONE_FORMULA, config)
    assert 0.5 in {round(float(p["descriptor"]["z_fraction"]), 6) for p in poses}


def _assert_pyridone_joint(name: str) -> None:
    edges = _screened_hbond_edges(load_snapshot(name))
    assert sum(e >= 1 for e in edges) >= 1, f"{name} produced no H-bond packs"


def _assert_oleic_100() -> None:
    snapshot = load_snapshot("oleic_100")
    slab = frame_atoms(snapshot["slab"])
    slab_pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    hits = sum(
        carboxyl_down(pose_atoms(snapshot, pose), slab_pos, cell)
        for pose in _placements(snapshot)
    )
    assert hits >= 60, f"oleic_100 carboxyl-down hits dropped to {hits}"


def _assert_oleic_step2_16(*, check_carboxyl_neighbor: bool = True) -> None:
    snapshot = load_snapshot("oleic_step2_16")
    config = edge_adsorption_config()
    slab = frame_atoms(snapshot["slab"])
    slab_pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    catalog = snapshot["catalog"]
    assert isinstance(catalog, dict)
    positive = {int(site) for site in catalog["positive_sites"]}
    poses = _placements(snapshot)
    assert poses
    if check_carboxyl_neighbor:
        hits = sum(
            carboxyl_down(pose_atoms(snapshot, pose), slab_pos, cell)
            and int(pose["descriptor"]["site_index"]) in positive
            for pose in poses
        )
        assert hits >= 1
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _OLEIC_FORMULA, config)
    _assert_neighbor_sites(snapshot, min_positive=1, min_open=1)


def test_pme3_au4_first_placements_point_phosphorus_at_gold() -> None:
    """Among the stored Au4 placements, most put P nearer Au than C."""
    _assert_pme3_au4_100()


def test_pme3_au4_short_draw_keeps_every_site_type() -> None:
    """Eight Au4 placements cover atop, bridge, and hollow, with P toward gold."""
    _assert_pme3_au4_8()


def test_pyridone_sequential_first_placements_can_hbond() -> None:
    """Stored step-2 pyridone poses include an NH···O contact and neighbor sites."""
    _assert_pyridone_step2_100()


def test_pyridone_step2_short_draw_explores_a_neighbor_site() -> None:
    """Sixteen covered pyridone poses stay intact and sample neighbor/open sites."""
    _assert_pyridone_step2_16()


def test_pyridone_pool_short_draw_reaches_contact_height() -> None:
    """Sixteen bare pyridone poses stay intact and include the contact height."""
    _assert_pyridone_pool_16()


@pytest.mark.slow
def test_pyridone_pair_budget_assembles_an_hbond() -> None:
    """Pair configs from the full-lattice pool include NH···O contacts."""
    _assert_pyridone_joint("pyridone_pair")


@pytest.mark.slow
def test_pyridone_trimer_budget_assembles_hbond_packs() -> None:
    """Trimer configs include packs with NH···O contacts."""
    _assert_pyridone_joint("pyridone_trimer")


def test_oleic_first_placements_point_carboxyl_down() -> None:
    """Stored oleic placements predominantly point a carboxyl oxygen at the metal."""
    _assert_oleic_100()


def test_oleic_step2_short_draw_has_a_carboxyl_down_neighbor() -> None:
    """Covered oleic poses stay intact and place carboxyl-down on neighbor sites."""
    _assert_oleic_step2_16()


def _slab_geometry_signature(slab: dict[str, Any]) -> dict[str, Any]:
    """Return a tiling-invariant geometric signature for periodic 2D slabs.

    ``cu111_for`` resizes periodic 2D slabs to the RDKit conformer span, so
    minor conformer differences on flexible chains (e.g. oleic acid across
    RDKit 2025 vs 2026) can shift the integer supercell repeat by +-1 while
    preserving composition, PBC, layer thickness/vacuum ``c``, in-plane
    aspect/angle, and surface area per atom. Non-2D substrates (nanoparticles)
    compare atom count and full cell directly.
    """
    symbols = list(slab["symbols"])
    pbc = [bool(flag) for flag in slab["pbc"]]
    cell = np.asarray(slab["cell"], dtype=float)
    base: dict[str, Any] = {
        "slab_elements": sorted(set(symbols)),
        "slab_pbc": pbc,
        "slab_nonempty": len(symbols) > 0,
    }
    if pbc == [True, True, False]:
        a_vec, b_vec, c_vec = cell[0], cell[1], cell[2]
        a_norm = float(np.linalg.norm(a_vec))
        b_norm = float(np.linalg.norm(b_vec))
        area = float(np.linalg.norm(np.cross(a_vec, b_vec)))
        base["slab_geom"] = [
            *c_vec.tolist(),
            area / max(len(symbols), 1),
            a_norm / max(b_norm, 1e-12),
            float(np.dot(a_vec, b_vec)) / max(a_norm * b_norm, 1e-12),
        ]
    else:
        base["slab_symbols"] = symbols
        base["slab_geom"] = cell.ravel().tolist()
    return base


def _snapshot_structural_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Extract dependency-version-invariant structural summary of a snapshot."""
    placements = _placements(snapshot)
    catalog = snapshot.get("catalog")
    slab = snapshot["slab"]
    assert isinstance(slab, dict)
    summary: dict[str, Any] = {
        "schema_version": snapshot.get("schema_version"),
        **_slab_geometry_signature(slab),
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


@pytest.mark.slow
def test_committed_edge_snapshots_match_current_code(tmp_path, monkeypatch) -> None:
    """Regenerate every edge snapshot and verify structural & physical parity."""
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
    assert {path.name for path in tmp_path.glob("*.json")} == {
        path.name for path in committed
    }

    stale: list[str] = []
    for path in committed:
        expected = committed_summaries[path.name]
        actual = _snapshot_structural_summary(
            json.loads((tmp_path / path.name).read_text(encoding="utf-8"))
        )
        geom_ok = bool(
            np.allclose(
                np.asarray(expected["slab_geom"], dtype=float),
                np.asarray(actual["slab_geom"], dtype=float),
                atol=1e-4,
                rtol=0.0,
            )
        )
        exp_meta = {k: v for k, v in expected.items() if k != "slab_geom"}
        act_meta = {k: v for k, v in actual.items() if k != "slab_geom"}
        if not geom_ok or exp_meta != act_meta:
            diff_keys = [
                k for k in sorted(exp_meta) if exp_meta.get(k) != act_meta.get(k)
            ]
            if not geom_ok:
                diff_keys.append("slab_geom")
            stale.append(f"{path.name} ({', '.join(diff_keys)})")
    assert not stale, f"Regenerate edge snapshots; stale fixtures: {stale}"

    _assert_pme3_au4_100()
    _assert_pme3_au4_8()
    _assert_pyridone_step2_100()
    _assert_pyridone_step2_16()
    _assert_pyridone_pool_16()
    _assert_pyridone_joint("pyridone_pair")
    _assert_pyridone_joint("pyridone_trimer")
    _assert_oleic_100()
    _assert_oleic_step2_16(check_carboxyl_neighbor=False)


def test_edge_pme3_au4_live_quick_placement_smoke() -> None:
    """Fast quick-suite smoke exercising live placement on PMe3/Au4."""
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
