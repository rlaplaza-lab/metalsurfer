"""Short-budget edge placements, read from materialized snapshots.

These checks replace the saturation smokes. They do not relax or call a
calculator. Regenerate from the repository root with
``PYTHONPATH=. python tests/edge_placement_snapshots.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.edge_chemistry_helpers import (
    _OLEIC_FORMULA,
    _PME3_FORMULA,
    _PYRIDONE_FORMULA,
    assert_intact,
    carboxyl_down,
    edge_adsorption_config,
    p_nearer_au_than_carbons,
)
from tests.edge_placement_snapshots import frame_atoms, load_snapshot, pose_atoms

pytestmark = pytest.mark.integration


def _placements(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    placements = snapshot["placements"]
    assert isinstance(placements, list)
    return placements


def _assert_neighbor_snapshot(
    snapshot: dict[str, Any], *, n_positive: int, n_open: int
) -> None:
    catalog = snapshot["catalog"]
    assert isinstance(catalog, dict)
    explored = {int(pose["descriptor"]["site_index"]) for pose in _placements(snapshot)}
    assert len(explored & set(catalog["positive_sites"])) == n_positive
    assert len(explored & set(catalog["open_atops"])) == n_open


def test_pme3_au4_short_draw_keeps_every_site_type() -> None:
    """Eight Au4 placements cover atop, bridge, and hollow, with P toward gold."""
    snapshot = load_snapshot("pme3_au4_8")
    slab = frame_atoms(snapshot["slab"])
    config = edge_adsorption_config()
    poses = _placements(snapshot)
    explored_types = {str(pose["descriptor"]["site_type"]) for pose in poses}
    assert {"atop", "bridge", "hollow"} <= explored_types
    au_pos = np.asarray(slab.get_positions(), dtype=float)
    hits = sum(
        p_nearer_au_than_carbons(pose_atoms(snapshot, pose), au_pos) for pose in poses
    )
    assert hits == 7
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _PME3_FORMULA, config)


def test_pyridone_step2_short_draw_explores_a_neighbor_site() -> None:
    """Sixteen covered pyridone poses include a neighbor count and an open atop.

    The NH···O geometry is checked on the 100-placement snapshot.
    """
    snapshot = load_snapshot("pyridone_step2_16")
    config = edge_adsorption_config()
    poses = _placements(snapshot)
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _PYRIDONE_FORMULA, config)
    _assert_neighbor_snapshot(snapshot, n_positive=8, n_open=5)


def test_pyridone_pool_short_draw_reaches_contact_height() -> None:
    """Sixteen bare pyridone poses stay intact and include the contact height.

    The packed NH···O dimer is the pair-budget assembly check.
    """
    snapshot = load_snapshot("pyridone_pool_16")
    config = edge_adsorption_config()
    poses = _placements(snapshot)
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _PYRIDONE_FORMULA, config)
    assert 0.5 in {round(float(pose["descriptor"]["z_fraction"]), 6) for pose in poses}


def test_oleic_step2_short_draw_has_a_carboxyl_down_neighbor() -> None:
    """One of the sixteen covered oleic poses points the carboxyl at a neighbor site."""
    snapshot = load_snapshot("oleic_step2_16")
    config = edge_adsorption_config()
    slab = frame_atoms(snapshot["slab"])
    slab_pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    catalog = snapshot["catalog"]
    assert isinstance(catalog, dict)
    positive = {int(site) for site in catalog["positive_sites"]}
    poses = _placements(snapshot)
    hits = sum(
        carboxyl_down(pose_atoms(snapshot, pose), slab_pos, cell)
        and int(pose["descriptor"]["site_index"]) in positive
        for pose in poses
    )
    assert hits == 10
    for pose in poses:
        assert_intact(pose_atoms(snapshot, pose), _OLEIC_FORMULA, config)
    _assert_neighbor_snapshot(snapshot, n_positive=6, n_open=4)
