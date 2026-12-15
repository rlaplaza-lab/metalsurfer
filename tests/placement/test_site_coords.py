"""Periodic coordinate utilities for site cataloguing."""

import numpy as np
import pytest
from scipy.spatial import KDTree

from metalsurfer.placement.site_classify import _build_site_records
from metalsurfer.placement.site_coords import (
    _deduplicate_points,
    mic_nn_distances,
    mic_support_positions,
    project_anchor_to_support_plane,
    project_supported_anchor,
    project_vertices_to_support_plane,
)
from metalsurfer.placement.site_plugins.wall_near import wall_near_batch_to_plugin
from metalsurfer.placement.site_wall_near_common import (
    AdaptiveGridResult,
    AdaptiveGridSpacing,
)


def test_deduplicate_points_returns_expected_keep_mask():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.01, 0.0],
            [1.0, 1.0, 1.0],
            [1.01, 1.0, 1.0],
        ]
    )
    keep = _deduplicate_points(points, tolerance=0.03)
    assert keep.dtype == bool
    assert keep.shape == (4,)
    assert int(np.sum(keep)) == 2
    kept_points = points[keep]
    assert len(kept_points) == 2


def test_deduplicate_points_is_order_independent():
    """Union-find dedup should pick the same representative regardless of input order."""
    points_a = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
        ]
    )
    points_b = points_a[[0, 2, 1]]
    keep_a = _deduplicate_points(points_a, tolerance=0.05)
    keep_b = _deduplicate_points(points_b, tolerance=0.05)
    assert int(np.sum(keep_a)) == 2
    assert int(np.sum(keep_b)) == 2
    kept_a = np.sort(points_a[keep_a], axis=0)
    kept_b = np.sort(points_b[keep_b], axis=0)
    np.testing.assert_allclose(kept_a, kept_b, atol=1e-10)


def _porous_wall_boundary_fixture():
    cell = np.diag([10.0, 10.0, 10.0])
    pbc = np.array([True, True, True], dtype=bool)
    positions = np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]], dtype=float)
    normal = np.array([1.0, 0.0, 0.0], dtype=float)
    vert = np.array([0.0, 5.5, 5.0], dtype=float)
    support = (0, 1)
    anchor = project_anchor_to_support_plane(
        vert,
        normal,
        mic_support_positions(vert, positions, support, cell=cell, pbc=pbc),
    )
    return cell, pbc, positions, normal, support, anchor


def test_project_vertices_to_support_plane_uses_mic_on_porous_wall():
    """Primary-cell supports must not yank a face site across the cell."""
    cell, pbc, positions, normal, support, anchor = _porous_wall_boundary_fixture()
    verts = anchor.reshape(1, 3)
    norms = normal.reshape(1, 3)
    primary = project_vertices_to_support_plane(verts, norms, [support], positions)[0]
    mic = project_vertices_to_support_plane(
        verts, norms, [support], positions, cell=cell, pbc=pbc
    )[0]
    assert float(np.linalg.norm(primary - anchor)) == pytest.approx(9.0, abs=1e-9)
    np.testing.assert_allclose(mic, anchor, atol=1e-9)


def test_project_supported_anchor_is_mic_stable():
    cell = np.diag([8.0, 8.0, 8.0])
    pbc = np.array([True, True, True], dtype=bool)
    positions = np.array(
        [[0.4, 4.0, 4.0], [7.6, 4.2, 4.0], [0.5, 3.5, 4.5]], dtype=float
    )
    normal = np.array([1.0, 0.2, 0.1], dtype=float)
    normal /= np.linalg.norm(normal)
    support = (0, 1, 2)
    xyz = np.array([3.0, 4.0, 4.0], dtype=float)
    stable = project_supported_anchor(
        xyz, normal, positions, support, cell=cell, pbc=pbc
    )
    supp = mic_support_positions(stable, positions, support, cell=cell, pbc=pbc)
    assert float(np.dot(stable, normal)) == pytest.approx(
        float(np.max(supp @ normal)), abs=1e-9
    )


def test_wall_near_and_classify_keep_mic_anchor_on_porous_wall():
    """Plugin pack + classify stay on a MIC support, not the far primary image."""
    cell, pbc, positions, normal, support, anchor = _porous_wall_boundary_fixture()
    result = AdaptiveGridResult(
        vertices=np.array([anchor], dtype=float),
        nn_dists=np.array([0.5], dtype=float),
        clearances=np.array([0.5], dtype=float),
        atom_indices=[support],
        normals=np.array([normal], dtype=float),
        spacing=AdaptiveGridSpacing(1.0, 1.0, 0.5, 0, 0.5),
        accessibility_tree=KDTree(positions),
    )
    batch = wall_near_batch_to_plugin(
        result, positions=positions, cell=cell, pbc=pbc, source_hint="adaptive_grid"
    )
    np.testing.assert_allclose(batch.vertices[0], anchor, atol=1e-9)
    sites = _build_site_records(
        batch.vertices,
        positions,
        ["C", "C"],
        KDTree(positions),
        "porous",
        pore_threshold=2.0,
        cell=cell,
        pbc=pbc,
        source_hints=list(batch.source_hints),
        atom_indices=list(batch.atom_indices),
        normals=batch.normals,
        clearances=batch.clearances,
        probe_radius=0.5,
    )
    assert len(sites) == 1
    xyz = np.asarray(sites[0].xyz, dtype=float)
    # Bridge snaps to the MIC bond midpoint (x≈0), not a primary-image yank to 9.5.
    assert abs(float(xyz[0])) == pytest.approx(0.0, abs=1e-6)
    assert abs(float(xyz[0]) - 9.5) > 1.0
    assert str(sites[0].site_type) == "bridge"


def test_mic_nn_distances_matches_find_mic_across_small_and_large_n():
    """mic_nn_distances handles n=1 periodic, direct MIC (n<=128), and KDTree (n>128)."""
    from ase.geometry import find_mic

    pbc = np.array([True, True, False], dtype=bool)
    cell_1x1 = np.array([[2.77, 0.0, 0.0], [1.385, 2.39889, 0.0], [0.0, 0.0, 20.0]])
    nn_1 = mic_nn_distances(np.array([[0.0, 0.0, 5.0]]), cell_1x1, pbc)
    assert nn_1 == pytest.approx([2.77], abs=1e-5)

    rng = np.random.default_rng(7)
    cell_large = np.diag([6.0, 18.0, 25.0])
    pts_large = rng.uniform([0.0, 0.0, 4.0], [6.0, 18.0, 8.0], size=(140, 3))
    got_large = mic_nn_distances(pts_large, cell_large, pbc)
    expected_large = []
    for i in range(len(pts_large)):
        _, d = find_mic(pts_large - pts_large[i], cell_large, pbc=pbc)
        d = np.asarray(d, dtype=float)
        d[i] = np.inf
        expected_large.append(float(np.min(d)))
    np.testing.assert_allclose(got_large, expected_large, rtol=0.0, atol=1e-9)
