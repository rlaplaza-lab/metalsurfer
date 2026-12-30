"""Periodic coordinate utilities for site cataloguing."""

import numpy as np
import pytest
from scipy.spatial import KDTree

from metalsurfer.placement.site_classify import build_site_records
from metalsurfer.placement.site_coords import (
    _deduplicate_points,
    _pbc_merge_pair_set,
    _pbc_pair_min_distances,
    _periodic_image_offsets,
    clearance_monotonic_mask,
    deduplicate_points_hemisphere_aware,
    mic_nn_distances,
    mic_support_positions,
    periodic_accessibility_tree,
    periodic_accessibility_tree_with_shifts,
    project_anchor_to_support_plane,
    project_supported_anchor_with_supports,
    ray_exposure_mask,
    shadowed_by_higher_mask,
    top_layer_mask_by_normal,
)
from metalsurfer.placement.site_types import SiteCandidateBatch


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
    stable, supp = project_supported_anchor_with_supports(
        xyz, normal, positions, support, cell=cell, pbc=pbc
    )
    assert float(np.dot(stable, normal)) == pytest.approx(
        float(np.max(supp @ normal)), abs=1e-9
    )


def test_wall_near_and_classify_keep_mic_anchor_on_porous_wall():
    """Plugin pack + classify stay on a MIC support, not the far primary image."""
    cell, pbc, positions, normal, support, anchor = _porous_wall_boundary_fixture()
    batch = SiteCandidateBatch(
        vertices=np.array([anchor], dtype=float),
        source_hints=["rolling_probe"],
        clearances=np.array([0.5], dtype=float),
        atom_indices=[support],
        normals=np.array([normal], dtype=float),
        accessibility_tree=KDTree(positions),
    )
    np.testing.assert_allclose(batch.vertices[0], anchor, atol=1e-9)
    sites = build_site_records(
        batch.vertices,
        positions,
        ["C", "C"],
        KDTree(positions),
        "porous",
        cell=cell,
        pbc=pbc,
        source_hints=list(batch.source_hints),
        atom_indices=list(batch.atom_indices),
        normals=batch.normals,
        clearances=batch.clearances,
    )
    assert len(sites) == 1
    xyz = np.asarray(sites[0].xyz, dtype=float)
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


def test_top_layer_mask_terrace_gap_measured_from_primary_bottom():
    """Terrace expansion stays reachable on rough bands but caps total bulk depth."""
    cell = np.diag([10.0, 10.0, 20.0])
    # Primary band spans z=5.4..4.4 (tol=1.2); step terrace at z=3.8 is 0.6 below
    # primary bottom (<= 1.0) and bulk at z=2.5 (depth 2.9 > tol+1.0=2.2) is excluded.
    positions = np.array(
        [
            [0.0, 0.0, 5.4],
            [2.5, 0.0, 4.4],
            [5.0, 0.0, 3.8],
            [7.5, 0.0, 2.5],
            [0.0, 0.0, 1.5],
        ],
        dtype=float,
    )
    mask = top_layer_mask_by_normal(positions, cell, 1.2)
    assert mask.tolist() == [True, True, True, False, False]


def test_slab_vacuum_face_sign_handles_planar_adsorbate_and_inverted_slab():
    """Large planar adsorbates do not drop bulk layers; genuinely inverted slabs return -1."""
    from metalsurfer._geom_pbc import slab_vacuum_face_sign

    # 2x2x3 slab (4 atoms/layer at z=0, 2.3, 4.6) + 12-atom planar benzene at z=9.5, c=14.
    cell = np.diag([5.0, 5.0, 14.0])
    bulk_pts = np.array(
        [[x, y, z] for z in (0.0, 2.3, 4.6) for x in (0.0, 2.5) for y in (0.0, 2.5)]
    )
    ring_angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    benzene = np.column_stack(
        [
            2.5 + 1.4 * np.cos(ring_angles),
            2.5 + 1.4 * np.sin(ring_angles),
            np.full(12, 9.5),
        ]
    )
    assert slab_vacuum_face_sign(np.vstack([bulk_pts, benzene]), cell) == 1.0

    # Genuinely inverted slab with vac_minus=14 A, vac_plus=8 A (< 2x ratio) -> -1.0.
    inv_cell = np.diag([6.0, 6.0, 26.6])
    inv_pts = bulk_pts + np.array([0.0, 0.0, 14.0])
    assert slab_vacuum_face_sign(inv_pts, inv_cell) == -1.0


def test_pbc_pair_helpers_and_tree_shifts_match_periodic_geometry():
    cell = np.diag([5.0, 5.0, 5.0])
    pbc = np.array([True, True, True], dtype=bool)
    pts = np.array([[0.1, 0.1, 0.1], [4.9, 0.1, 0.1], [2.5, 2.5, 2.5]], dtype=float)
    offsets = _periodic_image_offsets(cell, pbc, 0.5)
    pair_d = _pbc_pair_min_distances(pts, 0.5, image_offsets=offsets)
    pair_s = _pbc_merge_pair_set(pts, 0.5, image_offsets=offsets)
    assert pair_s == {(0, 1)}
    assert pair_d[(0, 1)] == pytest.approx(0.2, abs=1e-9)

    tree, shifts = periodic_accessibility_tree_with_shifts(pts, cell, pbc, 1.0)
    data = np.asarray(tree.data, dtype=float)
    assert len(data) == len(pts) * len(shifts)
    for idx in (0, len(pts) + 1, len(data) - 1):
        expected = pts[idx % len(pts)] + shifts[idx // len(pts)] @ cell
        np.testing.assert_allclose(data[idx], expected, atol=1e-12)


def test_batch_clearances_exact_and_hemisphere_dedup_nontransitive():
    from metalsurfer.placement.site_coords import batch_clearances

    # Many tiny-radius atoms closer than one large-radius atom: exact fallback finds big atom.
    tiny_pts = np.column_stack([np.linspace(0.0, 0.2, 20), np.zeros(20), np.zeros(20)])
    all_pts = np.vstack([tiny_pts, np.array([[1.0, 0.0, 0.0]])])
    radii = np.concatenate([np.full(20, 0.1), np.array([2.0])])
    q = np.array([[0.0, 0.0, 0.0]])
    clr = batch_clearances(q, KDTree(all_pts), radii, len(all_pts))
    assert np.isclose(
        clr[0], float(np.min(np.linalg.norm(all_pts - q, axis=1) - radii)), atol=1e-9
    )

    # Non-transitive dedup keeps representatives on both opposing hemispheres.
    pts = np.column_stack([np.linspace(0.0, 0.2, 5), np.zeros(5), np.zeros(5)])
    norms = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.7, 0.7, 0.0],
            [0.0, 1.0, 0.0],
            [-0.7, 0.7, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    keep = deduplicate_points_hemisphere_aware(
        pts,
        0.1,
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=np.array([False, False, False]),
        normals=norms,
    )
    assert bool(keep[0]) and bool(np.any(norms[keep, 0] < -0.5))


def test_periodic_dedup_wraps_multi_cell_unwrapped_duplicates():
    """Points separated by >= 2 unit cells must still merge as periodic duplicates."""
    cell = np.diag([5.0, 5.0, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    pts = np.array([[0.1, 0.1, 10.0], [10.12, 0.1, 10.0]], dtype=float)
    assert int(np.sum(_deduplicate_points(pts, 0.05, cell=cell, pbc=pbc))) == 1
    assert (
        int(
            np.sum(
                deduplicate_points_hemisphere_aware(
                    pts,
                    0.05,
                    cell=cell,
                    pbc=pbc,
                    normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                )
            )
        )
        == 1
    )


def test_mic_nn_1atom_skewed_cell_and_median_nn_zero_guard():
    """Skewed 1-atom periodic cells find exact shortest lattice vector; 0/NaN ignored."""
    from metalsurfer.placement.site_coords import median_nn_or_fallback

    skewed_cell = np.array(
        [[10.0, 0.0, 0.0], [100.0, 1.0, 0.0], [0.0, 0.0, 10.0]], dtype=float
    )
    nn = mic_nn_distances(
        np.array([[0.0, 0.0, 0.0]], dtype=float),
        skewed_cell,
        np.array([True, True, True], dtype=bool),
    )
    assert nn.shape == (1,) and float(nn[0]) == pytest.approx(1.0, abs=1e-12)

    assert median_nn_or_fallback(
        np.array([0.0, float("nan"), 2.5], dtype=float)
    ) == pytest.approx(2.5)
    assert median_nn_or_fallback(np.array([0.0, 0.0], dtype=float)) > 0.0

    # 0-D ndarray margin must not crash periodic_image_shifts.
    from metalsurfer.placement.site_coords import periodic_image_shifts

    shifts = periodic_image_shifts(
        np.diag([10.0, 10.0, 10.0]),
        np.array([True, True, False]),
        np.array(3.0),
    )
    assert shifts.ndim == 2 and shifts.shape[1] == 3 and len(shifts) == 9


# ---------------------------------------------------------------------------
# Slab vacuum-face sign & outward normal (merged from test_slab_vacuum_face)
# ---------------------------------------------------------------------------


def _inverted_pt_slab():
    from ase.build import fcc111

    slab = fcc111("Pt", size=(3, 3, 3), vacuum=12.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    c_len = float(np.linalg.norm(cell[2]))
    z_min, z_max = float(np.min(pos[:, 2])), float(np.max(pos[:, 2]))
    pos[:, 2] = pos[:, 2] - z_min + (c_len - (z_max - z_min) - 1.0)
    slab.set_positions(pos)
    return slab


def test_slab_vacuum_face_sign_aligned_vs_inverted():
    from ase.build import fcc111

    from metalsurfer._geom_pbc import slab_outward_normal, slab_vacuum_face_sign
    from metalsurfer.surface_prep._surfaces import ensure_slab_z_alignment

    aligned = fcc111("Pt", size=(3, 3, 3), vacuum=12.0, periodic=True)
    aligned.set_pbc([True, True, False])
    aligned = ensure_slab_z_alignment(aligned)
    assert (
        slab_vacuum_face_sign(
            np.asarray(aligned.get_positions(), dtype=float),
            np.asarray(aligned.get_cell(), dtype=float),
        )
        == 1.0
    )

    inv = _inverted_pt_slab()
    pos = np.asarray(inv.get_positions(), dtype=float)
    cell = np.asarray(inv.get_cell(), dtype=float)
    assert slab_vacuum_face_sign(pos, cell) == -1.0
    assert float(slab_outward_normal(pos, cell)[2]) < 0.0


def test_near_equal_vacuum_keeps_positive_ab_face():
    from ase.build import fcc111

    from metalsurfer._geom_pbc import slab_vacuum_face_sign

    slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    assert slab_vacuum_face_sign(pos, cell) == 1.0
    top = np.nonzero(top_layer_mask_by_normal(pos, cell, 0.5))[0]
    pos = pos.copy()
    pos[top[1], 2] += 0.45
    assert slab_vacuum_face_sign(pos, cell) == 1.0


def test_top_layer_mask_follows_vacuum_richer_face():
    from metalsurfer._geom_pbc import height_along_slab_normal

    slab = _inverted_pt_slab()
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    mask = top_layer_mask_by_normal(pos, cell, 0.5)
    heights = height_along_slab_normal(pos, cell)
    assert float(np.max(heights[mask])) <= float(np.min(heights[~mask])) + 1e-9


def test_all_site_plugins_explore_vacuum_richer_face_on_inverted_slab():
    from metalsurfer._geom_pbc import height_along_slab_normal, slab_outward_normal
    from metalsurfer.placement.site_enumeration import get_unified_sites

    slab = _inverted_pt_slab()
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    heights = height_along_slab_normal(pos, cell)
    h_mid = 0.5 * (float(np.min(heights)) + float(np.max(heights)))
    outward = slab_outward_normal(pos, cell)
    for plugin in ("auto", "rolling_probe", "topology"):
        sites = get_unified_sites(
            slab, site_generator=plugin, n_jobs=1, material_type="slab"
        )
        assert sites
        site_h = height_along_slab_normal(
            np.asarray([s.xyz for s in sites], dtype=float), cell
        )
        assert float(np.mean(site_h <= h_mid)) == 1.0
        dots = np.asarray(
            [float(np.dot(np.asarray(s.normal, dtype=float), outward)) for s in sites]
        )
        assert float(np.mean(dots >= -1e-6)) == 1.0


def test_mic_nn_distances_respects_min_distance_on_large_coincident_cluster():
    """n > 128 periodic branch must keep min_distance filter when coincident points exceed k."""
    cell = np.diag([20.0, 20.0, 20.0])
    pbc = np.array([True, True, False])
    # 5 coincident points at origin + 135 spaced grid points -> triggers n > 128 fallback.
    coincident = np.zeros((5, 3), dtype=float)
    xs, ys = np.meshgrid(np.linspace(2.0, 18.0, 15), np.linspace(2.0, 18.0, 9))
    grid = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    pts = np.vstack([coincident, grid])
    dists = mic_nn_distances(pts, cell, pbc, min_distance=1e-12)
    assert np.all(dists > 1e-12)
    assert dists[0] == pytest.approx(float(np.hypot(2.0, 2.0)), abs=1e-6)


def test_mic_nn_distances_non_pbc_dense_cluster_with_min_distance():
    """Non-PBC cluster > k=8 within min_distance falls back to exact finite neighbor."""
    cluster = np.column_stack([np.linspace(0.0, 0.2, 10), np.zeros(10), np.zeros(10)])
    far = np.array([[5.0, 0.0, 0.0]], dtype=float)
    pts = np.vstack([cluster, far])
    dists = mic_nn_distances(pts, min_distance=0.6)
    assert np.all(np.isfinite(dists))
    np.testing.assert_allclose(dists[:10], 5.0 - cluster[:, 0], atol=1e-9)
    assert float(dists[10]) == pytest.approx(4.8, abs=1e-9)


def test_mic_nn_distances_sheared_cell_large_clustered_with_min_distance():
    """Sheared periodic cell with n > 128 clustered points and min_distance > 0 matches exact MIC."""
    from metalsurfer._geom_pbc import minimum_image_cartesian_delta

    cell = np.array([[6.0, 0.0, 0.0], [12.0, 6.0, 0.0], [0.0, 0.0, 20.0]], dtype=float)
    pbc = np.array([True, True, False], dtype=bool)
    # 130 tightly clustered points near (0, 0, 0) + 1 partner at (3.0, 0.0, 0.0) across shear.
    cluster = np.column_stack(
        [np.linspace(0.0, 0.05, 130), np.zeros(130), np.zeros(130)]
    )
    pts = np.vstack([cluster, np.array([[3.0, 0.0, 0.0]])])
    got = mic_nn_distances(pts, cell, pbc, min_distance=0.2)
    deltas = minimum_image_cartesian_delta(pts[:, None, :] - pts[None, :, :], cell, pbc)
    dmat = np.linalg.norm(deltas, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    dmat = np.where(dmat > 0.2, dmat, np.inf)
    expected = np.min(dmat, axis=1)
    np.testing.assert_allclose(got, expected, atol=1e-9)


def test_clearance_monotonic_mask_handles_nan_and_posinf():
    """Monotonicity rejects NaN/drops and treats (+inf, +inf) steps as exposed."""
    clear = np.array(
        [
            [0.5, 0.8, 1.2],  # strictly increasing -> True
            [1.0, 1.0 - 1e-9, 1.1],  # within tolerance -> True
            [1.0, 0.7, 1.2],  # dip -> False
            [1.0, np.inf, np.inf],  # +inf plateau -> True
            [np.inf, 2.0, 3.0],  # +inf -> finite drop -> False
            [0.5, np.nan, 1.5],  # NaN -> False
        ],
        dtype=float,
    )
    mask = clearance_monotonic_mask(clear, tolerance=1e-6)
    assert mask.tolist() == [True, True, False, True, False, False]
    single = np.array([[1.0], [np.nan], [np.inf]], dtype=float)
    assert clearance_monotonic_mask(single).tolist() == [True, False, True]


def test_ray_exposure_mask_kdtree_matches_direct_with_tree_and_excludes():
    """KDTree path (n_fw > 128) matches direct periodic pairwise clearance and excludes."""
    cell = np.diag([16.0, 16.0, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    # 140 framework atoms (> 128) in a slab-like band plus an overhead blocker.
    xs, ys = np.meshgrid(np.linspace(1.0, 15.0, 10), np.linspace(1.0, 15.0, 14))
    fw = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 5.0)])
    fw[0, 2] = 7.2  # overhead blocker directly above (1.0, 1.0, 5.0)
    radii = np.full(len(fw), 1.0, dtype=float)
    radii[::5] = 1.4

    origins = np.array(
        [
            [1.0, 1.0, 5.1],  # blocked by atom 0 unless excluded
            [8.0, 8.0, 5.1],  # open upward
            [8.0, 8.0, 4.9],  # pointing down into slab
        ],
        dtype=float,
    )
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)
    excludes = np.array([[0], [-1], [-1]], dtype=int)

    # Direct reference via _MIC_NN_DIRECT_MAX_POINTS bypass (explicit pairwise).
    steps = np.arange(0, 5, dtype=float) * 0.25
    pts = origins[:, None, :] + steps[None, :, None] * normals[:, None, :]
    from metalsurfer._geom_pbc import minimum_image_cartesian_delta

    delta = minimum_image_cartesian_delta(
        pts[:, :, None, :] - fw[None, None, :, :], cell, pbc
    )
    dist = np.linalg.norm(delta, axis=-1) - radii.reshape(1, 1, -1)
    dist[0, :, 0] = np.inf
    expected = clearance_monotonic_mask(np.min(dist, axis=-1))

    tree = periodic_accessibility_tree(fw, cell, pbc, max_distance=10.0)
    got_auto = ray_exposure_mask(
        origins, normals, fw, radii, exclude_indices=excludes, cell=cell, pbc=pbc
    )
    got_prebuilt = ray_exposure_mask(
        origins,
        normals,
        fw,
        radii,
        exclude_indices=excludes,
        cell=cell,
        pbc=pbc,
        tree=tree,
        tree_margin=10.0,
    )
    np.testing.assert_array_equal(got_auto, expected)
    np.testing.assert_array_equal(got_prebuilt, expected)
    # Without excluding atom 0, origin 0 moves toward the overhead blocker -> False.
    blocked = ray_exposure_mask(
        origins[:1],
        normals[:1],
        fw,
        radii,
        cell=cell,
        pbc=pbc,
        tree=tree,
        tree_margin=10.0,
    )
    assert blocked.tolist() == [False]
    assert got_auto[0] and got_auto[1]


def test_shadowed_by_higher_mask_covers_subsurface_and_exposes_step():
    """Atoms under a higher atom within shadow radius are masked; open steps survive."""
    cell = np.diag([10.0, 10.0, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    positions = np.array(
        [
            [0.2, 5.0, 5.0],  # 0: higher atom near x=0 boundary
            [9.9, 5.0, 3.0],  # 1: shadowed across PBC (dx=0.3 <= shadow radius)
            [5.0, 5.0, 3.0],  # 2: exposed lower-terrace step (dx=4.8 > shadow radius)
            [0.2, 5.0, 6.0],  # 3: above atom 0 -> not shadowed by atom 0
        ],
        dtype=float,
    )
    mask = shadowed_by_higher_mask(
        np.array([1, 2, 3]),
        np.array([0]),
        positions,
        np.array([0.0, 0.0, 1.0]),
        median_nn=2.7,
        cell=cell,
        pbc=pbc,
    )
    assert mask.tolist() == [True, False, False]
    assert (
        shadowed_by_higher_mask(
            np.array([], dtype=int),
            np.array([0]),
            positions,
            np.array([0, 0, 1.0]),
            2.7,
        ).tolist()
        == []
    )
    assert shadowed_by_higher_mask(
        np.array([1, 2]), np.array([], dtype=int), positions, np.array([0, 0, 1.0]), 2.7
    ).tolist() == [False, False]


def test_periodic_image_shifts_warns_on_clamp_and_all_exports(caplog):
    """periodic_image_shifts logs a warning when clamped; public helpers are in __all__."""
    import logging

    import metalsurfer.placement.site_coords as site_coords_mod

    for name in (
        "project_anchor_to_support_plane",
        "project_supported_anchor_with_supports",
        "clearance_monotonic_mask",
        "ray_exposure_mask",
        "shadowed_by_higher_mask",
        "exposed_lower_band_indices",
    ):
        assert name in site_coords_mod.__all__

    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.site_coords"):
        shifts_3d = site_coords_mod.periodic_image_shifts(
            np.diag([3.0, 3.0, 3.0]), np.array([True, True, True]), margin=50.0
        )
    assert (
        len(shifts_3d) == (2 * site_coords_mod._MAX_IMAGE_SHELLS_PER_AXIS_3D + 1) ** 3
    )
    assert any("clamped" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.site_coords"):
        shifts_2d = site_coords_mod.periodic_image_shifts(
            np.diag([3.0, 3.0, 15.0]), np.array([True, True, False]), margin=80.0
        )
    assert (
        len(shifts_2d) == (2 * site_coords_mod._MAX_IMAGE_SHELLS_PER_AXIS_2D + 1) ** 2
    )
    assert any("clamped" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.site_coords"):
        offsets = site_coords_mod._basis_image_offsets(
            np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=float), margin=80.0
        )
    assert len(offsets) == (2 * site_coords_mod._MAX_IMAGE_SHELLS_PER_AXIS_2D + 1) ** 2
    assert any("_basis_image_offsets" in rec.message for rec in caplog.records)


def test_mic_nn_distances_caps_by_periodic_self_image_for_n_ge_2():
    """2-atom 1x1 periodic bilayer (a=b=2.55, dz=6.0) returns [2.55, 2.55]."""
    cell = np.diag([2.55, 2.55, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    bilayer = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 11.0]], dtype=float)
    got = mic_nn_distances(bilayer, cell, pbc)
    np.testing.assert_allclose(got, [2.55, 2.55], atol=1e-12)

    # Also verify large-n (>128) branch caps by periodic self-image distance.
    stack_z = np.linspace(0.0, 700.0, 140)
    tall_cell = np.diag([2.55, 2.55, 800.0])
    stack = np.column_stack([np.zeros(140), np.zeros(140), stack_z])
    got_large = mic_nn_distances(stack, tall_cell, pbc)
    np.testing.assert_allclose(got_large, np.full(140, 2.55), atol=1e-12)

    # exclude_self_image=True returns inter-atom MIC distance for both small and >128 branches.
    np.testing.assert_allclose(
        mic_nn_distances(bilayer, cell, pbc, exclude_self_image=True),
        [6.0, 6.0],
        atol=1e-12,
    )
    got_large_no_self = mic_nn_distances(stack, tall_cell, pbc, exclude_self_image=True)
    np.testing.assert_allclose(got_large_no_self, np.full(140, stack_z[1]), atol=1e-12)


def test_ray_exposure_mask_per_row_fallback_with_excluded():
    """Per-row fallback handles Python-sequence excluded indices without TypeError."""
    from scipy.spatial import KDTree

    from metalsurfer.placement.site_coords import ray_exposure_mask

    fw = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=float)
    radii = np.array([1.0, 1.0], dtype=float)
    origins = np.array([[0.0, 0.0, 1.5], [10.0, 0.0, 1.5]], dtype=float)
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)
    # Tight tree_margin forces fallback on both rows while exclude_indices is provided.
    mask = ray_exposure_mask(
        origins,
        normals,
        fw,
        radii,
        exclude_indices=np.array([0, 1], dtype=int),
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=np.array([True, True, False]),
        tree=KDTree(fw),
        tree_margin=0.5,
    )
    assert mask.tolist() == [True, True]


def test_tilted_slab_reduced_tree_and_sheared_dedup_mic():
    from metalsurfer.placement.site_coords import (
        deduplicate_points_hemisphere_aware,
        mic_nn_distances,
        periodic_accessibility_tree,
    )

    # Tilted non-periodic c on 2D slab: querying exact atom position must give 0 distance.
    tilted = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [3.0, 0.0, 10.0]])
    pbc2d = np.array([True, True, False])
    pts = np.array([[1.0, 1.0, 5.0]], dtype=float)
    tree = periodic_accessibility_tree(pts, tilted, pbc2d, max_distance=1.5)
    d, _ = tree.query(pts[0])
    assert float(d) == pytest.approx(0.0, abs=1e-9)

    # Sheared 2D cell: periodic duplicates across wrap boundary collapse & MIC > 128 stays finite.
    sheared = np.array([[6.0, 0.0, 0.0], [5.0, 6.0, 0.0], [0.0, 0.0, 20.0]])
    dup_pts = np.array([[0.1, 0.1, 2.0], [6.1, 0.1, 2.0]], dtype=float)
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)
    keep = deduplicate_points_hemisphere_aware(
        dup_pts, 0.2, cell=sheared, pbc=pbc2d, normals=normals
    )
    assert int(np.sum(keep)) == 1
    rng = np.random.default_rng(0)
    many = rng.uniform(0.0, 1.0, size=(140, 3)) @ sheared
    many[:, 2] = 2.0
    nn = mic_nn_distances(many, sheared, pbc2d)
    assert nn.shape == (140,) and np.all(np.isfinite(nn)) and np.all(nn >= 0.0)


def test_slab_2d_pbc_and_side_policy_validation():
    """_slab_cell_for_2d_pbc requires exactly one non-periodic axis; side_policy validated."""
    from metalsurfer.placement.site_coords import (
        _require_side_policy,
        _slab_cell_for_2d_pbc,
        _slab_side_policy_mask,
    )
    from metalsurfer.site_plugin_ids import SIDE_POLICY_OPTIONS

    cell = np.diag([6.0, 6.0, 15.0])
    for bad_pbc in (
        np.array([True, True, True]),
        np.array([True, False, False]),
        np.array([False, False, False]),
    ):
        with pytest.raises(ValueError, match="exactly one non-periodic axis"):
            _slab_cell_for_2d_pbc(cell, bad_pbc)

    for policy in SIDE_POLICY_OPTIONS:
        assert _require_side_policy(policy) == policy
    with pytest.raises(ValueError, match="Unknown side_policy"):
        _require_side_policy("bogus")

    with pytest.raises(ValueError, match="Unknown side_policy"):
        _slab_side_policy_mask(
            np.array([[0.0, 0.0, 1.0]]),
            np.array([True]),
            positions=np.array([[0.0, 0.0, 2.0]]),
            cell=cell,
            pbc=np.array([True, True, False]),
            side_policy="bogus",  # type: ignore[arg-type]
        )


def test_project_supported_anchor_warns_when_non_converged(monkeypatch, caplog):
    """Exhausting _SUPPORT_PLANE_MAX_ITERS emits a warning with final residual."""
    import logging

    import metalsurfer.placement.site_coords as site_coords_mod

    monkeypatch.setattr(site_coords_mod, "_SUPPORT_PLANE_MAX_ITERS", 1)
    positions = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    xyz = np.array([1.0, 0.5, 3.0], dtype=float)
    normal = np.array([0.0, 0.0, 1.0], dtype=float)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.site_coords"):
        anchor, supp = site_coords_mod.project_supported_anchor_with_supports(
            xyz, normal, positions, (0, 1, 2)
        )
    assert len(supp) == 3
    assert anchor[2] == pytest.approx(0.0, abs=1e-9)
    assert any("did not converge" in rec.message for rec in caplog.records)
