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


def test_directional_mic_half_span_wigner_seitz_hex_shear_and_tilted_slab():
    """Exact Wigner-Seitz half-span on 60° hex, unimodular shear, and tilted 2D slab."""
    from metalsurfer.placement.site_coords import _directional_mic_half_span

    a = 10.0
    hex_cell = np.array(
        [[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, 12.0]]
    )
    u_ab = hex_cell[0] + hex_cell[1]
    u_ab /= np.linalg.norm(u_ab)
    span_hex = float(_directional_mic_half_span(u_ab, hex_cell, [True, True, True])[0])
    assert span_hex == pytest.approx(a / np.sqrt(3.0), abs=1e-9)

    # Basis invariance under unimodular shear b' = b + 2a.
    sheared = hex_cell.copy()
    sheared[1] = sheared[1] + 2.0 * sheared[0]
    span_shear = float(_directional_mic_half_span(u_ab, sheared, [True, True, True])[0])
    assert span_shear == pytest.approx(span_hex, abs=1e-9)

    # 2D slab with tilted non-periodic c returns inf along z.
    tilted_slab = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [5.0, 0.0, 15.0]])
    span_z = float(
        _directional_mic_half_span(
            np.array([0.0, 0.0, 1.0]), tilted_slab, [True, True, False]
        )[0]
    )
    assert np.isinf(span_z)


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

    from metalsurfer.placement.site_coords import (
        batch_clearances,
        deduplicate_points_hemisphere_aware,
    )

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
    from metalsurfer.placement.site_coords import (
        median_nn_or_fallback,
        mic_nn_distances,
    )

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
    from metalsurfer.placement.site_coords import mic_nn_distances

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
