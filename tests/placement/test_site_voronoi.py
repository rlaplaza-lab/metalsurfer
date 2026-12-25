"""3D periodic Voronoi free-volume voids and 2D slab topology helpers."""

import numpy as np
import pytest
from ase.build import fcc100, fcc111
from scipy.spatial import KDTree, Voronoi

import metalsurfer.placement.site_voronoi as site_voronoi_module
from metalsurfer._geom_pbc import project_to_slab_plane
from metalsurfer.placement.geometry import framework_radii_from_symbols
from metalsurfer.placement.site_coords import top_layer_mask_by_normal
from metalsurfer.placement.site_enumeration import get_unified_sites
from metalsurfer.placement.site_voronoi import generate_voronoi_void_sites

from ..conftest import make_porous_framework
from ._site_systems import make_sio_channel


def test_voronoi_void_nn_and_clearance_match_periodic_images():
    porous = make_porous_framework()
    positions = np.asarray(porous.get_positions(), dtype=float)
    cell = np.asarray(porous.get_cell(), dtype=float)
    pbc = np.asarray(porous.get_pbc(), dtype=bool)
    symbols = list(porous.get_chemical_symbols())
    radii = framework_radii_from_symbols(symbols)

    verts, nn_dists, clearances, tree, margin = generate_voronoi_void_sites(
        positions,
        cell,
        pbc,
        void_min_clearance=1.5,
        symbols=symbols,
    )
    assert len(verts) > 0
    assert tree is not None and margin > 0.0
    assert np.all(clearances >= 1.5 - 1e-9)

    shifts = [([-1, 0, 1] if pbc[d] else [0]) for d in range(3)]
    extended = np.vstack(
        [
            positions + i * cell[0] + j * cell[1] + k * cell[2]
            for i in shifts[0]
            for j in shifts[1]
            for k in shifts[2]
        ]
    )
    expected_nn, _ = KDTree(extended).query(verts, k=1)
    np.testing.assert_allclose(nn_dists, np.ravel(expected_nn), atol=1e-8)

    # Radius-subtracted clearance matches exact minimum (d_i - r_i).
    k = min(24, len(extended))
    d_k, i_k = KDTree(extended).query(verts, k=k)
    d_k = np.atleast_2d(np.asarray(d_k, dtype=float))
    i_k = np.atleast_2d(np.asarray(i_k, dtype=int))
    expected_clr = np.min(d_k - radii[i_k % len(positions)], axis=1)
    np.testing.assert_allclose(clearances, expected_clr, atol=1e-6)


def test_voronoi_void_max_distance_caps_detached_centers():
    """void_max_distance filters centers farther than binding reach."""
    channel = make_sio_channel()
    positions = np.asarray(channel.get_positions(), dtype=float)
    cell = np.asarray(channel.get_cell(), dtype=float)
    pbc = np.asarray(channel.get_pbc(), dtype=bool)
    symbols = list(channel.get_chemical_symbols())

    uncapped_v, _, _, _, _ = generate_voronoi_void_sites(
        positions,
        cell,
        pbc,
        void_min_clearance=1.5,
        void_max_distance=None,
        symbols=symbols,
    )
    capped_v, capped_nn, _, _, _ = generate_voronoi_void_sites(
        positions,
        cell,
        pbc,
        void_min_clearance=1.5,
        void_max_distance=3.3,
        symbols=symbols,
    )
    assert len(uncapped_v) > 0
    assert np.all(capped_nn <= 3.3 + 1e-9)
    assert len(capped_v) <= len(uncapped_v)


def test_voronoi_void_min_clearance_monotonically_filters():
    porous = make_porous_framework()
    positions = np.asarray(porous.get_positions(), dtype=float)
    cell = np.asarray(porous.get_cell(), dtype=float)
    pbc = np.asarray(porous.get_pbc(), dtype=bool)
    symbols = list(porous.get_chemical_symbols())

    loose_v, _, _, _, _ = generate_voronoi_void_sites(
        positions, cell, pbc, void_min_clearance=1.2, symbols=symbols
    )
    tight_v, _, tight_c, _, _ = generate_voronoi_void_sites(
        positions, cell, pbc, void_min_clearance=2.0, symbols=symbols
    )
    assert len(loose_v) > len(tight_v) > 0
    assert float(np.min(tight_c)) >= 2.0 - 1e-9


def _primitive_in_plane_vectors(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p0 = pts[0]
    cands: list[np.ndarray] = []
    for d in [p - p0 for p in pts[1:]]:
        cands.append(np.asarray(d, dtype=float))
        cands.append(-np.asarray(d, dtype=float))
    cands.sort(key=lambda v: float(np.linalg.norm(v)))
    v1 = cands[0]
    for v in cands[1:]:
        if abs(v1[0] * v[1] - v1[1] * v[0]) > 1e-6:
            return v1, v
    raise RuntimeError("could not find two independent in-plane lattice vectors")


def _polygon_area(verts: np.ndarray) -> float:
    return 0.5 * abs(
        np.dot(verts[:, 0], np.roll(verts[:, 1], -1))
        - np.dot(verts[:, 1], np.roll(verts[:, 0], -1))
    )


def test_voronoi_area_conservation_fcc111():
    """Projected fcc111(2x2) top-layer Voronoi cells tile one surface unit cell."""
    slab = fcc111("Pt", (2, 2, 3), vacuum=10.0)
    positions = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    top_mask = top_layer_mask_by_normal(positions, cell, 0.5)
    top_xy = positions[top_mask][:, :2]
    n_top = len(top_xy)
    v1, v2 = _primitive_in_plane_vectors(top_xy)

    R = 5
    shifts = np.array(
        [[i, j] for i in range(-R, R + 1) for j in range(-R, R + 1)],
        dtype=float,
    )
    basis = np.stack([v1, v2])
    all_pts = (top_xy[:, None, :] + (shifts @ basis)[None, :, :]).reshape(-1, 2)
    vor = Voronoi(all_pts)

    central = R * (2 * R + 1) + R
    cell_area = abs(float(np.linalg.det(cell[:2, :2])))
    area_sum = 0.0
    for io in range(n_top):
        gi = io * len(shifts) + central
        region = vor.regions[vor.point_region[gi]]
        assert region and -1 not in region
        area_sum += _polygon_area(vor.vertices[region])
    assert area_sum == pytest.approx(cell_area, abs=1e-6)


def test_expand_top_layer_ab_images_matches_projection():
    """Hoisted ortho-basis projection equals the per-offset projection."""
    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    top_xy = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=float)
    top_3d = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=float)

    import metalsurfer.placement.site_topology as site_topology_module
    from metalsurfer._geom_pbc import _cached_reduced_periodic_basis

    pbc = np.array([True, True, False])
    exp_xy, _, _ = site_topology_module._expand_top_layer_ab_images(
        top_xy,
        cell=cell,
        pbc=pbc,
        top_positions_3d=top_3d,
    )
    reduced = _cached_reduced_periodic_basis(cell, pbc)
    assert reduced is not None
    vec_a, vec_b = reduced[0][0], reduced[0][1]
    ref_xy = []
    for ia in (-1, 0, 1):
        for ib in (-1, 0, 1):
            offset = ia * vec_a + ib * vec_b
            off_2d = project_to_slab_plane(offset.reshape(1, 3), cell)[0]
            for li in range(len(top_xy)):
                ref_xy.append(top_xy[li] + off_2d)
    assert np.allclose(exp_xy, np.asarray(ref_xy), atol=1e-12, rtol=0)


def test_topology_slab_uses_delaunay_without_voronoi():
    """Explicit topology plugin on a planar slab uses Delaunay only (0 Voronoi)."""
    import metalsurfer.placement.site_topology as site_topology_module

    counts = {"Delaunay": 0, "Voronoi": 0}
    real_d = site_topology_module.Delaunay
    real_v = site_voronoi_module.Voronoi

    class CountingDelaunay(real_d):
        def __init__(self, *args, **kwargs):
            counts["Delaunay"] += 1
            super().__init__(*args, **kwargs)

    def counting_voronoi(*args, **kwargs):
        counts["Voronoi"] += 1
        return real_v(*args, **kwargs)

    slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(site_topology_module, "Delaunay", CountingDelaunay)
        mp.setattr(site_voronoi_module, "Voronoi", counting_voronoi)
        sites = get_unified_sites(slab, material_type="slab", site_generator="topology")
    assert len(sites) > 0
    assert counts["Voronoi"] == 0
    assert counts["Delaunay"] == 1


def test_np_topology_path_one_convex_hull():
    """NP topology plugin builds ConvexHull once."""
    from ase.cluster import Icosahedron

    import metalsurfer.placement.site_topology as snp

    counts = {"hull": 0}
    real = snp.ConvexHull

    class CountingHull(real):
        def __init__(self, *args, **kwargs):
            counts["hull"] += 1
            super().__init__(*args, **kwargs)

    np_atoms = Icosahedron("Cu", noshells=2)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(snp, "ConvexHull", CountingHull)
        sites = get_unified_sites(
            np_atoms, material_type="nanoparticle", site_generator="topology"
        )
    assert len(sites) > 0
    assert counts["hull"] == 1


@pytest.mark.parametrize("site_generator", ["auto", "topology"])
def test_primitive_1x1_fcc100_preserves_fourfold_hollow_order(site_generator):
    """1x1 (100) slab preserves support multiplicity so 4-fold hollows keep CN=4."""
    slab = fcc100("Cu", (1, 1, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    sites = get_unified_sites(slab, material_type="slab", site_generator=site_generator)
    hollows = [s for s in sites if s.site_type == "hollow"]
    bridges = [s for s in sites if s.site_type == "bridge"]
    assert len(hollows) == 1
    assert hollows[0].hollow_order == 4
    assert len(hollows[0].slab_indices) == 4
    assert len(bridges) == 2
    assert all(len(b.slab_indices) == 2 for b in bridges)


def test_voronoi_extension_margin_and_custom_void_min_clearance():
    from ase import Atoms

    from metalsurfer.placement.site_voronoi import generate_voronoi_void_sites

    cell = np.diag([10.0, 10.0, 20.0])
    pos = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 10.0]])
    _, _, _, _, ext_margin = generate_voronoi_void_sites(
        pos,
        cell,
        np.array([True, True, True]),
        symbols=["Cu", "Cu"],
        void_min_clearance=1.5,
    )
    assert ext_margin <= 5.1 + 1e-9

    cage = Atoms(
        "Cu4",
        positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=[True, True, True],
    )
    sites = get_unified_sites(
        cage, material_type="porous", site_generator="voronoi", void_min_clearance=1.2
    )
    assert sites and all(s.site_type == "pore" for s in sites)


def test_voronoi_ridge_subdivision_skips_edges_to_rejected_endpoints():
    """Ridges connecting an accepted pore center to a rejected wall vertex are not subdivided."""
    from metalsurfer.placement.site_voronoi import generate_voronoi_void_sites

    cell = np.diag([10.0, 10.0, 10.0])
    pos = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5]],
        dtype=float,
    )
    verts, _, clears, _, _ = generate_voronoi_void_sites(
        pos,
        cell,
        np.array([True, True, True]),
        symbols=["C"] * 4,
        void_min_clearance=3.0,
        void_max_distance=None,
    )
    assert len(verts) > 0
    assert float(np.min(clears)) >= 3.0 - 1e-6

    # Unimodularly sheared 3D cell must not emit phantom voids when void_max_distance=None.
    ortho_pos = np.array([[0.0, 0.0, 0.0]], dtype=float)
    v_ortho, _, _, _, _ = generate_voronoi_void_sites(
        ortho_pos,
        np.diag([10.0, 10.0, 10.0]),
        np.array([True, True, True]),
        symbols=["C"],
        void_min_clearance=1.0,
        void_max_distance=None,
    )
    sheared_cell = np.array([[10.0, 0.0, 0.0], [30.0, 10.0, 0.0], [20.0, 0.0, 10.0]])
    v_shear, _, _, _, _ = generate_voronoi_void_sites(
        ortho_pos,
        sheared_cell,
        np.array([True, True, True]),
        symbols=["C"],
        void_min_clearance=1.0,
        void_max_distance=None,
    )
    assert len(v_shear) == len(v_ortho)
