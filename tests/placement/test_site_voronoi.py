"""3D periodic Voronoi free-volume voids and 2D slab topology helpers."""

import numpy as np
import pytest
from ase.build import fcc111
from scipy.spatial import KDTree

import metalsurfer.placement.site_voronoi as site_voronoi_module
from metalsurfer._geom_pbc import resolve_reduced_periodic_basis
from metalsurfer.placement.cutoffs import tabulated_radii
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
    radii = tabulated_radii(symbols, kind="covalent")

    verts, nn_dists, clearances, _normals, tree, margin = generate_voronoi_void_sites(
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

    uncapped_v, uncapped_nn, _, _, _, _ = generate_voronoi_void_sites(
        positions,
        cell,
        pbc,
        void_min_clearance=1.5,
        void_max_distance=None,
        symbols=symbols,
    )
    cap = 4.0
    capped_v, capped_nn, _, _, _, _ = generate_voronoi_void_sites(
        positions,
        cell,
        pbc,
        void_min_clearance=1.5,
        void_max_distance=cap,
        symbols=symbols,
    )
    assert len(uncapped_v) > 0
    assert float(np.max(uncapped_nn)) > cap
    assert 0 < len(capped_v) < len(uncapped_v)
    assert np.all(capped_nn <= cap + 1e-9)


def test_voronoi_void_min_clearance_monotonically_filters():
    porous = make_porous_framework()
    positions = np.asarray(porous.get_positions(), dtype=float)
    cell = np.asarray(porous.get_cell(), dtype=float)
    pbc = np.asarray(porous.get_pbc(), dtype=bool)
    symbols = list(porous.get_chemical_symbols())

    loose_v, _, _, _, _, _ = generate_voronoi_void_sites(
        positions, cell, pbc, void_min_clearance=1.2, symbols=symbols
    )
    tight_v, _, tight_c, _, _, _ = generate_voronoi_void_sites(
        positions, cell, pbc, void_min_clearance=2.0, symbols=symbols
    )
    assert len(loose_v) > len(tight_v) > 0
    assert float(np.min(tight_c)) >= 2.0 - 1e-9


def test_expand_top_layer_ab_images_matches_projection():
    """Hoisted ortho-basis projection equals the per-offset projection."""
    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    top_xy = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=float)
    top_3d = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=float)

    import metalsurfer.placement.site_topology as site_topology_module

    pbc = np.array([True, True, False])
    exp_xy, _, _ = site_topology_module._expand_top_layer_ab_images(
        top_xy,
        cell=cell,
        pbc=pbc,
        top_positions_3d=top_3d,
    )
    reduced = resolve_reduced_periodic_basis(cell, pbc)
    assert reduced is not None
    vec_a, vec_b = reduced[0][0], reduced[0][1]
    ortho_basis = site_topology_module._slab_ortho_basis(cell)
    ref_xy = []
    for ia in (-1, 0, 1):
        for ib in (-1, 0, 1):
            offset = ia * vec_a + ib * vec_b
            off_2d = offset @ ortho_basis.T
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


def test_voronoi_extension_margin_and_custom_void_min_clearance():
    from ase import Atoms

    cell = np.diag([10.0, 10.0, 20.0])
    pos = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 10.0]])
    _, _, _, _, _, ext_margin = generate_voronoi_void_sites(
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

    cell = np.diag([10.0, 10.0, 10.0])
    pos = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5]],
        dtype=float,
    )
    verts, _, clears, _, _, _ = generate_voronoi_void_sites(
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
    v_ortho, _, _, _, _, _ = generate_voronoi_void_sites(
        ortho_pos,
        np.diag([10.0, 10.0, 10.0]),
        np.array([True, True, True]),
        symbols=["C"],
        void_min_clearance=1.0,
        void_max_distance=None,
    )
    sheared_cell = np.array([[10.0, 0.0, 0.0], [30.0, 10.0, 0.0], [20.0, 0.0, 10.0]])
    v_shear, _, _, _, _, _ = generate_voronoi_void_sites(
        ortho_pos,
        sheared_cell,
        np.array([True, True, True]),
        symbols=["C"],
        void_min_clearance=1.0,
        void_max_distance=None,
    )
    assert len(v_shear) == len(v_ortho)


def test_voronoi_sheared_3d_cell_ret_tree_nn_clearance_and_normals(monkeypatch):
    """Sheared 3D cells rebuild ret_tree covering max(all_nn)+shell_tol; permutations skip rebuild."""
    from metalsurfer.placement.site_coords import batch_clearances
    from metalsurfer.placement.site_plugins import (
        SiteGenerationContext,
        VoronoiGenerator,
    )

    pbc = np.array([True, True, True], dtype=bool)
    ortho_cell = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 20.0]])
    sheared_cell = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [20.0, 20.0, 20.0]])
    # Two-atom pillar breaks z symmetry slightly so cage-shell normals are non-trivial.
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=float)
    symbols = ["Si", "Si"]
    radii = tabulated_radii(symbols, kind="covalent")

    v_o, nn_o, c_o, _n_o, tree_o, _ = generate_voronoi_void_sites(
        positions,
        ortho_cell,
        pbc,
        symbols=symbols,
        void_min_clearance=1.5,
        void_max_distance=None,
    )
    v_s, nn_s, c_s, _n_s, tree_s, margin_s = generate_voronoi_void_sites(
        positions,
        sheared_cell,
        pbc,
        symbols=symbols,
        void_min_clearance=1.5,
        void_max_distance=None,
    )
    assert len(v_s) == len(v_o) > 0
    assert tree_s is not None and tree_o is not None
    assert margin_s >= float(np.max(nn_s)) + 0.05 - 1e-9
    np.testing.assert_allclose(np.sort(nn_s), np.sort(nn_o), atol=1e-6)
    np.testing.assert_allclose(np.sort(c_s), np.sort(c_o), atol=1e-6)

    # ret_tree on the sheared cell must reproduce exact nn_distance and clearance.
    tree_clears, tree_nn = batch_clearances(
        v_s, tree_s, radii, len(positions), return_nn=True
    )
    np.testing.assert_allclose(tree_nn, nn_s, atol=1e-6)
    np.testing.assert_allclose(tree_clears, c_s, atol=1e-6)

    # Cage-shell normals from VoronoiGenerator must match the unsheared cell.
    batch_o = VoronoiGenerator().generate(
        SiteGenerationContext(
            positions=positions,
            cell=ortho_cell,
            pbc=pbc,
            symbols=symbols,
            material_type="porous",
            void_min_clearance=1.5,
            void_max_distance=None,
        )
    )
    batch_s = VoronoiGenerator().generate(
        SiteGenerationContext(
            positions=positions,
            cell=sheared_cell,
            pbc=pbc,
            symbols=symbols,
            material_type="porous",
            void_min_clearance=1.5,
            void_max_distance=None,
        )
    )
    assert len(batch_s.vertices) == len(batch_o.vertices)
    # Match vertices by z coordinate and clearance, then compare normals.
    ord_o = np.lexsort((batch_o.clearances, np.round(batch_o.vertices[:, 2], 4)))
    ord_s = np.lexsort((batch_s.clearances, np.round(batch_s.vertices[:, 2], 4)))
    np.testing.assert_allclose(
        batch_s.normals[ord_s], batch_o.normals[ord_o], atol=1e-6
    )

    # Unsorted orthorhombic cell is a pure row permutation -> no redundant ret_tree rebuild.
    rebuilds = 0
    real_tree_fn = site_voronoi_module._reduced_basis_tree_for_cell

    def _counting_tree(*args, **kwargs):
        nonlocal rebuilds
        rebuilds += 1
        return real_tree_fn(*args, **kwargs)

    monkeypatch.setattr(
        site_voronoi_module, "_reduced_basis_tree_for_cell", _counting_tree
    )
    unsorted_cell = np.diag([20.0, 4.0, 10.0])
    v_u, _, _, _, _, _ = generate_voronoi_void_sites(
        np.array([[0.0, 0.0, 0.0]], dtype=float),
        unsorted_cell,
        pbc,
        symbols=["Si"],
        void_min_clearance=1.5,
        void_max_distance=None,
    )
    assert len(v_u) > 0
    assert rebuilds == 0


def test_voronoi_extreme_sheared_5x5x5_cu_matches_cubic_exactly():
    """1-atom Cu in 5x5x5 cubic vs sheared a'=a+20*b matches clearance, nn_distance, normals."""
    from ase import Atoms

    cubic_cell = np.diag([5.0, 5.0, 5.0])
    sheared_cell = cubic_cell.copy()
    sheared_cell[0] = cubic_cell[0] + 20.0 * cubic_cell[1]
    pos = np.array([[0.0, 0.0, 0.0]], dtype=float)
    cu_cubic = Atoms("Cu", positions=pos, cell=cubic_cell, pbc=True)
    cu_sheared = Atoms("Cu", positions=pos, cell=sheared_cell, pbc=True)

    sites_c = get_unified_sites(
        cu_cubic,
        material_type="porous",
        site_generator="voronoi",
        void_min_clearance=1.5,
        void_max_distance=5.0,
        n_jobs=1,
    )
    sites_s = get_unified_sites(
        cu_sheared,
        material_type="porous",
        site_generator="voronoi",
        void_min_clearance=1.5,
        void_max_distance=5.0,
        n_jobs=1,
    )
    assert len(sites_s) == len(sites_c) > 0
    for s in sites_s:
        assert s.nn_distance is not None
        assert s.nn_distance <= 5.0 + 1e-6
    np.testing.assert_allclose(
        sorted(float(s.clearance or 0.0) for s in sites_s),
        sorted(float(s.clearance or 0.0) for s in sites_c),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        sorted(float(s.nn_distance or 0.0) for s in sites_s),
        sorted(float(s.nn_distance or 0.0) for s in sites_c),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray([s.normal for s in sites_s], dtype=float),
        np.asarray([s.normal for s in sites_c], dtype=float),
        atol=1e-6,
    )


def test_generate_voronoi_void_sites_input_validation():
    """Validate void_min_clearance > 0 & finite, symbols length, and 1D framework_radii."""
    pos = np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]], dtype=float)
    cell = np.diag([6.0, 6.0, 6.0])
    pbc = np.array([True, True, True], dtype=bool)

    for bad_clear in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="void_min_clearance"):
            generate_voronoi_void_sites(
                pos,
                cell,
                pbc,
                symbols=["Cu", "Cu"],
                void_min_clearance=bad_clear,
            )

    with pytest.raises(ValueError, match="symbols length"):
        generate_voronoi_void_sites(
            pos, cell, pbc, symbols=["Cu"], void_min_clearance=1.0
        )

    for bad_radii in (np.array([1.2]), np.array([[1.2], [1.2]]), np.ones((2, 2))):
        with pytest.raises(ValueError, match="framework_radii"):
            generate_voronoi_void_sites(
                pos,
                cell,
                pbc,
                symbols=["Cu", "Cu"],
                framework_radii=bad_radii,
                void_min_clearance=1.0,
            )
