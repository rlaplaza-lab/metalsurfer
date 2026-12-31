"""Rolling-probe site generator: contacts, exposure, and lean smoke paths."""

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial import KDTree

import metalsurfer.placement.site_rolling_probe as rolling_probe_module
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement.generators import (
    enumerate_placement_specs,
    generate_placements_from_specs,
)
from metalsurfer.placement.site_context import (
    _SITE_CONTEXT_CACHE,
    resolve_site_context_for_sampling,
)
from metalsurfer.placement.site_enumeration import (
    get_unified_sites,
)
from metalsurfer.placement.site_rolling_probe import (
    _atom_contacts,
    _exact_bridge_arc_midpoints,
    _fibonacci_sphere,
    _three_sphere_intersections,
    _two_sphere_circle_geometry,
)

from ..conftest import make_porous_framework, make_slab, mic_delta
from ._helpers import assert_placements_clash_free


def test_triplet_gate_uses_chosen_image_separation_not_mic(monkeypatch):
    """A far image pair is not a hollow just because another copy is closer."""
    from metalsurfer.placement.site_rolling_probe import WallFrameworkSetup
    from metalsurfer.placement.site_types import (
        empty_candidate_batch as empty_wall_contact_result,
    )

    positions = np.array(
        [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-2.2, 0.0, 0.0]],
        dtype=float,
    )
    cell = np.diag([3.0, 12.0, 12.0])
    pbc = np.array([True, False, False])
    radii = np.ones(3, dtype=float)
    skin = 0.2
    cutoff = float(radii[1] + radii[2] + 2.0 * skin)
    straight = float(np.linalg.norm(positions[2] - positions[1]))
    mic = float(np.linalg.norm(mic_delta(positions[2] - positions[1], cell, pbc=pbc)))
    assert straight > cutoff
    assert mic <= cutoff

    def _fake_intersection(*args, **kwargs):
        return [np.array([0.0, 0.0, 8.0], dtype=float)]

    monkeypatch.setattr(
        rolling_probe_module, "_point_clash_free_local", lambda *a, **k: True
    )
    monkeypatch.setattr(
        rolling_probe_module, "_three_sphere_intersections", _fake_intersection
    )
    tree = KDTree(positions)
    setup = WallFrameworkSetup(
        positions=positions,
        cell=cell,
        pbc=pbc,
        side_policy="positive",
        n_atoms=3,
        framework_radii=radii,
        probe_radius=skin,
        tree=tree,
        tree_margin=0.0,
        tree_image_shifts=np.zeros((1, 3), dtype=int),
        empty=empty_wall_contact_result(accessibility_tree=tree),
    )
    dirs, chord, adj = rolling_probe_module._cached_sphere_lattice(12)
    contacts = _atom_contacts(
        0,
        setup=setup,
        atop_dirs=dirs,
        covering_chord_scale=chord,
        atop_adj=adj,
    )
    assert all(len(contact.support_images) < 3 for contact in contacts)


def test_fibonacci_sphere_unit_norm():
    pts = _fibonacci_sphere(12)
    assert pts.shape == (12, 3)
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0, atol=1e-9)


def test_three_sphere_intersection_equilateral():
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([2.0, 0.0, 0.0])
    c3 = np.array([1.0, np.sqrt(3.0), 0.0])
    sols = _three_sphere_intersections(c1, 1.5, c2, 1.5, c3, 1.5)
    assert len(sols) == 2
    for p in sols:
        assert abs(float(np.linalg.norm(p - c1)) - 1.5) < 1e-6
        assert abs(float(np.linalg.norm(p - c2)) - 1.5) < 1e-6
        assert abs(float(np.linalg.norm(p - c3)) - 1.5) < 1e-6


def test_exact_bridge_arc_midpoints_and_circle_geometry():
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([2.0, 0.0, 0.0])
    geom = _two_sphere_circle_geometry(c1, 1.5, c2, 1.5)
    assert geom is not None
    mid, h, u, v = geom
    # Place one blocker directly along +u so the unique open arc centers on -u.
    blocker = mid + (h + 0.5) * u
    thetas = _exact_bridge_arc_midpoints(
        mid, h, u, v, np.array([c2, blocker]), np.array([1.5, 1.0]), ignore_idx=0
    )
    assert len(thetas) == 1
    p = mid + h * (np.cos(thetas[0]) * u + np.sin(thetas[0]) * v)
    assert abs(float(np.linalg.norm(p - c1)) - 1.5) < 1e-12
    assert abs(float(np.linalg.norm(p - c2)) - 1.5) < 1e-12
    assert float(np.dot((p - mid) / h, -u)) == pytest.approx(1.0, abs=1e-12)


def test_rolling_probe_matches_topology_sites_on_slab():
    slab = make_slab(nx=3, ny=3, n_layers=3)
    rp = get_unified_sites(
        slab, material_type="slab", site_generator="rolling_probe", n_jobs=1
    )
    topo = get_unified_sites(
        slab, material_type="slab", site_generator="topology", n_jobs=1
    )
    assert len(rp) == len(topo) > 0
    assert {s.site_source for s in rp} == {"rolling_probe"}
    types = {s.site_type for s in rp}
    assert {"atop", "bridge", "hollow"} <= types
    dists, _ = KDTree(np.asarray([s.xyz for s in rp], dtype=float)).query(
        np.asarray([s.xyz for s in topo], dtype=float), k=1
    )
    assert float(np.max(dists)) < 1e-5

    # Periodic translation across cell boundary preserves site count and types.
    shifted = slab.copy()
    shifted.positions += np.array([1.35, 1.35, 0.0], dtype=float)
    shifted_sites = get_unified_sites(
        shifted, material_type="slab", site_generator="rolling_probe", n_jobs=1
    )
    assert len(shifted_sites) == len(rp)
    assert {s.site_type for s in shifted_sites} == types


def test_side_policy_splits_slab_faces():
    slab = make_slab(nx=3, ny=3, n_layers=3)
    pos = get_unified_sites(
        slab,
        site_generator="rolling_probe",
        side_policy="positive",
        n_jobs=1,
        material_type="slab",
    )
    neg = get_unified_sites(
        slab,
        site_generator="rolling_probe",
        side_policy="negative",
        n_jobs=1,
        material_type="slab",
    )
    assert pos and neg
    assert np.mean([s.xyz[2] for s in pos]) > np.mean([s.xyz[2] for s in neg])


def test_porous_wall_near_not_pore_centres():
    """Pore-wall contacts exist; nn stays wall-near (not Voronoi pore centres)."""
    framework = make_porous_framework()
    rp = get_unified_sites(
        framework,
        site_generator="rolling_probe",
        n_jobs=1,
        material_type="porous",
    )
    assert rp
    assert {s.site_type for s in rp} & {"atop", "bridge", "hollow"}
    assert any(s.site_type in ("bridge", "hollow") for s in rp)
    assert all(s.site_source == "rolling_probe" and s.slab_indices for s in rp)
    vor = get_unified_sites(
        framework, material_type="porous", site_generator="voronoi", n_jobs=1
    )
    pore_nn = [float(s.nn_distance or 0.0) for s in vor if s.site_type == "pore"]
    assert pore_nn
    rp_nn = float(np.median([float(s.nn_distance or 0.0) for s in rp]))
    assert rp_nn < float(np.median(pore_nn))

    ads = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]])
    cfg = AdsorptionConfig(
        site_generator="rolling_probe",
        num_placements=6,
        num_conformers=1,
        n_jobs=1,
        slab_relaxation_mode="none",
    )
    specs = enumerate_placement_specs(
        [ads], framework, cfg, smiles="O=C=O", n_desired=6, material_type="porous"
    )
    assert specs
    results = generate_placements_from_specs(
        specs,
        [ads],
        framework,
        cfg,
        smiles="O=C=O",
        material_type="porous",
    )
    placed = [pair for pair, _reason in results if pair is not None]
    assert len(placed) >= max(2, len(specs) // 2), (
        f"porous/rolling_probe/CO2: only {len(placed)}/{len(specs)} materialized"
    )
    assert_placements_clash_free(
        placed, framework, material_type="porous", label="porous/rolling_probe/CO2"
    )


def test_rolling_probe_porous_keeps_all_walls():
    """3D-periodic porous catalogs keep every wall; side_policy is ignored."""
    porous = make_porous_framework()
    assert all(porous.get_pbc())
    by_policy = {
        policy: get_unified_sites(
            porous,
            material_type="porous",
            site_generator="rolling_probe",
            side_policy=policy,
            n_jobs=1,
        )
        for policy in ("positive", "negative", "all")
    }
    ref = by_policy["all"]
    assert ref
    assert all(s.kind == "wall" for s in ref)
    assert any(float(s.normal[2]) > 0.5 for s in ref)
    assert any(float(s.normal[2]) < -0.5 for s in ref)
    ref_xyz = np.asarray([s.xyz for s in ref], dtype=float)
    for policy in ("positive", "negative"):
        sites = by_policy[policy]
        assert len(sites) == len(ref)
        np.testing.assert_allclose(
            np.asarray([s.xyz for s in sites], dtype=float), ref_xyz, atol=1e-9
        )


def test_rolling_probe_site_context_uses_shared_symmetry_path():
    slab = make_slab(nx=3, ny=3, n_layers=3)
    cfg = AdsorptionConfig(
        site_generator="rolling_probe",
        n_jobs=1,
        slab_relaxation_mode="none",
    )
    _SITE_CONTEXT_CACHE.clear()
    ctx = resolve_site_context_for_sampling(
        slab, cfg, symmetry_broken=False, material_type="slab"
    )
    assert ctx.use_sites and len(ctx.sites) > 0
    assert all(s.slab_indices for s in ctx.sites)


def test_three_sphere_intersections_degenerate_h_zero_checks_y3():
    """Degenerate h==0 branch accounts for y3**2 before accepting midpoint."""

    # Spheres 1 and 2 touch tangentially at mid=(1, 0, 0) (h=0); sphere 3 at (1, 3, 0)
    # has distance 3 from mid, NOT 0, so r3=0.5 must return [] (not [mid]).
    sols_miss = _three_sphere_intersections(
        np.array([0.0, 0.0, 0.0]),
        1.0,
        np.array([2.0, 0.0, 0.0]),
        1.0,
        np.array([1.0, 3.0, 0.0]),
        0.5,
    )
    assert sols_miss == []
    sols_hit = _three_sphere_intersections(
        np.array([0.0, 0.0, 0.0]),
        1.0,
        np.array([2.0, 0.0, 0.0]),
        1.0,
        np.array([1.0, 3.0, 0.0]),
        3.0,
    )
    assert len(sols_hit) == 1
    assert np.allclose(sols_hit[0], [1.0, 0.0, 0.0])

    from metalsurfer.placement.site_rolling_probe import generate_rolling_probe_sites

    slab = make_slab(nx=2, ny=2)
    res = generate_rolling_probe_sites(
        np.asarray(slab.get_positions(), dtype=float),
        np.asarray(slab.get_cell(), dtype=float),
        np.array([True, True, False]),
        probe_radius=0.5,
        symbols=list(slab.get_chemical_symbols()),
    )
    assert len(res.vertices) > 0


def test_local_surface_normal_3d_tetrahedron_is_so3_equivariant_and_symbols_validated():
    """Non-planar 3D pockets use outward normals (SO(3)-equivariant); bad symbols raise."""
    from scipy.spatial.transform import Rotation

    from metalsurfer.placement.site_rolling_probe import (
        _surface_normal_and_collinear_axis,
        build_wall_framework_setup,
    )

    # Regular tetrahedron (centered.T @ centered = c*I) has no support plane.
    tet = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=float,
    )
    probe = np.array([0.0, 0.0, 2.5], dtype=float)
    n0 = _surface_normal_and_collinear_axis(probe, tet)[0]
    np.testing.assert_allclose(n0, [0.0, 0.0, 1.0], atol=1e-12)
    rot = Rotation.from_euler("xyz", [37.0, 61.0, 113.0], degrees=True).as_matrix()
    n_rot = _surface_normal_and_collinear_axis(probe @ rot.T, tet @ rot.T)[0]
    np.testing.assert_allclose(n_rot, n0 @ rot.T, atol=1e-12)

    with pytest.raises(ValueError, match="symbols length"):
        build_wall_framework_setup(
            tet,
            np.diag([20.0, 20.0, 20.0]),
            np.array([False, False, False]),
            probe_radius=1.0,
            symbols=["Cu", "Cu"],
        )

    with pytest.raises(ValueError, match="framework_radii length"):
        build_wall_framework_setup(
            tet,
            np.diag([20.0, 20.0, 20.0]),
            np.array([False, False, False]),
            probe_radius=1.0,
            framework_radii=np.array([1.2, 1.2]),
        )


def test_unblocked_atop_contacts_0d_dimer_so3_equivariant():
    """Unblocked atop contacts on a wide 0D dimer rotate equivariantly under SO(3)."""
    from scipy.spatial.transform import Rotation

    from metalsurfer.placement.site_rolling_probe import generate_rolling_probe_sites

    # Wide dimer (d = 6.0 A > 2*(r_Cu + r_probe) so neither atom blocks the other's atop).
    dimer = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=float)
    cell = np.diag([30.0, 30.0, 30.0])
    pbc = np.array([False, False, False], dtype=bool)
    res0 = generate_rolling_probe_sites(
        dimer, cell, pbc, probe_radius=1.0, symbols=["Cu", "Cu"]
    )
    rot = Rotation.from_euler("xyz", [31.0, 57.0, 109.0], degrees=True).as_matrix()
    res_rot = generate_rolling_probe_sites(
        dimer @ rot.T, cell, pbc, probe_radius=1.0, symbols=["Cu", "Cu"]
    )
    assert len(res0.vertices) == len(res_rot.vertices) >= 2
    expected_n = res0.normals @ rot.T
    for n_r in res_rot.normals:
        assert np.max(expected_n @ n_r) > 1.0 - 1e-6


def test_rolling_probe_tangent_dimers_so3_and_sphere_pair_tolerance():
    """Tangent two-sphere contacts are SO(3)-consistent and never bond-parallel."""
    from metalsurfer.placement._constants import _GEOM_TOL_TINY
    from metalsurfer.placement.site_rolling_probe import (
        _sphere_pair_circle,
        generate_rolling_probe_sites,
    )

    # 1. _sphere_pair_circle accepts boundary d = r1 + r2 + 0.5*_GEOM_TOL_TINY.
    circle = _sphere_pair_circle(
        np.array([0.0, 0.0, 0.0]),
        2.60,
        np.array([4.26 + 0.5 * _GEOM_TOL_TINY, 0.0, 0.0]),
        1.66,
    )
    assert circle is not None
    assert circle[3] == pytest.approx(0.0, abs=1e-12)

    # 2. Ti2 at exact tangent d = 2 * (r_Ti + 1.0) = 5.20 Å along X vs Z -> identical bridge counts.
    cell = np.diag([30.0, 30.0, 30.0])
    pbc = np.array([False, False, False], dtype=bool)
    ti2_x = Atoms(
        "Ti2", positions=[[0.0, 0.0, 0.0], [5.2, 0.0, 0.0]], cell=cell, pbc=False
    )
    ti2_z = Atoms(
        "Ti2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 5.2]], cell=cell, pbc=False
    )
    bx = [
        s
        for s in get_unified_sites(
            ti2_x,
            material_type="nanoparticle",
            site_generator="rolling_probe",
            n_jobs=1,
        )
        if s.site_type == "bridge"
    ]
    bz = [
        s
        for s in get_unified_sites(
            ti2_z,
            material_type="nanoparticle",
            site_generator="rolling_probe",
            n_jobs=1,
        )
        if s.site_type == "bridge"
    ]
    assert len(bx) == len(bz) == 1
    assert abs(float(np.dot(bx[0].normal, [1.0, 0.0, 0.0]))) < 1e-6
    assert abs(float(np.dot(bz[0].normal, [0.0, 0.0, 1.0]))) < 1e-6

    # 3. TiO at exact tangent d = 1.60 + 0.66 + 2*1.0 + 1e-13 = 4.26 + 1e-13 -> non-bond-parallel normal.
    tio = Atoms(
        "TiO",
        positions=[[0.0, 0.0, 0.0], [4.26 + 1e-13, 0.0, 0.0]],
        cell=cell,
        pbc=False,
    )
    tio_bridges = [
        s
        for s in get_unified_sites(
            tio, material_type="nanoparticle", site_generator="rolling_probe", n_jobs=1
        )
        if s.site_type == "bridge"
    ]
    assert len(tio_bridges) == 1
    assert abs(float(np.dot(tio_bridges[0].normal, [1.0, 0.0, 0.0]))) < 1e-6

    # 4. Tangent pair with an off-axis 3rd atom gets SO(3)-equivariant outward normal.
    from scipy.spatial.transform import Rotation

    trimer_pos = np.array([[0.0, 0.0, 0.0], [5.2, 0.0, 0.0], [2.6, -5.0, 0.0]])
    res0 = generate_rolling_probe_sites(
        trimer_pos, cell, pbc, probe_radius=1.0, symbols=["Ti", "Ti", "Ti"]
    )
    b0_idx = [i for i, ids in enumerate(res0.atom_indices) if set(ids) == {0, 1}]
    assert len(b0_idx) == 1
    n0 = res0.normals[b0_idx[0]]
    np.testing.assert_allclose(n0, [0.0, 1.0, 0.0], atol=1e-6)
    rot = Rotation.from_euler("xyz", [23.0, 47.0, 81.0], degrees=True).as_matrix()
    res_r = generate_rolling_probe_sites(
        trimer_pos @ rot.T, cell, pbc, probe_radius=1.0, symbols=["Ti", "Ti", "Ti"]
    )
    br_idx = [i for i, ids in enumerate(res_r.atom_indices) if set(ids) == {0, 1}]
    assert len(br_idx) == 1
    np.testing.assert_allclose(res_r.normals[br_idx[0]], n0 @ rot.T, atol=1e-6)


def test_rolling_probe_sparse_2d_slab_1d_row_emits_clean_slab_normals():
    """1D atomic row in a 2D slab emits clean ±slab_normal atop and bridge sites."""
    row = Atoms(
        "Cu",
        positions=[[0.0, 6.0, 7.5]],
        cell=np.diag([2.8, 12.0, 15.0]),
        pbc=[True, True, False],
    )
    pos_sites = get_unified_sites(
        row,
        material_type="slab",
        site_generator="rolling_probe",
        side_policy="positive",
        n_jobs=1,
    )
    atops = [s for s in pos_sites if s.site_type == "atop"]
    bridges = [s for s in pos_sites if s.site_type == "bridge"]
    assert len(atops) == 1
    assert len(bridges) == 1
    np.testing.assert_allclose(atops[0].normal, [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(bridges[0].normal, [0.0, 0.0, 1.0], atol=1e-6)

    all_sites = get_unified_sites(
        row,
        material_type="slab",
        site_generator="rolling_probe",
        side_policy="all",
        n_jobs=1,
    )
    all_atops = [s for s in all_sites if s.site_type == "atop"]
    all_bridges = [s for s in all_sites if s.site_type == "bridge"]
    assert len(all_atops) == 2
    assert len(all_bridges) == 2
    assert sorted(round(float(s.normal[2]), 5) for s in all_atops) == [-1.0, 1.0]
    assert sorted(round(float(s.normal[2]), 5) for s in all_bridges) == [-1.0, 1.0]


def test_rolling_probe_sheared_3d_cu2_matches_cubic_and_open_reach_tol():
    """Unimodularly sheared 3D Cu2 cell matches cubic 4x4x4 exactly; open_reach includes tol."""
    from collections import Counter

    from metalsurfer.placement.site_rolling_probe import (
        _OPENNESS_RAY_STEPS,
        _OPENNESS_STEP_MIN_ANGSTROM,
        _OPENNESS_STEP_SKIN_FRACTION,
        _TREE_MARGIN_EXTRA_PAD_ANGSTROM,
        _sightline_clear_mask,
        build_wall_framework_setup,
    )

    cell_cubic = np.diag([4.0, 4.0, 4.0])
    cell_sheared = cell_cubic.copy()
    cell_sheared[0] = cell_cubic[0] + 10.0 * cell_cubic[1]
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 0.0]], dtype=float)
    cu2_cubic = Atoms("Cu2", positions=pos, cell=cell_cubic, pbc=True)
    cu2_sheared = Atoms("Cu2", positions=pos, cell=cell_sheared, pbc=True)

    sites_c = get_unified_sites(
        cu2_cubic, material_type="porous", site_generator="rolling_probe", n_jobs=1
    )
    sites_s = get_unified_sites(
        cu2_sheared, material_type="porous", site_generator="rolling_probe", n_jobs=1
    )
    assert Counter(s.site_type for s in sites_c) == Counter({"bridge": 2, "hollow": 4})
    assert Counter(s.site_type for s in sites_s) == Counter({"bridge": 2, "hollow": 4})
    assert len(sites_s) == len(sites_c) == 6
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

    # open_reach branch of tree_dist includes + tol.
    setup = build_wall_framework_setup(
        np.array([[0.0, 0.0, 0.0]], dtype=float),
        np.diag([20.0, 20.0, 20.0]),
        np.array([False, False, False]),
        probe_radius=0.5,
        contact_tolerance=0.8,
        framework_radii=np.array([0.3], dtype=float),
    )
    open_reach = float(_OPENNESS_RAY_STEPS[-1]) * max(
        _OPENNESS_STEP_SKIN_FRACTION * 0.5, _OPENNESS_STEP_MIN_ANGSTROM
    )
    expected_dist = (0.3 + 0.5 + open_reach + 0.8) + _TREE_MARGIN_EXTRA_PAD_ANGSTROM
    assert setup.tree_margin >= expected_dist

    # _sightline_clear_mask falls back to query_ball_point when k neighbors are truncated.
    # Place 10 tiny atoms very close to the anchor + 1 large occluder overhead beyond k=8.
    supports = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    tiny_ring = np.array(
        [
            [0.3 * np.cos(th), 0.3 * np.sin(th), -0.5]
            for th in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        ],
        dtype=float,
    )
    occluder = np.array([[0.0, 0.0, 1.0]], dtype=float)
    all_pts = np.vstack([supports, tiny_ring, occluder])
    radii = np.concatenate([np.array([1.0, 1.0]), np.full(12, 0.05), np.array([1.2])])
    occ_setup = build_wall_framework_setup(
        all_pts,
        np.diag([30.0, 30.0, 30.0]),
        np.array([False, False, False]),
        probe_radius=1.0,
        framework_radii=radii,
    )
    mask = _sightline_clear_mask(
        anchors=np.array([[0.0, 0.0, 0.0]]),
        probes=np.array([[0.0, 0.0, 2.5]]),
        normals=np.array([[0.0, 0.0, 1.0]]),
        supports=[(0, 1)],
        support_positions=[supports],
        setup=occ_setup,
    )
    assert mask.tolist() == [False]
