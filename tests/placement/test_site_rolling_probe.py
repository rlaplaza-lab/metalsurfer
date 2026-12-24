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
    get_hollow_sites_for_adatoms,
    get_unified_sites,
)
from metalsurfer.placement.site_rolling_probe import (
    _atom_contacts,
    _exact_bridge_arc_midpoints,
    _fibonacci_sphere,
    _three_sphere_intersections,
    _two_sphere_circle_geometry,
)

from ..conftest import make_nanoparticle, make_porous_framework, make_slab, mic_delta
from ._helpers import MATERIAL_CASES


def test_rolling_probe_accepted_on_adsorption_config():
    cfg = AdsorptionConfig(site_generator="rolling_probe")
    assert cfg.site_generator == "rolling_probe"
    assert cfg.side_policy == "positive"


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
    dists, _ = KDTree(np.asarray([s.xyz for s in rp], dtype=float)).query(
        np.asarray([s.xyz for s in topo], dtype=float), k=1
    )
    assert float(np.max(dists)) < 1e-5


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


def test_rolling_probe_has_bridges_and_hollows_on_slab():
    slab = make_slab(nx=3, ny=3, n_layers=3)
    sites = get_unified_sites(
        slab, material_type="slab", site_generator="rolling_probe", n_jobs=1
    )
    types = {s.site_type for s in sites}
    assert {"atop", "bridge", "hollow"} <= types
    topo = get_unified_sites(
        slab, material_type="slab", site_generator="topology", n_jobs=1
    )
    assert len(sites) == len(topo)

    # Periodic translation across cell boundary preserves site count and types.
    shifted = slab.copy()
    shifted.positions += np.array([1.35, 1.35, 0.0], dtype=float)
    shifted_sites = get_unified_sites(
        shifted, material_type="slab", site_generator="rolling_probe", n_jobs=1
    )
    assert len(shifted_sites) == len(sites)
    assert {s.site_type for s in shifted_sites} == types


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
    assert any(pair is not None for pair, _reason in results)


def test_nanoparticle_sites_are_external():
    atoms = make_nanoparticle()
    sites = get_unified_sites(
        atoms, material_type="nanoparticle", site_generator="rolling_probe", n_jobs=1
    )
    assert sites
    com = np.mean(atoms.get_positions(), dtype=float, axis=0)
    r_hull = float(np.max(np.linalg.norm(atoms.get_positions() - com, axis=1)))
    for s in sites:
        r = float(np.linalg.norm(np.asarray(s.xyz, dtype=float) - com))
        assert r > 0.5 * r_hull


def test_rolling_probe_placement_materialization_on_slab():
    ads = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]])
    atoms = make_slab()
    cfg = AdsorptionConfig(
        site_generator="rolling_probe",
        num_placements=8,
        num_conformers=1,
        n_jobs=1,
        slab_relaxation_mode="none",
    )
    specs = enumerate_placement_specs(
        [ads], atoms, cfg, smiles="C=O", n_desired=8, material_type="slab"
    )
    assert specs
    results = generate_placements_from_specs(
        specs, [ads], atoms, cfg, smiles="C=O", material_type="slab"
    )
    ok = [pair for pair, _reason in results if pair is not None]
    assert len(ok) >= 6, f"only {len(ok)}/{len(results)} CO placements succeeded"
    from metalsurfer.placement.geometry import check_initial_placement_distance

    z_top = float(np.max(atoms.get_positions()[:, 2]))
    for placed, _desc in ok:
        pos = np.asarray(placed.get_positions(), dtype=float)
        assert pos.shape == (len(ads), 3)
        assert np.all(np.isfinite(pos))
        assert float(np.min(pos[:, 2])) > z_top
        dist_ok, min_d, reason = check_initial_placement_distance(
            placed,
            atoms,
            min_distance=cfg.min_initial_distance,
            min_contact_ratio=cfg.min_contact_ratio,
            material_type="slab",
        )
        assert dist_ok, f"CO slab clash: {reason} (min_d={min_d})"


def test_rolling_probe_dissociative_hollows_on_slab():
    hollows = get_hollow_sites_for_adatoms(
        make_slab(nx=3, ny=3, n_layers=3),
        site_generator="rolling_probe",
        material_type="slab",
    )
    assert hollows
    assert all(s.site_type in ("hollow", "pore") for s in hollows)


@pytest.mark.parametrize(
    ("material_type", "factory"),
    MATERIAL_CASES,
)
def test_rolling_probe_same_path_on_all_materials(material_type, factory):
    sites = get_unified_sites(
        factory(),
        material_type=material_type,
        site_generator="rolling_probe",
        n_jobs=1,
    )
    assert sites
    assert {s.site_source for s in sites} <= {"rolling_probe"}
    assert all(s.tangent_basis is not None for s in sites)


def test_rolling_probe_porous_keeps_all_walls():
    """3D-periodic porous catalogs keep every wall; side_policy is ignored."""
    porous = make_porous_framework()
    assert all(porous.get_pbc())
    sites = get_unified_sites(
        porous, material_type="porous", site_generator="rolling_probe", n_jobs=1
    )
    assert sites
    assert all(s.kind in ("wall", "void") for s in sites)
    assert all(s.site_type != "pore" or s.kind == "void" for s in sites)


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
    from metalsurfer.placement.site_rolling_probe import _three_sphere_intersections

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
        build_wall_framework_setup,
        local_surface_normal,
    )

    # Regular tetrahedron (centered.T @ centered = c*I) has no support plane.
    tet = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=float,
    )
    probe = np.array([0.0, 0.0, 2.5], dtype=float)
    n0 = local_surface_normal(probe, tet)
    np.testing.assert_allclose(n0, [0.0, 0.0, 1.0], atol=1e-12)
    rot = Rotation.from_euler("xyz", [37.0, 61.0, 113.0], degrees=True).as_matrix()
    n_rot = local_surface_normal(probe @ rot.T, tet @ rot.T)
    np.testing.assert_allclose(n_rot, n0 @ rot.T, atol=1e-12)

    with pytest.raises(ValueError, match="symbols length"):
        build_wall_framework_setup(
            tet,
            np.diag([20.0, 20.0, 20.0]),
            np.array([False, False, False]),
            probe_radius=1.0,
            symbols=["Cu", "Cu"],
        )
