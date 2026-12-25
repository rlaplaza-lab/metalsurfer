"""Unified site generation, clustering and enumeration."""

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc100, fcc111, hcp0001

from metalsurfer.placement import (
    check_initial_placement_distance,
    get_unified_sites,
)
from metalsurfer.placement.site_coords import (
    _slab_normal,
    _slab_outward_normal,
    mic_support_positions,
    top_layer_mask_by_normal,
)
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
)

from ..conftest import (
    adsorption_config_factory,
    make_nanoparticle,
    make_porous_framework,
    make_slab,
    water_conformers,
)
from ._helpers import (
    _generate_placements,
    _make_site,
    _tilted_make_slab,
)


def test_get_unified_sites_rejects_empty_atoms():
    with pytest.raises(ValueError, match="at least one atom"):
        get_unified_sites(Atoms(), material_type="slab")


def test_get_unified_sites_slab_nanoparticle_porous_have_expected_metadata():
    slab_sites = get_unified_sites(make_slab(), material_type="slab")
    np_sites = get_unified_sites(make_nanoparticle(), material_type="nanoparticle")
    porous_sites = get_unified_sites(make_porous_framework(), material_type="porous")

    assert len(slab_sites) > 0
    assert len(np_sites) > 0
    assert len(porous_sites) > 0

    for sites, mat in (
        (slab_sites, "slab"),
        (np_sites, "nanoparticle"),
        (porous_sites, "porous"),
    ):
        for site in sites:
            assert site.material_type == mat
            assert site.site_source in (
                "rolling_probe",
                "voronoi_void",
                "topology_atop",
                "topology_bridge",
                "topology_hollow",
            )
            assert site.nn_distance is not None
            assert np.asarray(site.xyz).shape == (3,)
            assert np.linalg.norm(np.asarray(site.normal)) > 0.5


def test_slab_catalog_xyz_is_support_plane_anchor():
    """Wall-near Site.xyz sits in the coordinating-atom plane after unlift."""
    from ase.build import fcc111

    from metalsurfer.surface_prep import apply_material_pbc

    slab = fcc111("Pt", size=(3, 3, 3), vacuum=10.0, periodic=True)
    apply_material_pbc(slab, "slab")
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = np.asarray(slab.get_pbc(), dtype=bool)
    for plugin in ("auto", "rolling_probe", "topology"):
        sites = get_unified_sites(
            slab, material_type="slab", site_generator=plugin, n_jobs=1
        )
        assert sites
        pos = np.asarray(slab.get_positions(), dtype=float)
        for s in sites:
            assert str(s.site_type) != "pore"
            assert s.slab_indices, f"{plugin} wall-near site missing supports"
            n_hat = np.asarray(s.normal, dtype=float)
            assert float(np.linalg.norm(n_hat)) == pytest.approx(1.0, abs=1e-6)
            xyz = np.asarray(s.xyz, dtype=float)
            supp = mic_support_positions(xyz, pos, s.slab_indices, cell=cell, pbc=pbc)
            support_h = float(np.max(supp @ n_hat))
            site_h = float(np.dot(xyz, n_hat))
            assert site_h == pytest.approx(support_h, abs=1e-6)
            assert s.clearance is not None and float(s.clearance) > 0.05


def test_porous_pore_xyz_stays_in_free_volume():
    """Pore catalog vertices remain void centres (not projected to walls)."""
    sites = get_unified_sites(make_porous_framework(), material_type="porous")
    pores = [s for s in sites if str(s.site_type) == "pore"]
    assert pores
    for s in pores:
        assert s.nn_distance is not None and float(s.nn_distance) > 1.0


def test_cluster_equivalent_sites_reduces_or_keeps_sites_per_material():
    slab = make_slab()
    nanoparticle = make_nanoparticle()
    porous = make_porous_framework()

    slab_raw = get_unified_sites(slab, material_type="slab")
    np_raw = get_unified_sites(nanoparticle, material_type="nanoparticle")
    porous_raw = get_unified_sites(porous, material_type="porous")

    slab_unique = _cluster_equivalent_sites(
        slab_raw, np.asarray(slab.get_cell()), tolerance=0.05
    )
    np_unique = _cluster_equivalent_sites(
        np_raw, np.asarray(nanoparticle.get_cell()), tolerance=0.05
    )
    porous_unique = _cluster_equivalent_sites(
        porous_raw, np.asarray(porous.get_cell()), tolerance=0.05
    )

    assert 0 < len(slab_unique) <= len(slab_raw)
    assert 0 < len(np_unique) <= len(np_raw)
    assert 0 < len(porous_unique) <= len(porous_raw)


@pytest.mark.parametrize(
    "sites,expected_count",
    [
        (
            [
                _make_site(
                    [1.0, 1.0, 5.0],
                    site_type="atop",
                ),
                _make_site(
                    [1.0, 1.0, 6.0],
                    site_type="atop",
                ),
            ],
            2,
        ),
        (
            [
                _make_site(
                    [1.0, 1.0, 5.0],
                    site_type="atop",
                    env_fingerprint=(("Ni",), (), 0),
                ),
                _make_site(
                    [1.0, 1.0, 5.0],
                    site_type="atop",
                    env_fingerprint=(("Pt",), (), 0),
                ),
            ],
            2,
        ),
        (
            [
                _make_site(
                    [1.0, 1.0, 5.0],
                    site_type="atop",
                    env_fingerprint=(("Ru",), (), 0),
                ),
                _make_site(
                    [1.001, 1.001, 5.0],
                    site_type="atop",
                    env_fingerprint=(("Ru",), (), 0),
                ),
            ],
            1,
        ),
    ],
)
def test_cluster_equivalent_sites_case_matrix(sites, expected_count):
    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]])
    unique = _cluster_equivalent_sites(sites, cell, tolerance=0.05)
    assert len(unique) == expected_count


def test_slab_enumeration_and_generation_have_high_success_and_site_coverage():
    slab = make_slab()
    config = adsorption_config_factory(
        num_placements=50,
        reject_vdw_overlaps=True,
    )
    results = _generate_placements(
        water_conformers(),
        slab,
        config,
        smiles="O",
        n_desired=50,
        material_type="slab",
    )

    min_ok = max(35, int(math.ceil(0.8 * 50)))
    assert len(results) >= min_ok, (
        f"slab water generation yield too low: {len(results)}/50 (need >= {min_ok})"
    )
    visited_sites = {spec.site_index for spec, _, _ in results}
    assert len(visited_sites) >= 2
    for _spec, adsorbate, _descriptor in results:
        ok, dist, reason = check_initial_placement_distance(
            adsorbate,
            slab,
            reject_vdw_overlaps=True,
            material_type="slab",
        )
        assert ok, f"Successful placement must pass contact gates: {reason}"
        # Contact-atom min distance vs COM z_offset (see material tests).
        assert dist <= float(_descriptor.z_offset) + 0.5, (
            f"Adsorbate–surface distance should be physical, got {dist:.3f}"
        )


def test_get_unified_sites_rejects_slab_with_ttt_pbc():
    """TTT atoms with material_type=slab raise; PBC is never rewritten."""
    from metalsurfer.exceptions import GeometryValidationError

    slab = make_slab()
    assert get_unified_sites(slab, material_type="slab")
    ttt = slab.copy()
    ttt.set_pbc([True, True, True])
    with pytest.raises(GeometryValidationError, match="inconsistent with"):
        get_unified_sites(ttt, material_type="slab")


def test_get_symmetry_aware_sites_mode_follows_material_type(
    monkeypatch,
):
    """SymmetryAnalyzer mode comes from material_type, not atoms.get_pbc()."""
    from metalsurfer.placement import get_symmetry_aware_sites
    from metalsurfer.placement import site_enumeration as se
    from metalsurfer.symmetry import SymmetryAnalyzer

    captured: dict[str, str] = {}
    real_analyzer = SymmetryAnalyzer

    def _capturing(*args, **kwargs):
        analyzer = real_analyzer(*args, **kwargs)
        captured["mode"] = analyzer._mode
        return analyzer

    monkeypatch.setattr(se, "SymmetryAnalyzer", _capturing)

    slab = make_slab(nx=2, ny=2)
    raw = get_unified_sites(slab, material_type="slab")
    get_symmetry_aware_sites(
        slab, material_type="slab", raw_sites=raw, symmetry_tolerance=0.15
    )
    assert captured["mode"] == "periodic"

    np_atoms = make_nanoparticle()
    np_raw = get_unified_sites(np_atoms, material_type="nanoparticle")
    assert np_raw
    get_symmetry_aware_sites(np_atoms, material_type="nanoparticle", raw_sites=np_raw)
    assert captured["mode"] == "cluster"


def test_topology_bridges_keep_distinct_pbc_midpoints():
    """Same atom-pair interior vs boundary bridges must both survive generation."""
    from metalsurfer.placement.site_topology import _generate_slab_topology_sites

    positions = np.array(
        [
            [1.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [3.0, 3.0, 0.0],
        ],
        dtype=float,
    )
    cell = np.diag([4.0, 4.0, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    top_idx = np.arange(4, dtype=int)
    from metalsurfer.placement.site_coords import (
        periodic_accessibility_tree as _periodic_accessibility_tree,
    )

    access_tree = _periodic_accessibility_tree(positions, cell, pbc, max_distance=5.0)
    res = _generate_slab_topology_sites(
        positions,
        cell,
        pbc,
        top_idx,
        access_tree,
        symbols=["Cu"] * len(positions),
        probe_radius=1.0,
        face_sign=1.0,
    )
    bridge_xy = [
        (round(float(v[0]), 3), round(float(v[1]), 3))
        for v, src in zip(res.vertices, res.source_hints, strict=True)
        if src == "topology_bridge"
    ]
    # Interior midpoints and the distinct PBC midpoints on each boundary.
    assert (2.0, 1.0) in bridge_xy
    assert (1.0, 2.0) in bridge_xy
    assert (0.0, 1.0) in bridge_xy
    assert (1.0, 0.0) in bridge_xy


@pytest.mark.parametrize("a_len", [8.1, 16.2])
@pytest.mark.parametrize(("dx", "expected"), [(0.04, 1), (0.06, 2)])
def test_cluster_equivalent_sites_cartesian_tolerance_scales_with_cell(
    a_len, dx, expected
):
    """0.05 Å tolerance merges a pair inside it and keeps a pair just outside."""
    site_a = _make_site(
        [1.0, 1.0, 5.0],
        site_type="atop",
        env_fingerprint=(("Ru",), (), 0),
    )
    site_b = _make_site(
        [1.0 + dx, 1.0, 5.0],
        site_type="atop",
        env_fingerprint=(("Ru",), (), 0),
    )
    cell = np.array([[a_len, 0.0, 0.0], [0.0, a_len, 0.0], [0.0, 0.0, 20.0]])
    unique = _cluster_equivalent_sites([site_a, site_b], cell, tolerance=0.05)
    assert len(unique) == expected, (a_len, dx)


def test_cluster_equivalent_sites_tilted_slab_uses_in_plane_distance():
    """Clustering must use slab-plane distance, not Cartesian xy.

    Along the tilted b vector, Cartesian ``[:2]`` under-reports separation, so a
    tolerance between cart_xy and plane distance merges under the old metric and
    keeps sites distinct under the plane metric.
    """
    tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.866, -0.5],
            [0.0, 0.5, 0.866],
        ],
        dtype=float,
    )
    cell = tilt @ np.diag([8.0, 8.0, 20.0])
    n = np.cross(cell[0], cell[1])
    n = n / np.linalg.norm(n)
    along_b = cell[1] / np.linalg.norm(cell[1])

    base = np.array([2.0, 2.0, 5.0], dtype=float)
    # sep=0.5 Å along b → cart_xy≈0.285, plane=0.5; tol=0.35 discriminates.
    other = base + 0.5 * along_b
    assert np.linalg.norm((other - base)[:2]) < 0.35
    assert np.linalg.norm((other - base) - np.dot(other - base, n) * n) > 0.35

    site_a = _make_site(
        base.copy(),
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    site_b = _make_site(
        other.copy(),
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    unique = _cluster_equivalent_sites(
        [site_a, site_b], cell, tolerance=0.35, z_abs_tolerance=0.2
    )
    assert len(unique) == 2

    # Same height, truly close in-plane → still merge.
    along_a = cell[0] / np.linalg.norm(cell[0])
    near = base + 0.05 * along_a
    site_near = _make_site(
        near.copy(),
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    unique_near = _cluster_equivalent_sites(
        [site_a, site_near], cell, tolerance=0.35, z_abs_tolerance=0.2
    )
    assert len(unique_near) == 1


def test_top_layer_mask_unchanged_for_bulk_slab():
    from metalsurfer.placement.site_coords import (
        _height_along_slab_normal,
        top_layer_mask_by_normal,
    )

    slab = make_slab()
    positions = slab.get_positions()
    cell = np.array(slab.get_cell())
    tol = 0.5
    heights = _height_along_slab_normal(positions, cell)
    legacy = heights >= (float(np.max(heights)) - tol)
    layered = top_layer_mask_by_normal(positions, cell, tol)
    assert np.array_equal(legacy, layered)


def test_top_layer_mask_includes_step_terrace_for_reconstructed_surface():
    from metalsurfer.placement.site_coords import top_layer_mask_by_normal

    positions = []
    for ix in range(3):
        for iy in range(3):
            positions.append([ix * 2.7, iy * 2.7, 5.4])
    for ix in range(3):
        positions.append([ix * 2.7, 0.0, 5.0])
    for ix in range(3):
        positions.append([ix * 2.7, 0.0, 2.7])
    positions = np.asarray(positions, dtype=float)
    cell = np.array([[8.1, 0.0, 0.0], [0.0, 8.1, 0.0], [0.0, 0.0, 20.0]])
    mask = top_layer_mask_by_normal(positions, cell, 0.5)
    assert mask.sum() == 12  # 9 top + 3 step; exclude bulk at 2.7
    assert np.any(positions[mask, 2] < 5.2)
    assert not np.any(np.isclose(positions[mask, 2], 2.7))


def test_top_layer_mask_includes_step_just_outside_tol():
    """Terrace just below the primary band is included via gap rule."""
    from metalsurfer.placement.site_coords import top_layer_mask_by_normal

    positions = []
    for ix in range(3):
        for iy in range(3):
            positions.append([ix * 2.7, iy * 2.7, 5.4])
    for ix in range(3):
        positions.append([ix * 2.7, 0.0, 4.8])  # Δh = 0.6 > tol=0.5
    for ix in range(3):
        positions.append([ix * 2.7, 0.0, 2.7])
    positions = np.asarray(positions, dtype=float)
    cell = np.array([[8.1, 0.0, 0.0], [0.0, 8.1, 0.0], [0.0, 0.0, 20.0]])
    mask = top_layer_mask_by_normal(positions, cell, 0.5)
    assert mask.sum() == 12
    assert np.any(np.isclose(positions[mask, 2], 4.8))
    assert not np.any(np.isclose(positions[mask, 2], 2.7))


def test_top_layer_mask_empty_positions():
    from metalsurfer.placement.site_coords import top_layer_mask_by_normal

    mask = top_layer_mask_by_normal(
        np.empty((0, 3)),
        np.eye(3) * 10.0,
        0.5,
    )
    assert mask.shape == (0,)
    assert mask.dtype == bool


def test_hollow_order_metadata_on_slab():
    """Slab hollow sites should carry hollow_order metadata when classified as hollow."""
    sites = get_unified_sites(make_slab(), material_type="slab")
    hollow_sites = [s for s in sites if s.site_type == "hollow"]
    assert len(hollow_sites) > 0
    for site in hollow_sites:
        order = site.hollow_order
        assert order is not None, f"hollow site {site.xyz} missing hollow_order"
        assert order in (3, 4), f"unexpected hollow_order {order} at {site.xyz}"


def _rotated(atoms, angle_deg: float):
    rotated = atoms.copy()
    rotated.rotate(angle_deg, "x", rotate_cell=True)
    return rotated


@pytest.mark.parametrize(
    "slab_factory",
    [
        lambda: fcc111("Pt", (3, 3, 4), vacuum=10.0),
        lambda: fcc100("Cu", (3, 3, 4), vacuum=10.0),
        lambda: hcp0001("Ru", (3, 3, 4), vacuum=10.0),
    ],
    ids=["fcc111", "fcc100", "hcp0001"],
)
def test_slab_site_normals_are_exactly_the_slab_normal(slab_factory):
    """A k-nearest centroid tilted slab normals by up to 56°; use vacuum-outward a×b."""
    slab = slab_factory()
    cell = np.asarray(slab.get_cell(), dtype=float)
    positions = np.asarray(slab.get_positions(), dtype=float)
    expected = _slab_outward_normal(positions, cell)

    sites = get_unified_sites(slab, material_type="slab")
    assert sites

    normals = np.array([s.normal for s in sites], dtype=float)
    assert np.allclose(normals, expected, atol=1e-12)
    assert np.allclose(normals[:, 2], 1.0, atol=1e-12)


def test_rotated_slab_site_normals_follow_the_rotated_cell():
    """Normals track the vacuum-outward cell normal, not Cartesian z."""
    slab = _rotated(fcc111("Pt", (3, 3, 4), vacuum=10.0), 30.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    positions = np.asarray(slab.get_positions(), dtype=float)
    expected = _slab_outward_normal(positions, cell)
    assert abs(float(expected[2])) < 0.99

    sites = get_unified_sites(slab, material_type="slab")
    assert sites
    normals = np.array([s.normal for s in sites], dtype=float)
    assert np.allclose(normals, expected, atol=1e-12)


@pytest.mark.parametrize("size", [3, 4, 5])
def test_hollow_count_is_twice_the_top_layer_on_fcc111(size):
    """Accessibility gating is periodic: no hollow is dropped at an a/b boundary."""
    slab = fcc111("Pt", (size, size, 4), vacuum=10.0)
    positions = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_top = int(np.count_nonzero(top_layer_mask_by_normal(positions, cell, 0.5)))
    assert n_top == size * size

    sites = get_unified_sites(slab, material_type="slab")
    n_hollow = sum(1 for s in sites if s.site_type == "hollow")
    assert n_hollow == 2 * n_top


def test_fcc111_site_type_ratios_and_coordination_numbers():
    """fcc111 site-type counts and CN (coordination = len(slab_indices)).

    The library labels sites only atop/bridge/hollow (no separate fcc/hcp tag),
    so we assert the verifiable decomposition: hollow count is 2× the top-layer
    count, bridge is 3× (triangular lattice), and atop is 1×. Each site's
    coordination number is the number of nearest substrate atoms in
    ``slab_indices`` (atop=1, bridge=2, hollow=3).
    """
    slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    positions = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_top = int(np.count_nonzero(top_layer_mask_by_normal(positions, cell, 0.5)))
    sites = get_unified_sites(slab, material_type="slab")

    by_type = {
        t: [s for s in sites if s.site_type == t] for t in ("atop", "bridge", "hollow")
    }
    assert len(by_type["atop"]) == n_top
    assert len(by_type["hollow"]) == 2 * n_top
    assert len(by_type["bridge"]) == 3 * n_top

    for s in sites:
        if s.site_type == "atop":
            assert len(s.slab_indices) == 1
        elif s.site_type == "bridge":
            assert len(s.slab_indices) == 2
        elif s.site_type == "hollow":
            assert len(s.slab_indices) == 3


@pytest.mark.parametrize("size", [3, 4, 5])
def test_fcc100_site_type_ratios_and_coordination_numbers(size):
    """fcc100 merges cocircular right-triangle pairs into 4-fold hollows (CN 1/2/4).

    Each square of the (100) top layer yields one 4-fold hollow
    (``hollow_order == 4``), while suppressing the shared diagonal pseudo-bridge
    so bridges are ``2 * n_top`` and hollows are ``n_top``.
    """
    slab = fcc100("Cu", (size, size, 4), vacuum=10.0)
    positions = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_top = int(np.count_nonzero(top_layer_mask_by_normal(positions, cell, 0.5)))
    sites = get_unified_sites(slab, material_type="slab")

    by_type = {
        t: [s for s in sites if s.site_type == t] for t in ("atop", "bridge", "hollow")
    }
    assert len(by_type["atop"]) == n_top
    assert len(by_type["bridge"]) == 2 * n_top
    assert len(by_type["hollow"]) == n_top

    for s in sites:
        if s.site_type == "atop":
            assert len(s.slab_indices) == 1
        elif s.site_type == "bridge":
            assert len(s.slab_indices) == 2
        elif s.site_type == "hollow":
            assert len(s.slab_indices) == 4
            assert s.hollow_order == 4


@pytest.mark.parametrize("nx,ny", [(1, 1), (1, 2)])
def test_primitive_periodic_fcc111_slabs_enumerate_bridges_and_hollows(
    nx: int, ny: int
) -> None:
    """1×1 and 1×2 periodic slabs expand images before Delaunay/Voronoi guards."""
    slab = fcc111("Pt", (nx, ny, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    n_top = nx * ny
    sites = get_unified_sites(slab, material_type="slab")
    by_type = {
        t: [s for s in sites if s.site_type == t] for t in ("atop", "bridge", "hollow")
    }
    assert len(by_type["atop"]) == n_top
    assert len(by_type["bridge"]) == 3 * n_top
    assert len(by_type["hollow"]) == 2 * n_top


def test_unified_sites_rejects_invalid_side_policy() -> None:
    slab = fcc111("Pt", (2, 2, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    with pytest.raises(ValueError, match="side_policy"):
        get_unified_sites(slab, material_type="slab", side_policy="bogus")


def test_issue6_ni55_and_ni13_expose_atop_bridge_hollow():
    """Issue #6: NPs expose typed sites with outward normals (xyz is support-plane)."""
    from collections import Counter

    from ase.cluster import Icosahedron, Octahedron
    from scipy.spatial import ConvexHull

    from metalsurfer.placement.site_topology import _hull_signed_distances

    for name, atoms in (
        ("Ni55", Octahedron("Ni", 5, 2)),
        ("Ni13", Icosahedron("Ni", 2)),
    ):
        sites = get_unified_sites(atoms, material_type="nanoparticle")
        counts = Counter(s.site_type for s in sites)
        assert counts.get("atop", 0) > 0, name
        assert counts.get("bridge", 0) > 0, name
        assert counts.get("hollow", 0) > 0, name

        pos = np.asarray(atoms.get_positions(), dtype=float)
        hull = ConvexHull(pos)
        com = np.mean(pos, axis=0)

        for s in sites:
            idx = [int(i) for i in s.slab_indices if 0 <= int(i) < len(pos)]
            assert idx, name
            n_hat = np.asarray(s.normal, dtype=float)
            assert float(np.linalg.norm(n_hat)) == pytest.approx(1.0, abs=1e-6)
            assert float(np.dot(n_hat, np.asarray(s.xyz, dtype=float) - com)) > 0.0, (
                name
            )
            eps = float(s.clearance) if s.clearance is not None else 0.5
            probe_xyz = np.asarray(s.xyz, dtype=float) + max(eps, 0.1) * n_hat
            assert (
                float(np.max(_hull_signed_distances(probe_xyz.reshape(1, 3), hull)))
                > 0.0
            ), name


def test_nanoparticle_asymmetric_cluster_still_has_typed_sites():
    """Lopsided convex NPs use hull-facet normals, not COM-radial only."""
    from collections import Counter

    from ase.cluster import Octahedron
    from scipy.spatial import ConvexHull

    from metalsurfer.placement.site_topology import _hull_signed_distances

    atoms = Octahedron("Ni", 5, 2)
    pos = atoms.get_positions()
    # Stretch one axis and shift a corner atom so the particle is asymmetric.
    pos[:, 0] *= 1.35
    pos[np.argmax(pos[:, 0]), 0] += 1.2
    atoms.set_positions(pos)

    sites = get_unified_sites(atoms, material_type="nanoparticle")
    counts = Counter(s.site_type for s in sites)
    assert counts.get("atop", 0) > 0
    assert counts.get("bridge", 0) > 0
    assert counts.get("hollow", 0) > 0
    hull = ConvexHull(atoms.get_positions())
    com = atoms.get_positions().mean(0)
    # Catalog anchors sit on the support plane; probe along normal exits hull.
    for s in sites:
        n_hat = np.asarray(s.normal, dtype=float)
        assert float(np.linalg.norm(n_hat)) == pytest.approx(1.0, abs=1e-6)
        if s.site_type == "atop":
            assert float(np.dot(n_hat, s.xyz - com)) > 0.0
        eps = float(s.clearance) if s.clearance is not None else 0.5
        probe_xyz = np.asarray(s.xyz, dtype=float) + max(eps, 0.1) * n_hat
        assert (
            float(np.max(_hull_signed_distances(probe_xyz.reshape(1, 3), hull))) > 0.0
        )


def test_issue6_ni111_slab_counts_unchanged():
    """Issue #6 control: Ni(111) 4×4 still yields textbook 16/48/32."""
    from collections import Counter

    slab = fcc111("Ni", size=(4, 4, 4), vacuum=12.0)
    sites = get_unified_sites(slab, material_type="slab")
    counts = Counter(s.site_type for s in sites)
    assert counts.get("atop", 0) == 16
    assert counts.get("bridge", 0) == 48
    assert counts.get("hollow", 0) == 32


def test_cluster_equivalent_sites_orders_by_slab_normal_height():
    """1.2: representative ordering follows slab-normal height, never Cartesian z.

    For a tilted slab the surface normal is not Cartesian-z; the ordered
    representatives must be keyed on height along the slab normal (as computed by
    the fixed ``_slab_coord``), reproduced here independently.
    """
    from metalsurfer._geom_pbc import height_along_slab_normal, slab_plane_projectors
    from metalsurfer.placement.site_enumeration import _cluster_equivalent_sites

    slab = _tilted_make_slab()
    sites = get_unified_sites(slab, material_type="slab")
    cell = np.asarray(slab.get_cell(), dtype=float)
    clustered = _cluster_equivalent_sites(sites, cell, tolerance=0.5)
    assert len(clustered) > 0

    pinv_ab_T, _ = slab_plane_projectors(cell)

    def slab_key(s):
        xyz = np.asarray(s.xyz, dtype=float)
        frac = xyz @ pinv_ab_T
        frac = frac - np.floor(frac)
        h = float(height_along_slab_normal(xyz.reshape(1, 3), cell)[0])
        return (float(frac[0]), float(frac[1]), h, str(s.site_type))

    # The output must already be in slab-normal-height order.
    assert clustered == sorted(clustered, key=slab_key)


def test_median_nn_or_fallback_elongated_cell_avoids_self_image():
    """k=len(offsets)+1 must recover true NN; naive k=2 leaks self-images."""
    from ase.geometry import find_mic

    from metalsurfer.placement.site_coords import (
        median_nn_or_fallback as _median_nn_or_fallback,
    )

    def reference_median_nn(points, cell, pbc):
        nn = []
        for i in range(len(points)):
            _, dists = find_mic(points - points[i], cell, pbc=pbc)
            dists = np.asarray(dists, dtype=float)
            dists[i] = np.inf
            nn.append(float(np.min(dists)))
        return float(np.median(nn))

    pbc = np.array([True, True, False], dtype=bool)
    elong_cell = np.diag([3.0, 20.0, 30.0])
    elong_points = np.array([[0.0, 0.0, 5.0], [0.0, 10.0, 5.0]], dtype=float)
    got = _median_nn_or_fallback(
        np.empty(0, dtype=float),
        reference_positions=elong_points,
        cell=elong_cell,
        pbc=pbc,
    )
    expected = reference_median_nn(elong_points, elong_cell, pbc)
    assert abs(got - expected) < 1e-9
    assert abs(got - 10.0) < 1e-9, f"self-image leaked into median NN: {got}"


def test_cluster_equivalent_sites_merges_mic_neighbors_on_skewed_slab():
    """In-plane Cartesian MIC merges a boundary pair and keeps a farther pair apart."""
    cell = np.array(
        [[2.5, 0.0, 0.0], [1.25, 2.165, 0.0], [0.0, 0.0, 20.0]],
        dtype=float,
    )
    n_hat = _slab_normal(cell)
    tol = 0.05
    base = 2.0 * n_hat
    site_a = _make_site(
        base + 0.01 * cell[0],
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    site_b = _make_site(
        base + 0.995 * cell[0],
        site_type="bridge",
        env_fingerprint=(("Cu",), (), 0),
    )
    gap = float(np.linalg.norm(0.015 * cell[0]))
    assert gap < tol
    unique = _cluster_equivalent_sites(
        [site_a, site_b], cell, tolerance=tol, z_abs_tolerance=0.2
    )
    assert len(unique) == 1

    site_far = _make_site(
        base + 0.01 * cell[0] + 0.25 * cell[1] / np.linalg.norm(cell[1]),
        site_type="hollow",
        env_fingerprint=(("Cu",), (), 0),
    )
    unique_far = _cluster_equivalent_sites(
        [site_a, site_far], cell, tolerance=tol, z_abs_tolerance=0.2
    )
    assert len(unique_far) == 2


def test_cluster_equivalent_sites_anisotropic_slab_metric_bound():
    """Pairs that pass dxy/dz but exceed 1.5*tol Cartesian must still merge."""
    from metalsurfer.placement.site_enumeration import _cluster_equivalent_sites

    cell = np.diag([10.0, 10.0, 20.0])
    tol = 0.05
    z_tol = 0.5
    site_a = _make_site(
        [1.0, 1.0, 5.0],
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    site_b = _make_site(
        [1.04, 1.0, 5.10],
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    cart = float(np.linalg.norm(np.asarray(site_b.xyz) - np.asarray(site_a.xyz)))
    assert cart > 1.5 * tol
    assert cart < float(np.hypot(tol, z_tol))
    unique = _cluster_equivalent_sites(
        [site_a, site_b], cell, tolerance=tol, z_abs_tolerance=z_tol
    )
    assert len(unique) == 1

    site_far = _make_site(
        [1.04, 1.0, 5.60],
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    cart_far = float(np.linalg.norm(np.asarray(site_far.xyz) - np.asarray(site_a.xyz)))
    assert cart_far > float(np.hypot(tol, z_tol))
    unique_far = _cluster_equivalent_sites(
        [site_a, site_far], cell, tolerance=tol, z_abs_tolerance=z_tol
    )
    assert len(unique_far) == 2


def test_symmetry_aware_sites_disables_planar_for_non_positive_side_policy():
    """Two-sided slab sites keep both faces distinct under side_policy='all'."""
    from metalsurfer.placement.site_enumeration import get_symmetry_aware_sites

    slab = fcc111("Pt", (2, 2, 3), vacuum=10.0)
    raw = get_unified_sites(
        slab,
        material_type="slab",
        site_generator="rolling_probe",
        side_policy="all",
        n_jobs=1,
    )
    assert any(float(s.normal[2]) > 0.5 for s in raw)
    assert any(float(s.normal[2]) < -0.5 for s in raw)
    reduced = get_symmetry_aware_sites(
        slab,
        material_type="slab",
        raw_sites=raw,
        side_policy="all",
    )
    assert any(float(s.normal[2]) > 0.5 for s in reduced)
    assert any(float(s.normal[2]) < -0.5 for s in reduced)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"probe_radius": 0.0}, "probe_radius"),
        ({"probe_radius": -0.5}, "probe_radius"),
        ({"contact_tolerance": -0.01}, "contact_tolerance"),
        ({"void_min_clearance": 0.0}, "void_min_clearance"),
        ({"void_max_distance": 0.0}, "void_max_distance"),
    ],
)
@pytest.mark.parametrize("site_generator", ["rolling_probe", "topology"])
def test_get_unified_sites_validates_numeric_knobs_up_front(
    site_generator, kwargs, match
):
    slab = fcc111("Pt", (2, 2, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    with pytest.raises(ValueError, match=match):
        get_unified_sites(
            slab,
            material_type="slab",
            site_generator=site_generator,
            **kwargs,
        )


def test_void_max_distance_forwarded_through_adatom_and_symmetry_helpers():
    from metalsurfer.placement.site_enumeration import (
        get_hollow_sites_for_adatoms,
        get_symmetry_aware_sites,
    )

    porous = make_porous_framework()
    capped = get_hollow_sites_for_adatoms(
        porous,
        material_type="porous",
        site_generator="voronoi",
        void_max_distance=3.0,
        n_jobs=1,
    )
    uncapped = get_hollow_sites_for_adatoms(
        porous,
        material_type="porous",
        site_generator="voronoi",
        void_max_distance=None,
        n_jobs=1,
    )
    assert capped and len(capped) < len(uncapped)
    assert all(float(s.nn_distance or 0.0) <= 3.0 + 1e-6 for s in capped)

    sym_capped = get_symmetry_aware_sites(
        porous,
        material_type="porous",
        site_generator="voronoi",
        void_max_distance=3.0,
        n_jobs=1,
    )
    assert sym_capped
    assert all(float(s.nn_distance or 0.0) <= 3.0 + 1e-6 for s in sym_capped)


def test_cluster_equivalent_sites_preserves_opposing_porous_faces():
    from metalsurfer.placement.site_types import Site

    cell = np.diag([6.0, 6.0, 12.0])
    sites = [
        Site(
            xyz=np.array([1.5, 1.5, 6.0]),
            normal=np.array([0.0, 0.0, sign]),
            site_type="atop",
            slab_indices=(0,),
            material_type="porous",
            site_source="rolling_probe",
            env_fingerprint=(("C",), (0.0,), 0),
            kind="wall",
        )
        for sign in (1.0, -1.0)
    ]
    clustered = _cluster_equivalent_sites(sites, cell, tolerance=0.2)
    assert sorted(int(np.sign(s.normal[2])) for s in clustered) == [-1, 1]


def test_topology_rejects_occupied_111_hexagons_and_handles_sheared_cell():
    """Buckled (111) emits no spurious 6-fold hollows; sheared cell stays invariant."""
    from ase.build import fcc111

    from metalsurfer.surface_prep import apply_material_pbc

    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0, periodic=True)
    apply_material_pbc(slab, "slab")
    pos = slab.get_positions()
    top_z = float(np.max(pos[:, 2]))
    top_idx = [i for i, z in enumerate(pos[:, 2]) if abs(z - top_z) < 0.2]
    pos[top_idx[4], 2] += 0.15  # buckle interior atom > 0.10 Å dedup tol
    slab.set_positions(pos)
    sites = get_unified_sites(
        slab, material_type="slab", site_generator="topology", n_jobs=1
    )
    assert not any(s.site_type == "hollow" and len(s.slab_indices) == 6 for s in sites)
    # Buckled hollow anchors must sit on max(supp @ n_hat), not the 3D mean.
    for s in sites:
        if s.site_type == "hollow":
            supp_z = pos[list(s.slab_indices), 2]
            assert float(s.xyz[2]) == pytest.approx(float(np.max(supp_z)), abs=1e-5)

    for size, expected_n in (((1, 1, 3), 6), ((2, 2, 3), 24)):
        unit = fcc111("Cu", size=size, vacuum=10.0, periodic=True)
        apply_material_pbc(unit, "slab")
        base_sites = get_unified_sites(
            unit, material_type="slab", site_generator="topology", n_jobs=1
        )
        sheared = unit.copy()
        cell = sheared.get_cell().array.copy()
        cell[1] = cell[1] + 2.0 * cell[0]
        sheared.set_cell(cell, scale_atoms=False)
        sheared.wrap()
        sheared_sites = get_unified_sites(
            sheared, material_type="slab", site_generator="topology", n_jobs=1
        )
        assert len(sheared_sites) == len(base_sites) == expected_n


# ---------------------------------------------------------------------------
# Nanoparticle & small-top-layer topology helpers (merged from test_site_np)
# ---------------------------------------------------------------------------


def test_try_delaunay_accepts_three_and_rejects_degenerate():
    from metalsurfer.placement.site_topology import try_delaunay

    tri = try_delaunay(np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]))
    assert tri is not None and tri.simplices.shape == (1, 3)
    for pts in (
        np.empty((0, 2), dtype=float),
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
    ):
        assert try_delaunay(pts) is None


def test_get_unified_sites_three_atom_top_layer_has_bridge_and_hollow():
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    z = slab.get_positions()[:, 2]
    top = np.nonzero(np.isclose(z, np.max(z)))[0]
    assert len(top) == 4
    del slab[int(top[-1])]
    assert len(np.nonzero(np.isclose(slab.get_positions()[:, 2], np.max(z)))[0]) == 3

    sites = get_unified_sites(slab, material_type="slab", site_generator="topology")
    sources = {s.site_source for s in sites}
    assert {"topology_bridge", "topology_hollow"} <= sources
    auto_sites = get_unified_sites(slab, material_type="slab")
    assert {"atop", "bridge", "hollow"} <= {s.site_type for s in auto_sites}


def test_nanoparticle_faceted_nanorod_preserves_hull_facet_normals() -> None:
    """Elongated nanorod side-wall sites use facet normals, not radial site - com."""
    a = 2.7
    coords = [
        [ix * a, iy * a, iz * a]
        for ix in range(2)
        for iy in range(2)
        for iz in range(6)
    ]
    rod = Atoms(
        ["Pt"] * len(coords),
        positions=coords,
        cell=[30.0, 30.0, 40.0],
        pbc=False,
    )
    rod.center()
    sites = get_unified_sites(
        rod, material_type="nanoparticle", site_generator="topology"
    )
    assert sites
    com = np.mean(rod.get_positions(), axis=0)
    side_hollows = [
        s
        for s in sites
        if s.site_type == "hollow"
        and abs(float(s.xyz[2] - com[2])) > 3.5
        and max(abs(float(s.xyz[0] - com[0])), abs(float(s.xyz[1] - com[1]))) > 1.0
    ]
    assert side_hollows
    for s in side_hollows:
        assert abs(float(s.normal[2])) < 1e-6


def test_dimer_bridge_normal_perpendicular_and_yz_plane_canonical():
    """Dimer bridge normal is perpendicular to bond; YZ-plane cluster has canonical +x normal."""
    from metalsurfer.placement.site_topology import _fallback_cluster_normals

    dimer = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    sites = get_unified_sites(dimer, material_type="nanoparticle")
    bridges = [s for s in sites if s.site_type == "bridge"]
    assert bridges
    bond_dir = np.array([1.0, 0.0, 0.0])
    for b in bridges:
        assert abs(float(np.dot(b.normal, bond_dir))) < 1e-6

    yz_tri = np.array([[0.0, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]])
    nrms = _fallback_cluster_normals(yz_tri)
    assert np.allclose(nrms, np.array([[1.0, 0.0, 0.0]] * 3))
