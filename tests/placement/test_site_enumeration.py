"""Unified site generation, clustering and enumeration."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc100, fcc111, hcp0001

from metalsurfer._geom_pbc import (
    slab_normal,
    slab_outward_normal,
)
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import get_unified_sites
from metalsurfer.placement.site_coords import top_layer_mask_by_normal
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
    _get_hollow_sites_for_adatoms,
)

from ..conftest import (
    make_nanoparticle,
    make_porous_framework,
    make_slab,
)
from ._helpers import (
    _make_site,
    _tilted_make_slab,
)


def test_get_unified_sites_rejects_empty_atoms():
    with pytest.raises(ValueError, match="at least one atom"):
        get_unified_sites(Atoms(), material_type="slab")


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


@pytest.mark.parametrize(
    ("material_type", "factory", "bad_pbc"),
    [
        ("slab", make_slab, [True, True, True]),
        ("nanoparticle", make_nanoparticle, [True, False, False]),
        ("porous", make_porous_framework, [True, True, False]),
    ],
)
def test_get_unified_sites_rejects_mismatched_pbc(material_type, factory, bad_pbc):
    """Mismatched atoms PBC raises GeometryValidationError; PBC is never rewritten."""
    from metalsurfer.exceptions import GeometryValidationError

    atoms = factory()
    assert get_unified_sites(atoms, material_type=material_type)
    bad = atoms.copy()
    bad.set_pbc(bad_pbc)
    with pytest.raises(GeometryValidationError, match="inconsistent with"):
        get_unified_sites(bad, material_type=material_type)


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
    unique = _cluster_equivalent_sites([site_a, site_b], cell, tolerance=0.35)
    assert len(unique) == 2

    # Same height, truly close in-plane → still merge.
    along_a = cell[0] / np.linalg.norm(cell[0])
    near = base + 0.05 * along_a
    site_near = _make_site(
        near.copy(),
        site_type="atop",
        env_fingerprint=(("Cu",), (), 0),
    )
    unique_near = _cluster_equivalent_sites([site_a, site_near], cell, tolerance=0.35)
    assert len(unique_near) == 1


def test_top_layer_mask_unchanged_for_bulk_slab():
    slab = make_slab()
    positions = slab.get_positions()
    cell = np.array(slab.get_cell())
    tol = 0.5
    heights = positions @ slab_normal(cell)
    legacy = heights >= (float(np.max(heights)) - tol)
    layered = top_layer_mask_by_normal(positions, cell, tol)
    assert np.array_equal(legacy, layered)


@pytest.mark.parametrize("step_z", [5.0, 4.8], ids=["inside_tol", "gap_rule"])
def test_top_layer_mask_includes_step_terrace(step_z):
    """Step terraces inside tol or within the gap rule are included; bulk excluded."""
    positions = (
        [[ix * 2.7, iy * 2.7, 5.4] for ix in range(3) for iy in range(3)]
        + [[ix * 2.7, 0.0, step_z] for ix in range(3)]
        + [[ix * 2.7, 0.0, 2.7] for ix in range(3)]
    )
    positions_arr = np.asarray(positions, dtype=float)
    cell = np.array([[8.1, 0.0, 0.0], [0.0, 8.1, 0.0], [0.0, 0.0, 20.0]])
    mask = top_layer_mask_by_normal(positions_arr, cell, 0.5)
    assert mask.sum() == 12  # 9 top + 3 step; exclude bulk at 2.7
    assert np.any(np.isclose(positions_arr[mask, 2], step_z))
    assert not np.any(np.isclose(positions_arr[mask, 2], 2.7))


def test_top_layer_mask_empty_positions():

    mask = top_layer_mask_by_normal(
        np.empty((0, 3)),
        np.eye(3) * 10.0,
        0.5,
    )
    assert mask.shape == (0,)
    assert mask.dtype == bool


@pytest.mark.parametrize(
    ("slab_factory", "angle_deg"),
    [
        (lambda: fcc111("Pt", (3, 3, 4), vacuum=10.0), 0.0),
        (lambda: fcc100("Cu", (3, 3, 4), vacuum=10.0), 0.0),
        (lambda: hcp0001("Ru", (3, 3, 4), vacuum=10.0), 0.0),
        (lambda: fcc111("Pt", (3, 3, 4), vacuum=10.0), 30.0),
    ],
    ids=["fcc111", "fcc100", "hcp0001", "fcc111-rot30"],
)
def test_slab_site_normals_follow_outward_cell_normal(slab_factory, angle_deg):
    """Normals track the vacuum-outward a×b cell normal even when rotated."""
    slab = slab_factory()
    if angle_deg:
        slab = slab.copy()
        slab.rotate(angle_deg, "x", rotate_cell=True)
    cell = np.asarray(slab.get_cell(), dtype=float)
    positions = np.asarray(slab.get_positions(), dtype=float)
    expected = slab_outward_normal(positions, cell)
    if angle_deg:
        assert abs(float(expected[2])) < 0.99

    sites = get_unified_sites(slab, material_type="slab")
    assert sites
    normals = np.array([s.normal for s in sites], dtype=float)
    assert np.allclose(normals, expected, atol=1e-12)
    if not angle_deg:
        assert np.allclose(normals[:, 2], 1.0, atol=1e-12)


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


def test_cluster_equivalent_sites_orders_by_slab_normal_height():
    """1.2: representative ordering follows slab-normal height, never Cartesian z.

    For a tilted slab the surface normal is not Cartesian-z; the ordered
    representatives must be keyed on height along the slab normal (as computed by
    the fixed ``_slab_coord``), reproduced here independently.
    """
    slab = _tilted_make_slab()
    sites = get_unified_sites(slab, material_type="slab")
    cell = np.asarray(slab.get_cell(), dtype=float)
    clustered = _cluster_equivalent_sites(sites, cell, tolerance=0.5)
    assert len(clustered) > 0

    pinv_ab_T = np.linalg.pinv(cell[:2])
    n_hat = slab_normal(cell)

    def slab_key(s):
        xyz = np.asarray(s.xyz, dtype=float)
        frac = xyz @ pinv_ab_T
        frac = frac - np.floor(frac)
        h = float(xyz @ n_hat)
        return (float(frac[0]), float(frac[1]), h, str(s.site_type))

    # The output must already be in slab-normal-height order.
    assert clustered == sorted(clustered, key=slab_key)


def test_framework_median_nn_elongated_cell_includes_periodic_self_image():
    """Periodic cells include shortest non-zero self-image lattice vector in NN."""
    from metalsurfer.placement.site_coords import framework_median_nn

    pbc = np.array([True, True, False], dtype=bool)
    elong_cell = np.diag([3.0, 20.0, 30.0])
    # Two atoms 10 Å apart along y, with periodic self-image at a = 3.0 Å.
    elong_points = np.array([[0.0, 0.0, 5.0], [0.0, 10.0, 5.0]], dtype=float)
    got = framework_median_nn(elong_points, elong_cell, pbc)
    assert abs(got - 3.0) < 1e-9

    # When another atom is closer than the shortest lattice vector, it wins.
    close_points = np.array([[0.0, 0.0, 5.0], [0.0, 2.0, 5.0]], dtype=float)
    got_close = framework_median_nn(close_points, elong_cell, pbc)
    assert abs(got_close - 2.0) < 1e-9


def test_cluster_equivalent_sites_merges_mic_neighbors_on_skewed_slab():
    """In-plane Cartesian MIC merges a boundary pair and keeps a farther pair apart."""
    cell = np.array(
        [[2.5, 0.0, 0.0], [1.25, 2.165, 0.0], [0.0, 0.0, 20.0]],
        dtype=float,
    )
    n_hat = slab_normal(cell)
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
    unique = _cluster_equivalent_sites([site_a, site_b], cell, tolerance=tol)
    assert len(unique) == 1

    site_far = _make_site(
        base + 0.01 * cell[0] + 0.25 * cell[1] / np.linalg.norm(cell[1]),
        site_type="hollow",
        env_fingerprint=(("Cu",), (), 0),
    )
    unique_far = _cluster_equivalent_sites([site_a, site_far], cell, tolerance=tol)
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
    from metalsurfer.placement.site_enumeration import get_symmetry_aware_sites

    porous = make_porous_framework()
    capped = _get_hollow_sites_for_adatoms(
        porous,
        AdsorptionConfig(
            site_generator="voronoi",
            binding_distance_threshold=3.0,
            n_jobs=1,
        ),
        material_type="porous",
    )
    uncapped = _get_hollow_sites_for_adatoms(
        porous,
        AdsorptionConfig(
            site_generator="voronoi",
            binding_distance_threshold=20.0,
            n_jobs=1,
        ),
        material_type="porous",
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
    cell = np.diag([6.0, 6.0, 12.0])
    sites = [
        _make_site(
            [1.5, 1.5, 6.0],
            site_type="atop",
            source="rolling_probe",
            normal=[0.0, 0.0, sign],
            slab_indices=(0,),
            material_type="porous",
            env_fingerprint=(("C",), (0.0,), 0),
            kind="wall",
        )
        for sign in (1.0, -1.0)
    ]
    clustered = _cluster_equivalent_sites(sites, cell, tolerance=0.2)
    assert sorted(int(np.sign(s.normal[2])) for s in clustered) == [-1, 1]


def test_topology_rejects_occupied_111_hexagons_and_handles_sheared_cell():
    """Buckled (111) emits no spurious 6-fold hollows; sheared cell stays invariant."""
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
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
        unit.set_pbc([True, True, False])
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


def test_cluster_equivalent_sites_preserves_higher_clearance_void():
    """Greedy clustering keeps the higher-clearance void center regardless of xyz order."""
    from metalsurfer.placement.site_enumeration import _cluster_equivalent_sites
    from metalsurfer.placement.site_types import Site

    low_clr = Site(
        xyz=np.array([1.0, 5.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        slab_indices=(),
        material_type="porous",
        site_source="voronoi_void",
        env_fingerprint=((), (), 0),
        nn_distance=2.4,
        clearance=1.6,
        kind="void",
    )
    high_clr = Site(
        xyz=np.array([1.3, 5.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        slab_indices=(),
        material_type="porous",
        site_source="voronoi_void",
        env_fingerprint=((), (), 0),
        nn_distance=3.2,
        clearance=2.4,
        kind="void",
    )
    clustered = _cluster_equivalent_sites(
        [low_clr, high_clr], cell=np.diag([10.0, 10.0, 10.0]), tolerance=0.5
    )
    assert len(clustered) == 1
    assert clustered[0].clearance == pytest.approx(2.4)
    np.testing.assert_allclose(clustered[0].xyz, [1.3, 5.0, 5.0])


def test_topology_per_site_probe_lift_rejects_buried_o_under_h_with_zr():
    """Per-site probe lift rejects O buried beneath H even when heavy Zr sets global max_r."""
    cell = np.diag([8.0, 8.0, 20.0])
    # Zr at (0,0,5) has r=1.75; O at (4,4,5) has r=0.66 with H directly above at (4,4,6.0).
    # Global max_r lift would place O's probe at z=5+2.75=7.75 (clearing H at z=6.0);
    # per-site lift places O's probe at z=5+1.66=6.66, which clashes with H (d=0.66-0.31=0.35 < 1.0).
    slab = Atoms(
        "ZrOH",
        positions=[[0.0, 0.0, 5.0], [4.0, 4.0, 5.0], [4.0, 4.0, 6.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    sites = get_unified_sites(
        slab,
        material_type="slab",
        site_generator="topology",
        top_layer_tolerance=1.5,
        n_jobs=1,
    )
    atop_indices = {s.slab_indices[0] for s in sites if s.site_type == "atop"}
    assert 0 in atop_indices  # exposed Zr
    assert 2 in atop_indices  # exposed H
    assert 1 not in atop_indices  # buried O must be rejected


def test_topology_fcc110_emits_first_to_second_layer_bridges():
    """Open-facet fcc(110) topology emits tilted 1st-to-2nd-layer bridges."""
    from ase.build import fcc110

    slab = fcc110("Cu", (2, 2, 4), vacuum=10.0)
    slab.set_pbc([True, True, False])
    sites = get_unified_sites(
        slab, material_type="slab", site_generator="topology", n_jobs=1
    )
    pos = np.asarray(slab.get_positions(), dtype=float)
    tilted_bridges = [
        s
        for s in sites
        if s.site_type == "bridge"
        and len(s.slab_indices) == 2
        and abs(float(pos[s.slab_indices[0], 2] - pos[s.slab_indices[1], 2])) > 0.5
    ]
    assert len(tilted_bridges) == 16


def test_topology_linear_pt3_cluster_emits_bridges_orthogonal_to_bond():
    """Linear Pt3 cluster emits topology bridge sites with normals orthogonal to the bond."""
    pt3 = Atoms(
        "Pt3",
        positions=[[-2.7, 0.0, 0.0], [0.0, 0.0, 0.0], [2.7, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    sites = get_unified_sites(
        pt3, material_type="nanoparticle", site_generator="topology", n_jobs=1
    )
    bridges = [s for s in sites if s.site_type == "bridge"]
    assert len(bridges) == 2
    bond_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    for b in bridges:
        assert abs(float(np.dot(b.normal, bond_axis))) < 1e-6


def test_site_topology_hex_ring_and_planar_quad_primitives():
    """Direct unit tests for site_topology hex-ring and planar-quad hollow detectors."""
    from metalsurfer.placement.site_topology import (
        _build_simplex_edge_graph,
        _chordless_planar_6rings,
        _merge_delaunay_quads,
    )

    # Regular planar hexagon in xy-plane with bond length 1.42 A (graphene ring).
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    hex_pts = np.column_stack(
        [1.42 * np.cos(angles), 1.42 * np.sin(angles), np.zeros(6)]
    )
    adj = {i: {(i - 1) % 6, (i + 1) % 6} for i in range(6)}
    rings = _chordless_planar_6rings(adj, hex_pts, planar_tol=0.1)
    assert len(rings) == 1
    assert set(rings[0]) == {0, 1, 2, 3, 4, 5}

    # Occupied center atom suppresses the 6-ring hollow.
    occ_pts = np.vstack([hex_pts, [[0.0, 0.0, 0.0]]])
    assert (
        _chordless_planar_6rings(adj, occ_pts, planar_tol=0.1, min_center_dist=0.5)
        == []
    )

    # Planar square (fcc 100 unit) split into two triangles merges into one 4-fold quad.
    sq_pts = np.array(
        [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 2.5, 0.0], [0.0, 2.5, 0.0]],
        dtype=float,
    )
    simplices = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    graph = _build_simplex_edge_graph(simplices, sq_pts)
    assert graph is not None
    median_nn1, _tree, valid_edges, _valid_tris, edge_to_tris = graph
    assert median_nn1 == pytest.approx(2.5)
    merged_tris, suppressed_diags, merged_quads = _merge_delaunay_quads(
        edge_to_tris, valid_edges, sq_pts, bridge_cutoff=3.0
    )
    assert merged_tris == {0, 1}
    assert len(suppressed_diags) == 1
    assert len(merged_quads) == 1
    assert set(merged_quads[0]) == {0, 1, 2, 3}


@pytest.mark.parametrize("margin", [0.1, None])
def test_site_enumeration_rebuilds_narrow_margin_periodic_tree(monkeypatch, margin):
    """Periodic batch with accessibility_tree_margin < req_margin or None triggers tree rebuild."""
    from scipy.spatial import KDTree

    import metalsurfer.placement.site_enumeration as enum_mod
    from metalsurfer.placement.site_types import SiteCandidateBatch

    cell = np.diag([10.0, 10.0, 10.0])
    atoms = Atoms("Pt", positions=[[0.2, 5.0, 5.0]], cell=cell, pbc=[True, True, True])
    # Primary-only tree has no periodic images; candidate sits at x=9.8 (0.4 Å from x=10.2 image).
    narrow_tree = KDTree(np.asarray(atoms.get_positions(), dtype=float))

    class _MarginPlugin:
        name = "margin_stub"

        def generate(self, ctx):
            return SiteCandidateBatch(
                vertices=np.array([[9.8, 5.0, 5.0]], dtype=float),
                source_hints=["voronoi_void"],
                atom_indices=[()],
                normals=np.array([[1.0, 0.0, 0.0]], dtype=float),
                clearances=np.array([0.4], dtype=float),
                accessibility_tree=narrow_tree,
                accessibility_tree_margin=margin,
            )

    rebuild_calls: list[float] = []
    real_tree_fn = enum_mod.periodic_accessibility_tree

    def _spy_tree(positions, cell_arg, pbc_arg, max_distance):
        rebuild_calls.append(float(max_distance))
        return real_tree_fn(positions, cell_arg, pbc_arg, max_distance)

    monkeypatch.setattr(
        enum_mod, "resolve_site_generators", lambda *a, **kw: (_MarginPlugin(),)
    )
    monkeypatch.setattr(enum_mod, "periodic_accessibility_tree", _spy_tree)

    sites = get_unified_sites(
        atoms,
        material_type="porous",
        probe_radius=1.0,
        void_min_clearance=1.5,
        void_max_distance=4.0,
    )
    assert len(sites) == 1
    assert rebuild_calls == [pytest.approx(5.5)]
    # Rebuilt periodic tree sees the periodic image at x=10.2 -> distance 0.4 Å (not 9.6 Å).
    assert sites[0].nn_distance == pytest.approx(0.4, abs=1e-6)


@pytest.mark.parametrize(
    ("material_type", "pbc"),
    [("slab", [True, True, False]), ("porous", [True, True, True])],
)
def test_get_unified_sites_rejects_degenerate_zero_volume_periodic_cell(
    material_type, pbc
):
    """Degenerate zero-volume periodic cell raises GeometryValidationError."""
    from metalsurfer.exceptions import GeometryValidationError

    atoms = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.zeros((3, 3), dtype=float),
        pbc=pbc,
    )
    with pytest.raises(GeometryValidationError, match="degenerate"):
        get_unified_sites(atoms, material_type=material_type)
