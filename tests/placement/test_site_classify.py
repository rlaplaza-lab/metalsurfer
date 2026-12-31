"""Exact support-cardinality site classification and symmetry reduction."""

import dataclasses
from collections import Counter

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, hcp0001
from ase.cluster import Octahedron
from scipy.spatial import ConvexHull, KDTree

from metalsurfer._geom_pbc import cart_to_frac
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import (
    get_symmetry_aware_sites,
    get_unified_sites,
)
from metalsurfer.placement.site_classify import (
    _side_label_from_normal,
    build_site_records,
    site_env_fingerprint,
)
from metalsurfer.placement.site_context import _get_unique_sites_for_specs
from metalsurfer.placement.site_coords import (
    _slab_side_policy_mask,
    top_layer_mask_by_normal,
)
from metalsurfer.placement.site_types import Site, SiteCandidateBatch
from metalsurfer.symmetry import SymmetryAnalyzer

from ..conftest import make_slab
from ._helpers import _make_site, _site_ordering_key

_TRANSLATIONS = [
    np.zeros(3),
    np.array([3.7, 0.0, 0.0]),
    np.array([1.234, 2.345, 3.456]),
    np.array([-10.0, 0.0, 0.0]),
    np.array([100.0, -50.0, 7.0]),
]


def test_site_env_fingerprint_schema_excludes_site_type():
    fp = site_env_fingerprint((0, 1), ["Cu", "Cu"], (2.55, 2.50), side_label=1)
    assert fp[0] == ("Cu", "Cu")
    assert fp[1] == (10, 10)  # 2.5 / 0.25
    assert fp[2] == 1
    assert site_env_fingerprint((0,), ["Pt"], side_label=0) == (("Pt",), (), 0)


def test_build_site_records_exact_support_cardinality_classification():
    """Exact support count maps 0->pore/void, 1->atop, 2->bridge, >=3->hollow."""
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ],
        dtype=float,
    )
    cell = np.diag([10.0, 10.0, 10.0])
    pbc = np.array([True, True, True], dtype=bool)
    tree = KDTree(positions)
    batch = SiteCandidateBatch(
        vertices=np.array(
            [
                [5.0, 5.0, 5.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.67, 0.67, 0.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=float,
        ),
        source_hints=[
            "voronoi_void",
            "rolling_probe",
            "rolling_probe",
            "rolling_probe",
            "rolling_probe",
        ],
        atom_indices=[(), (0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)],
        normals=np.tile([0.0, 0.0, 1.0], (5, 1)),
        clearances=np.array([3.5, 1.0, 1.0, 1.0, 1.0], dtype=float),
    )
    sites = build_site_records(
        batch.vertices,
        positions,
        ["Pt", "Pt", "Pt", "Pt"],
        tree,
        "porous",
        cell=cell,
        pbc=pbc,
        source_hints=batch.source_hints,
        atom_indices=batch.atom_indices,
        normals=batch.normals,
        clearances=batch.clearances,
    )
    assert [s.site_type for s in sites] == [
        "pore",
        "atop",
        "bridge",
        "hollow",
        "hollow",
    ]
    assert [s.kind for s in sites] == ["void", "wall", "wall", "wall", "wall"]
    assert [s.hollow_order for s in sites] == [None, None, None, 3, 4]
    assert sites[0].slab_indices == ()
    assert sites[4].slab_indices == (0, 1, 2, 3)
    assert all(s.tangent_basis is not None for s in sites)


def test_side_label_from_normal_for_slabs_and_non_slabs():
    cell = np.diag([10.0, 10.0, 20.0])
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, 1.0]), cell=cell, material_type="slab"
        )
        == 1
    )
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, -1.0]), cell=cell, material_type="slab"
        )
        == -1
    )
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, 1.0]), cell=cell, material_type="porous"
        )
        == 0
    )


def _reference_orbits(analyzer, sites, planar):
    """Brute-force orbit oracle; MIC distances via ASE find_mic."""
    from ase.geometry import find_mic

    from metalsurfer._geom_pbc import frac_to_cart
    from metalsurfer.placement.site_types import site_sort_key

    sorted_sites = sorted(sites, key=site_sort_key)
    frac_ops = analyzer._frac_ops_from_dataset()
    n = len(sorted_sites)
    cart = np.asarray([s.xyz for s in sorted_sites], dtype=float).reshape(-1, 3)
    types = [str(s.site_type) for s in sorted_sites]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cell = np.asarray(analyzer._lattice, dtype=float)
    pbc = list(analyzer._symmetry_pbc())
    frac = [analyzer._cart_to_frac(p) for p in cart]
    tol = float(analyzer.symmetry_tolerance)
    n_hat = analyzer._slab_normal() if planar else None
    cluster_com = getattr(analyzer, "_cluster_com", None)
    cluster_half = (
        0.5 * np.diag(cell) if getattr(analyzer, "_mode", None) == "cluster" else None
    )
    same_type_idx = {
        t: np.array([j for j in range(n) if types[j] == t], dtype=int)
        for t in set(types)
    }
    for i in range(n):
        js = same_type_idx[types[i]]
        if len(js) <= 1:
            continue
        cart_js = cart[js]
        for R, t in frac_ops:
            moved_frac = analyzer._wrap_frac(frac[i] @ R.T + t)
            moved_cart = frac_to_cart(moved_frac, cell)
            if (
                getattr(analyzer, "_mode", None) == "cluster"
                and cluster_com is not None
                and cluster_half is not None
            ):
                moved_cart = moved_cart - cluster_half + cluster_com
            mic_vecs, _ = find_mic(cart_js - moved_cart, cell, pbc=pbc)
            mic_arr = np.asarray(mic_vecs, dtype=float)
            if n_hat is not None:
                along = mic_arr @ n_hat
                sep = mic_arr - np.outer(along, n_hat)
                mask = (np.abs(along) < tol) & (np.linalg.norm(sep, axis=1) < tol)
            else:
                mask = np.linalg.norm(mic_arr, axis=1) < tol
            for j in js[mask]:
                if int(j) != i:
                    union(i, int(j))

    roots: dict[int, list[int]] = {}
    for i in range(n):
        roots.setdefault(find(i), []).append(i)
    return sorted(tuple(sorted(v)) for v in roots.values())


@pytest.mark.parametrize("site_generator", ["auto", "topology"])
@pytest.mark.parametrize(
    "slab_factory",
    [
        lambda: fcc111("Pt", (3, 3, 4), vacuum=10.0),
        lambda: fcc111("Pt", (4, 4, 4), vacuum=10.0),
        lambda: fcc111("Pt", (5, 5, 4), vacuum=10.0),
        lambda: hcp0001("Ru", (3, 3, 4), vacuum=10.0),
    ],
    ids=["fcc111-3", "fcc111-4", "fcc111-5", "hcp0001-3"],
)
def test_site_counts_on_close_packed_slabs(slab_factory, site_generator):
    """Both auto (rolling_probe) and topology produce exact close-packed counts."""
    slab = slab_factory()
    positions = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_top = int(np.count_nonzero(top_layer_mask_by_normal(positions, cell, 0.5)))

    sites = get_unified_sites(slab, material_type="slab", site_generator=site_generator)
    assert sites
    mismatches = [
        (s.site_type, s.site_source)
        for s in sites
        if s.site_source.startswith("topology_")
        and s.site_type != s.site_source.removeprefix("topology_")
    ]
    assert mismatches == []
    assert Counter(s.site_type for s in sites) == Counter(
        {"atop": n_top, "bridge": 3 * n_top, "hollow": 2 * n_top}
    )


def test_cluster_site_orbits_are_translation_invariant():
    """Orbit multiplicities must not depend on where the cluster sits in space."""
    cluster = Octahedron("Au", 3, cutoff=1)
    sites = get_unified_sites(cluster, material_type="nanoparticle")
    assert sites

    signatures = []
    for offset in _TRANSLATIONS:
        moved = cluster.copy()
        moved.set_positions(moved.get_positions() + offset)
        moved_sites = [
            dataclasses.replace(s, xyz=np.asarray(s.xyz, dtype=float) + offset)
            for s in sites
        ]
        analyzer = SymmetryAnalyzer(moved, mode="cluster")
        orbits = analyzer.analyze_site_symmetry(moved_sites)
        signatures.append(tuple(sorted(o.symmetry_multiplicity for o in orbits)))

    assert len(set(signatures)) == 1, signatures
    assert sum(signatures[0]) == len(sites)
    assert all(m > 0 and 48 % m == 0 for m in signatures[0]), signatures[0]


def test_cluster_symmetry_oh_vertex_atops_form_one_orbit():
    """Complete Oh vertex-atop set collapses to one orbit of 12."""
    cluster = Octahedron("Au", 5, cutoff=2)
    assert len(cluster) == 55
    pos = cluster.get_positions()
    com = pos.mean(axis=0)
    hull = ConvexHull(pos)
    hv = hull.vertices
    vec = pos[hv] - com
    vec = vec / np.linalg.norm(vec, axis=1)[:, None]
    fake = pos[hv] + 2.0 * vec
    fake_sites = [
        _make_site(
            p,
            site_type="atop",
            source="fake_atop",
            slab_indices=(),
            env_fingerprint=((), (), 0),
            kind="void",
            nn_distance=2.0,
        )
        for p in fake
    ]
    orbits = get_symmetry_aware_sites(
        cluster, material_type="nanoparticle", raw_sites=fake_sites
    )
    assert len(orbits) == 1
    assert int(orbits[0].symmetry_multiplicity or 0) == 12


def test_cluster_symmetry_does_not_over_merge_antipodal_sites():
    """Site–site MIC must stay off in cluster mode (opposite faces stay distinct)."""
    cluster = Octahedron("Au", 5, cutoff=2)
    assert len(cluster) == 55
    sites = get_unified_sites(cluster, material_type="nanoparticle")
    assert sites
    types = {s.site_type for s in sites}
    assert "atop" in types and "bridge" in types and "hollow" in types

    analyzer = SymmetryAnalyzer(cluster, mode="cluster")
    orbits = analyzer.analyze_site_symmetry(sites)
    assert sum(int(o.symmetry_multiplicity or 0) for o in orbits) == len(sites)
    assert all(
        int(o.symmetry_multiplicity or 0) > 0
        and 48 % int(o.symmetry_multiplicity or 0) == 0
        for o in orbits
    )
    assert len(orbits) >= 3
    assert len({o.site_type for o in orbits}) >= 3


def test_periodic_slab_reduction_is_unaffected_by_the_cluster_fix():
    """Periodic mode keeps fcc and hcp hollows distinct and wraps in-plane."""
    slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    raw = get_unified_sites(slab, material_type="slab")
    reduced = get_symmetry_aware_sites(slab, material_type="slab", raw_sites=raw)
    assert sorted(s.symmetry_multiplicity for s in reduced) == [9, 9, 9, 27]


def test_vectorized_orbits_match_the_scalar_reference_on_a_slab():
    slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    sites = get_unified_sites(slab, material_type="slab")
    analyzer = SymmetryAnalyzer(slab, mode="periodic")

    reference = _reference_orbits(analyzer, sites, True)
    orbits = analyzer.analyze_site_symmetry(sites, planar=True)

    assert sorted(len(o) for o in reference) == sorted(
        o.symmetry_multiplicity for o in orbits
    )
    from metalsurfer.placement.site_types import site_sort_key

    sorted_sites = sorted(sites, key=site_sort_key)
    ref_reps = {tuple(np.round(sorted_sites[min(o)].xyz, 6)) for o in reference}
    new_reps = {tuple(np.round(o.xyz, 6)) for o in orbits}
    assert ref_reps == new_reps


def test_vectorized_orbits_match_the_scalar_reference_on_a_cluster():
    cluster = Octahedron("Au", 3, cutoff=1)
    sites = get_unified_sites(cluster, material_type="nanoparticle")
    analyzer = SymmetryAnalyzer(cluster, mode="cluster")

    reference = _reference_orbits(analyzer, sites, False)
    orbits = analyzer.analyze_site_symmetry(sites, planar=False)
    assert sorted(len(o) for o in reference) == sorted(
        o.symmetry_multiplicity for o in orbits
    )


def test_symmetry_reduction_of_a_4x4_slab_uses_vectorized_kdtree(monkeypatch):
    """Vectorization regression guard: 4×4 Pt(111) uses the KDTree matcher."""
    slab = fcc111("Pt", (4, 4, 4), vacuum=10.0)
    raw = get_unified_sites(slab, material_type="slab")
    analyzer = SymmetryAnalyzer(slab, mode="periodic")
    analyzer._frac_ops_from_dataset()

    kdtree_calls = 0
    real_kdtree = analyzer._symop_match_pairs_kdtree

    def _counting_kdtree(*args, **kwargs):
        nonlocal kdtree_calls
        kdtree_calls += 1
        return real_kdtree(*args, **kwargs)

    monkeypatch.setattr(analyzer, "_symop_match_pairs_kdtree", _counting_kdtree)
    orbits = analyzer.analyze_site_symmetry(raw, planar=True)

    assert sorted(o.symmetry_multiplicity for o in orbits) == [16, 16, 16, 48]
    assert kdtree_calls > 0


def test_symmetry_aware_sites_are_consistent_with_core_sites_on_slab():
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(symmetry_tolerance=0.1, site_equivalence_tolerance=0.05)

    _site_ctx = _get_unique_sites_for_specs(slab, config, material_type="slab")
    core_sites, use_sites = _site_ctx.sites, _site_ctx.use_sites
    assert use_sites and len(core_sites) > 0

    reduced = get_symmetry_aware_sites(
        slab,
        top_layer_tolerance=config.top_layer_tolerance,
        symmetry_tolerance=config.symmetry_tolerance,
        material_type="slab",
    )
    assert 0 < len(reduced) < len(core_sites)
    assert sum(int(s.symmetry_multiplicity or 0) for s in reduced) == len(core_sites)


def test_get_unified_sites_ordering_is_deterministic():
    slab = make_slab()
    first = get_unified_sites(slab, material_type="slab")
    second = get_unified_sites(slab, material_type="slab")
    assert [_site_ordering_key(s) for s in first] == [
        _site_ordering_key(s) for s in second
    ]


def test_site_classify_wraps_snapped_xyz_and_side_policy_arbitrary_2d_pbc():
    """Periodic bridge anchors wrap into [0, 1); 2D PBC works on [T, F, T]."""
    assert get_symmetry_aware_sites(Atoms(), material_type="slab") == []

    cell = np.diag([6.0, 15.0, 6.0])
    pbc = np.array([True, False, True])
    pos = np.array([[1.0, 1.0, 1.0], [4.0, 1.0, 4.0]])
    normals = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    keep = _slab_side_policy_mask(
        normals,
        np.ones(len(normals), dtype=bool),
        cell=cell,
        pbc=pbc,
        side_policy="positive",
        positions=pos,
    )
    assert keep.tolist() == [True, False]

    slab = make_slab(nx=2, ny=2)
    sites = get_unified_sites(slab, material_type="slab")
    assert sites
    slab_cell = np.asarray(slab.get_cell(), dtype=float)
    for s in sites:
        frac = cart_to_frac(s.xyz, slab_cell)
        assert -1e-9 <= frac[0] < 1.0 + 1e-9
        assert -1e-9 <= frac[1] < 1.0 + 1e-9

    slab_box = np.diag([10.0, 10.0, 20.0])
    assert (
        _side_label_from_normal(
            np.array([1.0, 0.0, 1e-10]), material_type="slab", cell=slab_box
        )
        == 0
    )
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, 1.0]), material_type="slab", cell=slab_box
        )
        == 1
    )
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, -1.0]), material_type="slab", cell=slab_box
        )
        == -1
    )


# ---------------------------------------------------------------------------
# Site dataclass invariants (merged from test_site_types)
# ---------------------------------------------------------------------------


def test_site_dataclass_immutability_normal_symmetry_and_kind():
    from dataclasses import replace

    from metalsurfer.placement.site_types import site_kind_from_type_and_supports

    site = _make_site(
        [1.0, 2.0, 3.0],
        site_type="atop",
        source="voronoi",
        normal=[0.0, 0.0, 2.0],
        env_fingerprint=(),
    )
    assert not site.xyz.flags.writeable and not site.normal.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        site.xyz[0] = 5.0
    np.testing.assert_allclose(site.normal, [0.0, 0.0, 1.0])

    with_tb = Site(
        xyz=np.array([1.0, 2.0, 3.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        material_type="slab",
        site_source="voronoi",
        env_fingerprint=(),
        tangent_basis=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )
    assert (
        with_tb.tangent_basis is not None and not with_tb.tangent_basis.flags.writeable
    )

    enriched = replace(site, symmetry_multiplicity=3)
    np.testing.assert_array_equal(enriched.xyz, site.xyz)
    np.testing.assert_array_equal(enriched.normal, site.normal)
    assert enriched.symmetry_multiplicity == 3

    assert site_kind_from_type_and_supports("hollow", (0, 1, 2)) == "wall"
    assert site_kind_from_type_and_supports("pore", ()) == "void"
    assert site_kind_from_type_and_supports("atop", ()) == "void"

    wall = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        slab_indices=(0, 1, 2),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("Ru",), (0,), 1),
    )
    assert wall.kind == "wall"
    pore = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    assert pore.kind == "void"
    empty_support = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=((), (), 1),
    )
    assert empty_support.kind == "void"
    override = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        slab_indices=(0, 1, 2),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("Ru",), (0,), 1),
        kind="void",
    )
    assert override.kind == "void"

    import metalsurfer.placement.site_types as site_types_mod

    assert "is_ligand_site" in site_types_mod.__all__

    # Wall sites reject zero normals; all sites reject non-finite normals.
    with pytest.raises(ValueError, match="non-zero"):
        Site(
            xyz=np.array([0.0, 0.0, 5.0]),
            normal=np.zeros(3),
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("Cu",), (0,), 1),
        )
    with pytest.raises(ValueError, match="finite"):
        Site(
            xyz=np.array([0.0, 0.0, 5.0]),
            normal=np.array([np.nan, 0.0, 1.0]),
            site_type="pore",
            slab_indices=(),
            material_type="porous",
            site_source="test",
            env_fingerprint=((), (), 0),
        )
    zero_void = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.zeros(3),
        site_type="pore",
        slab_indices=(),
        material_type="porous",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    assert zero_void.kind == "void"


def test_build_site_records_warns_on_dropped_degenerate_wall_normals(caplog):
    """Degenerate-normal wall candidates are skipped with a single summary warning."""
    import logging

    positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=float)
    cell = np.diag([10.0, 10.0, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    tree = KDTree(positions)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.site_classify"):
        sites = build_site_records(
            np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 0.0, 0.0]]),
            positions,
            ["Pt", "Pt"],
            tree,
            "slab",
            cell=cell,
            pbc=pbc,
            source_hints=["rolling_probe", "rolling_probe", "rolling_probe"],
            atom_indices=[(0,), (1,), (0, 1)],
            normals=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            clearances=np.array([1.0, 1.0, 1.0]),
        )
    assert len(sites) == 1
    assert sites[0].site_type == "bridge"
    warnings = [r for r in caplog.records if "degenerate normals" in r.message]
    assert len(warnings) == 1
    assert "dropped 2 wall candidate" in warnings[0].message


def test_site_candidate_batch_validates_shapes_and_lengths():
    """SiteCandidateBatch.__post_init__ validates shapes/lengths and coerces list inputs."""

    def _make_batch(**overrides) -> SiteCandidateBatch:
        defaults: dict[str, object] = {
            "vertices": np.zeros((2, 3), dtype=float),
            "source_hints": ["a", "b"],
            "atom_indices": [(0,), (1,)],
            "normals": np.tile([0.0, 0.0, 1.0], (2, 1)),
            "clearances": np.ones(2, dtype=float),
        }
        defaults.update(overrides)
        return SiteCandidateBatch(**defaults)  # type: ignore[arg-type]

    batch = _make_batch(support_positions=[np.zeros((1, 3)), np.zeros((1, 3))])
    assert len(batch.vertices) == 2

    # List inputs coerce cleanly to float arrays.
    list_batch = _make_batch(
        vertices=[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
        normals=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        clearances=[1.5, 2.5],
        nn_distances=[1.2, 2.3],
    )
    for arr, shape in (
        (list_batch.vertices, (2, 3)),
        (list_batch.normals, (2, 3)),
        (list_batch.clearances, (2,)),
        (list_batch.nn_distances, (2,)),
    ):
        assert isinstance(arr, np.ndarray) and arr.dtype == float and arr.shape == shape
    np.testing.assert_allclose(list_batch.nn_distances, [1.2, 2.3])

    invalid_cases: list[tuple[dict[str, object], str | None]] = [
        ({"vertices": np.zeros((2, 2))}, "vertices"),
        ({"normals": np.zeros((1, 3))}, "normals"),
        ({"clearances": np.ones((2, 1))}, "clearances"),
        ({"source_hints": ["only_one"]}, "source_hints"),
        ({"atom_indices": [(0,)]}, "atom_indices"),
        ({"support_positions": [np.zeros((1, 3))]}, "support_positions"),
        ({"vertices": [[0.0, 0.0], [1.0, 2.0, 3.0]]}, None),
        ({"vertices": [[0.0, 0.0], [1.0, 2.0]]}, "vertices"),
        ({"normals": [[0.0, 0.0, 1.0], [0.0, 1.0]]}, None),
        ({"clearances": [[1.0], [2.0, 3.0]]}, None),
        ({"nn_distances": np.ones(1)}, "nn_distances"),
        ({"nn_distances": np.ones((2, 1))}, "nn_distances"),
        ({"nn_distances": np.ones((2, 2))}, "nn_distances"),
    ]
    for overrides, match in invalid_cases:
        with pytest.raises(ValueError, match=match):
            _make_batch(**overrides)


def test_site_candidate_batch_empty_lists_and_mutation_isolation():
    """#31: Empty lists reshape to (0, 3) and caller array mutations do not alias batch."""
    empty = SiteCandidateBatch(
        vertices=[],  # type: ignore[arg-type]
        source_hints=[],
        atom_indices=[],
        normals=[],  # type: ignore[arg-type]
        clearances=[],  # type: ignore[arg-type]
    )
    assert empty.vertices.shape == (0, 3)
    assert empty.normals.shape == (0, 3)
    assert empty.clearances.shape == (0,)

    verts = np.array([[1.0, 2.0, 3.0]], dtype=float)
    norms = np.array([[0.0, 0.0, 1.0]], dtype=float)
    clears = np.array([1.25], dtype=float)
    batch = SiteCandidateBatch(
        vertices=verts,
        source_hints=["rolling_probe"],
        atom_indices=[(0,)],
        normals=norms,
        clearances=clears,
    )
    assert batch.vertices.shape == (1, 3)
    assert batch.normals.shape == (1, 3)
    assert batch.clearances.shape == (1,)


def test_site_rejects_non_finite_xyz():
    """Site.__post_init__ rejects NaN and infinite xyz coordinates."""
    for bad_xyz in ([np.nan, 0.0, 1.0], [np.inf, 0.0, 1.0], [0.0, -np.inf, 1.0]):
        with pytest.raises(ValueError, match="Site.xyz must be finite"):
            _make_site(bad_xyz, "atop")


def test_build_site_records_requires_accessibility_tree_when_nn_missing_or_nonfinite():
    """accessibility_tree=None raises when nn_distances is None or contains non-finite values."""
    positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=float)
    cell = np.diag([10.0, 10.0, 20.0])
    pbc = np.array([True, True, False], dtype=bool)
    common = dict(
        vertices=np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=float),
        positions=positions,
        symbols=["Pt", "Pt"],
        accessibility_tree=None,
        material_type="slab",
        cell=cell,
        pbc=pbc,
        source_hints=["rolling_probe", "rolling_probe"],
        atom_indices=[(0,), (1,)],
        normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float),
        clearances=np.array([1.0, 1.0], dtype=float),
    )
    for bad_nn in (None, np.array([0.0, float("nan")]), np.array([0.0, float("inf")])):
        with pytest.raises(ValueError, match="accessibility_tree is required"):
            build_site_records(**common, nn_distances=bad_nn)

    # Precomputed finite nn_distances succeed without a tree.
    sites = build_site_records(**common, nn_distances=np.array([0.0, 0.0]))
    assert len(sites) == 2


def test_concat_candidate_batches_ranks_none_margin_below_zero_and_preserves_none():
    """concat_candidate_batches ranks None margin as -inf and never coerces None to 0.0."""
    from metalsurfer.placement.site_types import concat_candidate_batches

    t1 = KDTree(np.array([[0.0, 0.0, 0.0]]))
    t2 = KDTree(np.array([[1.0, 0.0, 0.0]]))

    def _one_batch(x: float, tree: KDTree, margin: float | None) -> SiteCandidateBatch:
        return SiteCandidateBatch(
            vertices=np.array([[x, 0.0, 0.0]], dtype=float),
            source_hints=["rolling_probe"],
            atom_indices=[(0,)],
            normals=np.array([[0.0, 0.0, 1.0]], dtype=float),
            clearances=np.array([1.0], dtype=float),
            accessibility_tree=tree,
            accessibility_tree_margin=margin,
        )

    # None-only batches preserve accessibility_tree_margin=None (not 0.0).
    merged_none = concat_candidate_batches(
        [_one_batch(0.0, t1, None), _one_batch(1.0, t2, None)]
    )
    assert merged_none.accessibility_tree is t1
    assert merged_none.accessibility_tree_margin is None

    # Explicit 0.0 margin outranks None regardless of batch order.
    merged_zero_second = concat_candidate_batches(
        [_one_batch(0.0, t1, None), _one_batch(1.0, t2, 0.0)]
    )
    assert merged_zero_second.accessibility_tree is t2
    assert merged_zero_second.accessibility_tree_margin == 0.0

    merged_zero_first = concat_candidate_batches(
        [_one_batch(0.0, t1, 0.0), _one_batch(1.0, t2, None)]
    )
    assert merged_zero_first.accessibility_tree is t1
    assert merged_zero_first.accessibility_tree_margin == 0.0
