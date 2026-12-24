"""Tests for spglib-backed symmetry analysis (periodic slabs and clusters)."""

import subprocess
import sys

import numpy as np
import pytest
import spglib
from ase import Atoms
from ase.build import bulk, fcc111, graphene

from metalsurfer._geom_pbc import minimum_image_cartesian_delta
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import get_symmetry_aware_sites, get_unified_sites
from metalsurfer.placement.site_types import Site
from metalsurfer.surface_prep import create_slab_from_atoms
from metalsurfer.symmetry import SymmetryAnalysisError, SymmetryAnalyzer

from .conftest import make_nanoparticle, make_slab


def _symop_roundtrip_preserves_structure(
    cell: np.ndarray,
    frac: np.ndarray,
    numbers: np.ndarray,
    symprec: float,
) -> None:
    """Every spglib symmetry operation is a permutation of atoms (MIC, same species)."""
    ds = spglib.get_symmetry_dataset(
        (cell.tolist(), frac.tolist(), numbers.tolist()),
        symprec=symprec,
    )
    assert ds is not None
    for R, t in zip(ds.rotations, ds.translations, strict=True):
        Rf = np.asarray(R, dtype=float)
        tf = np.asarray(t, dtype=float)
        frac_new = frac @ Rf.T + tf
        frac_new %= 1.0
        n = len(frac)
        used: set[int] = set()
        for i in range(n):
            matched = False
            for j in range(n):
                if j in used or numbers[i] != numbers[j]:
                    continue
                d = frac_new[i] - frac[j]
                d -= np.round(d)
                sep = d @ cell
                if float(np.linalg.norm(sep)) < symprec:
                    used.add(j)
                    matched = True
                    break
            assert matched, f"symop did not match atom {i}"
        assert len(used) == n


def _raw_indices_matching_orbit(
    equiv_xyz: list,
    raw_sites: list,
    tol: float = 1e-4,
) -> list[int]:
    """Indices of raw sites whose xyz lies on an equivalent position in this orbit."""
    idxs: list[int] = []
    for k, s in enumerate(raw_sites):
        sxyz = np.asarray(s.xyz, dtype=float)
        for xyz in equiv_xyz:
            if np.linalg.norm(sxyz - np.asarray(xyz, dtype=float)) < tol:
                idxs.append(k)
                break
    return sorted(set(idxs))


def _assert_orbit_pairwise_symops(
    analyzer: SymmetryAnalyzer,
    raw_sites: list,
    planar: bool,
) -> None:
    """Each orbit from ``analyze_site_symmetry`` is pairwise connected by one symop."""
    frac_ops = analyzer._frac_ops_from_dataset()
    cart_pts = [analyzer._site_3d_cart(s) for s in raw_sites]
    frac_pts = analyzer._cart_to_frac(np.asarray(cart_pts, dtype=float))
    grouped = analyzer.analyze_site_symmetry(raw_sites, planar=planar)
    assert sum(int(g.symmetry_multiplicity or 0) for g in grouped) == len(raw_sites)
    for g in grouped:
        idxs = _raw_indices_matching_orbit(
            list(g.symmetry_equivalent_sites or ()), raw_sites
        )
        assert len(idxs) == g.symmetry_multiplicity
        for ii, i in enumerate(idxs):
            for j in idxs[ii + 1 :]:
                assert analyzer._orbit_connectivity(frac_pts, frac_ops, i, [j], planar)[
                    0
                ]


def _spglib_cell_tuple(
    analyzer: SymmetryAnalyzer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copy of the lattice tuple ``SymmetryAnalyzer`` passes to spglib."""
    return (
        np.asarray(analyzer._lattice, dtype=float).copy(),
        np.asarray(analyzer._fractional, dtype=float).copy(),
        np.asarray(analyzer.numbers, dtype=int).copy(),
    )


def _assert_op_count_matches_spglib(analyzer: SymmetryAnalyzer, symprec: float) -> None:
    cell, frac, numbers = _spglib_cell_tuple(analyzer)
    ds = spglib.get_symmetry_dataset(
        (cell.tolist(), frac.tolist(), numbers.tolist()),
        symprec=symprec,
    )
    assert ds is not None
    assert len(analyzer._frac_ops_from_dataset()) == len(ds.rotations)


def test_bulk_cu_space_group_and_symop_count():
    """FCC primitive Cu has Fm-3m (225) and 48 symmetry operations."""
    atoms = bulk("Cu", "fcc", a=3.6)
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.01)
    ds = an._ensure_dataset()
    assert int(ds.number) == 225
    assert str(ds.international) == "Fm-3m"
    assert an._mode == "periodic"
    assert len(an._frac_ops_from_dataset()) == 48


def test_hexagonal_cell_not_p1():
    """Off-diagonal in-plane cell (graphene net) yields P6/mmm symmetry."""
    atoms = graphene(vacuum=10.0)
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.1)
    ds = an._ensure_dataset()
    assert int(ds.number) == 191
    assert str(ds.international) == "P6/mmm"
    assert len(an._frac_ops_from_dataset()) == 24


def test_spglib_symop_roundtrip_bulk_cu():
    """Symmetry operations permute atoms with MIC (FCC Cu)."""
    atoms = bulk("Cu", "fcc", a=3.6)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    inv = np.linalg.inv(cell)
    frac = atoms.get_positions() @ inv
    numbers = np.array(atoms.get_atomic_numbers(), dtype=int)
    _symop_roundtrip_preserves_structure(cell, frac, numbers, symprec=1e-4)


def test_fcc111_slab_consistent_symmetry():
    """ASE fcc111 Al slab is P-3m1 (164)."""
    slab = fcc111("Al", size=(2, 2, 3), vacuum=7.0)
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    assert int(an._ensure_dataset().number) == 164
    assert len(an._frac_ops_from_dataset()) == 48


def test_equivalent_atoms_bulk_cu():
    """Single-atom primitive cell: one Wyckoff class."""
    atoms = bulk("Cu", "fcc", a=3.6)
    an = SymmetryAnalyzer(atoms, 0.01)
    eq = np.asarray(an._ensure_dataset().equivalent_atoms, dtype=int)
    assert len(set(eq.tolist())) == 1
    assert int(eq[0]) == 0


def test_get_symmetry_aware_sites_multiplicity_partition():
    """Every raw site lies in exactly one orbit; multiplicities sum to raw count."""
    slab = make_slab(nx=2, ny=2)
    raw = get_unified_sites(slab, material_type="slab")
    assert raw is not None and len(raw) >= 1
    sym = get_symmetry_aware_sites(slab, material_type="slab")
    assert len(sym) >= 1
    assert sum((s.symmetry_multiplicity or 0) for s in sym) == len(raw)
    assert len(sym) <= len(raw)


def test_cluster_methane_td_operation_count():
    """Tetrahedral CH4 in a box: 24 symmetry operations (Td order)."""
    a = 1.09
    methane = Atoms(
        "CH4",
        positions=[
            [0, 0, 0],
            [a, a, a],
            [-a, -a, a],
            [-a, a, -a],
            [a, -a, -a],
        ],
    )
    methane.set_cell([20, 20, 20])
    methane.set_pbc([False, False, False])
    an = SymmetryAnalyzer(methane, symmetry_tolerance=0.15, mode="cluster")
    assert an._mode == "cluster"
    assert len(an._frac_ops_from_dataset()) == 24


def test_cluster_octahedron_oh_operation_count():
    """Octahedral Ni6 (vertices): Oh order 48 in cubic box."""
    pos = []
    for s in (1, -1):
        pos.extend([[s, 0, 0], [0, s, 0], [0, 0, s]])
    atoms = Atoms("Ni6", positions=pos)
    atoms.set_cell([20, 20, 20])
    atoms.set_pbc([False, False, False])
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.2, mode="cluster")
    assert len(an._frac_ops_from_dataset()) == 48


def test_detect_symmetry_breaking_distorted_cu():
    """Breaking FCC Cu cubic cell symmetry by displacing one atom is detected."""
    ref = bulk("Cu", "fcc", a=3.6, cubic=True)
    cur = ref.copy()
    cur.positions[0] += np.array([0.3, 0.1, 0.0])
    an = SymmetryAnalyzer(cur, symmetry_tolerance=0.01)
    assert an.detect_symmetry_breaking(ref)


def test_detect_symmetry_breaking_identical_false():
    """Identical structures are not flagged as broken."""
    ref = bulk("Cu", "fcc", a=3.6)
    an = SymmetryAnalyzer(ref.copy(), symmetry_tolerance=0.01)
    assert not an.detect_symmetry_breaking(ref)


def test_detect_symmetry_breaking_keeps_explicit_mode_when_pbc_disagrees():
    """Reference analysis uses this analyzer's mode, not ``atoms.get_pbc()``."""
    ref = bulk("Cu", "fcc", a=3.6)
    an = SymmetryAnalyzer(ref.copy(), symmetry_tolerance=0.05, mode="cluster")
    assert an._mode == "cluster"
    assert not an.detect_symmetry_breaking(ref)


def test_get_symmetry_aware_sites_nanoparticle_envelope():
    """Non-periodic cluster: envelope sites with cluster symmetry analyzer."""
    atoms = make_nanoparticle()  # Au₁₃ icosahedral
    raw = get_unified_sites(
        atoms, material_type="nanoparticle", top_layer_tolerance=2.0
    )
    assert raw and len(raw) >= 1
    sites = get_symmetry_aware_sites(
        atoms,
        top_layer_tolerance=2.0,
        symmetry_tolerance=0.3,
        raw_sites=raw,
        material_type="nanoparticle",
    )
    assert len(sites) >= 1
    # Orbit multiplicities must partition the raw site list exactly.
    assert sum(int(s.symmetry_multiplicity or 0) for s in sites) == len(raw)
    assert all(int(s.symmetry_multiplicity or 0) >= 1 for s in sites)


def test_cube_nanoparticle_symmetry_reduces_redundant_sites_deterministically():
    """Icosahedral Au₁₃ should collapse redundant sites consistently."""
    atoms = make_nanoparticle()  # Au₁₃ icosahedral
    raw = get_unified_sites(
        atoms, material_type="nanoparticle", top_layer_tolerance=2.0
    )

    sites1 = get_symmetry_aware_sites(
        atoms,
        top_layer_tolerance=2.0,
        symmetry_tolerance=0.1,
        raw_sites=raw,
        material_type="nanoparticle",
    )
    sites2 = get_symmetry_aware_sites(
        atoms,
        top_layer_tolerance=2.0,
        symmetry_tolerance=0.1,
        raw_sites=raw,
        material_type="nanoparticle",
    )

    assert len(sites1) == len(sites2)
    assert len(sites1) >= 1
    assert sum(int(s.symmetry_multiplicity or 0) for s in sites1) == len(raw)
    assert len(sites1) < len(raw), "symmetry should collapse redundant envelope sites"
    assert any(int(s.symmetry_multiplicity or 0) > 1 for s in sites1)
    for s1, s2 in zip(sites1, sites2, strict=True):
        np.testing.assert_allclose(np.asarray(s1.xy), np.asarray(s2.xy), atol=1e-8)
        assert int(s1.symmetry_multiplicity or 0) == int(s2.symmetry_multiplicity or 0)


def test_symmetry_dataset_includes_hall_and_mode():
    """spglib dataset includes Hall symbol; analyzer mode is periodic for bulk."""
    atoms = bulk("Cu", "fcc", a=3.6)
    an = SymmetryAnalyzer(atoms, 0.01)
    ds = an._ensure_dataset()
    assert ds.hall is not None
    assert an._mode == "periodic"


def test_spglib_returns_none_raises(monkeypatch):
    """spglib returning None raises SymmetryAnalysisError (no identity fallback)."""
    atoms = bulk("Cu", "fcc", a=3.6)

    def _none(*_a, **_kw):
        return None

    monkeypatch.setattr(spglib, "get_symmetry_dataset", _none)
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.01)
    with pytest.raises(SymmetryAnalysisError, match="returned None"):
        an._ensure_dataset()


def test_cluster_symop_roundtrip_ni6_and_ch4():
    """Cluster cell tuples: every symop permutes atoms (MIC) like bulk."""
    pos = []
    for s in (1, -1):
        pos.extend([[s, 0, 0], [0, s, 0], [0, 0, s]])
    ni6 = Atoms("Ni6", positions=pos)
    ni6.set_cell([20, 20, 20])
    ni6.set_pbc([False, False, False])
    an_ni = SymmetryAnalyzer(ni6, symmetry_tolerance=0.2, mode="cluster")
    c_ni, f_ni, z_ni = _spglib_cell_tuple(an_ni)
    _symop_roundtrip_preserves_structure(c_ni, f_ni, z_ni, symprec=0.2)

    a = 1.09
    methane = Atoms(
        "CH4",
        positions=[
            [0, 0, 0],
            [a, a, a],
            [-a, -a, a],
            [-a, a, -a],
            [a, -a, -a],
        ],
    )
    methane.set_cell([20, 20, 20])
    methane.set_pbc([False, False, False])
    an_ch4 = SymmetryAnalyzer(methane, symmetry_tolerance=0.15, mode="cluster")
    c_m, f_m, z_m = _spglib_cell_tuple(an_ch4)
    _symop_roundtrip_preserves_structure(c_m, f_m, z_m, symprec=0.15)


def test_cluster_op_count_matches_spglib_reference():
    """Operation count matches ``spglib`` on the same tuple (Ni6, CH4, square Cu4)."""
    pos = []
    for s in (1, -1):
        pos.extend([[s, 0, 0], [0, s, 0], [0, 0, s]])
    ni6 = Atoms("Ni6", positions=pos)
    ni6.set_cell([20, 20, 20])
    ni6.set_pbc([False, False, False])
    _assert_op_count_matches_spglib(
        SymmetryAnalyzer(ni6, symmetry_tolerance=0.2, mode="cluster"),
        symprec=0.2,
    )

    a = 1.09
    methane = Atoms(
        "CH4",
        positions=[
            [0, 0, 0],
            [a, a, a],
            [-a, -a, a],
            [-a, a, -a],
            [a, -a, -a],
        ],
    )
    methane.set_cell([20, 20, 20])
    methane.set_pbc([False, False, False])
    _assert_op_count_matches_spglib(
        SymmetryAnalyzer(methane, symmetry_tolerance=0.15, mode="cluster"),
        symprec=0.15,
    )

    d = 2.0
    square = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [d, 0, 0], [d, d, 0], [0, d, 0]],
    )
    square.set_cell([22, 22, 22])
    square.set_pbc([False, False, False])
    _assert_op_count_matches_spglib(
        SymmetryAnalyzer(square, symmetry_tolerance=0.12, mode="cluster"),
        symprec=0.12,
    )


def test_fcc111_pt_slab_symmetry_reduces_sites_and_verifies_orbits():
    """High-symmetry periodic slab: fewer unique sites; orbit pairwise check."""
    slab = create_slab_from_atoms(
        fcc111("Pt", size=(2, 2, 3), vacuum=7.0, orthogonal=True),
        material_type="slab",
    ).atoms
    raw = get_unified_sites(slab, material_type="slab")
    assert raw is not None and len(raw) >= 1
    sym = get_symmetry_aware_sites(slab, symmetry_tolerance=0.15, material_type="slab")
    assert len(sym) >= 1
    assert len(sym) <= len(raw)
    assert sum((s.symmetry_multiplicity or 0) for s in sym) == len(raw)

    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.15)
    _assert_orbit_pairwise_symops(an, raw, planar=True)


def test_fcc111_pt_2x2_top_atop_single_orbit():
    """fcc111(2×2) top-layer atop sites collapse to exactly one orbit of size 4.

    A (2×2) surface has four top-layer atoms, all symmetry-equivalent under the
    slab's point group, so symmetry reduction must yield a single atop orbit with
    ``symmetry_multiplicity == 4`` (the N² degeneracy of the 2×2 top layer).
    """
    slab = create_slab_from_atoms(
        fcc111("Pt", size=(2, 2, 3), vacuum=7.0, orthogonal=True),
        material_type="slab",
    ).atoms
    raw = get_unified_sites(slab, material_type="slab")
    sym = get_symmetry_aware_sites(slab, symmetry_tolerance=0.15, material_type="slab")

    atop_orbits = [s for s in sym if s.site_type == "atop"]
    assert len(atop_orbits) == 1
    assert atop_orbits[0].symmetry_multiplicity == 4
    hollow_orbits = [s for s in sym if s.site_type == "hollow"]
    assert sorted(int(s.symmetry_multiplicity or 0) for s in hollow_orbits) == [4, 4]
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.15, mode="periodic")
    signatures = []
    for planar in (False, True):
        orbits = an.analyze_site_symmetry(raw, planar=planar)
        signatures.append(
            tuple(
                sorted((o.site_type, int(o.symmetry_multiplicity or 0)) for o in orbits)
            )
        )
    assert signatures[0] == signatures[1]
    # The reduced multiplicity budget still accounts for every raw site.
    assert sum((s.symmetry_multiplicity or 0) for s in sym) == len(raw)


def test_make_slab_orbit_soundness():
    """Synthetic FCC-like slab: pairwise orbit property."""
    slab = make_slab(nx=2, ny=2)
    raw = get_unified_sites(slab, material_type="slab")
    assert raw is not None and len(raw) >= 1
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    _assert_orbit_pairwise_symops(an, raw, planar=True)


def test_angle_tolerance_passes_to_spglib(monkeypatch):
    """Optional ``angle_tolerance`` is forwarded to spglib."""
    atoms = bulk("Cu", "fcc", a=3.6)
    captured: dict = {}
    real_get = spglib.get_symmetry_dataset

    def recording_get(cell, **kwargs):
        captured.update(kwargs)
        return real_get(cell, **kwargs)

    monkeypatch.setattr(
        "metalsurfer.symmetry.spglib.get_symmetry_dataset", recording_get
    )
    an = SymmetryAnalyzer(
        atoms,
        symmetry_tolerance=0.01,
        angle_tolerance=5.0,
    )
    assert an._ensure_dataset().number == 225
    assert captured["angle_tolerance"] == 5.0
    assert captured["symprec"] == 0.01


def test_get_symmetry_aware_sites_precomputed_raw_matches_internal_fetch():
    """Passing *raw_sites* should match calling :func:`get_unified_sites` internally."""
    slab = make_slab()
    raw = get_unified_sites(slab, material_type="slab")
    assert len(raw) >= 1
    with_pre = get_symmetry_aware_sites(
        slab, material_type="slab", raw_sites=raw, symmetry_tolerance=0.1
    )
    without = get_symmetry_aware_sites(
        slab, material_type="slab", symmetry_tolerance=0.1
    )
    assert with_pre is not None and without is not None

    def signature(sites):
        return sorted(
            (
                str(s.site_type),
                tuple(np.round(np.asarray(s.xyz, dtype=float), 6)),
                int(s.symmetry_multiplicity or 0),
            )
            for s in sites
        )

    assert signature(with_pre) == signature(without)


def test_analyze_site_symmetry_keeps_distinct_site_types_separate():
    """Identical xyz with different site_type must not share an orbit."""
    from metalsurfer.placement.site_types import Site

    slab = make_slab(nx=2, ny=2)
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    xyz = np.array([1.0, 1.0, 5.0])
    normal = np.array([0.0, 0.0, 1.0])
    sites = [
        Site(
            xyz=xyz,
            normal=normal,
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("Cu",), (), 0),
        ),
        Site(
            xyz=xyz,
            normal=normal,
            site_type="hollow",
            slab_indices=(0, 1, 2),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("Cu", "Cu", "Cu"), (), 0),
        ),
    ]
    grouped = an.analyze_site_symmetry(sites, planar=True)
    assert len(grouped) == 2
    assert {g.site_type for g in grouped} == {"atop", "hollow"}
    assert all(int(g.symmetry_multiplicity or 0) == 1 for g in grouped)


def test_planar_cylinder_keeps_stacked_sites_apart():
    """A 2 Å normal stack is two orbits; 0.05 Å, inside tolerance, is one."""
    from metalsurfer.placement.site_types import Site

    slab = make_slab(nx=2, ny=2)
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    normal = an._slab_normal()
    anchor = np.asarray(slab.positions, dtype=float).mean(axis=0) + 8.0 * normal

    def _atop(xyz: np.ndarray) -> Site:
        return Site(
            xyz=xyz,
            normal=normal,
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("Cu",), (), 0),
        )

    counts = []
    for height in (2.0, 0.05):
        grouped = an.analyze_site_symmetry(
            [_atop(anchor), _atop(anchor + height * normal)],
            planar=True,
        )
        counts.append(sorted(int(g.symmetry_multiplicity or 0) for g in grouped))
    assert counts == [[1, 1], [2]]


def test_kdtree_matcher_agrees_with_dense_on_cell_images():
    """Dense and KD-tree matchers agree across a cell face, edge, and corner."""
    cell = np.diag([10.0, 10.0, 10.0])
    cubic = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=True)
    an = SymmetryAnalyzer(cubic, symmetry_tolerance=0.1, mode="periodic")
    fillers = np.random.default_rng(0).uniform(0.2, 0.8, size=(40, 3))
    origin = np.array([0.002, 0.002, 0.002])
    rotation = np.eye(3)
    translation = np.zeros(3)
    partners = (
        np.array([0.998, 0.998, 0.998]),
        np.array([0.998, 0.002, 0.002]),
        np.array([0.998, 0.998, 0.002]),
    )
    for partner in partners:
        frac = np.vstack([origin, partner, fillers])
        dense = an._symop_match_pairs_dense(frac, rotation, translation, False)
        kdtree = an._symop_match_pairs_kdtree(frac, rotation, translation, False)
        assert (0, 1) in dense or (1, 0) in dense
        assert (0, 1) in kdtree or (1, 0) in kdtree


def test_planar_separation_distance_uses_slab_normal_not_cartesian_xy():
    """Planar mode drops the a×b normal component, not Cartesian z."""
    # Orthorhombic cell rotated so the slab normal is not +z.
    tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.866, -0.5],
            [0.0, 0.5, 0.866],
        ],
        dtype=float,
    )
    atoms = make_slab(nx=2, ny=2)
    cell = tilt @ np.asarray(atoms.get_cell(), dtype=float)
    atoms.set_cell(cell)
    pos = atoms.get_positions()
    pos[:] = (tilt @ pos.T).T
    atoms.set_positions(pos)

    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.1)
    n = an._slab_normal()
    # Pure normal separation: planar distance must be ~0; Cartesian [:2] is not.
    sep = 1.5 * n
    assert float(an._separation_norms(sep.reshape(1, 3), planar=True)[0]) < 1e-9
    assert float(np.linalg.norm(sep[:2])) > 0.5
    # Pure in-plane separation along a: planar distance equals |sep|.
    sep_ab = np.asarray(an._lattice[0], dtype=float)
    sep_ab = sep_ab / np.linalg.norm(sep_ab)
    assert float(
        an._separation_norms(sep_ab.reshape(1, 3), planar=True)[0]
    ) == pytest.approx(1.0, abs=1e-9)


def test_tilted_slab_symmetry_multiplicities_partition_raw():
    """Tilted slab (normal ≠ +z) still partitions raw sites into orbits."""
    slab = make_slab(nx=2, ny=2)
    cell = np.array(slab.get_cell(), dtype=float)
    tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.866, -0.5],
            [0.0, 0.5, 0.866],
        ],
        dtype=float,
    )
    cell[:3] = tilt @ cell[:3]
    slab.set_cell(cell)
    pos = slab.get_positions()
    pos[:] = (tilt @ pos.T).T
    slab.set_positions(pos)

    raw = get_unified_sites(slab, material_type="slab")
    assert raw is not None and len(raw) >= 1
    sym = get_symmetry_aware_sites(slab, symmetry_tolerance=0.15, material_type="slab")
    assert len(sym) >= 1
    assert len(sym) <= len(raw)
    assert sum(int(s.symmetry_multiplicity or 0) for s in sym) == len(raw)
    # analyze_site_symmetry re-verifies orbit connectivity (raises on failure).
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.15)
    regrouped = an.analyze_site_symmetry(raw, planar=True)
    assert sum(int(g.symmetry_multiplicity or 0) for g in regrouped) == len(raw)


def _manual_graphene() -> Atoms:
    """Two-atom graphene cell (``ase.build.graphene`` basis, built explicitly)."""
    a = 2.46
    c = 12.0
    cell = [[a, 0.0, 0.0], [a * 0.5, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, c]]
    pos = [[0.0, 0.0, 0.0], [a / 2, a * np.sqrt(3) / 6, 0.0]]  # second C at (1/3, 1/3)
    return Atoms("C2", positions=pos, cell=cell, pbc=[True, True, False])


def test_fcc111_pt_spacegroup():
    """Non-orthogonal fcc(111) Pt slab is P-3m1 (164) with 48 operations."""
    slab = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=10.0)
    an = SymmetryAnalyzer(slab)
    ds = an._ensure_dataset()
    assert int(ds.number) == 164
    assert str(ds.international) == "P-3m1"
    assert len(an._frac_ops_from_dataset()) == 48


def test_bulk_mg_hcp_spacegroup():
    """Hexagonal bulk Mg is P6_3/mmc (194) with 24 operations."""
    atoms = bulk("Mg", "hcp", a=3.2, c=5.2)
    an = SymmetryAnalyzer(atoms)
    ds = an._ensure_dataset()
    assert int(ds.number) == 194
    assert str(ds.international) == "P6_3/mmc"
    assert len(an._frac_ops_from_dataset()) == 24


def test_manual_graphene_spacegroup():
    """Graphene honeycomb net is P6/mmm (191) with 24 operations."""
    an = SymmetryAnalyzer(_manual_graphene())
    ds = an._ensure_dataset()
    assert int(ds.number) == 191
    assert str(ds.international) == "P6/mmm"
    assert len(an._frac_ops_from_dataset()) == 24


def test_symmetry_module_imports_without_circular_import():
    """``metalsurfer.symmetry`` imports standalone (pytest masks the import cycle)."""
    proc = subprocess.run(
        [sys.executable, "-c", "from metalsurfer.symmetry import SymmetryAnalyzer"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_geom_pbc_is_the_single_source_of_cell_frame_helpers():
    """``site_coords`` re-exports ``_geom_pbc`` objects, not private copies."""
    from metalsurfer import _geom_pbc
    from metalsurfer.placement import site_coords

    assert site_coords._slab_normal is _geom_pbc.slab_normal
    assert site_coords._cart_to_frac is _geom_pbc.cart_to_frac
    assert site_coords._wrap_cartesian is _geom_pbc.wrap_cartesian


def test_geom_pbc_imports_without_placement_or_scipy():
    """``_geom_pbc`` must stay light so ``symmetry`` can import it at module scope.

    ``ase`` is excluded from the check because ``metalsurfer/__init__.py`` itself
    pulls it in; the point here is that ``_geom_pbc`` drags in neither ``scipy``
    nor the ``placement`` package (the latter is the circular-import trap).
    """
    code = (
        "import sys; import metalsurfer._geom_pbc; "
        "print([m for m in ('scipy', 'metalsurfer.placement') if m in sys.modules])"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]", proc.stdout


def test_equivalent_site_reduction_nonorthogonal():
    """Top-layer atop sites of a non-orthogonal fcc(111) slab collapse into orbits."""
    from metalsurfer.placement.site_types import Site

    slab = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=10.0)
    z = slab.positions[:, 2]
    top = slab.positions[z > float(z.max()) - 0.5]
    sites = [
        Site(
            xyz=p,
            normal=np.array([0.0, 0.0, 1.0]),
            site_type="atop",
            slab_indices=(),
            material_type="slab",
            site_source="test",
            env_fingerprint=(),
        )
        for p in top
    ]
    assert len(sites) >= 4

    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    reduced = an.analyze_site_symmetry(sites)
    assert sum(int(s.symmetry_multiplicity or 0) for s in reduced) == len(sites)
    assert len(reduced) < len(sites)


def test_mode_mismatch_periodic_on_non_pbc_cluster():
    """Periodic mode on a non-PBC cluster must raise a clear ValueError."""
    from ase.cluster import Octahedron

    from metalsurfer.symmetry import SymmetryAnalyzer

    cluster = Octahedron("Au", 3, cutoff=1)
    cluster.set_pbc(False)
    with pytest.raises(ValueError, match="Periodic symmetry requires"):
        SymmetryAnalyzer(cluster, mode="periodic")


def test_symmetry_tolerance_validation_and_small_positive_clamping():
    """Non-positive/non-finite/bool tolerances raise ValueError; tiny positive clamps symprec."""
    from ase.build import fcc111

    from metalsurfer.symmetry import SymmetryAnalyzer

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
    for bad_tol in (0.0, -0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="symmetry_tolerance"):
            SymmetryAnalyzer(slab, symmetry_tolerance=bad_tol)

    analyzer = SymmetryAnalyzer(slab, symmetry_tolerance=1e-8)
    assert analyzer.symmetry_tolerance == 1e-8
    assert analyzer.symprec == 1e-5
    assert len(analyzer._frac_ops_from_dataset()) >= 1


def test_empty_and_single_atom_site_lists():
    from ase.build import fcc111

    from metalsurfer.symmetry import SymmetryAnalyzer

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
    analyzer = SymmetryAnalyzer(slab, mode="periodic")
    assert analyzer.analyze_site_symmetry([]) == []


def test_rolling_probe_nanoparticle_symmetry_reduces():
    """rolling_probe NP catalog + symmetry prune succeed and reduce Pt13."""
    from ase.cluster import Icosahedron

    from metalsurfer.placement.site_context import (
        _SITE_CONTEXT_CACHE,
        resolve_site_context_for_sampling,
    )
    from metalsurfer.placement.site_enumeration import get_unified_sites

    cluster = Icosahedron("Pt", noshells=2)
    cluster.set_cell([30.0, 30.0, 30.0])
    cluster.center()
    cluster.pbc = False
    sites = get_unified_sites(
        cluster,
        site_generator="rolling_probe",
        n_jobs=1,
        probe_radius=1.0,
        material_type="nanoparticle",
    )
    assert len(sites) >= 5

    cfg = AdsorptionConfig(
        site_generator="rolling_probe",
        n_jobs=1,
        slab_relaxation_mode="none",
        site_probe_radius=1.0,
    )
    _SITE_CONTEXT_CACHE.clear()
    ctx = resolve_site_context_for_sampling(
        cluster, cfg, symmetry_broken=False, material_type="nanoparticle"
    )
    assert ctx.use_sites and len(ctx.sites) > 0
    assert len(ctx.sites) <= len(sites)


def test_skewed_cell_orbit_matches_cartesian_mic_not_fractional_fold():
    """A pair inside Cartesian MIC and outside the fractional fold is one orbit."""
    cell = np.array(
        [[2.5, 0.0, 0.0], [1.25, 2.165, 0.0], [0.0, 0.0, 10.0]],
        dtype=float,
    )
    pbc = np.array([True, True, True])
    raw = np.array([0.4, 0.4, 0.0]) @ cell
    raw_frac = raw @ np.linalg.inv(cell)
    long_len = float(np.linalg.norm((raw_frac - np.floor(raw_frac + 0.5)) @ cell))
    short_len = float(np.linalg.norm(minimum_image_cartesian_delta(raw, cell, pbc)))
    assert short_len < long_len
    tol = 0.5 * (short_len + long_len)

    atoms = Atoms("Cu", positions=[[0.0, 0.0, 5.0]], cell=cell, pbc=True)
    p0 = np.array([0.2, 0.2, 5.0], dtype=float)
    p1 = p0 + raw

    def _atop(xyz: np.ndarray) -> Site:
        return Site(
            xyz=xyz,
            normal=np.array([0.0, 0.0, 1.0]),
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="topology",
            env_fingerprint=(("Cu",), (), 1),
        )

    analyzer = SymmetryAnalyzer(atoms, symmetry_tolerance=tol, mode="periodic")
    orbits = analyzer.analyze_site_symmetry([_atop(p0), _atop(p1)], planar=False)
    assert len(orbits) == 1
    assert orbits[0].symmetry_multiplicity == 2
    equiv = orbits[0].symmetry_equivalent_sites
    assert equiv is not None and all(len(xyz) == 3 for xyz in equiv)


def test_empty_atoms_raises_value_error():
    """SymmetryAnalyzer rejects empty Atoms objects at construction."""
    assert spglib.error.OLD_ERROR_HANDLING is False
    with pytest.raises(ValueError, match="non-empty"):
        SymmetryAnalyzer(Atoms())


def test_kdtree_and_dense_matchers_agree_under_planar_tilted_c_and_unwrapped_frac():
    """KDTree and dense matchers agree identically under planar=True and tilted c."""
    # Tilted c-vector has a non-zero in-plane component while a, b lie in xy.
    cell = np.array(
        [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [2.5, 1.5, 16.0]],
        dtype=float,
    )
    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=True)
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.15, mode="periodic")

    rng = np.random.default_rng(123)
    fillers = rng.uniform(0.15, 0.85, size=(36, 3))
    fillers[:, 2] = 0.25
    # Site 0 sits near c-shifted in-plane periodic wrap of site 1 with unwrapped coords > 1.
    pt0 = np.array([1.004, -0.997, 0.25])
    pt1 = np.array([0.004, 0.003, 0.254])
    frac = np.vstack([pt0, pt1, fillers])

    rotation = np.eye(3)
    translation = np.zeros(3)
    dense = sorted(an._symop_match_pairs_dense(frac, rotation, translation, True))
    kdtree = sorted(an._symop_match_pairs_kdtree(frac, rotation, translation, True))
    assert dense == kdtree
    assert (0, 1) in kdtree and (1, 0) in kdtree


def test_tilted_slab_auto_detects_planar_along_slab_normal():
    """planar=None projects along a × b rather than reading raw Cartesian z."""
    tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.8, -0.6],
            [0.0, 0.6, 0.8],
        ],
        dtype=float,
    )
    slab = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=10.0)
    slab.set_cell(np.asarray(slab.get_cell(), dtype=float) @ tilt.T)
    slab.set_positions(slab.get_positions() @ tilt.T)

    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.15)
    n_hat = an._slab_normal()
    top_h = float(np.max(slab.get_positions() @ n_hat))
    top_pts = [
        p + 2.0 * n_hat
        for p in slab.get_positions()
        if abs(float(p @ n_hat) - top_h) < 1e-3
    ]
    assert len(top_pts) == 4
    # Raw Cartesian z varies by > 1 Angstrom across the tilted plane.
    assert float(np.ptp([p[2] for p in top_pts])) > 1.0
    sites = [
        Site(
            xyz=p,
            normal=n_hat,
            site_type="atop",
            slab_indices=(i,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("Pt",), (), 0),
        )
        for i, p in enumerate(top_pts)
    ]
    auto_grouped = an.analyze_site_symmetry(sites, planar=None)
    explicit_grouped = an.analyze_site_symmetry(sites, planar=True)
    assert len(auto_grouped) == len(explicit_grouped) == 1


def test_detect_symmetry_breaking_invariant_to_rigid_translation():
    """Rigid translations change symop fractional origins without breaking symmetry."""
    slab = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=10.0)
    shifted = slab.copy()
    shifted.positions += np.array([0.37, -0.61, 0.19])

    ref_an = SymmetryAnalyzer(slab, symmetry_tolerance=0.05, mode="periodic")
    cur_an = SymmetryAnalyzer(shifted, symmetry_tolerance=0.05, mode="periodic")
    assert not cur_an.detect_symmetry_breaking(slab, reference_analyzer=ref_an)


def test_rotated_centrosymmetric_cluster_recovers_full_symmetry():
    """Arbitrarily rotated centrosymmetric NP must not stop at P-1 (2 ops)."""
    from ase.cluster import Octahedron

    cluster = Octahedron("Au", 3, cutoff=1)
    # Arbitrary 3D rotation that breaks cubic box alignment while preserving inversion (2 ops).
    theta_x, theta_y, theta_z = 0.43, 0.71, 0.29
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(theta_x), -np.sin(theta_x)],
            [0.0, np.sin(theta_x), np.cos(theta_x)],
        ]
    )
    ry = np.array(
        [
            [np.cos(theta_y), 0.0, np.sin(theta_y)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta_y), 0.0, np.cos(theta_y)],
        ]
    )
    rz = np.array(
        [
            [np.cos(theta_z), -np.sin(theta_z), 0.0],
            [np.sin(theta_z), np.cos(theta_z), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rot = rz @ ry @ rx
    rotated = cluster.copy()
    rotated.set_positions(rotated.get_positions() @ rot.T)

    an = SymmetryAnalyzer(rotated, symmetry_tolerance=0.05, mode="cluster")
    assert len(an._frac_ops_from_dataset()) == 48

    oct_full = Octahedron("Au", 3, cutoff=0)
    oct_rot = oct_full.copy()
    oct_rot.set_positions(oct_rot.get_positions() @ rot.T)
    an_oct = SymmetryAnalyzer(oct_rot, symmetry_tolerance=0.05, mode="cluster")
    assert len(an_oct._frac_ops_from_dataset()) == 48

    cube = Atoms(
        "Au8",
        positions=[[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
    )
    cube.set_positions(cube.get_positions() @ rot.T)
    an_cube = SymmetryAnalyzer(cube, symmetry_tolerance=0.05, mode="cluster")
    assert len(an_cube._frac_ops_from_dataset()) == 48

    a = 1.09
    tet = Atoms(
        "CH4",
        positions=[
            [0, 0, 0],
            [a, a, a],
            [-a, -a, a],
            [-a, a, -a],
            [a, -a, -a],
        ],
    )
    tet.set_positions(tet.get_positions() @ rot.T)
    an_tet = SymmetryAnalyzer(tet, symmetry_tolerance=0.05, mode="cluster")
    assert len(an_tet._frac_ops_from_dataset()) == 24


def test_kdtree_matcher_matches_dense_on_heavily_sheared_cell():
    """Sheared periodic cells where nearest images require >1 cell shift match dense MIC."""
    cell = np.array(
        [[5.0, 0.0, 0.0], [15.0, 5.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=float,
    )
    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=True)
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.25, mode="periodic")
    rng = np.random.default_rng(7)
    fillers = rng.uniform(0.1, 0.9, size=(36, 3))
    # Two points separated by (-3, 1, 0) lattice shift plus small 0.05 A offset.
    inv_cell = np.linalg.inv(cell)
    p0_cart = np.array([1.0, 0.5, 5.0])
    p1_cart = p0_cart + np.array([0.05, 0.0, 0.0]) + np.array([-3.0, 1.0, 0.0]) @ cell
    frac = np.vstack([p0_cart @ inv_cell, p1_cart @ inv_cell, fillers])
    dense = sorted(an._symop_match_pairs_dense(frac, np.eye(3), np.zeros(3), False))
    kdtree = sorted(an._symop_match_pairs_kdtree(frac, np.eye(3), np.zeros(3), False))
    assert dense == kdtree
    assert (0, 1) in kdtree and (1, 0) in kdtree


def test_cluster_alignment_skips_extra_probes_on_c1_and_recovers_large_oh_shell(
    monkeypatch,
):
    """Non-degenerate C1 cluster skips outer-shell spglib probes; 48-atom Oh shell recovers 48 ops."""
    c1 = Atoms(
        "Au5",
        positions=[
            [0.0, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [0.3, 4.1, 0.0],
            [0.2, 0.5, 5.7],
            [-1.7, 2.2, 1.9],
        ],
    )
    calls = {"n": 0}
    real_get_ds = spglib.get_symmetry_dataset

    def _counting_ds(*args, **kwargs):
        calls["n"] += 1
        return real_get_ds(*args, **kwargs)

    monkeypatch.setattr(spglib, "get_symmetry_dataset", _counting_ds)
    SymmetryAnalyzer(c1, symmetry_tolerance=0.05, mode="cluster")
    # Base probe + single principal-inertia probe only (no ~15x outer-shell sweep).
    assert calls["n"] <= 2

    monkeypatch.setattr(spglib, "get_symmetry_dataset", real_get_ds)
    # 48-vertex general {1,2,3} Oh orbit rotated arbitrarily (>24 outer atoms).
    import itertools

    oh_pts = [
        [sx * a, sy * b, sz * c]
        for a, b, c in itertools.permutations((1.0, 2.0, 3.0))
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    tx, ty, tz = 0.37, 0.83, 0.51
    rx = np.array(
        [[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]]
    )
    ry = np.array(
        [[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]]
    )
    rz = np.array(
        [[np.cos(tz), -np.sin(tz), 0], [np.sin(tz), np.cos(tz), 0], [0, 0, 1]]
    )
    oh_rot = Atoms("Au48", positions=np.asarray(oh_pts) @ (rz @ ry @ rx).T)
    an_oh = SymmetryAnalyzer(oh_rot, symmetry_tolerance=0.05, mode="cluster")
    assert len(an_oh._frac_ops_from_dataset()) == 48


def test_symmetry_opposing_normals_asymmetric_sheet_and_prolate_d4h():
    from scipy.spatial.transform import Rotation

    from metalsurfer.placement.site_types import Site

    atoms = Atoms(
        "C4O",
        positions=[
            [0.0, 0.0, 6.0],
            [2.0, 0.0, 6.0],
            [0.0, 2.0, 6.0],
            [2.0, 2.0, 6.0],
            [1.0, 1.0, 7.5],
        ],
        cell=[4.0, 4.0, 14.0],
        pbc=[True, True, False],
    )
    sites = [
        Site(
            xyz=np.array([0.0, 0.0, 6.0]),
            normal=np.array([0.0, 0.0, sign]),
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("C",), (0.0,), int(sign)),
            kind="wall",
        )
        for sign in (1.0, -1.0)
    ]
    assert (
        len(
            SymmetryAnalyzer(atoms, mode="periodic").analyze_site_symmetry(
                sites, planar=False
            )
        )
        == 2
    )

    pts = np.array(
        [
            [0.0, 0.0, 3.0],
            [0.0, 0.0, -3.0],
            [1.5, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, -1.5, 0.0],
        ],
        dtype=float,
    )
    rot = Rotation.from_euler("xyz", [23.0, 41.0, 17.0], degrees=True).as_matrix()
    an = SymmetryAnalyzer(
        Atoms("Pt6", positions=(rot @ pts.T).T, pbc=False), mode="cluster"
    )
    assert an._dataset is not None
    assert len(an._frac_ops_from_dataset()) == 16


def test_orbit_verification_accepts_order_two_merge_within_symtol():
    """Sites within symmetry_tolerance merged via an order-2 op (g*g=I) verify cleanly."""
    from metalsurfer.placement.site_types import Site

    slab = Atoms(
        "Cu4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [2.5, 2.5, 0.0]],
        cell=[5.0, 5.0, 15.0],
        pbc=[True, True, False],
    )
    sites = [
        Site(
            xyz=np.array([x, 0.0, 0.0]),
            normal=np.array([0.0, 0.0, 1.0]),
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (0.0,), 0),
        )
        for x in (0.0, 0.06, 2.53)
    ]
    reduced = SymmetryAnalyzer(
        slab, symmetry_tolerance=0.10, mode="periodic"
    ).analyze_site_symmetry(sites, planar=True)
    assert len(reduced) == 1
    assert reduced[0].symmetry_multiplicity == 3
