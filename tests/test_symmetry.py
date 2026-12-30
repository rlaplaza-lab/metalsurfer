"""Tests for spglib-backed symmetry analysis (periodic slabs and clusters)."""

import subprocess
import sys

import numpy as np
import pytest
import spglib
from ase import Atoms
from ase.build import bulk, fcc111, graphene
from scipy.spatial.transform import Rotation

from metalsurfer._geom_pbc import minimum_image_cartesian_delta
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import get_symmetry_aware_sites, get_unified_sites
from metalsurfer.surface_prep import create_slab_from_atoms
from metalsurfer.symmetry import SymmetryAnalysisError, SymmetryAnalyzer

from .conftest import make_nanoparticle, make_slab
from .placement._helpers import _make_site as _base_make_site


def _make_site(
    xyz: np.ndarray | list[float],
    *,
    normal: np.ndarray | list[float] = (0.0, 0.0, 1.0),
    site_type: str = "atop",
    slab_indices: tuple[int, ...] = (0,),
    material_type: str = "slab",
    site_source: str = "test",
    env_fingerprint: tuple = (("Cu",), (), 0),
    kind: str = "wall",
):
    return _base_make_site(
        xyz,
        normal=normal,
        site_type=site_type,
        slab_indices=slab_indices,
        material_type=material_type,
        source=site_source,
        env_fingerprint=env_fingerprint,
        kind=kind,
    )


def _cu4_slab() -> Atoms:
    return Atoms(
        "Cu4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [2.5, 2.5, 0.0]],
        cell=[5.0, 5.0, 15.0],
        pbc=[True, True, False],
    )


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


def _assert_orbit_pairwise_symops(
    analyzer: SymmetryAnalyzer,
    raw_sites: list,
    planar: bool,
) -> None:
    """Each orbit from ``analyze_site_symmetry`` is pairwise connected by one symop."""
    frac_ops = analyzer._frac_ops_from_dataset()
    r_all = np.asarray([rot for rot, _ in frac_ops], dtype=float)
    t_all = np.asarray([trans for _, trans in frac_ops], dtype=float)
    cart_pts = [np.asarray(s.xyz, dtype=float).reshape(3) for s in raw_sites]
    frac_pts = analyzer._cart_to_frac(np.asarray(cart_pts, dtype=float))
    grouped = analyzer.analyze_site_symmetry(raw_sites, planar=planar)
    assert sum(int(g.symmetry_multiplicity or 0) for g in grouped) == len(raw_sites)
    # Match each representative to its raw index and check orbit membership.
    rep_indices: list[int] = []
    for g in grouped:
        gxyz = np.asarray(g.xyz, dtype=float)
        matches = [
            k for k, p in enumerate(cart_pts) if float(np.linalg.norm(p - gxyz)) < 1e-4
        ]
        assert matches
        rep_indices.append(matches[0])
    # Distinct representatives must not be symop-equivalent to each other (same env).
    for ii, ri in enumerate(rep_indices):
        for jj, rj in enumerate(rep_indices[ii + 1 :], start=ii + 1):
            if grouped[ii].env_fingerprint == grouped[jj].env_fingerprint:
                assert not analyzer._orbit_connectivity(
                    frac_pts, r_all, t_all, ri, [rj], planar
                )[0]
    # Every raw site is symop-equivalent to a representative with matching env.
    for k, s in enumerate(raw_sites):
        assert any(
            grouped[gi].env_fingerprint == s.env_fingerprint
            and analyzer._orbit_connectivity(frac_pts, r_all, t_all, ri, [k], planar)[0]
            for gi, ri in enumerate(rep_indices)
        )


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


@pytest.mark.parametrize(
    ("atoms_fn", "tol", "number", "international", "n_ops", "mode"),
    [
        (lambda: bulk("Cu", "fcc", a=3.6), 0.01, 225, "Fm-3m", 48, "periodic"),
        (lambda: graphene(vacuum=10.0), 0.1, 191, "P6/mmm", 24, None),
        (lambda: fcc111("Al", size=(2, 2, 3), vacuum=7.0), 0.1, 164, "P-3m1", 48, None),
        (
            lambda: fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=10.0),
            0.1,
            164,
            "P-3m1",
            48,
            None,
        ),
        (lambda: bulk("Mg", "hcp", a=3.2, c=5.2), 0.1, 194, "P6_3/mmc", 24, None),
        (lambda: _manual_graphene(), 0.1, 191, "P6/mmm", 24, None),
    ],
    ids=["bulk_cu", "graphene", "fcc111_al", "fcc111_pt", "hcp_mg", "manual_graphene"],
)
def test_canonical_space_groups_and_symop_counts(
    atoms_fn, tol, number, international, n_ops, mode
):
    """Canonical crystals/slabs yield expected space-group number, symbol, and ops."""
    an = SymmetryAnalyzer(atoms_fn(), symmetry_tolerance=tol)
    ds = an._ensure_dataset()
    assert int(ds.number) == number
    assert str(ds.international) == international
    assert len(an._frac_ops_from_dataset()) == n_ops
    if mode is not None:
        assert an._mode == mode


def test_spglib_symop_roundtrip_bulk_cu():
    """Symmetry operations permute atoms with MIC (FCC Cu)."""
    atoms = bulk("Cu", "fcc", a=3.6)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    inv = np.linalg.inv(cell)
    frac = atoms.get_positions() @ inv
    numbers = np.array(atoms.get_atomic_numbers(), dtype=int)
    _symop_roundtrip_preserves_structure(cell, frac, numbers, symprec=1e-4)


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


def _make_ch4_cluster(*, box: float | None = 20.0) -> Atoms:
    a = 1.09
    atoms = Atoms(
        "CH4",
        positions=[
            [0, 0, 0],
            [a, a, a],
            [-a, -a, a],
            [-a, a, -a],
            [a, -a, -a],
        ],
    )
    if box is not None:
        atoms.set_cell([box, box, box])
        atoms.set_pbc([False, False, False])
    return atoms


def _make_ni6_cluster() -> Atoms:
    pos = [v for s in (1, -1) for v in ([s, 0, 0], [0, s, 0], [0, 0, s])]
    atoms = Atoms("Ni6", positions=pos)
    atoms.set_cell([20, 20, 20])
    atoms.set_pbc([False, False, False])
    return atoms


@pytest.mark.parametrize(
    ("atoms_fn", "tol", "expected_ops"),
    [(_make_ch4_cluster, 0.15, 24), (_make_ni6_cluster, 0.2, 48)],
    ids=["ch4_td", "ni6_oh"],
)
def test_cluster_point_group_operation_counts(atoms_fn, tol, expected_ops):
    """Canonical clusters (Td CH4, Oh Ni6) recover exact point-group order."""
    an = SymmetryAnalyzer(atoms_fn(), symmetry_tolerance=tol, mode="cluster")
    assert an._mode == "cluster"
    assert len(an._frac_ops_from_dataset()) == expected_ops


@pytest.mark.parametrize("symmetry_tolerance", [0.1, 0.3])
def test_cube_nanoparticle_symmetry_reduces_redundant_sites_deterministically(
    symmetry_tolerance,
):
    """Icosahedral Au₁₃ collapses redundant envelope sites deterministically."""
    atoms = make_nanoparticle()  # Au₁₃ icosahedral
    raw = get_unified_sites(
        atoms, material_type="nanoparticle", top_layer_tolerance=2.0
    )

    sites1 = get_symmetry_aware_sites(
        atoms,
        top_layer_tolerance=2.0,
        symmetry_tolerance=symmetry_tolerance,
        raw_sites=raw,
        material_type="nanoparticle",
    )
    sites2 = get_symmetry_aware_sites(
        atoms,
        top_layer_tolerance=2.0,
        symmetry_tolerance=symmetry_tolerance,
        raw_sites=raw,
        material_type="nanoparticle",
    )

    assert len(sites1) == len(sites2) >= 1
    assert sum(int(s.symmetry_multiplicity or 0) for s in sites1) == len(raw)
    assert all(int(s.symmetry_multiplicity or 0) >= 1 for s in sites1)
    assert len(sites1) < len(raw), "symmetry should collapse redundant envelope sites"
    assert any(int(s.symmetry_multiplicity or 0) > 1 for s in sites1)
    for s1, s2 in zip(sites1, sites2, strict=True):
        np.testing.assert_allclose(
            np.asarray(s1.xyz[:2]), np.asarray(s2.xyz[:2]), atol=1e-8
        )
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
    for atoms, tol in ((_make_ni6_cluster(), 0.2), (_make_ch4_cluster(), 0.15)):
        an = SymmetryAnalyzer(atoms, symmetry_tolerance=tol, mode="cluster")
        cell, frac, z = _spglib_cell_tuple(an)
        _symop_roundtrip_preserves_structure(cell, frac, z, symprec=tol)


def test_cluster_op_count_matches_spglib_reference():
    """Operation count matches ``spglib`` on the same tuple (Ni6, CH4, square Cu4)."""
    d = 2.0
    square = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [d, 0, 0], [d, d, 0], [0, d, 0]],
        cell=[22, 22, 22],
        pbc=[False, False, False],
    )
    for atoms, tol in (
        (_make_ni6_cluster(), 0.2),
        (_make_ch4_cluster(), 0.15),
        (square, 0.12),
    ):
        _assert_op_count_matches_spglib(
            SymmetryAnalyzer(atoms, symmetry_tolerance=tol, mode="cluster"),
            symprec=tol,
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
    assert len(sym) < len(raw)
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

    slab = make_slab(nx=2, ny=2)
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    xyz = np.array([1.0, 1.0, 5.0])
    normal = np.array([0.0, 0.0, 1.0])
    sites = [
        _make_site(xyz, normal=normal, site_type="atop"),
        _make_site(
            xyz,
            normal=normal,
            site_type="hollow",
            slab_indices=(0, 1, 2),
            env_fingerprint=(("Cu", "Cu", "Cu"), (), 0),
        ),
    ]
    grouped = an.analyze_site_symmetry(sites, planar=True)
    assert len(grouped) == 2
    assert {g.site_type for g in grouped} == {"atop", "hollow"}
    assert all(int(g.symmetry_multiplicity or 0) == 1 for g in grouped)


def test_planar_cylinder_keeps_stacked_sites_apart():
    """A 2 Å normal stack is two orbits; 0.05 Å, inside tolerance, is one."""

    slab = make_slab(nx=2, ny=2)
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    normal = an._slab_normal()
    anchor = np.asarray(slab.positions, dtype=float).mean(axis=0) + 8.0 * normal

    counts = []
    for height in (2.0, 0.05):
        grouped = an.analyze_site_symmetry(
            [
                _make_site(anchor, normal=normal),
                _make_site(anchor + height * normal, normal=normal),
            ],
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
        kdtree_ctx = an._symop_kdtree_context(frac, False)
        assert kdtree_ctx is not None
        kdtree = an._symop_match_pairs_kdtree(
            frac, rotation, translation, False, kdtree_ctx=kdtree_ctx
        )
        assert {(0, 1), (1, 0)} <= set(dense)
        assert set(kdtree) == set(dense)


def test_planar_separation_distance_uses_slab_normal_not_cartesian_xy():
    """Planar mode evaluates normal and in-plane gaps against a×b, not Cartesian z."""
    from metalsurfer._geom_pbc import project_out_normal
    from tests.placement._helpers import _tilted_make_slab

    atoms = _tilted_make_slab(nx=2, ny=2)
    an = SymmetryAnalyzer(atoms, symmetry_tolerance=0.1)
    n = an._slab_normal()
    # Pure normal separation > tol must NOT match even though in-plane projection is ~0.
    sep = 1.5 * n
    assert float(np.linalg.norm(project_out_normal(sep, n))) < 1e-9
    assert float(np.linalg.norm(sep[:2])) > 0.5
    assert not bool(an._within_match_tolerance(sep.reshape(1, 3), planar=True)[0])
    assert bool(an._within_match_tolerance((0.05 * n).reshape(1, 3), planar=True)[0])
    # Pure in-plane separation along a: planar distance equals |sep|.
    sep_ab = np.asarray(an._lattice[0], dtype=float)
    sep_ab = sep_ab / np.linalg.norm(sep_ab)
    assert float(np.linalg.norm(project_out_normal(sep_ab, n))) == pytest.approx(
        1.0, abs=1e-9
    )
    assert not bool(an._within_match_tolerance(sep_ab.reshape(1, 3), planar=True)[0])


def test_tilted_slab_symmetry_multiplicities_partition_raw():
    """Tilted slab (normal ≠ +z) still partitions raw sites into orbits."""
    from tests.placement._helpers import _tilted_make_slab

    slab = _tilted_make_slab(nx=2, ny=2)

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


def test_symmetry_module_imports_without_circular_import():
    """``metalsurfer.symmetry`` imports standalone (pytest masks the import cycle)."""
    proc = subprocess.run(
        [sys.executable, "-c", "from metalsurfer.symmetry import SymmetryAnalyzer"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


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

    slab = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=10.0)
    z = slab.positions[:, 2]
    top = slab.positions[z > float(z.max()) - 0.5]
    sites = [_make_site(p, slab_indices=(), env_fingerprint=()) for p in top]
    assert len(sites) >= 4

    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.1)
    reduced = an.analyze_site_symmetry(sites)
    assert sum(int(s.symmetry_multiplicity or 0) for s in reduced) == len(sites)
    assert len(reduced) < len(sites)


def test_mode_mismatch_periodic_on_non_pbc_cluster():
    """Periodic mode on a non-PBC cluster must raise a clear ValueError."""
    from ase.cluster import Octahedron

    cluster = Octahedron("Au", 3, cutoff=1)
    cluster.set_pbc(False)
    with pytest.raises(ValueError, match="Periodic symmetry requires"):
        SymmetryAnalyzer(cluster, mode="periodic")


def test_symmetry_tolerance_validation_and_small_positive_clamping():
    """Non-positive/non-finite/bool tolerances raise ValueError; tiny positive clamps symprec."""

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
    for bad_tol in (0.0, -0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="symmetry_tolerance"):
            SymmetryAnalyzer(slab, symmetry_tolerance=bad_tol)

    analyzer = SymmetryAnalyzer(slab, symmetry_tolerance=1e-8)
    assert analyzer.symmetry_tolerance == 1e-8
    assert analyzer.symprec == 1e-5
    assert len(analyzer._frac_ops_from_dataset()) >= 1


def test_empty_and_single_atom_site_lists():
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
    analyzer = SymmetryAnalyzer(slab, mode="periodic")
    assert analyzer.analyze_site_symmetry([]) == []
    single = _make_site(
        slab.get_positions()[-1] + np.array([0.0, 0.0, 1.5]),
        env_fingerprint=(("Cu",), (0.0,), 0),
    )
    reduced = analyzer.analyze_site_symmetry([single])
    assert len(reduced) == 1
    assert int(reduced[0].symmetry_multiplicity or 0) == 1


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
    assert len(ctx.sites) < len(sites)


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

    analyzer = SymmetryAnalyzer(atoms, symmetry_tolerance=tol, mode="periodic")
    orbits = analyzer.analyze_site_symmetry(
        [
            _make_site(p0, site_source="topology", env_fingerprint=(("Cu",), (), 1)),
            _make_site(p1, site_source="topology", env_fingerprint=(("Cu",), (), 1)),
        ],
        planar=False,
    )
    assert len(orbits) == 1
    assert orbits[0].symmetry_multiplicity == 2
    assert len(orbits[0].xyz) == 3


def test_empty_atoms_raises_value_error(monkeypatch):
    """SymmetryAnalyzer rejects empty Atoms objects without mutating spglib globals."""
    for flag in (True, False):
        monkeypatch.setattr(spglib.error, "OLD_ERROR_HANDLING", flag)
        with pytest.raises(ValueError, match="non-empty"):
            SymmetryAnalyzer(Atoms())
        assert spglib.error.OLD_ERROR_HANDLING is flag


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
    kdtree_ctx = an._symop_kdtree_context(frac, True)
    assert kdtree_ctx is not None
    kdtree = sorted(
        an._symop_match_pairs_kdtree(
            frac, rotation, translation, True, kdtree_ctx=kdtree_ctx
        )
    )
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
        _make_site(p, normal=n_hat, slab_indices=(i,), env_fingerprint=(("Pt",), (), 0))
        for i, p in enumerate(top_pts)
    ]
    auto_grouped = an.analyze_site_symmetry(sites, planar=None)
    explicit_grouped = an.analyze_site_symmetry(sites, planar=True)
    assert len(auto_grouped) == len(explicit_grouped) == 1


def test_rotated_centrosymmetric_cluster_recovers_full_symmetry():
    """Arbitrarily rotated centrosymmetric NP must not stop at P-1 (2 ops)."""
    from ase.cluster import Octahedron

    cluster = Octahedron("Au", 3, cutoff=1)
    # Arbitrary 3D rotation that breaks cubic box alignment while preserving inversion (2 ops).
    rot = Rotation.from_euler("xyz", [0.43, 0.71, 0.29]).as_matrix()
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

    tet = _make_ch4_cluster(box=None)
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
    kdtree_ctx = an._symop_kdtree_context(frac, False)
    assert kdtree_ctx is not None
    kdtree = sorted(
        an._symop_match_pairs_kdtree(
            frac, np.eye(3), np.zeros(3), False, kdtree_ctx=kdtree_ctx
        )
    )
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
    rot = Rotation.from_euler("xyz", [0.37, 0.83, 0.51]).as_matrix()
    oh_rot = Atoms("Au48", positions=np.asarray(oh_pts) @ rot.T)
    an_oh = SymmetryAnalyzer(oh_rot, symmetry_tolerance=0.05, mode="cluster")
    assert len(an_oh._frac_ops_from_dataset()) == 48


def test_symmetry_opposing_normals_asymmetric_sheet_and_prolate_d4h():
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
        _make_site(
            [0.0, 0.0, 6.0],
            normal=[0.0, 0.0, sign],
            env_fingerprint=(("C",), (0.0,), int(sign)),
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
    sites = [
        _make_site(
            [x, 0.0, 0.0],
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (0.0,), 0),
        )
        for x in (0.0, 0.06, 2.53)
    ]
    reduced = SymmetryAnalyzer(
        _cu4_slab(), symmetry_tolerance=0.10, mode="periodic"
    ).analyze_site_symmetry(sites, planar=True)
    assert len(reduced) == 1
    assert reduced[0].symmetry_multiplicity == 3


def test_cluster_symmetry_outside_padded_box_and_rotated_trimer():
    """Cluster sites past the padded box radius do not wrap-split, and rotated Cu3 aligns."""
    # Octahedral Cu6: sites at (±7.5, 0, 0) sit outside half_width ≈ 6.5 Å.
    cu6 = Atoms(
        "Cu6",
        positions=[
            [1.5, 0, 0],
            [-1.5, 0, 0],
            [0, 1.5, 0],
            [0, -1.5, 0],
            [0, 0, 1.5],
            [0, 0, -1.5],
        ],
        pbc=False,
    )
    far_sites = [
        _make_site(
            [x, 0.0, 0.0],
            normal=[np.sign(x), 0.0, 0.0],
            material_type="nanoparticle",
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (0.0,), 0),
        )
        for x in (7.5, -7.5)
    ]
    reduced = SymmetryAnalyzer(cu6, mode="cluster").analyze_site_symmetry(
        far_sites, planar=False
    )
    assert len(reduced) == 1 and reduced[0].symmetry_multiplicity == 2

    # Rotated equilateral Cu3 recovers exact box-aligned op count (4).
    tri = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.1650635, 0.0]])
    rot = Rotation.from_euler("xyz", [23.0, 41.0, 17.0], degrees=True).as_matrix()
    cu3_an = SymmetryAnalyzer(
        Atoms("Cu3", positions=(rot @ tri.T).T, pbc=False), mode="cluster"
    )
    assert len(cu3_an._frac_ops_from_dataset()) == 4


def test_symmetry_rejects_nonfinite_atoms_and_site_xyz():
    """Non-finite atomic positions or site.xyz raise ValueError cleanly (no spglib crash)."""
    bad_atoms = Atoms(
        "Cu2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]], pbc=False
    )
    with pytest.raises(ValueError, match="finite atomic positions"):
        SymmetryAnalyzer(bad_atoms, mode="cluster")

    an = SymmetryAnalyzer(make_slab(nx=2, ny=2), mode="periodic")
    with pytest.raises(ValueError, match="finite"):
        an.analyze_site_symmetry([_make_site([float("nan"), 0.0, 5.0])], planar=True)


def test_analyze_site_symmetry_handles_normal_angle_chaining():
    """Chained normal tilts (0 -> 14 -> 28 deg) split cleanly without crashing _verify_site_orbits."""
    angles_deg = (0.0, 14.0, 28.0)
    coords = ([0.0, 0.0, 2.0], [2.5, 0.0, 2.0], [0.0, 2.5, 2.0])
    sites = [
        _make_site(
            xyz,
            normal=[
                0.0,
                float(np.sin(np.deg2rad(ang))),
                float(np.cos(np.deg2rad(ang))),
            ],
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (0.0,), 0),
        )
        for xyz, ang in zip(coords, angles_deg, strict=True)
    ]
    an = SymmetryAnalyzer(_cu4_slab(), symmetry_tolerance=0.10, mode="periodic")
    reduced = an.analyze_site_symmetry(sites, planar=True)
    assert len(reduced) == 2
    assert sorted(int(s.symmetry_multiplicity or 0) for s in reduced) == [1, 2]


def test_analyze_site_symmetry_handles_distance_chaining():
    """Chained position offsets (0.0 -> 0.07 -> 0.14 A past 0.10 A tol) split cleanly."""
    # Translation (+2.5, 0, 0) pairs (0.0 -> 2.57, d=0.07) and (2.57 -> 0.14, d=0.07),
    # while 0.0 and 0.14 are 0.14 A > 0.10 A apart under every symmetry op.
    sites = [
        _make_site(
            [x, 0.0, 2.0],
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (0.0,), 0),
        )
        for x in (0.0, 2.57, 0.14)
    ]
    an = SymmetryAnalyzer(_cu4_slab(), symmetry_tolerance=0.10, mode="periodic")
    reduced = an.analyze_site_symmetry(sites, planar=True)
    assert len(reduced) == 2
    assert sorted(int(s.symmetry_multiplicity or 0) for s in reduced) == [1, 2]


def test_analyze_site_symmetry_runs_single_orbit_connectivity_pass(monkeypatch):
    """analyze_site_symmetry must not run a redundant second _orbit_connectivity pass."""
    sites = [
        _make_site(
            [x, y, 2.0],
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (0.0,), 0),
        )
        for x in (0.0, 2.5)
        for y in (0.0, 2.5)
    ]
    an = SymmetryAnalyzer(_cu4_slab(), symmetry_tolerance=0.10, mode="periodic")
    calls = {"n": 0}
    orig = an._orbit_connectivity

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(an, "_orbit_connectivity", _counting)
    reduced = an.analyze_site_symmetry(sites, planar=True)
    assert len(reduced) == 1
    assert reduced[0].symmetry_multiplicity == 4
    # Single component of 4 equivalent sites -> exactly 1 _orbit_connectivity call.
    assert calls["n"] == 1


def test_identity_op_does_not_merge_distinct_sites_via_bridge():
    """Distinct sites 0.07 A apart sharing a mirror-bridge component must not merge via I."""
    # P1+mirror cell (mirror across x=0 only, no translation/C2 along x).
    slab = Atoms(
        "CuAu",
        positions=[[1.0, 1.0, 0.0], [4.0, 1.0, 0.0]],
        cell=[5.0, 5.0, 15.0],
        pbc=[True, True, False],
    )
    an = SymmetryAnalyzer(slab, symmetry_tolerance=0.10, mode="periodic")
    # Force pure mirror x -> 5 - x + identity only.
    mirror = np.diag([-1.0, 1.0, 1.0])
    an._frac_ops_from_dataset = lambda: [  # type: ignore[method-assign]
        (np.eye(3), np.zeros(3)),
        (mirror, np.zeros(3)),
    ]
    # s0=(1.0,1,2) and s1=(1.07,1,2) both map near bridge s2=(3.965,1,2) under mirror,
    # while no non-identity op maps s0 -> s1.
    sites = [
        _make_site([x, 1.0, 2.0], env_fingerprint=(("Cu",), (0.0,), 0))
        for x in (1.0, 1.07, 3.965)
    ]
    reduced = an.analyze_site_symmetry(sites, planar=True)
    assert sorted(int(s.symmetry_multiplicity or 0) for s in reduced) == [1, 2]


def test_cluster_mode_planar_none_uses_3d_distance():
    cluster = Atoms("CuFe", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    an = SymmetryAnalyzer(cluster, symmetry_tolerance=0.1, mode="cluster")
    sites = [
        _make_site([1.0, 0.0, z], env_fingerprint=(("Cu",), (0.0,), 0))
        for z in (0.0, 4.0)
    ]
    assert len(an.analyze_site_symmetry(sites, planar=None)) == 2


def test_symprec_floor_emits_warning_and_cluster_probe_errors_log(caplog, monkeypatch):
    """symmetry_tolerance < 1e-5 logs warning; spglib probe errors log debug + warning."""
    import logging

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=5.0)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.symmetry"):
        caplog.clear()
        an = SymmetryAnalyzer(slab, symmetry_tolerance=1e-8)
    assert an.symprec == 1e-5
    assert any("symprec floor" in r.getMessage() for r in caplog.records)

    # Probe SpglibError logs debug in _try_spglib_dataset and warning in alignment.
    from metalsurfer import symmetry as sym_mod

    real_get_ds = sym_mod._get_spglib_dataset
    call_count = {"n": 0}

    def _flaky_ds(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise spglib.SpglibError("synthetic probe error")
        return real_get_ds(*args, **kwargs)

    monkeypatch.setattr(sym_mod, "_get_spglib_dataset", _flaky_ds)
    c1 = Atoms(
        "Au4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.3, 3.8, 0.0], [0.1, 0.4, 5.1]],
        pbc=False,
    )
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.symmetry"):
        caplog.clear()
        SymmetryAnalyzer(c1, symmetry_tolerance=0.05, mode="cluster")
    assert any(
        r.levelno == logging.DEBUG and "probe failed" in r.getMessage()
        for r in caplog.records
    )
    assert any(
        r.levelno == logging.WARNING and "spglib probe failure" in r.getMessage()
        for r in caplog.records
    )


def test_cluster_inertia_deg_tol_uses_symprec_squared_floor():
    """Small-radius clusters use symprec**2 floor instead of linear symprec."""
    # Small molecule (r_max ~ 0.6 A) with distinct inertia eigenvalues separated by
    # ~0.04 A^2 (> 4 * r_max * symprec = 0.024 and > symprec^2 = 1e-4, whereas
    # old max(symprec, ...) with symprec=0.05 would have been 0.05 > 0.04).
    tiny = Atoms(
        "H3",
        positions=[[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.1, 0.35, 0.0]],
        pbc=False,
    )
    an = SymmetryAnalyzer(tiny, symmetry_tolerance=0.01, mode="cluster")
    rel = tiny.positions - tiny.positions.mean(axis=0)
    radii = np.linalg.norm(rel, axis=1)
    cands = an._cluster_alignment_candidates(rel, radii)
    # Non-degenerate principal frame is returned (and only 1 candidate: no degenerate sweep).
    assert len(cands) == 1
    assert np.linalg.det(cands[0]) == pytest.approx(1.0, abs=1e-12)


def test_periodic_mode_respects_pbc_on_slabs_and_thin_vacuum():
    """Non-periodic slab axis does not wrap across vacuum or keep 3D c-translations."""
    # 1. Centered fcc111 keeps inversion/mirror ops while _symmetry_pbc respects pbc.
    centered = fcc111("Pt", size=(2, 2, 3), a=3.92, vacuum=8.0)
    centered.set_pbc([True, True, False])
    an_cent = SymmetryAnalyzer(centered, symmetry_tolerance=0.1, mode="periodic")
    assert an_cent._symmetry_pbc().tolist() == [True, True, False]
    assert len(an_cent._frac_ops_from_dataset()) == 48

    # 2. Thin-vacuum 2-layer slab (z=0.0, 2.5 in c=5.0): 3D spglib invents a spurious
    # c-translation t=[0, 0, 0.5], which must be discarded for pbc=[True, True, False].
    thin_2l = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
        cell=[4.0, 4.0, 5.0],
        pbc=[True, True, False],
    )
    an_thin = SymmetryAnalyzer(thin_2l, symmetry_tolerance=0.05, mode="periodic")
    ops = an_thin._frac_ops_from_dataset()
    # Every kept op must map atoms onto original z positions without z-wrapping.
    orig_z = np.sort(thin_2l.positions[:, 2])
    for R, t in ops:
        mapped_cart = (an_thin._fractional @ R.T + t) @ an_thin._lattice
        np.testing.assert_allclose(np.sort(mapped_cart[:, 2]), orig_z, atol=0.1)
    # Specifically, pure 3D z-shift (I, [0, 0, 0.5]) must NOT be present.
    assert not any(
        np.allclose(R, np.eye(3), atol=1e-6) and abs(t[2]) > 0.1 for R, t in ops
    )

    # 3. Thin-vacuum asymmetric slab: top & bottom void/pore sites (zero normal)
    # 0.10 A apart across the vacuum boundary MUST NOT merge!
    asym = Atoms(
        "Cu4Au4",
        positions=[
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
            [0.0, 0.0, 3.0],
            [2.0, 0.0, 3.0],
            [0.0, 2.0, 3.0],
            [2.0, 2.0, 3.0],
        ],
        cell=[4.0, 4.0, 5.0],
        pbc=[True, True, False],
    )
    an_asym = SymmetryAnalyzer(asym, symmetry_tolerance=0.2, mode="periodic")
    void_sites = [
        _make_site(
            [0.0, 0.0, 4.95],
            normal=[0.0, 0.0, 0.0],
            site_type="pore",
            kind="void",
            env_fingerprint=(("Cu",), (), 0),
        ),
        _make_site(
            [2.0, 0.0, 0.05],
            normal=[0.0, 0.0, 0.0],
            site_type="pore",
            kind="void",
            env_fingerprint=(("Cu",), (), 0),
        ),
    ]
    orbits_asym = an_asym.analyze_site_symmetry(void_sites, planar=False)
    assert len(orbits_asym) == 2

    # 4. Thin-vacuum symmetric slab with void sites at different distances from slab
    # (z=4.95 is +1.95 above top, z=0.05 is -0.95 below bottom) must NOT merge across c.
    sym_thin = Atoms(
        "Cu8",
        positions=asym.get_positions(),
        cell=[4.0, 4.0, 5.0],
        pbc=[True, True, False],
    )
    an_sym_thin = SymmetryAnalyzer(sym_thin, symmetry_tolerance=0.2, mode="periodic")
    orbits_sym_thin = an_sym_thin.analyze_site_symmetry(void_sites, planar=False)
    assert len(orbits_sym_thin) == 2

    # 5. Porous 3D framework (pbc=[True, True, True]) still wraps along all 3 axes.
    porous = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
        cell=[4.0, 4.0, 5.0],
        pbc=[True, True, True],
    )
    an_porous = SymmetryAnalyzer(porous, symmetry_tolerance=0.2, mode="periodic")
    assert an_porous._symmetry_pbc().tolist() == [True, True, True]
    pore_3d = [
        _make_site(
            [0.0, 0.0, 4.95],
            normal=[0.0, 0.0, 0.0],
            site_type="pore",
            kind="void",
            env_fingerprint=(("Cu",), (), 0),
        ),
        _make_site(
            [0.0, 0.0, 2.45],
            normal=[0.0, 0.0, 0.0],
            site_type="pore",
            kind="void",
            env_fingerprint=(("Cu",), (), 0),
        ),
    ]
    orbits_porous = an_porous.analyze_site_symmetry(pore_3d, planar=False)
    assert len(orbits_porous) == 1 and orbits_porous[0].symmetry_multiplicity == 2


def test_periodic_mode_warns_on_all_false_pbc_and_filtered_ops(caplog, monkeypatch):
    """mode='periodic' warns when pbc=[F,F,F] or non-PBC filter drops all non-identity ops."""
    import logging
    from types import SimpleNamespace

    # 1. All-False PBC with mode='periodic' logs a warning.
    mol_in_box = Atoms(
        "H2",
        positions=[[5.0, 5.0, 5.0], [5.0, 5.0, 5.74]],
        cell=[10.0, 10.0, 10.0],
        pbc=[False, False, False],
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.symmetry"):
        caplog.clear()
        SymmetryAnalyzer(mol_in_box, symmetry_tolerance=0.1, mode="periodic")
    assert any("pbc=[False, False, False]" in r.getMessage() for r in caplog.records)

    # 2. Multi-op spglib dataset where non-PBC filtering discards all non-identity ops.
    z_shifted = Atoms(
        "Cu2O2",
        positions=[
            [0.1, 0.2, 0.0],
            [0.1, 0.2, 2.5],
            [1.1, 1.7, 0.8],
            [1.1, 1.7, 3.3],
        ],
        cell=[4.0, 5.0, 5.0],
        pbc=[True, True, False],
    )
    an_shift = SymmetryAnalyzer(z_shifted, symmetry_tolerance=0.05, mode="periodic")
    with caplog.at_level(logging.WARNING, logger="metalsurfer.symmetry"):
        caplog.clear()
        ops = an_shift._frac_ops_from_dataset()
    assert len(ops) == 1
    assert any(
        "Non-PBC symmetry filter retained 1 of" in r.getMessage()
        for r in caplog.records
    )

    # 3. Non-PBC filtering leaving zero ops also emits a warning.
    an_empty = SymmetryAnalyzer(z_shifted, symmetry_tolerance=0.05, mode="periodic")
    monkeypatch.setattr(
        an_empty,
        "_ensure_dataset",
        lambda: SimpleNamespace(
            rotations=np.array([np.eye(3)]),
            translations=np.array([[0.0, 0.0, 0.5]]),
        ),
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.symmetry"):
        caplog.clear()
        ops_empty = an_empty._frac_ops_from_dataset()
    assert ops_empty == []
    assert any(
        "Non-PBC symmetry filter retained 0 of 1" in r.getMessage()
        for r in caplog.records
    )


def test_symmetry_debug_logs_partial_filter_and_singleton_orbits(caplog):
    """Debug logs fire for partial non-PBC op filtering and identity-only site orbits."""
    import logging

    # Partial non-PBC filtering: symmetric Cu4 + O4 slab keeps in-plane ops while dropping z-mirrors.
    cu_top = _cu4_slab()
    o_layer = cu_top.copy()
    o_layer.set_chemical_symbols(["O"] * len(o_layer))
    o_layer.translate((0.0, 0.0, 2.0))
    asym_slab = cu_top + o_layer
    asym_slab.set_cell([5.0, 5.0, 4.0])
    asym_slab.set_pbc([True, True, False])
    an_partial = SymmetryAnalyzer(asym_slab, symmetry_tolerance=0.05, mode="periodic")
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.symmetry"):
        caplog.clear()
        ops = an_partial._frac_ops_from_dataset()
    assert len(ops) > 1
    assert any(
        r.levelno == logging.DEBUG
        and "Non-PBC symmetry filter retained" in r.getMessage()
        for r in caplog.records
    )

    # Identity-only structure with >= 2 sites logs debug singleton-orbit message.
    p1_slab = Atoms(
        "CuFeNi",
        positions=[[0.1, 0.2, 0.0], [2.3, 0.7, 0.4], [1.1, 3.2, 1.3]],
        cell=[5.0, 6.0, 15.0],
        pbc=[True, True, False],
    )
    an_p1 = SymmetryAnalyzer(p1_slab, symmetry_tolerance=0.05, mode="periodic")
    sites = [
        _make_site([0.1, 0.2, 2.0], slab_indices=(0,)),
        _make_site([2.3, 0.7, 2.0], slab_indices=(1,)),
    ]
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.symmetry"):
        caplog.clear()
        out = an_p1.analyze_site_symmetry(sites)
    assert len(out) == 2
    assert any(
        r.levelno == logging.DEBUG
        and "no non-identity symmetry operations" in r.getMessage()
        for r in caplog.records
    )
