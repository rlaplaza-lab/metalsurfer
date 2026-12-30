"""Tests for top-layer identification and frozen-index computation."""

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.surface_prep import (
    apply_surface_constraints,
    check_frozen_substrate_displacement,
    compute_frozen_indices,
    format_atom_index_ranges,
    frozen_indices_from_constraints,
    identify_relaxable_surface_indices,
    log_substrate_freeze_policy,
    max_frozen_substrate_displacement,
)

from .conftest import make_nanoparticle, make_porous_framework, make_slab


@pytest.fixture
def small_slab_4l():
    return make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)


@pytest.fixture
def small_slab_2l():
    return make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)


def test_identify_relaxable_surface_slab(small_slab_4l):
    top = identify_relaxable_surface_indices(
        small_slab_4l, material_type="slab", tolerance=0.5
    )
    assert len(top) == 4
    assert all(abs(small_slab_4l.get_positions()[idx, 2] - 6.0) < 1e-9 for idx in top)


@pytest.mark.parametrize(
    ("kwargs", "expected_len"),
    [
        ({"relax_top_layer": True, "top_layer_tolerance": 0.5}, 12),
        ({"relax_top_layer": False}, 16),
        ({"relax_top_layer": False, "freeze_symbols": []}, 16),
        ({"relax_top_layer": False, "freeze_symbols": None}, 16),
    ],
    ids=["relax_top", "all_frozen", "empty_symbols", "none_symbols"],
)
def test_compute_frozen_indices_slab_modes(small_slab_4l, kwargs, expected_len):
    frozen = compute_frozen_indices(small_slab_4l, material_type="slab", **kwargs)
    assert len(frozen) == expected_len
    if kwargs.get("relax_top_layer"):
        top_z = max(small_slab_4l.get_positions()[:, 2])
        assert all(
            small_slab_4l.get_positions()[i, 2] < top_z - 0.5 + 1e-6 for i in frozen
        )
    else:
        assert frozen == list(range(len(small_slab_4l)))


def test_freeze_symbols_matching_and_warnings(small_slab_2l, caplog):
    with pytest.raises(ValueError, match="matched no atoms"):
        compute_frozen_indices(
            small_slab_2l, freeze_symbols=["Pt"], material_type="slab"
        )

    syms = small_slab_2l.get_chemical_symbols()
    for i in range(0, len(syms), 2):
        syms[i] = "Cu"
    small_slab_2l.set_chemical_symbols(syms)

    assert compute_frozen_indices(
        small_slab_2l, freeze_symbols=["Ru"], material_type="slab"
    ) == [1, 3, 5, 7]

    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep.freeze"):
        frozen = compute_frozen_indices(
            small_slab_2l, freeze_symbols=["Ru", "Pt"], material_type="slab"
        )
    assert "Pt" in caplog.text
    assert frozen == [1, 3, 5, 7]


def test_apply_and_read_surface_constraints(small_slab_4l, small_slab_2l):
    small_slab_4l.set_constraint()
    constrained = apply_surface_constraints(
        small_slab_4l,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        material_type="slab",
    )
    assert frozen_indices_from_constraints(constrained) == compute_frozen_indices(
        small_slab_4l,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        material_type="slab",
    )

    small_slab_2l.set_constraint(FixAtoms(indices=[0, 1, 2]))
    assert frozen_indices_from_constraints(small_slab_2l) == [0, 1, 2]
    assert format_atom_index_ranges([]) == "(none)"
    assert format_atom_index_ranges([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8"


@pytest.mark.parametrize(
    ("n_layers", "relax_top", "expected_substrings"),
    [
        (2, False, ["all 8 substrate atoms frozen", "Ru×8"]),
        (4, True, ["12/16 substrate atoms frozen", "4 free to move", "moving"]),
    ],
    ids=["all_frozen", "partial_freeze"],
)
def test_log_substrate_freeze_policy(caplog, n_layers, relax_top, expected_substrings):
    slab = make_slab(nx=2, ny=2, n_layers=n_layers, spacing=2.0)
    if relax_top:
        slab.set_constraint()
        slab = apply_surface_constraints(
            slab, relax_top_layer=True, top_layer_tolerance=0.5, material_type="slab"
        )
    with caplog.at_level("INFO"):
        log_substrate_freeze_policy(slab, context="Test slab")
    for substr in expected_substrings:
        assert substr in caplog.text


def test_relaxable_surface_nanoparticle_outer_shell():
    nanoparticle = make_nanoparticle()
    free = identify_relaxable_surface_indices(
        nanoparticle,
        tolerance=0.5,
        material_type="nanoparticle",
    )
    positions = nanoparticle.get_positions()
    com = positions.mean(axis=0)
    dists = np.linalg.norm(positions - com, axis=1)
    r_max = float(np.max(dists))
    assert free
    for idx in free:
        assert dists[idx] >= r_max - 0.5 - 1e-6
    frozen = compute_frozen_indices(
        nanoparticle,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        material_type="nanoparticle",
    )
    center = int(np.argmin(dists))
    assert center in frozen


def test_porous_freeze_empty_pore_uses_mic_neighbor(monkeypatch):
    """An empty-support pore just inside +a selects the atom just inside a=0."""
    from metalsurfer.placement.site_types import Site
    from metalsurfer.surface_prep import freeze as freeze_mod

    cell = np.diag([10.0, 10.0, 10.0])
    framework = Atoms(
        "C2",
        positions=[[0.2, 5.0, 5.0], [5.0, 5.0, 5.0]],
        cell=cell,
        pbc=[True, True, True],
    )
    pore = Site(
        xyz=np.array([9.7, 5.0, 5.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        site_type="pore",
        slab_indices=(),
        material_type="nanoparticle",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    monkeypatch.setattr(freeze_mod, "get_unified_sites", lambda *_a, **_k: [pore])
    free = identify_relaxable_surface_indices(
        framework, material_type="porous", tolerance=0.5
    )
    assert free == [0]


def test_relaxable_surface_porous_pore_boundary():
    porous = make_porous_framework()
    free = identify_relaxable_surface_indices(
        porous,
        tolerance=0.5,
        material_type="porous",
    )
    assert free
    assert len(free) <= len(porous)
    frozen = compute_frozen_indices(
        porous,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        material_type="porous",
    )
    assert len(frozen) + len(free) == len(porous)
    constrained = apply_surface_constraints(
        porous,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        material_type="porous",
    )
    assert frozen_indices_from_constraints(constrained) == (
        frozen if frozen else list(range(len(porous)))
    )


def test_porous_freeze_selects_all_equidistant_pore_wall_atoms(monkeypatch):
    """Symmetric pore cavity must free all equidistant wall atoms, not just k=1."""
    from metalsurfer.placement.site_types import Site
    from metalsurfer.surface_prep import freeze as freeze_mod

    a = 3.0
    coords = []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                if (ix, iy, iz) == (1, 1, 1):
                    continue  # central pore cavity at (3.0, 3.0, 3.0)
                coords.append([ix * a, iy * a, iz * a])
    framework = Atoms(
        "C" * len(coords),
        positions=coords,
        cell=np.diag([3 * a, 3 * a, 3 * a]),
        pbc=[True, True, True],
    )
    pore = Site(
        xyz=np.array([a, a, a]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        slab_indices=(),
        material_type="porous",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    monkeypatch.setattr(freeze_mod, "get_unified_sites", lambda *_a, **_k: [pore])
    free = identify_relaxable_surface_indices(
        framework, material_type="porous", tolerance=0.2
    )
    # Exactly the 6 face-sharing neighbors at distance a=3.0 (not 12 edge at 4.24 A).
    assert len(free) == 6


def test_max_frozen_substrate_displacement_ignores_negative_indices():
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    combined = slab.copy()
    combined += Atoms("H", positions=[[0.0, 0.0, 8.0]])
    moved = combined.copy()
    pos = moved.get_positions()
    pos[-1, 0] += 3.0  # move only the adsorbate atom at index -1
    moved.set_positions(pos, apply_constraint=False)
    disp = max_frozen_substrate_displacement(
        moved,
        slab,
        slab_size=len(slab),
        frozen_indices=[-1, 0, 1],
    )
    assert disp == pytest.approx(0.0)


def test_check_frozen_substrate_displacement_detects_drift():
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    slab = apply_surface_constraints(slab, relax_top_layer=False, material_type="slab")
    combined = slab.copy()
    combined += Atoms("H", positions=[[0.0, 0.0, 8.0]])
    drifted = combined.copy()
    drifted.set_constraint()
    pos = drifted.get_positions()
    pos[0, 0] += 0.05
    drifted.set_positions(pos)
    ok, reason = check_frozen_substrate_displacement(drifted, slab, slab_size=len(slab))
    assert not ok
    assert "displaced" in reason
    assert max_frozen_substrate_displacement(drifted, slab, slab_size=len(slab)) > 0.04


def test_check_frozen_substrate_displacement_passes_when_fixed():
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    slab = apply_surface_constraints(slab, relax_top_layer=False, material_type="slab")
    combined = slab.copy()
    combined += Atoms("H", positions=[[0.0, 0.0, 8.0]])
    ok, _ = check_frozen_substrate_displacement(combined, slab, slab_size=len(slab))
    assert ok


def test_max_frozen_substrate_displacement_raises_on_short_atoms():
    from metalsurfer.exceptions import GeometryValidationError

    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    slab = apply_surface_constraints(slab, relax_top_layer=False, material_type="slab")
    combined = slab.copy()
    combined += Atoms("H", positions=[[0.0, 0.0, 8.0]])
    short = combined[:2].copy()
    with pytest.raises(GeometryValidationError, match="optimized structure"):
        max_frozen_substrate_displacement(short, slab, slab_size=len(slab))


def test_relax_top_layer_two_layer_tolerance_freezes_bottom_half():
    """Large top_layer_tolerance must free only the top band, not the whole slab.

    Multi-layer Cu(111)-like slabs use ~2 Å interlayer spacing; a 2.1 Å tolerance
    should leave two layers free and freeze the rest (camphor demo policy).
    """
    slab = make_slab(nx=4, ny=4, n_layers=4, spacing=2.08)
    free = identify_relaxable_surface_indices(slab, material_type="slab", tolerance=2.1)
    frozen = compute_frozen_indices(
        slab,
        relax_top_layer=True,
        top_layer_tolerance=2.1,
        material_type="slab",
    )
    assert len(free) == 32  # two layers × 4×4
    assert len(frozen) == 32
    constrained = apply_surface_constraints(
        slab,
        relax_top_layer=True,
        top_layer_tolerance=2.1,
        material_type="slab",
    )
    assert frozen_indices_from_constraints(constrained) == frozen


def test_relax_top_layer_empty_freeze_falls_back_to_full_substrate(caplog):
    """If every atom would be free, apply_surface_constraints freezes all atoms."""
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    # Tolerance larger than slab thickness → simple band frees everyone.
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        constrained = apply_surface_constraints(
            slab,
            relax_top_layer=True,
            top_layer_tolerance=100.0,
            material_type="slab",
        )
    frozen = frozen_indices_from_constraints(constrained)
    assert frozen == list(range(len(slab)))
    assert any("no atoms frozen" in r.message for r in caplog.records)


def test_deposit_adatoms_refreshes_fixatoms_for_new_atoms(tmp_path):
    """Appending adatoms must not leave them free under stale base FixAtoms."""
    from metalsurfer.surface_prep import Substrate, deposit_adatoms

    base = Substrate(make_slab(nx=4, ny=4, n_layers=3), material_type="slab")
    n_base = len(base.atoms)
    assert frozen_indices_from_constraints(base.atoms) == list(range(n_base))

    deposited = deposit_adatoms(
        base,
        "Sn",
        coverage_fraction=0.2,
        seed=42,
        results_dir=str(tmp_path),
        relaxation_mode="none",
        config=AdsorptionConfig(),
    )
    n_total = len(deposited.atoms)
    assert n_total > n_base
    assert frozen_indices_from_constraints(deposited.atoms) == list(range(n_total))


def test_check_frozen_substrate_displacement_rejects_nan_positions():
    """Non-finite frozen coordinates must fail instead of slipping past NaN > tol."""
    from metalsurfer.surface_prep.freeze import check_frozen_substrate_displacement

    slab = apply_surface_constraints(
        make_slab(nx=2, ny=2, n_layers=2), relax_top_layer=True, material_type="slab"
    )
    bad = slab.copy()
    pos = bad.get_positions()
    pos[0, 0] = float("nan")
    bad.set_positions(pos, apply_constraint=False)
    ok, reason = check_frozen_substrate_displacement(bad, slab)
    assert not ok
    assert "non-finite" in reason


@pytest.mark.parametrize("material_type", ["slab", "nanoparticle", "porous"])
def test_identify_relaxable_surface_indices_rejects_nonfinite_all_materials(
    material_type: str,
):
    """Non-finite atomic positions raise GeometryValidationError for all material types."""
    from metalsurfer.exceptions import GeometryValidationError

    atoms = make_slab(nx=2, ny=2, n_layers=2)
    pos = atoms.get_positions()
    pos[0, 2] = float("nan")
    atoms.set_positions(pos, apply_constraint=False)
    with pytest.raises(GeometryValidationError, match="non-finite atomic positions"):
        identify_relaxable_surface_indices(atoms, material_type=material_type)

    # List/empty positions work cleanly with include_sparse_decorations=True.
    from metalsurfer.surface_prep.freeze import top_layer_indices_by_height

    assert (
        top_layer_indices_by_height(
            [], np.eye(3) * 10.0, 0.5, include_sparse_decorations=True
        )
        == []
    )
    assert top_layer_indices_by_height(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 2.0]],
        np.diag([10.0, 10.0, 20.0]),
        0.5,
        include_sparse_decorations=True,
    ) == [1]


def test_deposit_adatoms_preserves_partial_fixatoms_and_freezes_unconstrained_base(
    tmp_path,
):
    """Partial base FixAtoms stays intact (top layer + adatoms free); unconstrained base freezes all."""
    from metalsurfer.surface_prep import Substrate, deposit_adatoms

    partial_slab = apply_surface_constraints(
        make_slab(nx=4, ny=4, n_layers=3),
        relax_top_layer=True,
        material_type="slab",
    )
    base_frozen = frozen_indices_from_constraints(partial_slab)
    n_base = len(partial_slab)
    assert 0 < len(base_frozen) < n_base

    deposited_partial = deposit_adatoms(
        Substrate(partial_slab, material_type="slab"),
        "Sn",
        coverage_fraction=0.2,
        seed=42,
        results_dir=str(tmp_path / "partial"),
        relaxation_mode="none",
        config=AdsorptionConfig(),
    )
    assert len(deposited_partial.atoms) > n_base
    assert frozen_indices_from_constraints(deposited_partial.atoms) == base_frozen

    unconstrained = make_slab(nx=4, ny=4, n_layers=3)
    unconstrained.set_constraint()
    assert frozen_indices_from_constraints(unconstrained) == []
    deposited_unconstrained = deposit_adatoms(
        Substrate(unconstrained, material_type="slab"),
        "Sn",
        coverage_fraction=0.2,
        seed=42,
        results_dir=str(tmp_path / "unconstrained"),
        relaxation_mode="none",
        config=AdsorptionConfig(),
    )
    n_total = len(deposited_unconstrained.atoms)
    assert n_total > len(unconstrained)
    assert frozen_indices_from_constraints(deposited_unconstrained.atoms) == list(
        range(n_total)
    )


def test_top_layer_indices_by_height_strict_vs_sparse_decorations():
    from metalsurfer.surface_prep.freeze import top_layer_indices_by_height

    slab = make_slab(nx=3, ny=2, n_layers=3)
    cell = np.asarray(slab.get_cell(), dtype=float)
    top_z = float(np.max(slab.positions[:, 2]))
    pos_with_adatom = np.vstack([slab.positions, [[2.0, 2.0, top_z + 1.8]]])
    adatom_idx = len(slab)
    strict = top_layer_indices_by_height(pos_with_adatom, cell, 0.5)
    assert strict == [adatom_idx]
    with_dec = top_layer_indices_by_height(
        pos_with_adatom, cell, 0.5, include_sparse_decorations=True
    )
    assert adatom_idx in with_dec and len(with_dec) >= 7


def test_identify_relaxable_surface_1ml_adsorbate_and_benzene_preserve_top_substrate():
    """Full 1 ML O or planar benzene on Cu(2,2,4) leaves adsorbate + top Cu free."""
    from ase.build import fcc111

    cu = fcc111("Cu", size=(2, 2, 4), vacuum=10.0)
    cu.set_pbc([True, True, False])
    z_top = float(np.max(cu.positions[:, 2]))
    top_cu = [i for i, z in enumerate(cu.positions[:, 2]) if z >= z_top - 0.5]
    assert len(top_cu) == 4

    # 1 ML O (4 O atoms) directly above the 4 top Cu atoms
    o_layer = Atoms(
        "O4",
        positions=[
            [cu.positions[i, 0], cu.positions[i, 1], z_top + 1.3] for i in top_cu
        ],
    )
    cu_o = cu + o_layer
    free_o = set(
        identify_relaxable_surface_indices(cu_o, material_type="slab", tolerance=0.5)
    )
    frozen_o = set(
        compute_frozen_indices(
            cu_o, relax_top_layer=True, top_layer_tolerance=0.5, material_type="slab"
        )
    )
    assert free_o == set(top_cu) | {16, 17, 18, 19}
    assert len(frozen_o) == 12  # bottom 3 Cu layers frozen

    # Planar benzene (6 C + 6 H = 12 atoms > layer size 4) on Cu(2,2,4)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    cx, cy = float(np.mean(cu.positions[:, 0])), float(np.mean(cu.positions[:, 1]))
    c_pos = [[cx + 1.4 * np.cos(a), cy + 1.4 * np.sin(a), z_top + 2.2] for a in angles]
    h_pos = [[cx + 2.5 * np.cos(a), cy + 2.5 * np.sin(a), z_top + 2.2] for a in angles]
    cu_bz = cu + Atoms("C6H6", positions=c_pos + h_pos)
    free_bz = set(
        identify_relaxable_surface_indices(cu_bz, material_type="slab", tolerance=0.5)
    )
    assert free_bz == set(top_cu) | set(range(16, 28))

    # Homometallic 1 ML Cu-on-Cu (bottom-anchored) stays as the topmost Cu layer
    cu_anchored = cu.copy()
    cu_anchored.translate((0.0, 0.0, -float(np.min(cu_anchored.positions[:, 2]))))
    z_top_anc = float(np.max(cu_anchored.positions[:, 2]))
    cu_extra = cu_anchored + Atoms(
        "Cu4",
        positions=[
            [cu_anchored.positions[i, 0], cu_anchored.positions[i, 1], z_top_anc + 2.08]
            for i in top_cu
        ],
    )
    free_cu5 = set(
        identify_relaxable_surface_indices(
            cu_extra, material_type="slab", tolerance=0.5
        )
    )
    assert free_cu5 == {16, 17, 18, 19}


def test_identify_relaxable_surface_oxide_slab_and_substrate_indices():
    """Oxide O-termination is not over-peeled; explicit substrate_indices anchors top layer."""
    # Layered RuO2-like slab: interior layers contain both Ru and O, top layer is O.
    positions = []
    symbols = []
    xy = [(0.0, 0.0), (2.2, 0.0), (0.0, 2.2), (2.2, 2.2)]
    layer_specs = [
        (0.0, ["O"] * 4),
        (1.3, ["Ru"] * 4),
        (2.6, ["O"] * 4),
        (3.9, ["Ru"] * 4),
        (5.2, ["O"] * 4),
    ]
    for z, syms in layer_specs:
        for (x, y), sym in zip(xy, syms, strict=True):
            positions.append([x, y, z])
            symbols.append(sym)
    ruo2 = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[4.4, 4.4, 20.0],
        pbc=[True, True, False],
    )
    free_oxide = identify_relaxable_surface_indices(
        ruo2, material_type="slab", tolerance=0.5
    )
    # Only the top O termination (indices 16..19) is free; subsurface Ru/O stay frozen.
    assert free_oxide == [16, 17, 18, 19]

    # Adding an O2 adsorbate on RuO2 shares element O with substrate:
    # passing substrate_indices explicitly keeps both O2 and top RuO2 O layer free.
    ruo2_o2 = ruo2 + Atoms("O2", positions=[[1.1, 1.1, 7.0], [1.1, 1.1, 8.2]])
    free_with_sub_idx = identify_relaxable_surface_indices(
        ruo2_o2,
        material_type="slab",
        tolerance=0.5,
        substrate_indices=list(range(len(ruo2))),
    )
    assert free_with_sub_idx == [16, 17, 18, 19, 20, 21]

    with pytest.raises(ValueError, match="non-empty"):
        identify_relaxable_surface_indices(
            ruo2, material_type="slab", substrate_indices=[]
        )
    with pytest.raises(ValueError, match="out-of-range"):
        identify_relaxable_surface_indices(
            ruo2, material_type="slab", substrate_indices=[0, 999]
        )


def test_compute_frozen_indices_rejects_freeze_symbols_with_relax_top_layer(
    small_slab_4l,
):
    with pytest.raises(
        ValueError, match="Cannot combine freeze_symbols with relax_top_layer=True"
    ):
        compute_frozen_indices(
            small_slab_4l,
            relax_top_layer=True,
            freeze_symbols=["Ru"],
            material_type="slab",
        )


def test_apply_surface_constraints_preserves_non_fixatoms_constraints(small_slab_4l):
    """apply_surface_constraints replaces FixAtoms while keeping other ASE constraints."""
    from ase.constraints import FixedLine

    line_c = FixedLine(12, [0, 0, 1])
    small_slab_4l.set_constraint([line_c, FixAtoms(indices=[0, 1])])
    constrained = apply_surface_constraints(
        small_slab_4l,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        material_type="slab",
    )
    line_constraints = [c for c in constrained.constraints if isinstance(c, FixedLine)]
    fix_constraints = [c for c in constrained.constraints if isinstance(c, FixAtoms)]
    assert len(line_constraints) == 1
    assert len(fix_constraints) == 1
    assert len(frozen_indices_from_constraints(constrained)) == 12


def test_identify_relaxable_surface_bottom_passivated_slab_keeps_top_face():
    """Element-disjoint bottom passivation layer must not flip face_sign to -1 (#4)."""
    xy = [(0.0, 0.0), (2.2, 0.0), (0.0, 2.2), (2.2, 2.2)]
    positions = []
    symbols = []
    # Bottom H passivation at z=5.0, Si slab at z=8.0, 10.0, 12.0 in c=18.5:
    # vac_minus = 5.0, vac_plus = 6.5 -> top Si (z=12.0) is the exposed face.
    for z, sym in ((5.0, "H"), (8.0, "Si"), (10.0, "Si"), (12.0, "Si")):
        for x, y in xy:
            positions.append([x, y, z])
            symbols.append(sym)
    si_h = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[4.4, 4.4, 18.5],
        pbc=[True, True, False],
    )
    free = identify_relaxable_surface_indices(si_h, material_type="slab", tolerance=0.5)
    # Top Si layer (indices 12..15) is freed; bottom H + lower Si stay frozen.
    assert free == [12, 13, 14, 15]

    # Inverted slab (more vacuum below than above) with bottom O overlayer
    # still peels the bottom overlayer and frees bottom O + bottom Cu.
    inv_pos = []
    inv_syms = []
    for z, sym in ((12.5, "O"), (14.0, "Cu"), (16.0, "Cu"), (18.0, "Cu")):
        for x, y in xy:
            inv_pos.append([x, y, z])
            inv_syms.append(sym)
    inv_slab = Atoms(
        symbols=inv_syms,
        positions=inv_pos,
        cell=[4.4, 4.4, 20.0],
        pbc=[True, True, False],
    )
    free_inv = identify_relaxable_surface_indices(
        inv_slab, material_type="slab", tolerance=0.5
    )
    assert free_inv == [0, 1, 2, 3, 4, 5, 6, 7]


def test_identify_relaxable_surface_symmetric_overlayers_and_porous_guard():
    """#5/#22/#23/#46/#57: symmetric overlayers, bottom passivation, oxide, custom tol, porous guard."""
    xy = [(0.0, 0.0), (2.2, 0.0), (0.0, 2.2), (2.2, 2.2)]

    def _layered_slab(layers: list[tuple[float, str]], c: float = 22.0) -> Atoms:
        pos, syms = [], []
        for z, sym in layers:
            for x, y in xy:
                pos.append([x, y, z])
                syms.append(sym)
        return Atoms(
            symbols=syms,
            positions=pos,
            cell=[4.4, 4.4, c],
            pbc=[True, True, False],
        )

    # (a) Symmetric [O, Cu, Cu, Cu, O] peels both O overlayers -> top Cu + top O free.
    sym_o_cu = _layered_slab(
        [(2.0, "O"), (3.5, "Cu"), (5.5, "Cu"), (7.5, "Cu"), (9.0, "O")], c=22.0
    )
    assert identify_relaxable_surface_indices(
        sym_o_cu, material_type="slab", tolerance=0.5
    ) == [12, 13, 14, 15, 16, 17, 18, 19]

    # (b) Bottom-passivated [H, Si, Si, Si] with top O overlayer keeps face_sign=+1
    # and frees top Si + top O (bottom H stays frozen).
    passivated_with_o = _layered_slab(
        [(5.0, "H"), (8.0, "Si"), (10.0, "Si"), (12.0, "Si"), (13.5, "O")], c=18.5
    )
    assert identify_relaxable_surface_indices(
        passivated_with_o, material_type="slab", tolerance=0.5
    ) == [12, 13, 14, 15, 16, 17, 18, 19]

    # (c) Inverted bottom-exposed symmetric [O, Cu, Cu, Cu, O] frees bottom O + bottom Cu.
    inv_sym = _layered_slab(
        [(11.0, "O"), (12.5, "Cu"), (14.5, "Cu"), (16.5, "Cu"), (18.0, "O")], c=20.0
    )
    assert identify_relaxable_surface_indices(
        inv_sym, material_type="slab", tolerance=0.5
    ) == [0, 1, 2, 3, 4, 5, 6, 7]

    # (d) Alternating oxide O-Ru-O-Ru-O is NOT over-peeled: only top O is free.
    oxide = _layered_slab(
        [(2.0, "O"), (3.3, "Ru"), (4.6, "O"), (5.9, "Ru"), (7.2, "O")], c=20.0
    )
    assert identify_relaxable_surface_indices(
        oxide, material_type="slab", tolerance=0.5
    ) == [16, 17, 18, 19]

    # (e) Custom tolerance=1.5 with substrate_indices uses layer_tol=1.5 so a stepped
    # top layer 1.0 Å above the next layer merges into the dense core rather than
    # being peeled as sparse at default layer_tol=0.5.
    stepped = Atoms(
        symbols=["Cu"] * 9,
        positions=[
            [0.0, 0.0, 14.0],
            [2.2, 0.0, 14.0],
            [0.0, 2.2, 14.0],
            [2.2, 2.2, 14.0],
            [0.0, 0.0, 16.0],
            [2.2, 0.0, 16.0],
            [0.0, 2.2, 16.0],
            [2.2, 2.2, 16.0],
            [1.1, 1.1, 17.0],
        ],
        cell=[4.4, 4.4, 20.0],
        pbc=[True, True, False],
    )
    free_stepped = identify_relaxable_surface_indices(
        stepped,
        material_type="slab",
        tolerance=1.5,
        substrate_indices=list(range(len(stepped))),
    )
    # Inverted (vac_minus=14.0 >> vac_plus=3.0): bottom layer (0..3) is free.
    assert free_stepped == [0, 1, 2, 3]

    # (f) #46: substrate_indices on porous raises ValueError explicitly.
    cage = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [5, 0, 0], [0, 5, 0], [5, 5, 0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )
    with pytest.raises(
        ValueError,
        match="substrate_indices is not supported for material_type='porous'",
    ):
        identify_relaxable_surface_indices(
            cage, material_type="porous", substrate_indices=[0, 1]
        )
