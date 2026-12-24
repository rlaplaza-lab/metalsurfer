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


def test_identify_relaxable_surface_slab():
    slab = make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)
    top = identify_relaxable_surface_indices(slab, material_type="slab", tolerance=0.5)
    expected_z = 6.0
    for idx in top:
        assert abs(slab.get_positions()[idx, 2] - expected_z) < 1e-9
    assert len(top) == 4


def test_frozen_indices_default_relax_top():
    slab = make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)
    frozen = compute_frozen_indices(
        slab, relax_top_layer=True, top_layer_tolerance=0.5, material_type="slab"
    )
    assert len(frozen) == 12
    top_z = max(slab.get_positions()[:, 2])
    for idx in frozen:
        assert slab.get_positions()[idx, 2] < top_z - 0.5 + 1e-6


def test_frozen_indices_all_frozen():
    slab = make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)
    frozen = compute_frozen_indices(slab, relax_top_layer=False, material_type="slab")
    assert len(frozen) == len(slab)


def test_frozen_indices_by_symbol():
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    syms = slab.get_chemical_symbols()
    for i in range(0, len(syms), 2):
        syms[i] = "Cu"
    slab.set_chemical_symbols(syms)

    frozen = compute_frozen_indices(slab, freeze_symbols=["Ru"], material_type="slab")
    assert frozen == [1, 3, 5, 7]


def test_freeze_symbols_no_match_raises():
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    with pytest.raises(ValueError, match="matched no atoms"):
        compute_frozen_indices(slab, freeze_symbols=["Pt"], material_type="slab")


def test_freeze_symbols_partial_match_warns(caplog):
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    syms = slab.get_chemical_symbols()
    for i in range(0, len(syms), 2):
        syms[i] = "Cu"
    slab.set_chemical_symbols(syms)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep.freeze"):
        frozen = compute_frozen_indices(
            slab, freeze_symbols=["Ru", "Pt"], material_type="slab"
        )
    assert "Pt" in caplog.text
    assert frozen
    assert all(slab.get_chemical_symbols()[i] == "Ru" for i in frozen)


def test_frozen_indices_empty_symbols_means_freeze_all():
    """YAML/API ``freeze_symbols=[]`` must not silently freeze nothing."""
    slab = make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)
    frozen_empty = compute_frozen_indices(
        slab, relax_top_layer=False, freeze_symbols=[], material_type="slab"
    )
    frozen_none = compute_frozen_indices(
        slab, relax_top_layer=False, freeze_symbols=None, material_type="slab"
    )
    assert frozen_empty == list(range(len(slab)))
    assert frozen_empty == frozen_none


def test_apply_surface_constraints_round_trip():
    slab = make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)
    slab.set_constraint()
    constrained = apply_surface_constraints(
        slab, relax_top_layer=True, top_layer_tolerance=0.5, material_type="slab"
    )
    assert frozen_indices_from_constraints(constrained) == compute_frozen_indices(
        slab, relax_top_layer=True, top_layer_tolerance=0.5, material_type="slab"
    )


def test_frozen_indices_from_constraints_reads_fixatoms():
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    slab.set_constraint(FixAtoms(indices=[0, 1, 2]))
    assert frozen_indices_from_constraints(slab) == [0, 1, 2]


def test_format_atom_index_ranges():
    assert format_atom_index_ranges([]) == "(none)"
    assert format_atom_index_ranges([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8"


def test_log_substrate_freeze_policy_all_frozen(caplog):
    slab = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    with caplog.at_level("INFO"):
        log_substrate_freeze_policy(slab, context="Test slab")
    assert "all 8 substrate atoms frozen" in caplog.text
    assert "Ru×8" in caplog.text


def test_log_substrate_freeze_policy_partial_freeze(caplog):
    slab = make_slab(nx=2, ny=2, n_layers=4, spacing=2.0)
    slab.set_constraint()
    slab = apply_surface_constraints(
        slab, relax_top_layer=True, top_layer_tolerance=0.5, material_type="slab"
    )
    with caplog.at_level("INFO"):
        log_substrate_freeze_policy(slab, context="Test slab")
    assert "12/16 substrate atoms frozen" in caplog.text
    assert "4 free to move" in caplog.text
    assert "moving" in caplog.text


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
    # At pore_threshold=3.2 A, only the main zeolite channel pores qualify, so
    # channel-wall atoms stay free while interior framework atoms remain frozen.
    free = identify_relaxable_surface_indices(
        porous,
        tolerance=0.5,
        pore_threshold=3.2,
        material_type="porous",
    )
    assert free
    assert len(free) < len(porous)
    frozen = compute_frozen_indices(
        porous,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        pore_threshold=3.2,
        material_type="porous",
    )
    assert len(frozen) + len(free) == len(porous)
    constrained = apply_surface_constraints(
        porous,
        relax_top_layer=True,
        top_layer_tolerance=0.5,
        pore_threshold=3.2,
        material_type="porous",
    )
    assert frozen_indices_from_constraints(constrained) == frozen

    # A stricter centre-to-centre pore_threshold frees no more atoms than 3.2 Å.
    strict_free = identify_relaxable_surface_indices(
        porous,
        tolerance=0.5,
        pore_threshold=3.8,
        material_type="porous",
    )
    assert strict_free
    assert len(strict_free) <= len(free)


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
