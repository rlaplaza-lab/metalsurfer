"""Comprehensive tests for decomposition, desorption, and duplicate filters.

The decomposition filter must catch:
- Complete fragmentation (molecule splits into pieces)
- Atom loss / gain (H migration to surface, formula mismatch)
- Bond breaking (C-O, C-C, O-H cleavage)
- Ring opening
- Subtle rearrangements (H shift changing per-atom coordination)
- Bond formation (spurious new bonds)

The filter must NOT reject:
- Intact molecules at various heights above the surface
- Intact molecules with multiple surface element types
"""

import logging
from collections import Counter
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import GeometryValidationError
from metalsurfer.filters import (
    _adsorbate_distance_and_threshold,
    _bond_counts_from_bonded,
    _bonded_matrix,
    _cached_pose_assignment_rmsd,
    _coordination_fingerprint_from_bonded,
    _covalent_threshold_matrix,
    _deduplicate_by_energy_and_rmsd,
    _mic_pairwise_distances,
    _pbc_for_cell,
    _prepare_cached_local_pose,
    check_decomposition,
    check_desorption,
    compile_reference_fingerprint,
    count_adsorbate_connected_components,
    filter_results,
)
from metalsurfer.models import ScreeningResult
from metalsurfer.placement._material import (
    calculator_pbc_for_atoms,
    material_aware_pbc,
)

from .conftest import (
    make_ethanol_ccoh6 as _make_ethanol,
)
from .conftest import (
    make_screening_result,
    make_slab,
    make_slab_with_two_waters,
    make_water,
    place_adsorbate_above_slab,
    place_molecule_on_slab,
)


def _adsorbate_assignment_rmsd(
    a1: Atoms,
    a2: Atoms,
    *,
    material_type: str,
    prefix_atoms: int,
) -> float:
    n1 = len(a1) - prefix_atoms
    n2 = len(a2) - prefix_atoms
    if prefix_atoms < 0 or n1 != n2 or n1 <= 0:
        return float("inf")
    if Counter(a1.get_chemical_symbols()[prefix_atoms:]) != Counter(
        a2.get_chemical_symbols()[prefix_atoms:]
    ):
        return float("inf")
    cell = np.asarray(a1.get_cell(), dtype=float)
    pbc = _pbc_for_cell(material_type, cell)
    pose1 = _prepare_cached_local_pose(
        a1, prefix_atoms=prefix_atoms, cell=cell, pbc=pbc
    )
    pose2 = _prepare_cached_local_pose(
        a2, prefix_atoms=prefix_atoms, cell=cell, pbc=pbc
    )
    if pose1 is None or pose2 is None:
        return float("inf")
    return _cached_pose_assignment_rmsd(pose1, pose2)


def _adsorbate_graph(atoms, prefix_atoms, multiplier=1.3, *, material_type="slab"):
    """Return (syms, bonded) for trailing adsorbate atoms."""
    syms, dist_matrix, threshold = _adsorbate_distance_and_threshold(
        atoms, prefix_atoms, multiplier, material_type=material_type
    )
    return syms, _bonded_matrix(dist_matrix, threshold)


def _sr(atoms, energy_adsorption, placement_id, molecule="test"):
    """Shorthand to build a ScreeningResult for testing."""
    return make_screening_result(
        molecule=molecule,
        placement_id=placement_id,
        energy_adsorption=energy_adsorption,
        energy_adslab=energy_adsorption,
        energy_slab=0.0,
        energy_adsorbate=0.0,
        atoms=atoms,
        slab_size=16,
        distance=2.5,
    )


def _slab() -> Atoms:
    """Fresh default reference slab (single Ru layer)."""
    return make_slab(n_layers=1)


def _filter_config(**overrides: Any) -> AdsorptionConfig:
    """Standard dedup filter config with optional overrides."""
    params: dict[str, Any] = {
        "energy_dedup_threshold": 0.05,
        "rmsd_dedup_threshold": 0.1,
        "connectivity_multiplier": 1.3,
    }
    params.update(overrides)
    return AdsorptionConfig(**params)


# ---------------------------------------------------------------------------
# test helpers
# ---------------------------------------------------------------------------


def _make_alloy_slab():
    """A Ru/Cu alloy slab at z=0 using the shared reference layout."""
    atoms = _slab()
    syms = atoms.get_chemical_symbols()
    for i in range(len(syms)):
        if i % 2 == 1:
            syms[i] = "Cu"
    atoms.set_chemical_symbols(syms)
    return atoms


def _make_methanol():
    """CH3OH – 6 atoms."""
    r_CO = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["O"]]
    r_CH = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    r_OH = covalent_radii[atomic_numbers["O"]] + covalent_radii[atomic_numbers["H"]]
    return Atoms(
        "COH4",
        positions=[
            [0.0, 0.0, 0.0],
            [r_CO, 0.0, 0.0],
            [r_CO + r_OH, 0.0, 0.0],
            [-r_CH * 0.33, r_CH * 0.94, 0.0],
            [-r_CH * 0.33, -r_CH * 0.47, r_CH * 0.82],
            [-r_CH * 0.33, -r_CH * 0.47, -r_CH * 0.82],
        ],
    )


def _make_acetic_acid():
    """CH3COOH – 8 atoms with C-C, C=O, C-O, O-H, C-H bonds.

    Uses 120-degree O-C-O angle so the two oxygens are far enough apart
    that no spurious O-O bond is detected at multiplier=1.3.
    """
    r_CC = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["C"]]
    r_CO = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["O"]]
    r_CH = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    r_OH = covalent_radii[atomic_numbers["O"]] + covalent_radii[atomic_numbers["H"]]
    cos60 = 0.5
    sin60 = 0.866
    return Atoms(
        "CCO2H4",
        positions=[
            [0.0, 0.0, 0.0],  # C1 (methyl)
            [r_CC, 0.0, 0.0],  # C2 (carboxyl)
            [r_CC + r_CO * cos60, r_CO * sin60, 0.0],  # O (=O)
            [r_CC + r_CO * cos60, -r_CO * sin60, 0.0],  # O (-OH)
            [r_CC + r_CO * cos60 + r_OH, -r_CO * sin60, 0.0],  # H (on OH)
            [-r_CH * 0.33, r_CH * 0.94, 0.0],  # H (on C1)
            [-r_CH * 0.33, -r_CH * 0.47, r_CH * 0.82],  # H (on C1)
            [-r_CH * 0.33, -r_CH * 0.47, -r_CH * 0.82],  # H (on C1)
        ],
    )


# ---------------------------------------------------------------------------
# SMILES-derived reference helpers
# ---------------------------------------------------------------------------


def _formula_from_smiles(smiles):
    fp = compile_reference_fingerprint(smiles)
    return None if fp is None else dict(fp.formula)


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("O", {"O": 1, "H": 2}),
        ("CCO", {"C": 2, "H": 6, "O": 1}),
        ("CC(=O)O", {"C": 2, "H": 4, "O": 2}),
        ("not_a_smiles_xyz!!!", None),
    ],
)
def test_formula_from_smiles(smiles, expected):
    assert _formula_from_smiles(smiles) == expected


@pytest.mark.parametrize(
    ("smiles", "expected_bonds", "expected_fp"),
    [
        (
            "O",
            {frozenset({"O", "H"}): 2},
            {"O": [2], "H": [1, 1]},
        ),
        (
            "CCO",
            {
                frozenset({"C"}): 1,
                frozenset({"C", "O"}): 1,
                frozenset({"C", "H"}): 5,
                frozenset({"O", "H"}): 1,
            },
            {"C": [4, 4], "O": [2], "H": [1, 1, 1, 1, 1, 1]},
        ),
    ],
)
def test_mol_reference_bonds_and_coordination(smiles, expected_bonds, expected_fp):
    fp = compile_reference_fingerprint(smiles)
    assert fp is not None
    assert dict(fp.bonds) == expected_bonds
    assert fp.coord == expected_fp


@pytest.mark.parametrize(
    ("case", "expected_connected"),
    [
        ("intact_water", True),
        ("fragmented_water", False),
        ("single_atom", True),
    ],
)
def test_is_molecule_connected_from_dist_cases(case, expected_connected):
    slab = _slab()
    if case == "intact_water":
        combined = place_molecule_on_slab(slab, make_water())
    elif case == "fragmented_water":
        combined = _fragmented_water_on_slab(slab)
    else:
        slab_z = max(slab.get_positions()[:, 2])
        combined = slab + Atoms("O", positions=[[5.0, 5.0, slab_z + 3.0]])
        combined.set_cell(slab.get_cell())
        combined.set_pbc(slab.get_pbc())
    n_comp = count_adsorbate_connected_components(
        combined, len(slab), 1.3, material_type="slab"
    )
    assert (n_comp == 1) is expected_connected


def test_connectivity_multiplier_sensitivity():
    """Tight multiplier can flag structures that a loose one accepts."""
    slab = _slab()
    water = make_water()
    combined = place_molecule_on_slab(slab, water)
    # stretch one O-H bond to 1.5x covalent sum
    pos = combined.get_positions().copy()
    slab_size = len(slab)
    o_pos = pos[slab_size]
    h_pos = pos[slab_size + 1]
    r_OH = covalent_radii[atomic_numbers["O"]] + covalent_radii[atomic_numbers["H"]]
    direction = h_pos - o_pos
    direction /= np.linalg.norm(direction)
    pos[slab_size + 1] = o_pos + direction * r_OH * 1.5
    combined.set_positions(pos)

    assert (
        count_adsorbate_connected_components(
            combined, slab_size, 1.6, material_type="slab"
        )
        == 1
    )
    assert (
        count_adsorbate_connected_components(
            combined, slab_size, 1.2, material_type="slab"
        )
        > 1
    )


def _h_shifted_ethanol_on_slab(
    slab: Atoms | None = None, *, z_offset: float = 3.0
) -> Atoms:
    """Ethanol on *slab* with H#4 shifted from C1 to C2 (1,2-H shift)."""
    slab = _slab() if slab is None else slab
    combined = place_molecule_on_slab(slab, _make_ethanol(), z_offset=z_offset)
    pos = combined.get_positions().copy()
    slab_size = len(slab)
    r_ch = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    pos[slab_size + 4] = pos[slab_size + 1] + np.array([0.0, 0.0, r_ch * 0.9])
    combined.set_positions(pos)
    return combined


@pytest.mark.parametrize(
    ("mode", "fn", "fp_attr", "expect_equal"),
    [
        ("intact", _bond_counts_from_bonded, "bonds", True),
        ("cc_break", _bond_counts_from_bonded, "bonds", False),
        ("intact", _coordination_fingerprint_from_bonded, "coord", True),
        ("h_shift", _coordination_fingerprint_from_bonded, "coord", False),
    ],
)
def test_ethanol_bonds_and_coordination_from_dist(mode, fn, fp_attr, expect_equal):
    slab = _slab()
    if mode == "h_shift":
        combined = _h_shifted_ethanol_on_slab(slab)
    else:
        combined = place_molecule_on_slab(slab, _make_ethanol())
        if mode == "cc_break":
            pos = combined.get_positions().copy()
            s = len(slab)
            for idx in (s + 1, s + 2, s + 3, s + 7, s + 8):
                pos[idx, 0] += 5.0
            combined.set_positions(pos)
    actual = fn(*_adsorbate_graph(combined, len(slab), 1.3))
    fp = compile_reference_fingerprint("CCO")
    assert fp is not None
    assert (actual == getattr(fp, fp_attr)) is expect_equal


# ---------------------------------------------------------------------------
# check_decomposition — intact molecules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mol_factory", "smiles", "multiplier", "slab_factory"),
    [
        (make_water, "O", 1.3, _slab),
        (_make_ethanol, "CCO", 1.3, _slab),
        (_make_methanol, "CO", 1.3, _slab),
        (_make_acetic_acid, "CC(=O)O", 1.3, _slab),
        (make_water, "O", 1.3, _make_alloy_slab),
    ],
)
def test_decomposition_intact(mol_factory, smiles, multiplier, slab_factory):
    slab = slab_factory()
    combined = place_molecule_on_slab(slab, mol_factory())
    ok, reason = check_decomposition(
        combined,
        reference_smiles=smiles,
        connectivity_multiplier=multiplier,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert ok, reason


def test_decomposition_no_smiles_reference():
    """Without reference SMILES, only the fragment check runs."""
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water())
    ok, reason = check_decomposition(
        combined,
        reference_smiles=None,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert ok, reason
    assert "no SMILES" in reason


def test_decomposition_unparseable_smiles_fails_closed():
    """Unparseable reference SMILES must reject rather than skip fingerprint checks."""
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water())
    ok, reason = check_decomposition(
        combined,
        reference_smiles="not-a-valid-smiles-string",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok
    assert "unparseable" in reason.lower()


# ---------------------------------------------------------------------------
# check_decomposition — fragmentation
# ---------------------------------------------------------------------------


def _fragmented_water_on_slab(slab: Atoms) -> Atoms:
    slab_z = float(np.max(slab.get_positions()[:, 2]))
    mol = Atoms(
        "OH2",
        positions=[
            [5.0, 5.0, slab_z + 3.0],
            [0.0, 0.0, slab_z + 11.0],
            [9.0, 9.0, slab_z + 11.0],
        ],
    )
    combined = slab + mol
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    return combined


def _desorbed_coverage_case(
    substrate: Atoms, *, x_shift: float = 5.0, y_shift: float = 5.0
) -> tuple[Atoms, Atoms]:
    """Build ``(coverage_slab, combined)`` with a high water next to a C pre-adsorbate."""
    water = place_molecule_on_slab(
        substrate, make_water(), z_offset=10.0, x_shift=x_shift, y_shift=y_shift
    )[len(substrate) :]
    coverage = substrate + Atoms("C", positions=[water.get_positions()[0].copy()])
    coverage.set_cell(substrate.get_cell())
    coverage.set_pbc(substrate.get_pbc())
    combined = coverage + water
    combined.set_cell(coverage.get_cell())
    combined.set_pbc(coverage.get_pbc())
    return coverage, combined


@pytest.mark.parametrize(
    ("case", "smiles", "expected_substr"),
    [
        ("fragmented_water", "O", "not connected"),
        ("fragmented_ethanol", "CCO", ""),
        ("h_loss", "O", "formula mismatch"),
        ("extra_atom", "O", "formula mismatch"),
        ("oh_bond_break", "CO", "mismatch"),
        ("h_shift", "CCO", "mismatch"),
    ],
)
def test_decomposition_rejects_broken_or_rearranged(case, smiles, expected_substr):
    slab = _slab()
    if case == "fragmented_water":
        combined = _fragmented_water_on_slab(slab)
    elif case == "fragmented_ethanol":
        combined = place_molecule_on_slab(slab, _make_ethanol())
        pos = combined.get_positions().copy()
        s = len(slab)
        for idx in (s + 1, s + 2, s + 3, s + 7, s + 8):
            pos[idx, 0] += 8.0
        combined.set_positions(pos)
    elif case == "h_loss":
        full = place_molecule_on_slab(slab, make_water())
        keep = list(range(len(slab))) + [len(slab), len(slab) + 1]
        combined = full[keep]
        combined.set_cell(slab.get_cell())
        combined.set_pbc(slab.get_pbc())
    elif case == "extra_atom":
        combined = place_molecule_on_slab(slab, make_water())
        slab_z = max(slab.get_positions()[:, 2])
        combined = combined + Atoms("O", positions=[[4.0, 4.0, slab_z + 3.5]])
        combined.set_cell(slab.get_cell())
        combined.set_pbc(slab.get_pbc())
    elif case == "oh_bond_break":
        combined = place_molecule_on_slab(slab, _make_methanol())
        pos = combined.get_positions().copy()
        s = len(slab)
        r_ch = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
        pos[s + 2] = pos[s] + np.array([0.0, 0.0, r_ch * 0.9])
        combined.set_positions(pos)
    else:  # h_shift
        combined = _h_shifted_ethanol_on_slab(slab)

    ok, reason = check_decomposition(
        combined,
        reference_smiles=smiles,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok, f"{case} should fail decomposition, got: {reason}"
    if expected_substr:
        assert expected_substr in reason


def test_decomposition_bond_mismatch_wrong_molecule():
    """Bond-count check catches constitutional isomers (COC dimethyl ether vs CCO ethanol)."""
    from ase.build import molecule

    slab = _slab()
    dme = molecule("CH3OCH3")  # C2H6O: 2 C-O, 6 C-H, 0 C-C, 0 O-H (same formula as CCO)
    combined = place_molecule_on_slab(slab, dme, z_offset=3.0)
    ok, reason = check_decomposition(
        combined,
        reference_smiles="CCO",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok
    assert "bond pattern mismatch" in reason

    # Single-atom adsorbate with non-finite coordinates must be rejected.
    bad_atom = slab + Atoms("H", positions=[[float("nan"), 0.0, 5.0]])
    bad_atom.set_cell(slab.get_cell())
    bad_atom.set_pbc(slab.get_pbc())
    ok_nan, reason_nan = check_decomposition(
        bad_atom,
        reference_smiles="[H]",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok_nan
    assert "non-finite" in reason_nan

    # occupancy_sigma_scale maps only +inf to 1.0, -inf to peak shell, and rejects NaN.
    from metalsurfer.filters import occupancy_sigma_scale

    assert occupancy_sigma_scale(float("inf"), 1.3) == 1.0
    assert occupancy_sigma_scale(float("-inf"), 1.3) > 1.0
    with pytest.raises(ValueError, match="NaN"):
        occupancy_sigma_scale(float("nan"), 1.3)


def test_check_decomposition_prefix_and_filter_prefix_contract():
    """Prefix checks validate only trailing adsorbate and enforce slab-prefix contract."""
    slab, slab_plus_first, combined = make_slab_with_two_waters(
        separated=True, slab=_slab()
    )
    ok, reason = check_decomposition(
        combined,
        reference_smiles="O",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab_plus_first),
        material_type="slab",
    )
    assert ok, reason

    ok_two, reason_two = check_decomposition(
        combined,
        reference_smiles="O",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok_two and "not connected" in reason_two

    with pytest.raises(ValueError, match="adsorbate_prefix_atoms"):
        check_decomposition(
            slab,
            reference_smiles="O",
            connectivity_multiplier=1.3,
            adsorbate_prefix_atoms=999,
            material_type="slab",
        )

    config = AdsorptionConfig(connectivity_multiplier=1.3)
    results = [_sr(combined, -1.0, 0)]
    assert (
        len(
            filter_results(
                results,
                slab=slab_plus_first,
                reference_smiles="O",
                config=config,
                material_type="slab",
            )
        )
        == 1
    )
    with pytest.raises(ValueError, match="prefix contract"):
        filter_results(
            results,
            slab=slab,
            reference_smiles="O",
            config=config,
            material_type="slab",
        )


# ---------------------------------------------------------------------------
# check_desorption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("z_offset", "expect_ok", "reason_substr"),
    [
        (2.5, True, None),
        (10.0, False, "too far"),
        (4.5, False, "too far"),
    ],
)
def test_desorption_by_height(z_offset, expect_ok, reason_substr):
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=z_offset)
    ok, reason = check_desorption(
        combined, slab, binding_threshold=4.0, material_type="slab"
    )
    assert ok is expect_ok
    if reason_substr is not None:
        assert reason_substr in reason
    elif expect_ok:
        assert ok, reason


def test_desorption_threshold_is_strict_greater_than():
    """Exactly at binding_threshold remains adsorbed; epsilon beyond is desorbed."""
    from metalsurfer.placement import calculate_min_distance

    slab = _slab()
    threshold = 3.0
    # Monoatomic adsorbate directly above a surface atom → MIC min == Δz.
    surface_atom = slab.get_positions()[0]
    ads = Atoms(
        "He",
        positions=[[surface_atom[0], surface_atom[1], surface_atom[2] + threshold]],
    )
    combined = slab + ads
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    cell = combined.get_cell()
    min_at = calculate_min_distance(
        combined[len(slab) :].get_positions(),
        slab.get_positions(),
        cell,
        use_pbc=True,
        pbc=[True, True, False],
    )
    assert min_at == pytest.approx(threshold, abs=1e-6)

    ok_eq, reason_eq = check_desorption(
        combined, slab, binding_threshold=threshold, material_type="slab"
    )
    assert ok_eq, reason_eq
    assert "adsorbed" in reason_eq

    pos = combined.get_positions().copy()
    pos[len(slab) :, 2] += 1e-3
    combined.set_positions(pos)
    ok_gt, reason_gt = check_desorption(
        combined, slab, binding_threshold=threshold, material_type="slab"
    )
    assert not ok_gt
    assert "too far" in reason_gt


def test_desorption_uses_material_pbc_not_calculator_pbc(monkeypatch):
    """Desorption is a geometric criterion, so it must use the material's PBC.

    Using the calculator's promoted 3D PBC lets an adsorbate that flew off the
    surface minimum-image-wrap through the vacuum gap to the bottom of the
    periodic image, where it scores as still bound. The ``material_type``
    argument exists precisely to select the right convention and must not be
    ignored.
    """
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)

    captured = {}

    def _fake(_ads_pos, _slab_pos, _cell, *, pbc=None, **_kwargs):
        captured["pbc"] = list(pbc)
        return 0.0

    monkeypatch.setattr("metalsurfer.filters.calculate_min_distance", _fake)
    ok, _reason = check_desorption(
        combined, slab, binding_threshold=4.0, material_type="slab"
    )
    assert ok
    assert captured["pbc"] == material_aware_pbc("slab") == [True, True, False]
    # Explicitly *not* the calculator convention, which would wrap through vacuum.
    assert captured["pbc"] != calculator_pbc_for_atoms(combined)

    for material_type in ("porous", "nanoparticle"):
        check_desorption(
            combined, slab, binding_threshold=4.0, material_type=material_type
        )
        assert captured["pbc"] == material_aware_pbc(material_type)


def test_desorption_uses_relaxed_substrate_positions():
    """Desorption distance must use optimized substrate, not reference slab."""
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    # The slab atoms are fixed by constraints; clear them so the artificial
    # relaxation below is actually applied to the stored positions.
    combined.set_constraint()
    n_slab = len(slab)
    pos = combined.get_positions().copy()
    pos[:n_slab, 2] -= 3.0
    combined.set_positions(pos)
    ok, reason = check_desorption(
        combined, slab, binding_threshold=4.0, material_type="slab"
    )
    assert not ok, f"shifted substrate should expose desorption, got: {reason}"
    assert "too far" in reason


def test_desorption_detects_liftoff_without_wrapping_through_vacuum():
    """Regression: a lifted adsorbate must not wrap to the image slab below.

    With the enforced minimum cell height (18 A) an adsorbate ~12 A above the
    surface is closer to the periodic image below than the 4 A binding
    threshold. Under 3D PBC that structure was reported as "adsorbed".
    """
    slab = _slab()
    cell = slab.get_cell()
    cell[2, 2] = 18.0
    slab.set_cell(cell)

    combined = place_molecule_on_slab(slab, make_water(), z_offset=12.0)
    combined.set_cell(cell)

    ok, reason = check_desorption(
        combined, slab, binding_threshold=4.0, material_type="slab"
    )
    assert not ok, f"lifted adsorbate should be desorbed, got: {reason}"
    assert "too far" in reason


def test_desorption_no_adsorbate():
    slab = _slab()
    ok, reason = check_desorption(
        slab, slab, binding_threshold=4.0, material_type="slab"
    )
    assert not ok
    assert "no adsorbate" in reason


@pytest.mark.parametrize(
    ("substrate_fn", "shift"),
    [
        (_slab, 5.0),
        (
            lambda: Atoms(
                "CCC",
                positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.75, 1.3, 0.0]],
                cell=[12.0, 12.0, 20.0],
                pbc=True,
            ),
            4.0,
        ),
    ],
    ids=["metal_slab", "shared_symbol_framework"],
)
def test_desorption_ignores_pre_adsorbed_atoms_with_surface_prefix(substrate_fn, shift):
    """Coverage slabs include prior adsorbates; bare prefix prevents masking."""
    substrate = substrate_fn()
    coverage, combined = _desorbed_coverage_case(
        substrate, x_shift=shift, y_shift=shift
    )

    ok, _ = check_desorption(
        combined,
        coverage,
        binding_threshold=4.0,
        material_type="slab",
    )
    assert ok, "Without surface_prefix_atoms, prior adsorbates can mask desorption"

    ok, reason = check_desorption(
        combined,
        coverage,
        binding_threshold=4.0,
        surface_prefix_atoms=len(substrate),
        material_type="slab",
    )
    assert not ok
    assert "too far" in reason


def test_check_desorption_nanoparticle_and_porous():
    import itertools

    from metalsurfer.placement import calculate_min_distance, get_unified_sites

    from .conftest import make_nanoparticle, make_porous_framework

    nanoparticle = make_nanoparticle()
    porous = make_porous_framework()

    water_far = make_water()
    water_far.set_positions(water_far.get_positions() + np.array([20.0, 20.0, 20.0]))
    np_combined = nanoparticle + water_far
    np_combined.set_cell(nanoparticle.get_cell())
    np_combined.set_pbc(nanoparticle.get_pbc())
    ok_np_far, reason_np_far = check_desorption(
        np_combined, nanoparticle, binding_threshold=4.0, material_type="nanoparticle"
    )
    assert not ok_np_far and "too far" in reason_np_far
    dist_np_far = calculate_min_distance(
        water_far.get_positions(),
        nanoparticle.get_positions(),
        nanoparticle.get_cell(),
        use_pbc=True,
        pbc=list(nanoparticle.get_pbc()),
    )
    assert float(dist_np_far) > 28.0

    np_sites = get_unified_sites(nanoparticle, material_type="nanoparticle")
    assert np_sites
    water_near_np = make_water()
    site0 = np_sites[0]
    n_hat = np.asarray(site0.normal, dtype=float)
    n_hat = n_hat / float(np.linalg.norm(n_hat))
    wpos = water_near_np.get_positions().copy()
    wpos = (
        wpos - np.mean(wpos, axis=0) + np.asarray(site0.xyz, dtype=float) + 1.5 * n_hat
    )
    water_near_np.set_positions(wpos)
    np_near_combined = nanoparticle + water_near_np
    np_near_combined.set_cell(nanoparticle.get_cell())
    np_near_combined.set_pbc(nanoparticle.get_pbc())
    ok_np_near, reason_np_near = check_desorption(
        np_near_combined,
        nanoparticle,
        binding_threshold=4.0,
        material_type="nanoparticle",
    )
    assert ok_np_near and "adsorbed" in reason_np_near
    dist_np_near = calculate_min_distance(
        water_near_np.get_positions(),
        nanoparticle.get_positions(),
        nanoparticle.get_cell(),
        use_pbc=True,
        pbc=list(nanoparticle.get_pbc()),
    )
    assert 0.8 <= float(dist_np_near) <= 2.0

    water_near = make_water()
    site = get_unified_sites(porous, material_type="porous")[0]
    wpos = water_near.get_positions().copy()
    wpos = (
        wpos
        - np.mean(wpos, axis=0)
        + np.asarray(site.xyz, dtype=float)
        + 1.0 * np.asarray(site.normal, dtype=float)
    )
    water_near.set_positions(wpos)
    porous_combined = porous + water_near
    porous_combined.set_cell(porous.get_cell())
    porous_combined.set_pbc(porous.get_pbc())
    ok_porous_near, reason_porous_near = check_desorption(
        porous_combined, porous, binding_threshold=4.0, material_type="porous"
    )
    assert ok_porous_near and "adsorbed" in reason_porous_near

    water_far_porous = make_water()
    cell = np.asarray(porous.get_cell(), dtype=float)
    porous_positions = porous.get_positions()
    best_d = -1.0
    best_com = None
    fracs = np.linspace(0.05, 0.95, 6)
    for fa, fb, fc in itertools.product(fracs, repeat=3):
        com = np.array([fa, fb, fc]) @ cell
        wpos = water_far_porous.get_positions().copy()
        wpos = wpos - np.mean(wpos, axis=0) + com
        d = calculate_min_distance(
            wpos, porous_positions, cell, use_pbc=True, pbc=[True, True, True]
        )
        if float(d) > best_d:
            best_d = float(d)
            best_com = com
    assert best_com is not None and best_d > 3.5
    wpos = water_far_porous.get_positions().copy()
    wpos = wpos - np.mean(wpos, axis=0) + best_com
    water_far_porous.set_positions(wpos)
    porous_far_combined = porous + water_far_porous
    porous_far_combined.set_cell(porous.get_cell())
    porous_far_combined.set_pbc(porous.get_pbc())
    ok_porous_far, reason_porous_far = check_desorption(
        porous_far_combined, porous, binding_threshold=3.5, material_type="porous"
    )
    assert not ok_porous_far and "too far" in reason_porous_far


def test_filter_results_desorption_uses_surface_prefix():
    """filter_results desorption uses surface_prefix_atoms for coverage slabs."""
    slab_metal = _slab()
    slab_with_pre_adsorbate, combined = _desorbed_coverage_case(slab_metal)
    results = [_sr(combined, -1.0, 0)]

    config = AdsorptionConfig(skip_topology_check=True, connectivity_multiplier=1.3)
    kept_masked = filter_results(
        results,
        slab=slab_with_pre_adsorbate,
        reference_smiles=None,
        config=config,
        material_type="slab",
    )
    assert kept_masked == results, "Without prefix, prior adsorbate masks desorption"

    filtered = filter_results(
        results,
        slab=slab_with_pre_adsorbate,
        reference_smiles=None,
        config=config,
        surface_prefix_atoms=len(slab_metal),
        material_type="slab",
    )
    assert filtered == []


# ---------------------------------------------------------------------------
# duplicate detection
# ---------------------------------------------------------------------------


def test_duplicate_removal_rejects_mixed_cells():
    """MIC RMSD shares one cell; mixed cells are a contract error."""
    slab = _slab()
    combined1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    combined2 = combined1.copy()
    cell2 = np.asarray(combined2.get_cell(), dtype=float).copy()
    cell2[0, 0] *= 1.25
    combined2.set_cell(cell2, scale_atoms=False)

    results = [
        _sr(combined1, -1.0, 0),
        _sr(combined2, -1.01, 1),
    ]
    config = _filter_config()
    with pytest.raises(ValueError, match="homogeneous cell"):
        filter_results(results, slab=slab, config=config, material_type="slab")


def test_duplicate_removal_tracks_removed_duplicates():
    slab = _slab()
    combined1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    combined2 = combined1.copy()

    results = [
        _sr(combined1, -1.0, 0),
        _sr(combined2, -1.01, 1),
    ]
    config = _filter_config()
    removed: list[ScreeningResult] = []
    filtered = filter_results(
        results,
        slab=slab,
        config=config,
        duplicate_results_out=removed,
        material_type="slab",
    )

    assert len(filtered) == 1
    assert filtered[0].placement_id == 1
    assert len(removed) == 1
    assert removed[0].placement_id == 0


@pytest.mark.parametrize(
    ("case", "e2", "expected_len"),
    [
        ("lattice_image", -1.01, 1),
        ("rotated_180", -1.01, 2),
        ("different_energy", -3.0, 2),
        ("small_shift", -1.01, 1),
        ("across_periodic_face", -1.01, 1),
        ("wrapped_periodic_image", -1.01, 1),
        ("permuted_long_translation", -1.01, 1),
    ],
)
def test_duplicate_removal_pose_cases(case, e2, expected_len):
    slab = _slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    a_len = float(np.linalg.norm(cell[0]))
    prefix = len(slab)
    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)

    if case == "lattice_image":
        other = base.copy()
        pos = other.get_positions().copy()
        pos[prefix:] += cell[0]
        other.set_positions(pos)
    elif case == "rotated_180":
        rotated = make_water().copy()
        rotated.rotate(180.0, "x", center="COM")
        other = place_molecule_on_slab(slab, rotated, z_offset=2.5)
    elif case == "different_energy":
        other = base.copy()
    elif case == "small_shift":
        other = base.copy()
        pos = other.get_positions().copy()
        pos[prefix:, 0] += 0.08
        other.set_positions(pos)
    elif case == "across_periodic_face":
        pos = base.get_positions().copy()
        pos[prefix:, 0] += (a_len - 0.04) - pos[prefix:].mean(axis=0)[0]
        base.set_positions(pos)
        other = base.copy()
        other_pos = other.get_positions().copy()
        other_pos[prefix:, 0] += 0.07
        other.set_positions(other_pos)
    elif case == "wrapped_periodic_image":
        other = base.copy()
        pos = other.get_positions().copy()
        pos[prefix:] += cell[0] + np.array([a_len / 4.0, 0.0, 0.0])
        other.set_positions(pos)
        assert np.any(other.get_positions()[prefix:, 0] >= a_len)
        other.wrap()
        assert not np.allclose(
            other.get_positions()[prefix:], base.get_positions()[prefix:]
        )
        assert (
            _adsorbate_assignment_rmsd(
                base, other, material_type="slab", prefix_atoms=prefix
            )
            < 0.1
        )
    else:  # permuted_long_translation
        other = base.copy()
        pos = other.get_positions().copy()
        pos[prefix:] += 0.7 * cell[0]
        pos[[prefix + 1, prefix + 2]] = pos[[prefix + 2, prefix + 1]]
        other.set_positions(pos)
        assert (
            _adsorbate_assignment_rmsd(
                base, other, material_type="slab", prefix_atoms=prefix
            )
            < 0.1
        )

    cfg = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(
        [_sr(base, -1.0, 0), _sr(other, e2, 1)],
        slab=slab,
        config=cfg,
        material_type="slab",
    )
    assert len(filtered) == expected_len
    if expected_len == 1:
        assert filtered[0].placement_id == 1


def _slab_with_prior_water() -> tuple[Atoms, Atoms]:
    slab_metal = _slab()
    return slab_metal, place_molecule_on_slab(
        slab_metal, make_water(), z_offset=2.0, x_shift=1.0, y_shift=1.0
    )


def test_duplicate_removal_ignores_prior_adsorbate_geometry():
    """Saturation dedup compares only the trailing adsorbate, not priors."""
    slab_metal, slab_with_prior = _slab_with_prior_water()
    new_water = place_adsorbate_above_slab(
        slab_metal, make_water(), z_offset=2.5, x_shift=5.0, y_shift=5.0
    )
    combined1 = slab_with_prior + new_water
    combined1.set_cell(slab_with_prior.get_cell())
    combined1.set_pbc(slab_with_prior.get_pbc())

    # Shift only the prior adsorbate; trailing water stays identical.
    combined2 = combined1.copy()
    pos2 = combined2.get_positions().copy()
    pos2[len(slab_metal) : len(slab_with_prior), 0] += 0.4
    combined2.set_positions(pos2)

    filtered = filter_results(
        [_sr(combined1, -1.0, 0), _sr(combined2, -1.01, 1)],
        slab=slab_with_prior,
        config=_filter_config(skip_topology_check=True, skip_desorption_check=True),
        material_type="slab",
    )
    assert len(filtered) == 1


@pytest.mark.parametrize(
    ("x_shift_b", "turn_b", "expected_len"),
    [
        (7.0, False, 1),  # translated trailing pose collapses (prior ignored)
        (5.0, True, 2),  # 90° rotated trailing pose stays distinct
    ],
)
def test_duplicate_removal_trailing_adsorbate_with_same_prior(
    x_shift_b, turn_b, expected_len
):
    """Saturation dedup compares only the trailing adsorbate suffix, ignoring prior coverage."""
    slab_metal, slab_with_prior = _slab_with_prior_water()

    def _place_new(x_shift: float, *, turn: bool = False) -> Atoms:
        water = make_water()
        if turn:
            water.rotate(90.0, "z", center="COP")
        adsorbate = place_adsorbate_above_slab(
            slab_metal, water, z_offset=2.5, x_shift=x_shift, y_shift=5.0
        )
        combined = slab_with_prior + adsorbate
        combined.set_cell(slab_with_prior.get_cell())
        combined.set_pbc(slab_with_prior.get_pbc())
        return combined

    filtered = filter_results(
        [
            _sr(_place_new(5.0), -1.0, 0),
            _sr(_place_new(x_shift_b, turn=turn_b), -1.01, 1),
        ],
        slab=slab_with_prior,
        config=_filter_config(skip_topology_check=True, skip_desorption_check=True),
        material_type="slab",
    )
    assert len(filtered) == expected_len
    if expected_len == 1:
        assert filtered[0].placement_id == 1


def test_duplicate_removal_collapses_same_pose_on_distant_sites():
    """The same local pose on other terrace sites is one structure."""
    slab = _slab()
    placements = []
    for i, x in enumerate((1.0, 4.0, 7.0, 10.0)):
        atoms = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
        pos = atoms.get_positions().copy()
        pos[len(slab) :, 0] += x
        atoms.set_positions(pos)
        placements.append(_sr(atoms, -1.0 - 0.001 * i, i))

    config = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(
        placements, slab=slab, config=config, material_type="slab"
    )
    assert len(filtered) == 1
    assert filtered[0].placement_id == 3


def test_default_rmsd_threshold_collapses_a_mild_distortion():
    """Default 0.35 Å treats a ~0.2 Å heavy-atom change as the same pose."""
    slab = _slab()
    base = place_molecule_on_slab(slab, _make_ethanol(), z_offset=2.5)
    distorted = base.copy()
    pos = distorted.get_positions().copy()
    ads = pos[len(slab) :]
    com = ads.mean(axis=0)
    pos[len(slab) :] = com + (ads - com) * 1.18
    distorted.set_positions(pos)

    prefix = len(slab)
    assignment_rmsd = _adsorbate_assignment_rmsd(
        base, distorted, material_type="slab", prefix_atoms=prefix
    )
    assert 0.1 < assignment_rmsd < 0.35

    near = [
        _sr(base, -1.0, 0),
        _sr(distorted, -1.01, 1),
    ]
    default = AdsorptionConfig(
        connectivity_multiplier=1.3,
        skip_topology_check=True,
        skip_desorption_check=True,
    )
    assert default.rmsd_dedup_threshold == 0.35
    assert (
        len(filter_results(near, slab=slab, config=default, material_type="slab")) == 1
    )

    strict = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    assert (
        len(filter_results(near, slab=slab, config=strict, material_type="slab")) == 2
    )


@pytest.mark.parametrize(("mode", "expected_len"), [("swap_h", 1), ("rotate_90", 2)])
def test_duplicate_removal_assignment_rmsd_invariance(mode, expected_len):
    """Identical-element permutation collapses; rigid 90° in-plane rotation stays distinct."""
    slab = _slab()
    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    other = base.copy()
    pos = other.get_positions().copy()
    if mode == "swap_h":
        h1, h2 = len(slab) + 1, len(slab) + 2
        pos[[h1, h2]] = pos[[h2, h1]]
    else:
        ads = pos[len(slab) :]
        com = ads.mean(axis=0)
        rel = ads - com
        turned = rel.copy()
        turned[:, 0], turned[:, 1] = -rel[:, 1], rel[:, 0]
        pos[len(slab) :] = turned + com
    other.set_positions(pos)

    rmsd = _adsorbate_assignment_rmsd(
        base, other, material_type="slab", prefix_atoms=len(slab)
    )
    assert (rmsd < 0.1) if expected_len == 1 else (rmsd >= 0.1)

    filtered = filter_results(
        [_sr(base, -1.0, 0), _sr(other, -1.01, 1)],
        slab=slab,
        config=_filter_config(skip_topology_check=True, skip_desorption_check=True),
        material_type="slab",
    )
    assert len(filtered) == expected_len
    if expected_len == 1:
        assert filtered[0].placement_id == 1


# ---------------------------------------------------------------------------
# filter_results pipeline — integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "smiles", "cfg_kwargs", "expected_ids"),
    [
        ("decomposed_and_desorbed", "O", {"connectivity_multiplier": 1.3}, {0}),
        ("rearranged_ethanol", "CCO", {"connectivity_multiplier": 1.3}, {0}),
        ("empty", None, {}, set()),
        ("all_rejected", "O", {"connectivity_multiplier": 1.3}, set()),
        (
            "skip_topology",
            "O",
            {"connectivity_multiplier": 1.3, "skip_topology_check": True},
            {0, 1},
        ),
        ("skip_desorption", "O", {"skip_desorption_check": True}, {0, 1}),
        ("alloy_surface", "O", {"connectivity_multiplier": 1.3}, {0}),
    ],
)
def test_filter_pipeline_cases(case, smiles, cfg_kwargs, expected_ids):
    slab = _make_alloy_slab() if case == "alloy_surface" else _slab()
    if case == "empty":
        results = []
    elif case == "all_rejected":
        results = [_sr(_fragmented_water_on_slab(slab), -1.0, 0)]
    elif case == "rearranged_ethanol":
        results = [
            _sr(place_molecule_on_slab(slab, _make_ethanol(), z_offset=2.5), -1.5, 0),
            _sr(_h_shifted_ethanol_on_slab(slab, z_offset=2.5), -2.0, 1),
        ]
    elif case == "skip_topology":
        results = [
            _sr(place_molecule_on_slab(slab, make_water(), z_offset=2.5), -1.0, 0),
            _sr(_fragmented_water_on_slab(slab), -0.5, 1),
        ]
    elif case in ("skip_desorption", "alloy_surface"):
        results = [
            _sr(place_molecule_on_slab(slab, make_water(), z_offset=2.5), -1.0, 0),
            _sr(place_molecule_on_slab(slab, make_water(), z_offset=10.0), -0.8, 1),
        ]
    else:  # decomposed_and_desorbed
        results = [
            _sr(place_molecule_on_slab(slab, make_water(), z_offset=2.5), -1.0, 0),
            _sr(_fragmented_water_on_slab(slab), -0.5, 1),
            _sr(place_molecule_on_slab(slab, make_water(), z_offset=10.0), -0.8, 2),
        ]

    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles=smiles,
        config=AdsorptionConfig(**cfg_kwargs),
        material_type="slab",
    )
    assert {r.placement_id for r in filtered} == expected_ids


def test_filter_pipeline_catches_atom_loss():
    """A molecule that lost an H is a slab-prefix contract violation."""
    slab = _slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)

    full = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    pos = full.get_positions()
    syms = full.get_chemical_symbols()
    keep = list(range(len(slab))) + [len(slab), len(slab) + 1]
    truncated = Atoms(
        symbols=[syms[i] for i in keep],
        positions=pos[keep],
    )
    truncated.set_cell(slab.get_cell())
    truncated.set_pbc(slab.get_pbc())

    with pytest.raises(ValueError, match="prefix contract"):
        filter_results(
            [_sr(good, -1.0, 0), _sr(truncated, -2.0, 1)],
            slab=slab,
            reference_smiles="O",
            config=AdsorptionConfig(connectivity_multiplier=1.3),
            material_type="slab",
        )


# ---------------------------------------------------------------------------
# PBC-crossing molecule should not be flagged as decomposed
# ---------------------------------------------------------------------------


def test_connected_molecule_across_pbc():
    """A molecule straddling the periodic boundary must not be flagged decomposed."""
    slab = _slab()
    mol = make_water()
    pos = mol.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    surface_z = max(slab.get_positions()[:, 2])
    pos[:, 2] += surface_z + 2.5
    lx = float(slab.get_cell()[0, 0])
    pos[0, 0] = 0.03 * lx
    pos[1, 0] = 0.97 * lx
    pos[2, 0] = 0.01 * lx
    pos[:, 1] += 5.0
    mol.set_positions(pos)

    combined = slab + mol
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())

    ok, reason = check_decomposition(
        combined,
        reference_smiles="O",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert ok, f"Molecule crossing PBC should be seen as connected, got: {reason}"


def test_filters_mic_distances_use_left_handed_cells():

    cell = np.diag([6.0, 6.0, -20.0])
    atoms = Atoms("H2", positions=[[0.5, 0.5, 0.0], [5.5, 0.5, 0.0]], cell=cell)
    atoms.set_pbc([True, True, False])
    dist = _mic_pairwise_distances(atoms.get_positions(), atoms, material_type="slab")
    assert float(dist[0, 1]) == pytest.approx(1.0, abs=1e-6)


def test_decomposition_uses_material_pbc_not_calculator_pbc():
    """Real MIC decomposition uses material_type PBC even when atoms.pbc is TTT."""
    cell = np.diag([10.0, 10.0, 18.0])
    slab = Atoms("Ru", positions=[[5.0, 5.0, 9.0]], cell=cell, pbc=[True, True, False])

    # H2 split across the z=0 / z=18 vacuum boundary: 0.8 A under 3D PBC,
    # 17.2 A without c-axis wrapping.
    h2_across_z = Atoms(
        "H2",
        positions=[[5.0, 5.0, 0.4], [5.0, 5.0, 17.6]],
        cell=cell,
    )
    combined_z = slab + h2_across_z
    combined_z.set_cell(cell)
    combined_z.set_pbc(calculator_pbc_for_atoms(combined_z))
    assert list(combined_z.get_pbc()) == [True, True, True]

    ok_slab, reason_slab = check_decomposition(
        combined_z,
        reference_smiles=None,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok_slab
    assert "not connected" in reason_slab

    ok_porous, reason_porous = check_decomposition(
        combined_z,
        reference_smiles=None,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="porous",
    )
    assert ok_porous, reason_porous

    # H2 split across the x=0 / x=10 lateral boundary: connected on slab,
    # disconnected on 0D nanoparticle even when atoms.pbc is [True, True, True].
    h2_across_x = Atoms(
        "H2",
        positions=[[0.4, 5.0, 11.5], [9.6, 5.0, 11.5]],
        cell=cell,
    )
    combined_x = slab + h2_across_x
    combined_x.set_cell(cell)
    combined_x.set_pbc([True, True, True])

    ok_slab_x, _ = check_decomposition(
        combined_x,
        reference_smiles=None,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert ok_slab_x

    ok_np_x, reason_np_x = check_decomposition(
        combined_x,
        reference_smiles=None,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="nanoparticle",
    )
    assert not ok_np_x
    assert "not connected" in reason_np_x


def test_mst_unwrapping_handles_long_chain_and_is_atom_order_invariant():
    """Chains spanning > L/2 unwrap contiguously regardless of atom ordering."""
    cell = np.diag([10.0, 10.0, 20.0])
    slab = Atoms("Ru", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=[True, True, False])
    # 6-carbon chain spanning 7.5 A (> L/2 = 5.0 A), shifted across the x=10 face
    # and wrapped into [0, 10).
    chain_x = (8.2 + 1.5 * np.arange(6)) % 10.0
    pos_ordered = np.column_stack([chain_x, np.full(6, 3.0), np.full(6, 4.0)])
    perm = [3, 5, 0, 4, 1, 2]
    pos_permuted = pos_ordered[perm]

    a1 = slab + Atoms("C6", positions=pos_ordered)
    a1.set_cell(cell)
    a2 = slab + Atoms("C6", positions=pos_permuted)
    a2.set_cell(cell)

    rmsd = _adsorbate_assignment_rmsd(
        a1,
        a2,
        material_type="slab",
        prefix_atoms=len(slab),
    )
    assert rmsd == pytest.approx(0.0, abs=1e-12)


def test_filter_results_drops_non_finite_adsorption_energies():
    """NaN and Inf adsorption energies are filtered out before deduplication."""
    slab = _slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    results = [
        _sr(good.copy(), float("nan"), 0),
        _sr(good.copy(), -1.2, 1),
        _sr(good.copy(), float("inf"), 2),
    ]
    cfg = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    kept = filter_results(results, slab=slab, config=cfg, material_type="slab")
    assert [r.placement_id for r in kept] == [1]

    assert (
        filter_results(
            [_sr(good.copy(), float("nan"), 0)],
            slab=slab,
            config=cfg,
            material_type="slab",
        )
        == []
    )


def test_count_adsorbate_connected_components_and_bounds():
    """count_adsorbate_connected_components matches fragment count and checks bounds."""
    slab, slab_plus_one, slab_plus_two = make_slab_with_two_waters(
        separated=True, slab=_slab()
    )
    base_len = len(slab)
    assert count_adsorbate_connected_components(slab, base_len) == 0
    assert (
        count_adsorbate_connected_components(
            slab_plus_one,
            base_len,
            1.3,
            material_type="slab",
        )
        == 1
    )
    assert (
        count_adsorbate_connected_components(
            slab_plus_two,
            base_len,
            1.3,
            material_type="slab",
        )
        == 2
    )

    for invalid in (-1, len(slab_plus_one) + 1):
        with pytest.raises(ValueError, match="base_slab_len"):
            count_adsorbate_connected_components(slab_plus_one, invalid)


@pytest.mark.parametrize("n_ads", [1, 2])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_count_adsorbate_connected_components_rejects_non_finite_positions(
    n_ads, bad_val
):
    slab = _slab()
    coords = [[5.0, 5.0, 5.0]] * n_ads
    coords[-1] = [bad_val, 5.0, 5.0]
    combined = slab + Atoms("H" * n_ads, positions=coords)
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    with pytest.raises(GeometryValidationError, match="non-finite"):
        count_adsorbate_connected_components(combined, len(slab), material_type="slab")


def test_desorption_rejects_zero_surface_prefix_and_empty_smiles_treated_as_unset():
    """surface_prefix_atoms=0 raises ValueError; empty/whitespace reference_smiles acts as unset."""
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    with pytest.raises(ValueError, match="surface_prefix_atoms"):
        check_desorption(
            combined,
            slab,
            surface_prefix_atoms=0,
            material_type="slab",
        )

    for empty_smiles in ("", "   "):
        kept = filter_results(
            [_sr(combined, -1.0, 0)],
            slab=slab,
            reference_smiles=empty_smiles,
            config=AdsorptionConfig(connectivity_multiplier=1.3),
            material_type="slab",
        )
        assert len(kept) == 1
        ok, reason = check_decomposition(
            combined,
            reference_smiles=empty_smiles,
            connectivity_multiplier=1.3,
            adsorbate_prefix_atoms=len(slab),
            material_type="slab",
        )
        assert ok, reason

    # Genuinely unparseable non-empty SMILES still fails closed.
    bad_kept = filter_results(
        [_sr(combined, -1.0, 0)],
        slab=slab,
        reference_smiles="not_a_valid_smiles!!!",
        config=AdsorptionConfig(connectivity_multiplier=1.3),
        material_type="slab",
    )
    assert bad_kept == []


def test_check_decomposition_empty_adsorbate_without_smiles_returns_false():
    """Empty adsorbate with reference_smiles=None must fail instead of returning True."""
    slab = _slab()
    ok, reason = check_decomposition(
        slab,
        reference_smiles=None,
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=len(slab),
        material_type="slab",
    )
    assert not ok
    assert reason == "no adsorbate atoms after prefix"


def test_threshold_matrix_and_adjacency_mask_invariants():
    syms = np.array(["C", "O", "H"])
    mat = _covalent_threshold_matrix(syms, 1.3)
    assert mat.shape == (3, 3)
    np.testing.assert_array_equal(mat, mat.T)
    assert np.all(mat > 0)

    dist = np.array([[0.0, 1.0, 5.0], [1.0, 0.0, 1.0], [5.0, 1.0, 0.0]])
    bonded = _bonded_matrix(dist, np.full((3, 3), 2.0))
    assert bonded[0, 1] and bonded[1, 2] and bonded[1, 0]
    assert not bonded[0, 2] and not bonded[0, 0]


def test_nan_adsorbate_positions_rejected_by_desorption_and_rmsd_dedup():
    """NaN adsorbate coordinates must fail desorption and not crash RMSD dedup."""
    slab = _slab()
    bad = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    pos = bad.get_positions().copy()
    pos[-1, 0] = float("nan")
    bad.set_positions(pos)

    ok, reason = check_desorption(bad, slab, material_type="slab")
    assert not ok
    assert "non-finite" in reason

    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    kept = filter_results(
        [_sr(bad, -1.0, 0), _sr(good, -1.0, 1)],
        slab=slab,
        reference_smiles=None,
        config=AdsorptionConfig(skip_topology_check=True, skip_desorption_check=True),
        material_type="slab",
    )
    assert len(kept) == 2


def test_single_atom_adsorbate_dedup_site_env_and_degenerate_cell():
    """Distinct single-atom sites stay separate; equivalent sites collapse; degenerate cell raises."""
    slab = _slab()

    def _o_at(x: float, y: float) -> Atoms:
        combined = slab + Atoms("O", positions=[[x, y, 2.0]])
        combined.set_cell(slab.get_cell())
        combined.set_pbc(slab.get_pbc())
        return combined

    atop0 = _o_at(0.0, 0.0)
    atop1 = _o_at(2.7, 0.0)  # symmetry-equivalent atop site
    hollow = _o_at(1.35, 1.35)  # distinct hollow site

    cfg = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    # Distinct sites (atop vs hollow) with ΔE < 0.05 eV must both be kept.
    distinct = filter_results(
        [_sr(atop0, -1.0, 0), _sr(hollow, -1.01, 1)],
        slab=slab,
        config=cfg,
        material_type="slab",
    )
    assert {r.placement_id for r in distinct} == {0, 1}

    # Symmetry-equivalent atop sites with ΔE < 0.05 eV collapse to the lower-energy pose.
    equiv = filter_results(
        [_sr(atop0, -1.0, 0), _sr(atop1, -1.01, 1)],
        slab=slab,
        config=cfg,
        material_type="slab",
    )
    assert [r.placement_id for r in equiv] == [1]

    # Degenerate periodic cell raises GeometryValidationError in dedup.
    bad1 = atop0.copy()
    bad1.set_cell(np.zeros((3, 3)))
    bad2 = hollow.copy()
    bad2.set_cell(np.zeros((3, 3)))
    with pytest.raises(GeometryValidationError, match="degenerate"):
        _deduplicate_by_energy_and_rmsd(
            [_sr(bad1, -1.0, 0), _sr(bad2, -1.01, 1)],
            prefix_atoms=len(slab),
            material_type="slab",
            energy_dedup_threshold=0.05,
            rmsd_dedup_threshold=0.1,
        )


def test_single_atom_dedup_continuous_across_degenerate_multielement_shell():
    """Cu6Au + H: tiny displacement across a degenerate 6th-neighbor shell stays continuous."""
    # 6 Cu atoms on a circle of radius 3.0 A around (5, 5, 0) plus 1 Au atom at exact
    # distance 3.0 A directly below (5, 5, 0) — all 7 substrate atoms equidistant from
    # H at (5, 5, 2.0) (d = sqrt(9 + 4) = sqrt(13) for Cu; place Au at z = 2 - sqrt(13)).
    r_shell = float(np.sqrt(3.0**2 + 2.0**2))
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    cu_pos = [[5.0 + 3.0 * np.cos(a), 5.0 + 3.0 * np.sin(a), 0.0] for a in angles]
    au_pos = [[5.0, 5.0, 2.0 - r_shell]]
    slab = Atoms(
        "Cu6Au",
        positions=cu_pos + au_pos,
        cell=[15.0, 15.0, 20.0],
        pbc=[True, True, False],
    )
    prefix = len(slab)

    # Displace H by 1.4e-5 A along z so Au moves inside/outside the 6th-neighbor boundary.
    h_lo = slab + Atoms("H", positions=[[5.0, 5.0, 2.0 - 0.7e-5]])
    h_hi = slab + Atoms("H", positions=[[5.0, 5.0, 2.0 + 0.7e-5]])
    for comb in (h_lo, h_hi):
        comb.set_cell(slab.get_cell())
        comb.set_pbc(slab.get_pbc())

    rmsd_near = _adsorbate_assignment_rmsd(
        h_lo, h_hi, material_type="slab", prefix_atoms=prefix
    )
    assert np.isfinite(rmsd_near)
    assert rmsd_near < 2e-5

    cfg = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    kept_near = filter_results(
        [_sr(h_lo, -1.0, 0), _sr(h_hi, -1.01, 1)],
        slab=slab,
        config=cfg,
        material_type="slab",
    )
    assert [r.placement_id for r in kept_near] == [1]

    # Genuinely distinct sites (atop Cu vs atop Au) still produce large RMSD and stay distinct.
    atop_cu = slab + Atoms("H", positions=[[8.0, 5.0, 1.6]])
    atop_au = slab + Atoms("H", positions=[[5.0, 5.0, 2.0 - r_shell + 1.6]])
    for comb in (atop_cu, atop_au):
        comb.set_cell(slab.get_cell())
        comb.set_pbc(slab.get_pbc())
    rmsd_distinct = _adsorbate_assignment_rmsd(
        atop_cu, atop_au, material_type="slab", prefix_atoms=prefix
    )
    assert rmsd_distinct > 1.0
    kept_distinct = filter_results(
        [_sr(atop_cu, -1.0, 0), _sr(atop_au, -1.01, 1)],
        slab=slab,
        config=cfg,
        material_type="slab",
    )
    assert {r.placement_id for r in kept_distinct} == {0, 1}


@pytest.mark.parametrize(
    "bad_mult", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0]
)
def test_occupancy_sigma_scale_rejects_nonfinite_or_nonpositive_multiplier(bad_mult):
    from metalsurfer.filters import occupancy_sigma_scale

    with pytest.raises(ValueError, match="connectivity_multiplier"):
        occupancy_sigma_scale(1.5, bad_mult)


@pytest.mark.parametrize(
    ("e_thresh", "rmsd_thresh"),
    [(0.0, 0.1), (0.05, 0.0), (0.0, 0.0)],
)
def test_dedup_disabled_allows_heterogeneous_cells(e_thresh, rmsd_thresh):
    """Disabling dedup (threshold <= 0) returns early before homogeneous-cell check."""
    slab = _slab()
    combined1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    combined2 = combined1.copy()
    cell2 = np.asarray(combined2.get_cell(), dtype=float).copy()
    cell2[0, 0] *= 1.25
    combined2.set_cell(cell2, scale_atoms=False)

    results = [_sr(combined1, -1.0, 0), _sr(combined2, -1.01, 1)]
    cfg = _filter_config(
        energy_dedup_threshold=e_thresh,
        rmsd_dedup_threshold=rmsd_thresh,
        skip_topology_check=True,
        skip_desorption_check=True,
    )
    kept = filter_results(results, slab=slab, config=cfg, material_type="slab")
    assert [r.placement_id for r in kept] == [1, 0]


def test_filters_accept_numpy_integral_and_reject_bool_prefix_args():
    """numbers.Integral (e.g. np.int64) is accepted; bool is still rejected."""
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    slab_n = np.int64(len(slab))

    assert (
        count_adsorbate_connected_components(
            combined,
            slab_n,  # type: ignore[arg-type]
            material_type="slab",
        )
        == 1
    )
    with pytest.raises(ValueError, match="base_slab_len"):
        count_adsorbate_connected_components(combined, True, material_type="slab")

    ok_decomp, reason_decomp = check_decomposition(
        combined,
        reference_smiles="O",
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=slab_n,  # type: ignore[arg-type]
        material_type="slab",
    )
    assert ok_decomp, reason_decomp
    with pytest.raises(ValueError, match="adsorbate_prefix_atoms"):
        check_decomposition(
            combined,
            reference_smiles="O",
            connectivity_multiplier=1.3,
            adsorbate_prefix_atoms=True,
            material_type="slab",
        )

    ok_desorp, reason_desorp = check_desorption(
        combined,
        slab,
        surface_prefix_atoms=slab_n,  # type: ignore[arg-type]
        material_type="slab",
    )
    assert ok_desorp, reason_desorp
    with pytest.raises(ValueError, match="surface_prefix_atoms"):
        check_desorption(
            combined,
            slab,
            surface_prefix_atoms=True,
            material_type="slab",
        )
    with pytest.raises(ValueError, match="binding_threshold"):
        check_desorption(
            combined,
            slab,
            binding_threshold=float("nan"),
            material_type="slab",
        )
    with pytest.raises(ValueError, match="connectivity_multiplier"):
        count_adsorbate_connected_components(
            combined, len(slab), connectivity_multiplier=0.0
        )


def test_filter_guards_bad_reference_fingerprint_and_empty_slab():
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    with pytest.raises(TypeError, match="reference_fingerprint"):
        check_decomposition(
            combined,
            reference_smiles="O",
            connectivity_multiplier=1.3,
            adsorbate_prefix_atoms=len(slab),
            material_type="slab",
            reference_fingerprint="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="at least 1 surface atom"):
        check_desorption(
            combined,
            Atoms(),
            material_type="slab",
        )


def test_deduplicate_warns_when_dropping_non_finite_adsorption_energies(caplog):
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    results = [
        _sr(combined, float("nan"), 0),
        _sr(combined, float("inf"), 1),
        _sr(combined, -1.2, 2),
    ]
    with caplog.at_level(logging.WARNING, logger="metalsurfer.filters"):
        kept, dups = _deduplicate_by_energy_and_rmsd(
            results,
            prefix_atoms=len(slab),
            material_type="slab",
            energy_dedup_threshold=0.05,
            rmsd_dedup_threshold=0.1,
        )
    assert [r.placement_id for r in kept] == [2]
    assert dups == []
    assert any(
        "Dropped 2 candidate(s) with non-finite adsorption energy before deduplication"
        in rec.getMessage()
        for rec in caplog.records
    )
