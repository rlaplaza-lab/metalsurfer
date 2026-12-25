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

from collections import Counter
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import (
    _adjacency_mask,
    _bond_counts_from_dist,
    _bond_counts_from_mol,
    _cached_pose_assignment_rmsd,
    _coordination_fingerprint_from_dist,
    _coordination_fingerprint_from_mol,
    _covalent_threshold_matrix,
    _formula_from_mol,
    _is_molecule_connected_from_dist,
    _mic_pairwise_distances,
    _mol_from_smiles,
    _nonsurface_distance_and_threshold,
    _pbc_for_cell,
    _prepare_cached_local_pose,
    adsorbates_mutually_disconnected,
    check_decomposition,
    check_desorption,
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
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_water,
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


def _nonsurface_graph(atoms, surface_symbols, multiplier=1.3, *, material_type="slab"):
    """Return (syms, dist_matrix, threshold) for non-surface atoms."""
    syms, dist_matrix, threshold = _nonsurface_distance_and_threshold(
        atoms, surface_symbols, multiplier, material_type=material_type
    )
    return syms, dist_matrix, threshold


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
        placement_descriptor=make_placement_descriptor(placement_id=placement_id),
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
    mol = _mol_from_smiles(smiles)
    return None if mol is None else _formula_from_mol(mol)


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("O", {"O": 1, "H": 2}),
        ("CCO", {"C": 2, "H": 6, "O": 1}),
        ("CC(=O)O", {"C": 2, "H": 4, "O": 2}),
    ],
)
def test_formula_from_smiles(smiles, expected):
    assert _formula_from_smiles(smiles) == expected


def test_formula_from_smiles_invalid():
    assert _formula_from_smiles("not_a_smiles_xyz!!!") is None


def test_bond_counts_from_mol_water():
    b = _bond_counts_from_mol(_mol_from_smiles("O"))
    assert b[frozenset({"O", "H"})] == 2
    assert len(b) == 1


def test_bond_counts_from_mol_ethanol():
    b = _bond_counts_from_mol(_mol_from_smiles("CCO"))
    assert b[frozenset({"C"})] == 1
    assert b[frozenset({"C", "O"})] == 1
    assert b[frozenset({"C", "H"})] == 5
    assert b[frozenset({"O", "H"})] == 1


def test_coordination_fingerprint_from_mol_water():
    fp = _coordination_fingerprint_from_mol(_mol_from_smiles("O"))
    assert fp["O"] == [2]
    assert fp["H"] == [1, 1]


def test_coordination_fingerprint_from_mol_ethanol():
    fp = _coordination_fingerprint_from_mol(_mol_from_smiles("CCO"))
    # Ethanol (CCO): two carbons with degree 4, oxygen with degree 2.
    assert sorted(fp["C"]) == [4, 4]
    assert fp["O"] == [2]
    assert sorted(fp["H"]) == [1, 1, 1, 1, 1, 1]


# ---------------------------------------------------------------------------
# formula check on combined slab+molecule (via check_decomposition)
# ---------------------------------------------------------------------------


def test_formula_detects_missing_hydrogen():
    """Simulate H migrating away from the molecule."""
    slab = _slab()
    water = make_water()
    combined = place_molecule_on_slab(slab, water)
    pos = combined.get_positions()
    syms = combined.get_chemical_symbols()
    keep = list(range(len(slab))) + [len(slab), len(slab) + 1]
    new_atoms = Atoms(
        symbols=[syms[i] for i in keep],
        positions=pos[keep],
    )
    new_atoms.set_cell(slab.get_cell())
    new_atoms.set_pbc(slab.get_pbc())
    ok, reason = check_decomposition(
        new_atoms,
        "O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.25,
        material_type="slab",
    )
    assert not ok
    assert "formula mismatch" in reason.lower()


# ---------------------------------------------------------------------------
# connectivity checks
# ---------------------------------------------------------------------------


def test_is_connected_intact_water():
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water())
    syms, dist, thresh = _nonsurface_graph(combined, ["Ru"], 1.3)
    assert _is_molecule_connected_from_dist(syms, dist, thresh)


def test_is_connected_fragmented():
    slab = _slab()
    slab_z = max(slab.get_positions()[:, 2])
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
    syms, dist, thresh = _nonsurface_graph(combined, ["Ru"], 1.3)
    assert not _is_molecule_connected_from_dist(syms, dist, thresh)


def test_is_connected_single_atom():
    """A single non-surface atom is always 'connected'."""
    slab = _slab()
    slab_z = max(slab.get_positions()[:, 2])
    mol = Atoms("O", positions=[[5.0, 5.0, slab_z + 3.0]])
    combined = slab + mol
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    syms, dist, thresh = _nonsurface_graph(combined, ["Ru"], 1.3)
    assert _is_molecule_connected_from_dist(syms, dist, thresh)


def test_connectivity_multiplier_sensitivity():
    """Tight multiplier can flag structures that a loose one accepts."""
    slab = _slab()
    water = make_water()
    combined = place_molecule_on_slab(slab, water)
    # stretch one O-H bond to 1.8x covalent sum
    pos = combined.get_positions().copy()
    slab_size = len(slab)
    o_pos = pos[slab_size]
    h_pos = pos[slab_size + 1]
    r_OH = covalent_radii[atomic_numbers["O"]] + covalent_radii[atomic_numbers["H"]]
    direction = h_pos - o_pos
    direction /= np.linalg.norm(direction)
    pos[slab_size + 1] = o_pos + direction * r_OH * 1.5
    combined.set_positions(pos)

    loose = _nonsurface_graph(combined, ["Ru"], 1.6)
    tight = _nonsurface_graph(combined, ["Ru"], 1.2)
    assert _is_molecule_connected_from_dist(*loose)
    assert not _is_molecule_connected_from_dist(*tight)


# ---------------------------------------------------------------------------
# bond-count checks
# ---------------------------------------------------------------------------


def test_bond_counts_intact_ethanol():
    slab = _slab()
    combined = place_molecule_on_slab(slab, _make_ethanol())
    actual = _bond_counts_from_dist(*_nonsurface_graph(combined, ["Ru"], 1.3))
    ref = _bond_counts_from_mol(_mol_from_smiles("CCO"))
    assert actual == ref


def test_bond_counts_detect_cc_break():
    """Breaking the C-C bond should change bond counts."""
    slab = _slab()
    ethanol = _make_ethanol()
    combined = place_molecule_on_slab(slab, ethanol)
    pos = combined.get_positions().copy()
    slab_size = len(slab)
    # push C2 far from C1 to break C-C bond
    pos[slab_size + 1, 0] += 5.0
    # also move atoms bonded to C2 (O, H_O, H_C2_1, H_C2_2)
    for idx in [slab_size + 2, slab_size + 3, slab_size + 7, slab_size + 8]:
        pos[idx, 0] += 5.0
    combined.set_positions(pos)
    actual = _bond_counts_from_dist(*_nonsurface_graph(combined, ["Ru"], 1.3))
    ref = _bond_counts_from_mol(_mol_from_smiles("CCO"))
    assert actual != ref


# ---------------------------------------------------------------------------
# coordination fingerprint checks
# ---------------------------------------------------------------------------


def test_coordination_fingerprint_intact_ethanol():
    slab = _slab()
    combined = place_molecule_on_slab(slab, _make_ethanol())
    actual = _coordination_fingerprint_from_dist(
        *_nonsurface_graph(combined, ["Ru"], 1.3)
    )
    ref = _coordination_fingerprint_from_mol(_mol_from_smiles("CCO"))
    assert actual == ref


def test_coordination_fingerprint_detects_h_shift():
    """Simulate a 1,2-H shift: move one H from C1 to C2.

    Total bond-pair counts may stay the same (both C-H), but the
    per-atom coordination changes: C1 goes from 4 to 3, C2 goes from
    3-ish to 4-ish (or vice versa), changing the sorted fingerprint.
    """
    slab = _slab()
    ethanol = _make_ethanol()
    combined = place_molecule_on_slab(slab, ethanol)
    pos = combined.get_positions().copy()
    slab_size = len(slab)

    # H at index slab_size+4 is bonded to C1 (index slab_size+0).
    # Move it close to C2 (index slab_size+1) instead.
    c2_pos = pos[slab_size + 1]
    r_CH = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    pos[slab_size + 4] = c2_pos + np.array([0.0, 0.0, r_CH * 0.9])
    combined.set_positions(pos)

    actual = _coordination_fingerprint_from_dist(
        *_nonsurface_graph(combined, ["Ru"], 1.3)
    )
    ref = _coordination_fingerprint_from_mol(_mol_from_smiles("CCO"))
    assert actual != ref, (
        f"H-shift should change coordination fingerprint: ref={ref}, actual={actual}"
    )


# ---------------------------------------------------------------------------
# check_decomposition — intact molecules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mol_factory", "smiles", "surface_symbols", "multiplier", "slab_factory"),
    [
        (make_water, "O", ["Ru"], 1.3, _slab),
        (_make_ethanol, "CCO", ["Ru"], 1.3, _slab),
        (_make_methanol, "CO", ["Ru"], 1.3, _slab),
        (_make_acetic_acid, "CC(=O)O", ["Ru"], 1.3, _slab),
        (make_water, "O", ["Ru", "Cu"], 1.3, _make_alloy_slab),
    ],
)
def test_decomposition_intact(
    mol_factory, smiles, surface_symbols, multiplier, slab_factory
):
    combined = place_molecule_on_slab(slab_factory(), mol_factory())
    ok, reason = check_decomposition(
        combined,
        reference_smiles=smiles,
        surface_symbols=surface_symbols,
        connectivity_multiplier=multiplier,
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
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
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
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok
    assert "unparseable" in reason.lower()


# ---------------------------------------------------------------------------
# check_decomposition — fragmentation
# ---------------------------------------------------------------------------


def test_decomposition_fragmented_water():
    slab = _slab()
    slab_z = max(slab.get_positions()[:, 2])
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
    ok, reason = check_decomposition(
        combined,
        reference_smiles="O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok
    assert "not connected" in reason


def _combined_slab_two_waters_far_apart():
    """slab + H2O + H2O (two disconnected intact waters) for saturation-style checks."""
    slab = _slab()
    first = place_molecule_on_slab(
        slab, make_water(), z_offset=3.0, x_shift=2.0, y_shift=2.0
    )
    w2 = make_water().copy()
    slab_z = float(np.max(slab.get_positions()[:, 2]))
    z_offset = 3.0
    pos2 = w2.get_positions().copy()
    pos2 -= np.mean(pos2, axis=0)
    pos2[:, 0] += 7.0
    pos2[:, 1] += 2.0
    pos2[:, 2] += slab_z + z_offset
    w2.set_positions(pos2)
    combined = first + w2
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    return slab, first, combined


def test_check_decomposition_prefix_ignores_prior_adsorbate():
    """Only the trailing adsorbate is validated (sequential saturation)."""
    slab, slab_plus_first, combined = _combined_slab_two_waters_far_apart()
    prefix = len(slab_plus_first)
    ok, reason = check_decomposition(
        combined,
        reference_smiles="O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=prefix,
        material_type="slab",
    )
    assert ok, reason

    ok_legacy, reason_legacy = check_decomposition(
        combined,
        reference_smiles="O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok_legacy
    assert "not connected" in reason_legacy


def test_check_decomposition_prefix_invalid():
    ok, reason = check_decomposition(
        _slab(),
        reference_smiles="O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        adsorbate_prefix_atoms=999,
        material_type="slab",
    )
    assert not ok
    assert "invalid adsorbate_prefix_atoms" in reason


def test_filter_results_uses_slab_prefix_for_decomposition():
    """filter_results passes len(slab) so the second molecule is checked alone."""
    slab, slab_plus_first, combined = _combined_slab_two_waters_far_apart()
    config = AdsorptionConfig(connectivity_multiplier=1.3)
    results = [_sr(combined, -1.0, 0)]
    filtered = filter_results(
        results,
        slab=slab_plus_first,
        reference_smiles="O",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 1

    with pytest.raises(ValueError, match="prefix contract"):
        filter_results(
            results,
            slab=slab,
            reference_smiles="O",
            config=config,
            material_type="slab",
        )


def test_decomposition_fragmented_ethanol_two_pieces():
    """Ethanol splits into CH3 + CH2OH.

    With MIC-aware distances in a 10 A cell, an 8 A displacement wraps
    to ~2 A, so the connectivity check may not trigger — but the bond
    pattern / coordination fingerprint checks still catch the
    rearrangement.  We only assert the decomposition is detected.
    """
    slab = _slab()
    ethanol = _make_ethanol()
    combined = place_molecule_on_slab(slab, ethanol)
    pos = combined.get_positions().copy()
    slab_size = len(slab)
    # move C2 and everything bonded to it far away
    for idx in [
        slab_size + 1,
        slab_size + 2,
        slab_size + 3,
        slab_size + 7,
        slab_size + 8,
    ]:
        pos[idx, 0] += 8.0
    combined.set_positions(pos)
    ok, reason = check_decomposition(
        combined,
        reference_smiles="CCO",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok, f"Fragmented ethanol should be detected, got: {reason}"


# ---------------------------------------------------------------------------
# check_decomposition — formula mismatch (atom loss / gain)
# ---------------------------------------------------------------------------


def test_decomposition_h_loss():
    """One H migrated away and is no longer part of the system."""
    slab = _slab()
    water = make_water()
    combined = place_molecule_on_slab(slab, water)
    # remove the last H entirely
    pos = combined.get_positions()
    syms = combined.get_chemical_symbols()
    keep = list(range(len(slab))) + [len(slab), len(slab) + 1]
    truncated = Atoms(
        symbols=[syms[i] for i in keep],
        positions=pos[keep],
    )
    truncated.set_cell(slab.get_cell())
    truncated.set_pbc(slab.get_pbc())
    ok, reason = check_decomposition(
        truncated,
        reference_smiles="O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok
    assert "formula mismatch" in reason


def test_decomposition_extra_atom():
    """An extra O appeared among the adsorbate atoms (e.g. surface O migrated)."""
    slab = _slab()
    water = make_water()
    combined = place_molecule_on_slab(slab, water)
    slab_z = max(slab.get_positions()[:, 2])
    extra = Atoms("O", positions=[[4.0, 4.0, slab_z + 3.5]])
    combined = combined + extra
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    ok, reason = check_decomposition(
        combined,
        reference_smiles="O",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok
    assert "formula mismatch" in reason


# ---------------------------------------------------------------------------
# check_decomposition — bond-pair mismatch
# ---------------------------------------------------------------------------


def test_decomposition_bond_mismatch_wrong_molecule():
    """Bond-count check catches constitutional isomers (COC dimethyl ether vs CCO ethanol)."""
    from ase.build import molecule

    slab = _slab()
    dme = molecule("CH3OCH3")  # C2H6O: 2 C-O, 6 C-H, 0 C-C, 0 O-H (same formula as CCO)
    combined = place_molecule_on_slab(slab, dme, z_offset=3.0)
    ok, reason = check_decomposition(
        combined,
        reference_smiles="CCO",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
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
        surface_symbols=None,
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


def test_decomposition_oh_bond_break():
    """Break the O-H bond in methanol while keeping everything connected via C."""
    slab = _slab()
    methanol = _make_methanol()
    combined = place_molecule_on_slab(slab, methanol)
    pos = combined.get_positions().copy()
    slab_size = len(slab)
    # methanol atom order: C, O, H(O), H(C), H(C), H(C)
    # move H(O) far from O but close to C to keep it "connected"
    c_pos = pos[slab_size + 0]
    r_CH = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    pos[slab_size + 2] = c_pos + np.array([0.0, 0.0, r_CH * 0.9])
    combined.set_positions(pos)
    ok, reason = check_decomposition(
        combined,
        reference_smiles="CO",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok
    # the H moved from O to C: coordination changes
    assert "mismatch" in reason


# ---------------------------------------------------------------------------
# check_decomposition — subtle rearrangement (coordination fingerprint)
# ---------------------------------------------------------------------------


def test_decomposition_h_shift_caught_by_coordination():
    """1,2-H shift in ethanol: H moves from C1 to C2.

    Bond-pair counts (C-H total) could stay the same, but the per-atom
    coordination fingerprint must change because C1 loses a neighbour
    and C2 gains one.
    """
    slab = _slab()
    ethanol = _make_ethanol()
    combined = place_molecule_on_slab(slab, ethanol)
    pos = combined.get_positions().copy()
    slab_size = len(slab)

    # move H#4 (on C1) close to C2
    c2_pos = pos[slab_size + 1]
    r_CH = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    pos[slab_size + 4] = c2_pos + np.array([0.0, 0.0, r_CH * 0.9])
    combined.set_positions(pos)

    ok, reason = check_decomposition(
        combined,
        reference_smiles="CCO",
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok, (
        "H-shift should be caught by coordination fingerprint or bond mismatch"
    )
    assert "mismatch" in reason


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


def test_desorption_ignores_pre_adsorbed_atoms_with_surface_prefix():
    """Saturation coverage slabs include prior adsorbates; use bare prefix."""
    slab_metal = _slab()
    x_shift = 5.0
    y_shift = 5.0
    z_offset = 10.0

    slab_metal_z = float(np.max(slab_metal.get_positions()[:, 2]))
    water = make_water().copy()
    pos = water.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    pos[:, 0] += x_shift
    pos[:, 1] += y_shift
    pos[:, 2] += slab_metal_z + z_offset
    water.set_positions(pos)

    o_pos = water.get_positions()[0].copy()
    pre_adsorbed = Atoms("C", positions=[o_pos])
    slab_with_pre_adsorbate = slab_metal + pre_adsorbed
    slab_with_pre_adsorbate.set_cell(slab_metal.get_cell())
    slab_with_pre_adsorbate.set_pbc(slab_metal.get_pbc())

    combined = slab_with_pre_adsorbate + water
    combined.set_cell(slab_with_pre_adsorbate.get_cell())
    combined.set_pbc(slab_with_pre_adsorbate.get_pbc())

    ok, _ = check_desorption(
        combined,
        slab_with_pre_adsorbate,
        binding_threshold=4.0,
        material_type="slab",
    )
    assert ok, "Without surface_prefix_atoms, prior adsorbates can mask desorption"

    ok, reason = check_desorption(
        combined,
        slab_with_pre_adsorbate,
        binding_threshold=4.0,
        surface_prefix_atoms=len(slab_metal),
        material_type="slab",
    )
    assert not ok
    assert "too far" in reason


def test_desorption_prefix_ignores_shared_symbol_pre_adsorbate():
    """Organic/porous substrates share C/H/O with adsorbates; use bare prefix."""
    framework = Atoms(
        "CCC",
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.75, 1.3, 0.0]],
        cell=[12.0, 12.0, 20.0],
        pbc=True,
    )
    z_top = float(np.max(framework.get_positions()[:, 2]))
    water = make_water().copy()
    pos = water.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    pos[:, 0] += 4.0
    pos[:, 1] += 4.0
    pos[:, 2] += z_top + 10.0
    water.set_positions(pos)
    o_pos = water.get_positions()[0].copy()
    pre_adsorbed = Atoms("C", positions=[o_pos])
    coverage = framework + pre_adsorbed
    coverage.set_cell(framework.get_cell())
    coverage.set_pbc(framework.get_pbc())
    combined = coverage + water
    combined.set_cell(coverage.get_cell())
    combined.set_pbc(coverage.get_pbc())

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
        surface_prefix_atoms=len(framework),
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
    x_shift = 5.0
    y_shift = 5.0
    z_offset = 10.0

    slab_metal_z = float(np.max(slab_metal.get_positions()[:, 2]))
    water = make_water().copy()
    pos = water.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    pos[:, 0] += x_shift
    pos[:, 1] += y_shift
    pos[:, 2] += slab_metal_z + z_offset
    water.set_positions(pos)

    o_pos = water.get_positions()[0].copy()
    pre_adsorbed = Atoms("C", positions=[o_pos])
    slab_with_pre_adsorbate = slab_metal + pre_adsorbed
    slab_with_pre_adsorbate.set_cell(slab_metal.get_cell())
    slab_with_pre_adsorbate.set_pbc(slab_metal.get_pbc())

    combined = slab_with_pre_adsorbate + water
    combined.set_cell(slab_with_pre_adsorbate.get_cell())
    combined.set_pbc(slab_with_pre_adsorbate.get_pbc())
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


def test_duplicate_removal():
    slab = _slab()
    combined1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    combined2 = combined1.copy()

    results = [
        _sr(combined1, -1.0, 0),
        _sr(combined2, -1.01, 1),
    ]
    config = _filter_config()
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 1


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
    assert len(removed) == 1
    assert removed[0].placement_id != filtered[0].placement_id


def test_duplicate_removal_lattice_image_poses():
    """Two poses related by an in-plane lattice translation collapse under MIC RMSD.

    Shifting the adsorbate by one cell vector yields an equivalent image under
    periodic boundary conditions; filter_results must report a single unique pose.
    """
    slab = _slab()
    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    translated = base.copy()
    pos = translated.get_positions().copy()
    slab_size = len(slab)
    cell = np.asarray(slab.get_cell(), dtype=float)
    pos[slab_size:] += cell[0]  # one in-plane lattice vector
    translated.set_positions(pos)

    results = [
        _sr(base, -1.0, 0),
        _sr(translated, -1.01, 1),
    ]
    config = _filter_config()
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 1


def test_distinct_kept():
    """A translated copy is kept when the adsorption energies differ."""
    slab = _slab()
    combined1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    combined2 = combined1.copy()
    pos = combined2.get_positions().copy()
    slab_size = len(slab)
    pos[slab_size:, 0] += 3.0
    combined2.set_positions(pos)

    results = [
        _sr(combined1, -1.0, 0),
        _sr(combined2, -2.0, 1),
    ]
    config = _filter_config()
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 2


def test_duplicate_different_energy_kept():
    """Same positions but very different energies -> not duplicates."""
    slab = _slab()
    combined1 = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    combined2 = combined1.copy()

    results = [
        _sr(combined1, -1.0, 0),
        _sr(combined2, -3.0, 1),
    ]
    config = _filter_config()
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 2


def _slab_with_prior_water() -> tuple[Atoms, Atoms]:
    slab_metal = _slab()
    prior = make_water().copy()
    prior_pos = prior.get_positions().copy()
    prior_pos -= np.mean(prior_pos, axis=0)
    prior_pos[:, 0] += 1.0
    prior_pos[:, 1] += 1.0
    prior_pos[:, 2] += float(np.max(slab_metal.get_positions()[:, 2])) + 2.0
    prior.set_positions(prior_pos)

    slab_with_prior = slab_metal + prior
    slab_with_prior.set_cell(slab_metal.get_cell())
    slab_with_prior.set_pbc(slab_metal.get_pbc())
    return slab_metal, slab_with_prior


def test_duplicate_removal_ignores_prior_adsorbate_geometry():
    """Saturation dedup compares only the trailing adsorbate, not priors."""
    slab_metal, slab_with_prior = _slab_with_prior_water()

    new_water = make_water().copy()
    new_pos = new_water.get_positions().copy()
    new_pos -= np.mean(new_pos, axis=0)
    new_pos[:, 0] += 5.0
    new_pos[:, 1] += 5.0
    new_pos[:, 2] += float(np.max(slab_metal.get_positions()[:, 2])) + 2.5
    new_water.set_positions(new_pos)

    combined1 = slab_with_prior + new_water
    combined1.set_cell(slab_with_prior.get_cell())
    combined1.set_pbc(slab_with_prior.get_pbc())

    # Shift only the prior adsorbate; trailing water stays identical.
    combined2 = combined1.copy()
    pos2 = combined2.get_positions().copy()
    prior_start = len(slab_metal)
    prior_end = len(slab_with_prior)
    pos2[prior_start:prior_end, 0] += 0.4
    combined2.set_positions(pos2)

    results = [
        _sr(combined1, -1.0, 0),
        _sr(combined2, -1.01, 1),
    ]
    config = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(
        results,
        slab=slab_with_prior,
        config=config,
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
        water = make_water().copy()
        pos = water.get_positions().copy()
        pos -= np.mean(pos, axis=0)
        if turn:
            rel = pos.copy()
            pos[:, 0] = -rel[:, 1]
            pos[:, 1] = rel[:, 0]
        pos[:, 0] += x_shift
        pos[:, 1] += 5.0
        pos[:, 2] += float(np.max(slab_metal.get_positions()[:, 2])) + 2.5
        water.set_positions(pos)
        combined = slab_with_prior + water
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


def test_duplicate_removal_across_adjacent_com_bins():
    """A sub-threshold rigid shift of the same pose still collapses."""
    slab = _slab()
    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    shifted = base.copy()
    pos = shifted.get_positions().copy()
    pos[len(slab) :, 0] += 0.08
    shifted.set_positions(pos)

    results = [
        _sr(base, -1.0, 0),
        _sr(shifted, -1.01, 1),
    ]
    config = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 1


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


def test_duplicate_removal_across_periodic_cell_face():
    """Near-dups whose COMs sit on opposite periodic faces still collapse."""
    slab = _slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    a_len = float(np.linalg.norm(cell[0]))

    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    # Park the adsorbate just inside +a, then place a near-dup just across 0.
    pos = base.get_positions().copy()
    ads = pos[len(slab) :]
    ads_com = ads.mean(axis=0)
    shift = (a_len - 0.04) - ads_com[0]
    pos[len(slab) :, 0] += shift
    base.set_positions(pos)

    near = base.copy()
    near_pos = near.get_positions().copy()
    near_pos[len(slab) :, 0] += 0.07  # wraps across the a-face under MIC
    near.set_positions(near_pos)

    results = [
        _sr(base, -1.0, 0),
        _sr(near, -1.01, 1),
    ]
    config = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 1


def test_duplicate_removal_collapses_wrapped_periodic_image():
    """The same pose, stored wrapped in the primary cell, is one structure.

    The copy is shifted by one cell vector plus one terrace spacing, then
    folded back with ``Atoms.wrap`` the way a relaxed geometry is stored.
    """
    slab = _slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    a_len = float(np.linalg.norm(cell[0]))
    terrace = a_len / 4.0
    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    moved = base.copy()
    pos = moved.get_positions().copy()
    prefix = len(slab)
    pos[prefix:] += cell[0] + np.array([terrace, 0.0, 0.0])
    moved.set_positions(pos)
    outside = np.asarray(moved.get_positions()[prefix:], dtype=float)
    assert np.any(outside[:, 0] >= a_len)
    moved.wrap()

    wrapped = np.asarray(moved.get_positions()[prefix:], dtype=float)
    assert np.all(wrapped[:, 0] >= -1e-8)
    assert np.all(wrapped[:, 0] < a_len + 1e-8)
    assert not np.allclose(wrapped, base.get_positions()[prefix:])

    assignment_rmsd = _adsorbate_assignment_rmsd(
        base, moved, material_type="slab", prefix_atoms=prefix
    )
    assert assignment_rmsd < 0.1

    results = [
        _sr(base, -1.0, 0),
        _sr(moved, -1.01, 1),
    ]
    config = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 1
    assert filtered[0].placement_id == 1


def test_assignment_rmsd_collapses_permuted_long_translation():
    """An H swap plus a shift longer than half a cell vector is one pose.

    MIC of the centroid difference wraps that shift toward zero and used to
    leave the unwrapped coordinates a cell apart.
    """
    slab = _slab()
    base = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    moved = base.copy()
    pos = moved.get_positions().copy()
    prefix = len(slab)
    cell = np.asarray(slab.get_cell(), dtype=float)
    pos[prefix:] += 0.7 * cell[0]
    h1 = prefix + 1
    h2 = prefix + 2
    pos[[h1, h2]] = pos[[h2, h1]]
    moved.set_positions(pos)

    assignment_rmsd = _adsorbate_assignment_rmsd(
        base, moved, material_type="slab", prefix_atoms=prefix
    )
    assert assignment_rmsd < 0.1

    results = [
        _sr(base, -1.0, 0),
        _sr(moved, -1.01, 1),
    ]
    config = _filter_config(skip_topology_check=True, skip_desorption_check=True)
    filtered = filter_results(results, slab=slab, config=config, material_type="slab")
    assert len(filtered) == 1
    assert filtered[0].placement_id == 1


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


def test_filter_pipeline_removes_decomposed_and_desorbed():
    """Unified filter drops both decomposed and desorbed."""
    slab = _slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    slab_z = max(slab.get_positions()[:, 2])
    decomposed_mol = Atoms(
        "OH2",
        positions=[
            [5.0, 5.0, slab_z + 3.0],
            [0.0, 0.0, slab_z + 11.0],
            [9.0, 9.0, slab_z + 11.0],
        ],
    )
    decomposed = slab + decomposed_mol
    decomposed.set_cell(slab.get_cell())
    decomposed.set_pbc(slab.get_pbc())
    desorbed = place_molecule_on_slab(slab, make_water(), z_offset=10.0)

    results = [
        _sr(good, -1.0, 0),
        _sr(decomposed, -0.5, 1),
        _sr(desorbed, -0.8, 2),
    ]
    config = AdsorptionConfig(connectivity_multiplier=1.3)
    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles="O",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 1
    assert filtered[0].placement_id == 0


def test_filter_pipeline_catches_rearranged():
    """Pipeline must reject rearranged molecules (H-shift), not just
    fragmented ones."""
    slab = _slab()
    good = place_molecule_on_slab(slab, _make_ethanol(), z_offset=2.5)

    rearranged_ethanol = _make_ethanol()
    rearranged = place_molecule_on_slab(slab, rearranged_ethanol, z_offset=2.5)
    pos = rearranged.get_positions().copy()
    slab_size = len(slab)
    c2_pos = pos[slab_size + 1]
    r_CH = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    pos[slab_size + 4] = c2_pos + np.array([0.0, 0.0, r_CH * 0.9])
    rearranged.set_positions(pos)

    results = [
        _sr(good, -1.5, 0),
        _sr(rearranged, -2.0, 1),
    ]
    config = AdsorptionConfig(connectivity_multiplier=1.3)
    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles="CCO",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 1
    assert filtered[0].placement_id == 0


def test_filter_pipeline_catches_atom_loss():
    """A molecule that lost an H is a slab-prefix contract violation."""
    slab = _slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)

    water = make_water()
    full = place_molecule_on_slab(slab, water, z_offset=2.5)
    pos = full.get_positions()
    syms = full.get_chemical_symbols()
    keep = list(range(len(slab))) + [len(slab), len(slab) + 1]
    truncated = Atoms(
        symbols=[syms[i] for i in keep],
        positions=pos[keep],
    )
    truncated.set_cell(slab.get_cell())
    truncated.set_pbc(slab.get_pbc())

    results = [
        _sr(good, -1.0, 0),
        _sr(truncated, -2.0, 1),
    ]
    config = AdsorptionConfig(connectivity_multiplier=1.3)
    with pytest.raises(ValueError, match="prefix contract"):
        filter_results(
            results,
            slab=slab,
            reference_smiles="O",
            config=config,
            material_type="slab",
        )


def test_filter_pipeline_empty_input():
    slab = _slab()
    filtered = filter_results(
        [], slab=slab, config=AdsorptionConfig(), material_type="slab"
    )
    assert filtered == []


def test_filter_pipeline_all_rejected():
    """When every result is bad, return an empty list."""
    slab = _slab()
    decomposed_mol = Atoms(
        "OH2",
        positions=[
            [5.0, 5.0, 3.0],
            [0.0, 0.0, 11.0],
            [9.0, 9.0, 11.0],
        ],
    )
    combined = slab + decomposed_mol
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())

    results = [_sr(combined, -1.0, 0)]
    config = AdsorptionConfig(connectivity_multiplier=1.3)
    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles="O",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 0


def test_filter_pipeline_skip_topology_check_allows_decomposed():
    """When skip_topology_check=True, decomposed structures pass through."""
    slab = _slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    slab_z = max(slab.get_positions()[:, 2])
    decomposed_mol = Atoms(
        "OH2",
        positions=[
            [5.0, 5.0, slab_z + 3.0],
            [0.0, 0.0, slab_z + 11.0],
            [9.0, 9.0, slab_z + 11.0],
        ],
    )
    decomposed = slab + decomposed_mol
    decomposed.set_cell(slab.get_cell())
    decomposed.set_pbc(slab.get_pbc())

    results = [
        _sr(good, -1.0, 0),
        _sr(decomposed, -0.5, 1),
    ]
    config = AdsorptionConfig(connectivity_multiplier=1.3, skip_topology_check=True)
    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles="O",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 2
    assert {r.placement_id for r in filtered} == {0, 1}


def test_filter_pipeline_skip_desorption_check_allows_desorbed():
    """When skip_desorption_check=True, desorbed structures pass through."""
    slab = _slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    desorbed = place_molecule_on_slab(slab, make_water(), z_offset=10.0)

    results = [
        _sr(good, -1.0, 0),
        _sr(desorbed, -0.8, 1),
    ]
    config = AdsorptionConfig(skip_desorption_check=True)
    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles="O",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 2
    assert {r.placement_id for r in filtered} == {0, 1}


def test_filter_pipeline_alloy_surface():
    """Filters work correctly when surface has multiple element types."""
    slab = _make_alloy_slab()
    good = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    desorbed = place_molecule_on_slab(slab, make_water(), z_offset=10.0)

    results = [
        _sr(good, -1.0, 0),
        _sr(desorbed, -0.2, 1),
    ]
    config = AdsorptionConfig(connectivity_multiplier=1.3)
    filtered = filter_results(
        results,
        slab=slab,
        reference_smiles="O",
        config=config,
        material_type="slab",
    )
    assert len(filtered) == 1
    assert filtered[0].placement_id == 0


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
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert ok, f"Molecule crossing PBC should be seen as connected, got: {reason}"


def test_filters_mic_distances_use_left_handed_cells():
    from ase import Atoms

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
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok_slab
    assert "not connected" in reason_slab

    ok_porous, reason_porous = check_decomposition(
        combined_z,
        reference_smiles=None,
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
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
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert ok_slab_x

    ok_np_x, reason_np_x = check_decomposition(
        combined_x,
        reference_smiles=None,
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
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
    slab, slab_plus_one, slab_plus_two = _combined_slab_two_waters_far_apart()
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
    assert adsorbates_mutually_disconnected(
        slab_plus_two[base_len : base_len + 3],
        slab_plus_two[base_len + 3 :],
        1.3,
        material_type="slab",
    )

    for invalid in (-1, len(slab_plus_one) + 1):
        with pytest.raises(ValueError, match="base_slab_len"):
            count_adsorbate_connected_components(slab_plus_one, invalid)


def test_desorption_rejects_zero_surface_prefix_and_empty_smiles_fails_closed():
    """surface_prefix_atoms=0 raises ValueError; reference_smiles='' fails closed."""
    slab = _slab()
    combined = place_molecule_on_slab(slab, make_water(), z_offset=2.5)
    with pytest.raises(ValueError, match="surface_prefix_atoms"):
        check_desorption(
            combined,
            slab,
            surface_prefix_atoms=0,
            material_type="slab",
        )

    kept = filter_results(
        [_sr(combined, -1.0, 0)],
        slab=slab,
        reference_smiles="",
        config=AdsorptionConfig(connectivity_multiplier=1.3),
        material_type="slab",
    )
    assert kept == []


def test_check_decomposition_empty_adsorbate_without_smiles_returns_false():
    """Empty adsorbate with reference_smiles=None must fail instead of returning True."""
    slab = _slab()
    ok, reason = check_decomposition(
        slab,
        reference_smiles=None,
        surface_symbols=["Ru"],
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert not ok
    assert reason == "no adsorbate atoms found"


def test_threshold_matrix_and_adjacency_mask_invariants():
    syms = np.array(["C", "O", "H"])
    mat = _covalent_threshold_matrix(syms, 1.3)
    assert mat.shape == (3, 3)
    np.testing.assert_array_equal(mat, mat.T)
    assert np.all(mat > 0)

    dist = np.array([[0.0, 1.0, 5.0], [1.0, 0.0, 1.0], [5.0, 1.0, 0.0]])
    mask = _adjacency_mask(dist, np.full((3, 3), 2.0))
    assert mask[0, 1] and mask[1, 2]
    assert not mask[0, 2] and not mask[1, 0]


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
