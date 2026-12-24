"""Post-relaxation filtering: decomposition, desorption, and deduplication.

:func:`filter_results` runs one pipeline: decomposition, desorption, then
energy/RMSD dedup. The adsorption-energy cap is applied per candidate before
this batch step, not here. Decomposition can check connectivity
(at multiple radii), formula, bond-pair counts, and coordination vs reference SMILES.

:func:`count_adsorbate_connected_components` counts bonded adsorbate fragments
without allocating ``Atoms`` slices (used by saturation topology checks when
``saturation_discard_topology_rearrangements`` is enabled);
:func:`adsorbate_connected_components` returns the fragment ``Atoms`` objects.
:func:`interadsorbate_clearance` is the adsorbate–adsorbate clash /
BO occupancy-sigma decision (placement, n-tuplet packing, clash recovery).
:func:`check_decomposition` is used by :func:`filter_results`.
"""

import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from ._geom_pbc import mic_pairwise_deltas_and_distances, mic_unwrapped_positions
from ._logging import warn_once
from ._messages import SKIP_TOPOLOGY_CHECK_WARNING, warn_skip_desorption_check
from ._numeric_defaults import (
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    DEFAULT_CONNECTIVITY_MULTIPLIER,
)
from ._rdkit import (
    Chem,
    parse_smiles_preserving_mapped_hs,
    require_rdkit_chem,
)
from ._utils import cell_has_volume, deduplicate_sorted_by_energy_window
from .config import AdsorptionConfig
from .exceptions import GeometryValidationError
from .models import ScreeningResult
from .placement._constants import _OCCUPANCY_SIGMA_SHELL_SCALE
from .placement._material import material_aware_pbc
from .placement.cutoffs import pair_thresholds, tabulated_radii
from .placement.geometry import (
    _mol_slab_pairwise_distances,
    calculate_min_distance,
)
from .placement.occupancy import lateral_contact_shell

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# connectivity helpers
# ---------------------------------------------------------------------------


def _pbc_for_cell(material_type: str, cell: np.ndarray) -> list[bool]:
    """Material-aware PBC; raise if a periodic material has a degenerate cell."""
    pbc = material_aware_pbc(material_type)
    if not cell_has_volume(cell) and any(pbc):
        raise GeometryValidationError(
            f"cell is degenerate while material_type={material_type!r} "
            "expects periodic boundaries"
        )
    return pbc


def _mic_pairwise_distances(
    coords: np.ndarray,
    atoms: Atoms,
    *,
    material_type: str,
) -> np.ndarray:
    """Return an (n, n) MIC-aware distance matrix for *coords*.

    Uses :func:`material_aware_pbc` (not ``atoms.get_pbc()``) so calculator
    TTT promotion cannot invent vacuum-wrap bonds on slabs.
    """
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    if n <= 1:
        return np.zeros((n, n))
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = _pbc_for_cell(material_type, cell)
    _, dist_matrix = mic_pairwise_deltas_and_distances(coords, cell, pbc)
    return dist_matrix


def _covalent_threshold_matrix(syms: np.ndarray, multiplier: float) -> np.ndarray:
    """Build (n, n) matrix of ``multiplier * (r_cov_i + r_cov_j)``."""
    radii = tabulated_radii([str(s) for s in syms], kind="covalent")
    return pair_thresholds(radii, radii, multiplier)


def _nonsurface_distance_and_threshold(
    atoms: Atoms,
    surface_symbols: list[str] | None,
    multiplier: float,
    *,
    material_type: str,
    prefix_atoms: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice or mask out surface atoms and return ``(syms, dist_matrix, threshold)``."""
    if prefix_atoms is not None:
        coords = np.asarray(atoms.get_positions()[prefix_atoms:], dtype=float)
        syms = np.asarray(atoms.get_chemical_symbols()[prefix_atoms:])
    else:
        syms = np.array(atoms.get_chemical_symbols())
        mask = (
            ~np.isin(syms, surface_symbols)
            if surface_symbols is not None
            else np.ones(len(syms), dtype=bool)
        )
        coords = atoms.get_positions()[mask]
        syms = syms[mask]
    dist_matrix = _mic_pairwise_distances(coords, atoms, material_type=material_type)
    threshold = _covalent_threshold_matrix(syms, multiplier)
    return syms, dist_matrix, threshold


def _bonded_matrix(dist_matrix: np.ndarray, threshold_matrix: np.ndarray) -> np.ndarray:
    """Full boolean adjacency matrix where distance <= threshold, no self-bonds."""
    bonded = dist_matrix <= threshold_matrix
    np.fill_diagonal(bonded, False)
    return bonded


def _adjacency_mask(
    dist_matrix: np.ndarray,
    threshold_matrix: np.ndarray,
    bonded: np.ndarray | None = None,
) -> np.ndarray:
    """Upper-triangle boolean mask where distance <= threshold."""
    if bonded is None:
        bonded = _bonded_matrix(dist_matrix, threshold_matrix)
    return np.triu(bonded, k=1)


def _bond_counts_from_dist(
    syms: np.ndarray,
    dist_matrix: np.ndarray,
    threshold: np.ndarray,
    bonded: np.ndarray | None = None,
) -> Counter:
    """Count bonds (by element-pair) from a precomputed distance matrix."""
    pairs_i, pairs_j = np.nonzero(_adjacency_mask(dist_matrix, threshold, bonded))

    bonds: Counter = Counter()
    for i, j in zip(pairs_i, pairs_j, strict=True):
        bonds[frozenset({syms[i], syms[j]})] += 1
    return bonds


_UNPARSED_REFERENCE = object()


class _ReferenceFingerprint(NamedTuple):
    """Precomputed reference formula, bond-count, and coordination fingerprint."""

    formula: Counter[str]
    bonds: Counter[frozenset[str]]
    coord: dict[str, list[int]]


def _fingerprint_from_mol(mol) -> _ReferenceFingerprint:
    return _ReferenceFingerprint(
        formula=_formula_from_mol(mol),
        bonds=_bond_counts_from_mol(mol),
        coord=_coordination_fingerprint_from_mol(mol),
    )


def _mol_from_smiles(smiles: str):
    """Parse SMILES to an RDKit mol with Hs; ``None`` only if missing/unparseable."""
    if Chem is None:
        return None
    mol = parse_smiles_preserving_mapped_hs(smiles, feature="_mol_from_smiles")
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Chem.AddHs(mol)


def _bond_counts_from_mol(mol) -> Counter:
    """Derive bond counts from an already-parsed RDKit molecule."""
    bonds: Counter = Counter()
    for bond in mol.GetBonds():
        s1 = bond.GetBeginAtom().GetSymbol()
        s2 = bond.GetEndAtom().GetSymbol()
        bonds[frozenset({s1, s2})] += 1
    return bonds


def _formula_from_mol(mol) -> Counter:
    """Return the molecular formula as a Counter of element symbols."""
    return Counter(atom.GetSymbol() for atom in mol.GetAtoms())


def _coordination_fingerprint_from_dist(
    syms: np.ndarray,
    dist_matrix: np.ndarray,
    threshold: np.ndarray,
    bonded: np.ndarray | None = None,
) -> dict[str, list[int]]:
    """Per-element sorted coordination numbers from a distance matrix."""
    if bonded is None:
        bonded = _bonded_matrix(dist_matrix, threshold)
    coord_counts = bonded.sum(axis=1).astype(int)

    fingerprint: dict[str, list[int]] = {}
    for i, s in enumerate(syms):
        fingerprint.setdefault(s, []).append(int(coord_counts[i]))
    for key in fingerprint:
        fingerprint[key].sort()
    return fingerprint


def _coordination_fingerprint_from_mol(mol) -> dict[str, list[int]]:
    """Per-element sorted coordination numbers from an RDKit mol graph."""
    fingerprint: dict[str, list[int]] = {}
    for atom in mol.GetAtoms():
        s = atom.GetSymbol()
        degree = atom.GetDegree()
        fingerprint.setdefault(s, []).append(degree)
    for key in fingerprint:
        fingerprint[key].sort()
    return fingerprint


def _adsorbate_component_labels(
    coords: np.ndarray,
    syms: np.ndarray,
    atoms: Atoms,
    multiplier: float,
    *,
    material_type: str,
) -> tuple[int, np.ndarray]:
    """Return ``(n_components, labels)`` for bonded clusters in *coords*."""
    n = len(coords)
    if n <= 1:
        return n, np.zeros(n, dtype=int)
    dist_matrix = _mic_pairwise_distances(coords, atoms, material_type=material_type)
    threshold = _covalent_threshold_matrix(syms, multiplier)
    bonded = _bonded_matrix(dist_matrix, threshold)
    n_components, labels = connected_components(bonded, directed=False)
    return int(n_components), labels


def _connected_components_from_coords(
    coords: np.ndarray,
    syms: np.ndarray,
    atoms: Atoms,
    multiplier: float,
    *,
    material_type: str,
) -> list[np.ndarray]:
    """Return boolean masks (one per fragment) for bonded clusters in *coords*."""
    n_components, labels = _adsorbate_component_labels(
        coords, syms, atoms, multiplier, material_type=material_type
    )
    return [labels == label for label in range(n_components)]


def _validate_base_slab_len(atoms: Atoms, base_slab_len: int) -> None:
    """Validate that ``0 <= base_slab_len <= len(atoms)``."""
    if isinstance(base_slab_len, bool) or not isinstance(base_slab_len, int):
        raise ValueError(f"base_slab_len must be an int, got {base_slab_len!r}")
    if base_slab_len < 0 or base_slab_len > len(atoms):
        raise ValueError(
            f"base_slab_len ({base_slab_len}) must be in [0, {len(atoms)}] (len(atoms))"
        )


def count_adsorbate_connected_components(
    atoms: Atoms,
    base_slab_len: int,
    connectivity_multiplier: float = DEFAULT_CONNECTIVITY_MULTIPLIER,
    *,
    material_type: str = "slab",
) -> int:
    """Count connected adsorbate components in ``atoms[base_slab_len:]``.

    Operates directly on positions, chemical symbols, and covalent radii
    without allocating intermediate ``Atoms`` slice objects.

    Parameters
    ----------
    atoms
        Combined slab+adsorbate ASE Atoms.
    base_slab_len
        Number of atoms belonging to the base slab.
    connectivity_multiplier
        Covalent-radius multiplier for bond detection.
    material_type
        Geometric PBC via :func:`material_aware_pbc`.
    """
    _validate_base_slab_len(atoms, base_slab_len)
    n_ads = len(atoms) - base_slab_len
    if n_ads <= 1:
        return n_ads

    coords = np.asarray(atoms.get_positions()[base_slab_len:], dtype=float)
    syms = np.asarray(atoms.get_chemical_symbols()[base_slab_len:])
    n_components, _ = _adsorbate_component_labels(
        coords,
        syms,
        atoms,
        connectivity_multiplier,
        material_type=material_type,
    )
    return n_components


def adsorbate_connected_components(
    atoms: Atoms,
    base_slab_len: int,
    connectivity_multiplier: float,
    *,
    material_type: str,
) -> list[Atoms]:
    """Split ``atoms[base_slab_len:]`` into connected adsorbate fragments.

    Parameters
    ----------
    atoms
        Combined slab+adsorbate ASE Atoms.
    base_slab_len
        Number of atoms belonging to the base slab.
    connectivity_multiplier
        Covalent-radius multiplier for bond detection.
    material_type
        Geometric PBC via :func:`material_aware_pbc`.
    """
    _validate_base_slab_len(atoms, base_slab_len)
    if base_slab_len == len(atoms):
        return []

    ads = atoms[base_slab_len:]
    syms = np.array(ads.get_chemical_symbols())
    coords = ads.get_positions()
    masks = _connected_components_from_coords(
        coords,
        syms,
        atoms,
        connectivity_multiplier,
        material_type=material_type,
    )
    return [ads[mask] for mask in masks]


def _min_covalent_ratio_from_arrays(
    pos_a: np.ndarray,
    rad_a: np.ndarray,
    pos_b: np.ndarray,
    rad_b: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: list[bool],
) -> float:
    """Return minimum pairwise ``d_ij / (r_i + r_j)`` from precomputed arrays."""
    if len(pos_a) == 0 or len(pos_b) == 0:
        return float("inf")
    dists = _mol_slab_pairwise_distances(pos_a, pos_b, cell, pbc)
    return float(np.min(dists / (rad_a[:, None] + rad_b[None, :])))


def min_interadsorbate_covalent_ratio(
    a: Atoms,
    b: Atoms,
    *,
    material_type: str,
    cell: np.ndarray | None = None,
) -> float:
    """Minimum ``d_ij / (r_i + r_j)`` between atoms of *a* and *b* (MIC).

    Returns ``inf`` when either cloud is empty. Radii match clash / placement
    via :func:`~metalsurfer.placement.cutoffs.tabulated_radii` (missing symbols raise).
    """
    if len(a) == 0 or len(b) == 0:
        return float("inf")

    cell_arr = np.asarray(
        a.get_cell() if cell is None else cell,
        dtype=float,
    )
    pbc = _pbc_for_cell(material_type, cell_arr)
    return _min_covalent_ratio_from_arrays(
        np.asarray(a.get_positions(), dtype=float),
        tabulated_radii(list(a.get_chemical_symbols()), kind="covalent"),
        np.asarray(b.get_positions(), dtype=float),
        tabulated_radii(list(b.get_chemical_symbols()), kind="covalent"),
        cell=cell_arr,
        pbc=pbc,
    )


def occupancy_sigma_scale(
    covalent_ratio: float,
    connectivity_multiplier: float,
) -> float:
    """Sigma inflation beside occupied adsorbates: ``min(shell, max(1, shell·m/s))``.

    *covalent_ratio* is :func:`min_interadsorbate_covalent_ratio`. Scale peaks
    at ``_OCCUPANCY_SIGMA_SHELL_SCALE`` on the clash boundary and returns to 1
    once ``s`` reaches that many times *connectivity_multiplier*. Non-finite
    *s* (empty cloud) yields 1; non-positive *s* (coincident) yields the peak.
    """
    s = float(covalent_ratio)
    inner, outer = lateral_contact_shell(connectivity_multiplier)
    if inner <= 0.0:
        raise ValueError(f"connectivity_multiplier must be positive, got {inner!r}")
    shell = float(_OCCUPANCY_SIGMA_SHELL_SCALE)
    if not np.isfinite(s):
        return 1.0
    if s <= 0.0:
        return shell
    return float(min(shell, max(1.0, outer / s)))


def interadsorbate_clearance(
    a: Atoms,
    b: Atoms,
    connectivity_multiplier: float,
    *,
    material_type: str,
    cell: np.ndarray | None = None,
) -> tuple[float, bool, float]:
    """Return ``(ratio, disconnected, sigma_scale)`` for two adsorbate clouds.

    Shared clash / BO occupancy-sigma decision. *ratio* is
    :func:`min_interadsorbate_covalent_ratio`; disconnected when
    ``ratio > connectivity_multiplier`` (empty either side → ``inf`` → clear).
    *cell* overrides ``a.get_cell()`` for MIC.
    """
    ratio = min_interadsorbate_covalent_ratio(
        a,
        b,
        material_type=material_type,
        cell=cell,
    )
    m = float(connectivity_multiplier)
    return ratio, ratio > m, occupancy_sigma_scale(ratio, m)


def adsorbates_mutually_disconnected(
    a: Atoms,
    b: Atoms,
    connectivity_multiplier: float,
    *,
    material_type: str,
    cell: np.ndarray | None = None,
) -> bool:
    """Return whether *a* and *b* share no covalent bond under *multiplier*.

    See :func:`interadsorbate_clearance`. Empty either side is disconnected.
    *cell* overrides ``a.get_cell()`` for MIC.
    """
    return interadsorbate_clearance(
        a,
        b,
        connectivity_multiplier,
        material_type=material_type,
        cell=cell,
    )[1]


def _is_molecule_connected_from_dist(
    syms: np.ndarray,
    dist_matrix: np.ndarray,
    threshold: np.ndarray,
    bonded: np.ndarray | None = None,
) -> bool:
    """Return ``True`` if atoms form a single connected fragment."""
    if len(syms) <= 1:
        return True
    if bonded is None:
        bonded = _bonded_matrix(dist_matrix, threshold)
    n_components, _ = connected_components(bonded, directed=False)
    return n_components == 1


# ---------------------------------------------------------------------------
# individual filter predicates
# ---------------------------------------------------------------------------


def _mismatch_reason(
    label: str,
    expected,
    actual,
    *,
    as_dict: bool,
) -> str:
    """Format a decomposition mismatch; counters render as plain dicts."""
    if as_dict:
        expected, actual = dict(expected), dict(actual)
    return f"{label} mismatch: expected {expected}, got {actual}"


def check_decomposition(
    atoms: Atoms,
    reference_smiles: str | None,
    surface_symbols: list[str] | None,
    connectivity_multiplier: float,
    adsorbate_prefix_atoms: int | None = None,
    *,
    material_type: str,
    reference_fingerprint: _ReferenceFingerprint | None | object = (
        _UNPARSED_REFERENCE
    ),
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` indicating whether the adsorbate decomposed.

    ``ok=False`` means the adsorbate decomposed or rearranged.
    When *adsorbate_prefix_atoms* is set, only ``atoms[adsorbate_prefix_atoms:]``
    is checked (sequential saturation: slab already contains prior adsorbates).
    That slice must match ASE ordering ``slab_passed_to_filter + new_adsorbate``,
    consistent with :func:`check_desorption`. When unset, all non-surface atoms
    in *atoms* are checked (legacy behaviour).

    Parameters
    ----------
    atoms
        Structure to check.
    reference_smiles
        SMILES of the original molecule for reference connectivity.
    surface_symbols
        Element symbols of the surface atoms.
    connectivity_multiplier
        Covalent-radius multiplier for bond detection.
    adsorbate_prefix_atoms
        When set, only ``atoms[adsorbate_prefix_atoms:]`` is checked.
    material_type
        Geometric PBC via :func:`material_aware_pbc` (see :func:`check_desorption`).
    reference_fingerprint
        Precomputed reference fingerprint, or ``None`` if parsing already failed.
        Omit to parse *reference_smiles*.
    """
    if adsorbate_prefix_atoms is not None:
        if (
            isinstance(adsorbate_prefix_atoms, bool)
            or adsorbate_prefix_atoms < 0
            or adsorbate_prefix_atoms > len(atoms)
        ):
            return (
                False,
                f"invalid adsorbate_prefix_atoms ({adsorbate_prefix_atoms} "
                f"for {len(atoms)} atoms)",
            )
        if adsorbate_prefix_atoms == len(atoms):
            return False, "no adsorbate atoms after prefix"
    syms, dist_matrix, threshold = _nonsurface_distance_and_threshold(
        atoms,
        surface_symbols,
        connectivity_multiplier,
        material_type=material_type,
        prefix_atoms=adsorbate_prefix_atoms,
    )
    if len(syms) == 0:
        return False, "no adsorbate atoms found"

    bonded = _bonded_matrix(dist_matrix, threshold)
    if not _is_molecule_connected_from_dist(syms, dist_matrix, threshold, bonded):
        return False, f"adsorbate not connected (multiplier={connectivity_multiplier})"

    if reference_smiles is None:
        return True, "connectivity intact (no SMILES reference for deeper checks)"

    ref_fp: _ReferenceFingerprint | None
    if reference_fingerprint is _UNPARSED_REFERENCE:
        require_rdkit_chem("check_decomposition")
        ref_mol = _mol_from_smiles(reference_smiles)
        ref_fp = _fingerprint_from_mol(ref_mol) if ref_mol is not None else None
    elif isinstance(reference_fingerprint, _ReferenceFingerprint):
        ref_fp = reference_fingerprint
    elif reference_fingerprint is None:
        ref_fp = None
    else:
        raise TypeError(
            "reference_fingerprint must be a _ReferenceFingerprint or None, "
            f"got {type(reference_fingerprint).__name__}"
        )

    if ref_fp is None:
        return (
            False,
            f"unparseable reference SMILES {reference_smiles!r}; "
            "cannot verify formula/bond/coordination fingerprint",
        )

    actual_formula = Counter(syms.tolist())
    if actual_formula != ref_fp.formula:
        return False, _mismatch_reason(
            "formula", ref_fp.formula, actual_formula, as_dict=True
        )

    actual_bonds = _bond_counts_from_dist(syms, dist_matrix, threshold, bonded)
    if actual_bonds != ref_fp.bonds:
        return False, _mismatch_reason(
            "bond pattern", ref_fp.bonds, actual_bonds, as_dict=True
        )

    actual_coord = _coordination_fingerprint_from_dist(
        syms, dist_matrix, threshold, bonded
    )
    if actual_coord != ref_fp.coord:
        return False, _mismatch_reason(
            "coordination fingerprint", ref_fp.coord, actual_coord, as_dict=False
        )

    return True, "connectivity intact"


def _adsorbate_surface_min_distance(
    atoms: Atoms,
    slab: Atoms,
    *,
    material_type: str,
    surface_prefix_atoms: int | None = None,
) -> float | None:
    """Minimum adsorbate-to-surface distance using material-aware PBC.

    *slab* supplies ``slab_size`` (new adsorbate starts at ``len(slab)``).
    Substrate positions come from the optimized ``atoms[:slab_size]`` slice so
    relaxed substrate motion is reflected in the distance check.

    When *surface_prefix_atoms* is set, only ``atoms[:surface_prefix_atoms]``
    counts as the binding surface (bare substrate under saturation). When unset,
    the full coverage prefix ``atoms[:slab_size]`` is used.

    Returns ``None`` when the combined structure has no adsorbate atoms.
    """
    slab_size = len(slab)
    if len(atoms) <= slab_size:
        return None

    cell_arr = np.asarray(atoms.get_cell(), dtype=float)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    adsorbate_positions = positions[slab_size:]
    slab_positions = positions[:slab_size]
    if surface_prefix_atoms is not None:
        if (
            isinstance(surface_prefix_atoms, bool)
            or surface_prefix_atoms < 1
            or surface_prefix_atoms > slab_size
        ):
            raise ValueError(
                f"surface_prefix_atoms ({surface_prefix_atoms}) must be in "
                f"[1, {slab_size}] (len(slab))"
            )
        slab_positions = slab_positions[:surface_prefix_atoms]
    elif slab_size < 1:
        raise ValueError("slab must contain at least 1 surface atom")

    pbc_for_dist = _pbc_for_cell(material_type, cell_arr)
    return calculate_min_distance(
        adsorbate_positions,
        slab_positions,
        cell_arr,
        use_pbc=True,
        pbc=pbc_for_dist,
    )


def check_desorption(
    atoms: Atoms,
    slab: Atoms,
    binding_threshold: float = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    *,
    material_type: str,
    surface_prefix_atoms: int | None = None,
) -> tuple[bool, str]:
    """Return ``(ok, reason)``; ``ok=False`` means the adsorbate desorbed.

    Complementary to placement: the initial floor is
    ``max(min_initial_distance, min_contact_ratio * (r_i + r_j))``. This
    filter rejects structures farther than ``binding_threshold``
    (default 4.0 Å).

    Periodicity note: this is a *geometric* criterion, so it uses the substrate's
    real periodicity (:func:`material_aware_pbc`) rather than the calculator's
    promoted 3D PBC. For a slab the difference is the ``c`` axis, which is the
    vacuum direction: under 3D PBC an adsorbate that has flown off the surface
    minimum-image-wraps to the bottom of the periodic image and is scored as
    still bound. With ``MIN_CALCULATOR_CELL_C_ANG = 18`` a molecule 12 Å above a
    slab whose top sits at z=3 gives an image distance of 3 Å, i.e. below the
    default 4 Å threshold, so desorption would go undetected. Porous frameworks
    keep ``[True, True, True]`` because there the wrap is physical. The same
    material-aware convention applies to :func:`check_decomposition` and
    duplicate RMSD.

    Parameters
    ----------
    atoms
        Optimized structure to check.
    slab
        Reference slab Atoms (coverage prefix; new adsorbate starts at ``len(slab)``).
    binding_threshold
        Maximum allowed adsorbate-surface distance in Å.
    material_type
        Material type string (e.g. "slab", "porous", "nanoparticle").
    surface_prefix_atoms
        Bare-substrate atom count. When set, prior adsorbates in the coverage
        prefix are ignored by index. When unset, the full coverage prefix is used.
    """
    min_d = _adsorbate_surface_min_distance(
        atoms,
        slab,
        material_type=material_type,
        surface_prefix_atoms=surface_prefix_atoms,
    )
    if min_d is None:
        return False, "no adsorbate atoms found"
    if not math.isfinite(min_d):
        return False, "non-finite adsorbate-surface distance"
    if min_d > binding_threshold:
        return False, f"adsorbate too far from surface ({min_d:.2f} A)"

    return True, f"adsorbed (min distance {min_d:.2f} A)"


# ---------------------------------------------------------------------------
# duplicate detection
# ---------------------------------------------------------------------------


def _local_pose_atoms(
    pos: np.ndarray,
    symbols: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Atoms that define a local pose.

    Hydrogens are dropped when at least two heavy atoms are present, so a
    relaxed H placement does not split one heavy-atom geometry into two.
    One heavy atom (water) or none (H2) keeps every atom: centering a single
    point would report RMSD 0 for every orientation.
    """
    heavy = [i for i, symbol in enumerate(symbols) if atomic_numbers[symbol] > 1]
    if len(heavy) >= 2:
        idx = np.asarray(heavy, dtype=int)
        return pos[idx], [symbols[i] for i in heavy]
    return pos, list(symbols)


class _CachedLocalPose(NamedTuple):
    """Precomputed centered, MST-unwrapped, element-grouped local adsorbate pose."""

    n_local: int
    composition: tuple[tuple[str, int], ...]
    element_coords: dict[str, np.ndarray]


def _prepare_cached_local_pose(
    atoms: Atoms,
    *,
    prefix_atoms: int,
    cell: np.ndarray,
    pbc: list[bool],
) -> _CachedLocalPose | None:
    """Build a centered, unwrapped element-grouped local pose for ``atoms[prefix_atoms:]``."""
    if prefix_atoms < 0 or len(atoms) <= prefix_atoms:
        return None
    pos = np.asarray(atoms.get_positions()[prefix_atoms:], dtype=float)
    if not np.all(np.isfinite(pos)):
        return None
    syms = list(atoms.get_chemical_symbols()[prefix_atoms:])
    composition = tuple(sorted(Counter(syms).items()))
    local_pos, local_syms = _local_pose_atoms(pos, syms)
    unwrapped = mic_unwrapped_positions(local_pos, cell, pbc)
    centered = unwrapped - unwrapped.mean(axis=0)
    groups: dict[str, list[int]] = {}
    for idx, symbol in enumerate(local_syms):
        groups.setdefault(symbol, []).append(idx)
    element_coords = {element: centered[indices] for element, indices in groups.items()}
    return _CachedLocalPose(
        n_local=len(centered),
        composition=composition,
        element_coords=element_coords,
    )


def _cached_pose_assignment_rmsd(
    pose1: _CachedLocalPose,
    pose2: _CachedLocalPose,
) -> float:
    """Element-matched assignment RMSD between two pre-centered local poses."""
    if (
        pose1.composition != pose2.composition
        or pose1.n_local != pose2.n_local
        or pose1.n_local == 0
    ):
        return float("inf")
    total = 0.0
    for element, left in pose1.element_coords.items():
        right = pose2.element_coords[element]
        if len(left) == 1:
            diff = left[0] - right[0]
            total += float(np.dot(diff, diff))
        else:
            diff = left[:, None, :] - right[None, :, :]
            cost_sq = np.einsum("ijk,ijk->ij", diff, diff)
            rows, cols = linear_sum_assignment(cost_sq)
            total += float(np.sum(cost_sq[rows, cols]))
    return float(np.sqrt(total / pose1.n_local))


def _adsorbate_assignment_rmsd(
    a1: Atoms,
    a2: Atoms,
    *,
    material_type: str,
    prefix_atoms: int,
) -> float:
    """Element-matched RMSD of the centered local pose. No rotation.

    Each adsorbate is unwrapped contiguously via Prim's MST over pairwise MIC
    displacements, then its Cartesian centroid is subtracted. That removes a
    site-to-site or periodic-image translation, including one longer than half
    a cell vector, and is strictly invariant to atom ordering.
    """
    n1 = len(a1) - prefix_atoms
    n2 = len(a2) - prefix_atoms
    if prefix_atoms < 0 or n1 != n2 or n1 <= 0:
        return float("inf")
    sym1 = list(a1.get_chemical_symbols()[prefix_atoms:])
    sym2 = list(a2.get_chemical_symbols()[prefix_atoms:])
    if Counter(sym1) != Counter(sym2):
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


def _deduplicate_by_energy_and_rmsd(
    results: list[ScreeningResult],
    *,
    prefix_atoms: int,
    material_type: str,
    energy_dedup_threshold: float,
    rmsd_dedup_threshold: float,
) -> tuple[list[ScreeningResult], list[ScreeningResult]]:
    """Keep the lowest-energy copy of each local adsorbate pose.

    Uniqueness is the trailing adsorbate (``prefix_atoms``), not prior
    coverage. Candidates are every kept result in the energy window with the
    same adsorbate atom count. Site-to-site distance is not a filter: the
    same local geometry on another terrace site is one pose. The comparison
    is element assignment on the centered local pose (no rotation).
    """
    finite_results = [r for r in results if math.isfinite(float(r.energy_adsorption))]
    if not finite_results:
        return [], []

    sorted_results = sorted(finite_results, key=lambda r: float(r.energy_adsorption))
    ref_cell = np.asarray(sorted_results[0].atoms.get_cell(), dtype=float)
    # Periodic unwrapping shares one cell; non-periodic 0D clusters ignore the cell.
    if any(material_aware_pbc(material_type)):
        for entry in sorted_results[1:]:
            other = np.asarray(entry.atoms.get_cell(), dtype=float)
            if other.shape != ref_cell.shape or not np.allclose(other, ref_cell):
                raise ValueError(
                    "filter_results deduplication requires a homogeneous cell; "
                    "got mixed cells across ScreeningResult.atoms"
                )

    if (
        len(sorted_results) == 1
        or energy_dedup_threshold <= 0.0
        or rmsd_dedup_threshold <= 0.0
    ):
        return list(sorted_results), []

    has_adsorbates = any(
        len(entry.atoms) > prefix_atoms and prefix_atoms >= 0
        for entry in sorted_results
    )
    pbc = (
        _pbc_for_cell(material_type, ref_cell)
        if has_adsorbates
        else material_aware_pbc(material_type)
    )

    prepared_records: list[
        tuple[ScreeningResult, float, int, _CachedLocalPose | None]
    ] = []
    for entry in sorted_results:
        e = float(entry.energy_adsorption)
        n_ads = len(entry.atoms) - prefix_atoms
        pose = (
            None
            if n_ads <= 0 or prefix_atoms < 0
            else _prepare_cached_local_pose(
                entry.atoms,
                prefix_atoms=prefix_atoms,
                cell=ref_cell,
                pbc=pbc,
            )
        )
        prepared_records.append((entry, e, n_ads, pose))

    def _is_pose_dup(
        cand: tuple[ScreeningResult, float, int, _CachedLocalPose | None],
        kept: tuple[ScreeningResult, float, int, _CachedLocalPose | None],
    ) -> bool:
        _, _, cand_n, cand_pose = cand
        _, _, kept_n, kept_pose = kept
        if cand_n <= 0 or prefix_atoms < 0 or cand_n != kept_n:
            return False
        if cand_pose is None or kept_pose is None:
            return False
        return _cached_pose_assignment_rmsd(cand_pose, kept_pose) < rmsd_dedup_threshold

    unique_records, dup_records = deduplicate_sorted_by_energy_window(
        prepared_records,
        energy_fn=lambda rec: rec[1],
        energy_threshold=energy_dedup_threshold,
        is_duplicate_fn=_is_pose_dup,
    )
    return [rec[0] for rec in unique_records], [rec[0] for rec in dup_records]


# ---------------------------------------------------------------------------
# unified filter entry point
# ---------------------------------------------------------------------------


def _run_filter_phase(
    name: str,
    entries: list[ScreeningResult],
    predicate: Callable[[ScreeningResult], tuple[bool, str]],
    *,
    drop_noun: str,
    report_reasons: bool = False,
) -> list[ScreeningResult]:
    """Apply a per-entry ``(ok, reason)`` predicate and log the outcome.

    Shared scaffolding for the decomposition and desorption phases: timing,
    per-entry debug logging, dropped counters, and the info summary.
    """
    t0 = time.perf_counter()
    kept: list[ScreeningResult] = []
    dropped = 0
    reasons: dict[str, list[int]] = {}
    for entry in entries:
        ok, reason = predicate(entry)
        if ok:
            kept.append(entry)
            continue
        dropped += 1
        if report_reasons:
            reasons.setdefault(reason, []).append(entry.placement_id)
        logger.debug("%s filter (pid=%s): %s", name, entry.placement_id, reason)

    elapsed = time.perf_counter() - t0
    if dropped:
        logger.info("Filtered %d %s structures (%.3fs)", dropped, drop_noun, elapsed)
        if report_reasons:
            for reason, pids in sorted(reasons.items(), key=lambda item: -len(item[1])):
                example = pids[0]
                logger.info(
                    "%s reason (%d): %s  [example placement_id=%s]",
                    name.lower(),
                    len(pids),
                    reason,
                    example,
                )
    return kept


def filter_results(
    results: list[ScreeningResult],
    slab: Atoms,
    reference_smiles: str | None = None,
    *,
    config: AdsorptionConfig,
    material_type: str,
    duplicate_results_out: list[ScreeningResult] | None = None,
    surface_prefix_atoms: int | None = None,
    already_desorption_checked: bool = False,
    already_topology_checked: bool = False,
) -> list[ScreeningResult]:
    """Apply decomposition, desorption and duplicate filters in sequence.

    Parameters
    ----------
    results:
        Typed :class:`ScreeningResult` objects from the compute pipeline.
    slab:
        Reference slab Atoms. Contract: *slab* must be the cumulative substrate
        prefix of every ``entry.atoms`` (bare slab + all previously accepted
        adsorbates). It is used for the desorption distance check and, when
        decomposition is enabled, as the atom-count prefix ``len(slab)`` for
        validating only the newly added adsorbate in each ``entry.atoms``.
        Duplicate RMSD uniqueness is also on that trailing adsorbate suffix,
        not prior coverage. A suffix/formula mismatch now raises
        :class:`ValueError` instead of silently dropping the entry as
        decomposed.
    reference_smiles:
        SMILES of the original molecule; enables formula, bond-count, and
        coordination-fingerprint decomposition checks.
    config:
        Screening configuration (provides thresholds). When
        ``config.skip_topology_check`` is True, decomposition checks are skipped
        (e.g. for dissociative adsorption). When ``config.skip_desorption_check``
        is True, desorption distance checks are skipped.
    duplicate_results_out:
        Optional sink for entries removed by duplicate filtering.
    surface_prefix_atoms:
        Bare-substrate atom count for desorption. When unset, the full coverage
        prefix ``len(slab)`` is treated as the surface.
    """
    if not results:
        return results

    # -- decomposition --------------------------------------------------------
    if config.skip_topology_check:
        warn_once(
            logger,
            "config.skip_topology_check",
            SKIP_TOPOLOGY_CHECK_WARNING,
        )
    if config.skip_desorption_check:
        warn_skip_desorption_check(logger)

    if not config.skip_topology_check and not already_topology_checked:
        prefix = len(slab)
        ref_fp: _ReferenceFingerprint | None = None
        decomp_pred: Callable[[ScreeningResult], tuple[bool, str]]
        if reference_smiles is not None:
            require_rdkit_chem("check_decomposition")
            ref_mol = _mol_from_smiles(reference_smiles)
            if ref_mol is None:
                unparseable_reason = (
                    f"unparseable reference SMILES {reference_smiles!r}; "
                    "cannot verify formula/bond/coordination fingerprint"
                )
                decomp_pred = lambda _entry: (False, unparseable_reason)  # noqa: E731
            else:
                ref_fp = _fingerprint_from_mol(ref_mol)
                expected_suffix = sum(ref_fp.formula.values())
                for entry in results:
                    got = len(entry.atoms) - prefix
                    if got != expected_suffix:
                        raise ValueError(
                            "filter_results slab prefix contract violated for "
                            f"placement_id={entry.placement_id}: len(entry.atoms)="
                            f"{len(entry.atoms)} minus len(slab)={prefix} leaves {got} "
                            f"adsorbate atoms, but reference_smiles {reference_smiles!r} has "
                            f"{expected_suffix}. Pass the cumulative substrate prefix (bare "
                            "slab + all previously accepted adsorbates) as `slab`."
                        )
        if reference_smiles is None or ref_fp is not None:
            decomp_pred = lambda entry: check_decomposition(  # noqa: E731
                entry.atoms,
                reference_smiles=reference_smiles,
                surface_symbols=None,
                connectivity_multiplier=config.connectivity_multiplier,
                adsorbate_prefix_atoms=prefix,
                material_type=material_type,
                reference_fingerprint=ref_fp,
            )

        results = _run_filter_phase(
            "Decomposition",
            results,
            decomp_pred,
            drop_noun="decomposed",
            report_reasons=True,
        )

    # -- desorption -----------------------------------------------------------
    if not config.skip_desorption_check and not already_desorption_checked:

        def _desorption(entry: ScreeningResult) -> tuple[bool, str]:
            return check_desorption(
                entry.atoms,
                slab,
                binding_threshold=config.binding_distance_threshold,
                material_type=material_type,
                surface_prefix_atoms=surface_prefix_atoms,
            )

        results = _run_filter_phase(
            "Desorption",
            results,
            _desorption,
            drop_noun="desorbed",
        )

    # -- duplicates -----------------------------------------------------------
    results = [r for r in results if math.isfinite(float(r.energy_adsorption))]
    if len(results) <= 1:
        return results

    t0 = time.perf_counter()
    unique, deduplicated = _deduplicate_by_energy_and_rmsd(
        results,
        prefix_atoms=len(slab),
        material_type=material_type,
        energy_dedup_threshold=config.energy_dedup_threshold,
        rmsd_dedup_threshold=config.rmsd_dedup_threshold,
    )
    t_dedup = time.perf_counter() - t0

    dup_count = len(results) - len(unique)
    if dup_count:
        logger.info(
            "Filtered %d duplicate results (%d/%d remain, %.3fs)",
            dup_count,
            len(unique),
            len(results),
            t_dedup,
        )
    if duplicate_results_out is not None and deduplicated:
        duplicate_results_out.extend(deduplicated)
    return unique
