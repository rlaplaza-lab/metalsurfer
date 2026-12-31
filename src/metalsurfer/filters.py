"""Post-relaxation filtering: decomposition, desorption, and deduplication.

:func:`filter_results` runs one pipeline: decomposition, desorption, then
energy/RMSD dedup. The adsorption-energy cap is applied per candidate before
this batch step, not here. Decomposition checks connectivity, formula,
bond-pair counts, and coordination vs reference SMILES.

:func:`count_adsorbate_connected_components` counts bonded adsorbate fragments
without allocating ``Atoms`` slices (used by saturation topology checks when
``saturation_discard_topology_rearrangements`` is enabled).
:func:`occupancy_sigma_scale` and :func:`_min_covalent_ratio_from_arrays`
support adsorbate–adsorbate clash and BO occupancy-sigma scaling.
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
from ase.data import atomic_numbers, chemical_symbols
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from ._geom_pbc import (
    apply_reduced_basis_mic,
    mic_pairwise_deltas_and_distances,
    mic_unwrapped_positions,
    minimum_image_cartesian_delta,
    resolve_reduced_periodic_basis,
)
from ._logging import warn_once
from ._messages import warn_skip_desorption_check
from ._numeric_defaults import (
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    DEFAULT_CONNECTIVITY_MULTIPLIER,
)
from ._rdkit import (
    parse_smiles_preserving_mapped_hs,
    require_rdkit_chem,
)
from ._utils import (
    cell_has_volume,
    check_positive,
    deduplicate_sorted_by_energy_window,
    is_exact_int,
)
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

_SKIP_TOPOLOGY_CHECK_WARNING = (
    "skip_topology_check=True: decomposition checks disabled; "
    "results may include decomposed/rearranged structures"
)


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
    """Return an ``(n, n)`` material-aware MIC distance matrix for *coords*."""
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    if n <= 1:
        return np.zeros((n, n))
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = _pbc_for_cell(material_type, cell)
    _, dist_matrix = mic_pairwise_deltas_and_distances(coords, cell, pbc)
    return dist_matrix


def _covalent_threshold_matrix(syms: Sequence[str], multiplier: float) -> np.ndarray:
    """Build (n, n) matrix of ``multiplier * (r_cov_i + r_cov_j)``."""
    radii = tabulated_radii(syms, kind="covalent")
    return pair_thresholds(radii, radii, multiplier)


def _adsorbate_distance_and_threshold(
    atoms: Atoms,
    prefix_atoms: int,
    multiplier: float,
    *,
    material_type: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Slice ``atoms[prefix_atoms:]`` and return ``(syms, dist_matrix, threshold)``."""
    coords = np.asarray(atoms.positions[prefix_atoms:], dtype=float)
    syms = [chemical_symbols[int(z)] for z in atoms.numbers[prefix_atoms:]]
    if not syms:
        empty = np.empty((0, 0), dtype=float)
        return syms, empty, empty
    if not np.all(np.isfinite(coords)):
        nan_mat = np.full((len(syms), len(syms)), np.nan, dtype=float)
        return syms, nan_mat, nan_mat
    dist_matrix = _mic_pairwise_distances(coords, atoms, material_type=material_type)
    threshold = _covalent_threshold_matrix(syms, multiplier)
    return syms, dist_matrix, threshold


def _bonded_matrix(dist_matrix: np.ndarray, threshold_matrix: np.ndarray) -> np.ndarray:
    """Full boolean adjacency matrix where distance <= threshold, no self-bonds."""
    bonded = dist_matrix <= threshold_matrix
    np.fill_diagonal(bonded, False)
    return bonded


def _bond_counts_from_bonded(syms: Sequence[str], bonded: np.ndarray) -> Counter:
    """Count bonds (by element-pair) from a boolean adjacency matrix."""
    pairs_i, pairs_j = np.nonzero(np.triu(bonded, k=1))
    bonds: Counter = Counter()
    for i, j in zip(pairs_i, pairs_j, strict=True):
        bonds[frozenset({syms[int(i)], syms[int(j)]})] += 1
    return bonds


# Reload-safe built-in singleton (survives importlib.reload(filters)).
_UNPARSED_REFERENCE = ...


class _ReferenceFingerprint(NamedTuple):
    """Precomputed reference formula, bond-count, and coordination fingerprint."""

    formula: Counter[str]
    bonds: Counter[frozenset[str]]
    coord: dict[str, list[int]]


def compile_reference_fingerprint(
    smiles: str, *, feature: str = "check_decomposition"
) -> _ReferenceFingerprint | None:
    """Parse *smiles* with RDKit and return its reference fingerprint, or ``None``."""
    chem = require_rdkit_chem(feature)
    parsed = parse_smiles_preserving_mapped_hs(smiles, feature=feature)
    if parsed is None or parsed.GetNumAtoms() == 0:
        return None
    mol = chem.AddHs(parsed)
    bonds: Counter[frozenset[str]] = Counter()
    for bond in mol.GetBonds():
        bonds[
            frozenset({bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()})
        ] += 1
    coord: dict[str, list[int]] = {}
    for atom in mol.GetAtoms():
        coord.setdefault(atom.GetSymbol(), []).append(atom.GetDegree())
    for degrees in coord.values():
        degrees.sort()
    return _ReferenceFingerprint(
        formula=Counter(atom.GetSymbol() for atom in mol.GetAtoms()),
        bonds=bonds,
        coord=coord,
    )


def _coordination_fingerprint_from_bonded(
    syms: Sequence[str],
    bonded: np.ndarray,
) -> dict[str, list[int]]:
    """Per-element sorted coordination numbers from a boolean adjacency matrix."""
    coord_counts = bonded.sum(axis=1).astype(int)
    fingerprint: dict[str, list[int]] = {}
    for i, s in enumerate(syms):
        fingerprint.setdefault(s, []).append(int(coord_counts[i]))
    for degrees in fingerprint.values():
        degrees.sort()
    return fingerprint


def _unparseable_smiles_reason(reference_smiles: str) -> str:
    return (
        f"unparseable reference SMILES {reference_smiles!r}; "
        "cannot verify formula/bond/coordination fingerprint"
    )


def _validate_base_slab_len(
    atoms: Atoms, base_slab_len: int, *, name: str = "base_slab_len"
) -> int:
    """Validate that ``0 <= base_slab_len <= len(atoms)`` and return ``int``."""
    if not is_exact_int(base_slab_len):
        raise ValueError(f"{name} must be an int, got {base_slab_len!r}")
    ival = int(base_slab_len)
    if not (0 <= ival <= len(atoms)):
        raise ValueError(f"{name} ({ival}) must be in [0, {len(atoms)}] (len(atoms))")
    return ival


def _normalize_reference_smiles(reference_smiles: str | None) -> str | None:
    return (
        reference_smiles.strip()
        if isinstance(reference_smiles, str) and reference_smiles.strip()
        else None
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
    connectivity_multiplier = check_positive(
        "connectivity_multiplier", connectivity_multiplier
    )
    base_slab_len = _validate_base_slab_len(atoms, base_slab_len)
    syms, dist_matrix, threshold = _adsorbate_distance_and_threshold(
        atoms,
        base_slab_len,
        connectivity_multiplier,
        material_type=material_type,
    )
    if len(syms) == 0:
        return 0
    if not np.all(np.isfinite(dist_matrix)):
        raise GeometryValidationError("non-finite adsorbate positions")
    if len(syms) == 1:
        return 1
    n_components, _ = connected_components(
        _bonded_matrix(dist_matrix, threshold), directed=False
    )
    return int(n_components)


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


def occupancy_sigma_scale(
    covalent_ratio: float,
    connectivity_multiplier: float,
) -> float:
    """Sigma inflation beside occupied adsorbates: ``min(shell, max(1, shell·m/s))``.

    *covalent_ratio* is the minimum pairwise ``d_ij / (r_i + r_j)`` between
    adsorbates. Scale peaks at ``_OCCUPANCY_SIGMA_SHELL_SCALE`` on the clash
    boundary and returns to 1 once ``s`` reaches that many times
    *connectivity_multiplier*. Non-finite *s* (empty cloud) yields 1;
    non-positive *s* (coincident) yields the peak.
    """
    s = float(covalent_ratio)
    inner, outer = lateral_contact_shell(connectivity_multiplier)
    if not math.isfinite(inner) or not math.isfinite(outer) or inner <= 0.0:
        raise ValueError(
            "connectivity_multiplier must be finite and positive, "
            f"got {connectivity_multiplier!r}"
        )
    shell = float(_OCCUPANCY_SIGMA_SHELL_SCALE)
    if math.isnan(s):
        raise ValueError(f"covalent_ratio must not be NaN, got {covalent_ratio!r}")
    if s <= 0.0:
        return shell
    if math.isinf(s):
        return 1.0
    return float(min(shell, max(1.0, outer / s)))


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
    connectivity_multiplier: float,
    adsorbate_prefix_atoms: int = 0,
    *,
    material_type: str,
    reference_fingerprint: _ReferenceFingerprint | object | None = (
        _UNPARSED_REFERENCE
    ),
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` indicating whether ``atoms[adsorbate_prefix_atoms:]`` decomposed.

    ``ok=False`` means the adsorbate decomposed or rearranged.
    *adsorbate_prefix_atoms* specifies the substrate/coverage prefix length
    matching ASE ordering ``slab_passed_to_filter + new_adsorbate`` (pass ``0``
    to check all atoms in an isolated adsorbate).

    Parameters
    ----------
    atoms
        Structure to check.
    reference_smiles
        SMILES of the original molecule for reference connectivity.
    connectivity_multiplier
        Covalent-radius multiplier for bond detection.
    adsorbate_prefix_atoms
        Number of leading substrate/coverage atoms to skip (default ``0``).
    material_type
        Geometric PBC via :func:`material_aware_pbc` (see :func:`check_desorption`).
    reference_fingerprint
        Precomputed reference fingerprint, or ``None`` if parsing already failed.
        Omit to parse *reference_smiles*.
    """
    connectivity_multiplier = check_positive(
        "connectivity_multiplier", connectivity_multiplier
    )
    prefix_int = _validate_base_slab_len(
        atoms, adsorbate_prefix_atoms, name="adsorbate_prefix_atoms"
    )
    if prefix_int == len(atoms):
        return False, "no adsorbate atoms after prefix"
    syms, dist_matrix, threshold = _adsorbate_distance_and_threshold(
        atoms,
        prefix_int,
        connectivity_multiplier,
        material_type=material_type,
    )
    if not np.all(np.isfinite(dist_matrix)):
        return False, "non-finite adsorbate positions"

    bonded = _bonded_matrix(dist_matrix, threshold)
    if len(syms) > 1:
        n_components, _ = connected_components(bonded, directed=False)
        if n_components != 1:
            return (
                False,
                f"adsorbate not connected (multiplier={connectivity_multiplier})",
            )

    effective_smiles = _normalize_reference_smiles(reference_smiles)
    if effective_smiles is None:
        return True, "connectivity intact (no SMILES reference for deeper checks)"

    ref_fp: _ReferenceFingerprint | None
    if reference_fingerprint is _UNPARSED_REFERENCE:
        ref_fp = compile_reference_fingerprint(effective_smiles)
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
        return False, _unparseable_smiles_reason(effective_smiles)

    actual_formula = Counter(syms)
    if actual_formula != ref_fp.formula:
        return False, _mismatch_reason(
            "formula", ref_fp.formula, actual_formula, as_dict=True
        )

    actual_bonds = _bond_counts_from_bonded(syms, bonded)
    if actual_bonds != ref_fp.bonds:
        return False, _mismatch_reason(
            "bond pattern", ref_fp.bonds, actual_bonds, as_dict=True
        )

    actual_coord = _coordination_fingerprint_from_bonded(syms, bonded)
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
    """Return minimum adsorbate-to-surface MIC distance, or ``None`` if no adsorbate."""
    slab_size = len(slab)
    if len(atoms) <= slab_size:
        return None

    cell_arr = np.asarray(atoms.get_cell(), dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    adsorbate_positions = positions[slab_size:]
    slab_positions = positions[:slab_size]
    if surface_prefix_atoms is not None:
        if not is_exact_int(surface_prefix_atoms) or not (
            1 <= int(surface_prefix_atoms) <= slab_size
        ):
            raise ValueError(
                f"surface_prefix_atoms ({surface_prefix_atoms}) must be in "
                f"[1, {slab_size}] (len(slab))"
            )
        slab_positions = slab_positions[: int(surface_prefix_atoms)]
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
    binding_threshold = check_positive("binding_threshold", binding_threshold)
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
    """Return local-pose atoms, dropping hydrogens when at least two heavy atoms exist."""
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
    site_env_by_element: dict[str, np.ndarray] | None = None


# First-shell (1–4 neighbors on close-packed surfaces) plus 2nd-shell
# discrimination when fingerprinting monoatomic adsorbate sites per element.
_SINGLE_ATOM_ENV_K: int = 6


def _prepare_cached_local_pose(
    atoms: Atoms,
    *,
    prefix_atoms: int,
    cell: np.ndarray,
    pbc: list[bool],
    reduced_basis: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> _CachedLocalPose | None:
    """Build a centered, unwrapped element-grouped local pose for ``atoms[prefix_atoms:]``."""
    if prefix_atoms < 0 or len(atoms) <= prefix_atoms:
        return None
    pos = np.asarray(atoms.positions[prefix_atoms:], dtype=float)
    if not np.all(np.isfinite(pos)):
        return None
    syms = [chemical_symbols[int(z)] for z in atoms.numbers[prefix_atoms:]]
    composition = tuple(sorted(Counter(syms).items()))
    local_pos, local_syms = _local_pose_atoms(pos, syms)
    site_env_by_element: dict[str, np.ndarray] | None = None
    if len(local_pos) == 1:
        if prefix_atoms > 0:
            sub_pos = np.asarray(atoms.positions[:prefix_atoms], dtype=float)
            if not np.all(np.isfinite(sub_pos)):
                return None
            raw_deltas = sub_pos - local_pos[0]
            sub_deltas = (
                apply_reduced_basis_mic(raw_deltas, reduced_basis)
                if reduced_basis is not None
                else minimum_image_cartesian_delta(raw_deltas, cell, pbc)
            )
            sub_dists = np.linalg.norm(sub_deltas, axis=1)
            sub_nums = np.asarray(atoms.numbers[:prefix_atoms], dtype=int)
            site_env_by_element = {}
            for z in np.unique(sub_nums):
                el_dists = sub_dists[sub_nums == z]
                k = min(_SINGLE_ATOM_ENV_K, len(el_dists))
                if k < len(el_dists):
                    el_dists = np.partition(el_dists, k - 1)[:k]
                site_env_by_element[chemical_symbols[int(z)]] = np.sort(el_dists)
        # Preserve raw 3D coordinate when prefix_atoms == 0 so distinct
        # isolated single-atom positions are not collapsed to zero.
        centered = local_pos.copy()
    else:
        unwrapped = mic_unwrapped_positions(
            local_pos, cell, pbc, reduced_basis=reduced_basis
        )
        centered = unwrapped - unwrapped.mean(axis=0)
    groups: dict[str, list[int]] = {}
    for idx, symbol in enumerate(local_syms):
        groups.setdefault(symbol, []).append(idx)
    element_coords = {element: centered[indices] for element, indices in groups.items()}
    return _CachedLocalPose(
        n_local=len(centered),
        composition=composition,
        element_coords=element_coords,
        site_env_by_element=site_env_by_element,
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
    if pose1.site_env_by_element is not None or pose2.site_env_by_element is not None:
        if (
            pose1.site_env_by_element is None
            or pose2.site_env_by_element is None
            or pose1.site_env_by_element.keys() != pose2.site_env_by_element.keys()
        ):
            return float("inf")
        max_rmsd = 0.0
        for element, d1 in pose1.site_env_by_element.items():
            d2 = pose2.site_env_by_element[element]
            if d1.shape != d2.shape or d1.size == 0:
                return float("inf")
            diff = d1 - d2
            el_rmsd = float(np.sqrt(np.mean(diff * diff)))
            max_rmsd = max(max_rmsd, el_rmsd)
        return max_rmsd
    total = 0.0
    for element, left in pose1.element_coords.items():
        right = pose2.element_coords[element]
        if len(left) == 1:
            diff = left[0] - right[0]
            total += float(np.dot(diff, diff))
        else:
            cost_sq = cdist(left, right, metric="sqeuclidean")
            rows, cols = linear_sum_assignment(cost_sq)
            total += float(np.sum(cost_sq[rows, cols]))
    return float(np.sqrt(total / pose1.n_local))


def _deduplicate_by_energy_and_rmsd(
    results: list[ScreeningResult],
    *,
    prefix_atoms: int,
    material_type: str,
    energy_dedup_threshold: float,
    rmsd_dedup_threshold: float,
) -> tuple[list[ScreeningResult], list[ScreeningResult]]:
    """Keep the lowest-energy copy of each local adsorbate pose within the energy/RMSD window."""
    finite_results = [r for r in results if math.isfinite(float(r.energy_adsorption))]
    n_dropped = len(results) - len(finite_results)
    if n_dropped > 0:
        logger.warning(
            "Dropped %d candidate(s) with non-finite adsorption energy before deduplication",
            n_dropped,
        )
    if not finite_results:
        return [], []

    sorted_results = sorted(finite_results, key=lambda r: float(r.energy_adsorption))
    if (
        len(sorted_results) == 1
        or prefix_atoms < 0
        or not (energy_dedup_threshold > 0.0 and rmsd_dedup_threshold > 0.0)
    ):
        return list(sorted_results), []

    ref_cell = np.asarray(sorted_results[0].atoms.get_cell(), dtype=float)
    base_pbc = material_aware_pbc(material_type)
    # Periodic unwrapping shares one cell; non-periodic 0D clusters ignore the cell.
    if any(base_pbc):
        for entry in sorted_results[1:]:
            other = np.asarray(entry.atoms.get_cell(), dtype=float)
            if not np.allclose(other, ref_cell):
                raise ValueError(
                    "filter_results deduplication requires a homogeneous cell; "
                    "got mixed cells across ScreeningResult.atoms"
                )

    if not any(len(entry.atoms) > prefix_atoms for entry in sorted_results):
        return list(sorted_results), []
    pbc = _pbc_for_cell(material_type, ref_cell)
    reduced_basis = resolve_reduced_periodic_basis(ref_cell, pbc)

    prepared_records: list[tuple[ScreeningResult, float, _CachedLocalPose | None]] = []
    for entry in sorted_results:
        e = float(entry.energy_adsorption)
        pose = (
            None
            if len(entry.atoms) <= prefix_atoms
            else _prepare_cached_local_pose(
                entry.atoms,
                prefix_atoms=prefix_atoms,
                cell=ref_cell,
                pbc=pbc,
                reduced_basis=reduced_basis,
            )
        )
        prepared_records.append((entry, e, pose))

    def _is_pose_dup(
        cand: tuple[ScreeningResult, float, _CachedLocalPose | None],
        kept: tuple[ScreeningResult, float, _CachedLocalPose | None],
    ) -> bool:
        _, _, cand_pose = cand
        _, _, kept_pose = kept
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
    material_type:
        Substrate material type (``"slab"``, ``"nanoparticle"``, or ``"porous"``)
        used for PBC-aware distance and RMSD calculations.
    duplicate_results_out:
        Optional sink for entries removed by duplicate filtering.
    surface_prefix_atoms:
        Bare-substrate atom count for desorption. When unset, the full coverage
        prefix ``len(slab)`` is treated as the surface.
    already_desorption_checked:
        Skip the desorption filter when callers already applied it earlier in
        the pipeline.
    already_topology_checked:
        Skip the decomposition/topology filter when callers already applied it
        earlier in the pipeline.
    """
    if not results:
        return results

    # -- decomposition --------------------------------------------------------
    if config.skip_topology_check:
        warn_once(
            logger,
            "config.skip_topology_check",
            _SKIP_TOPOLOGY_CHECK_WARNING,
        )
    if config.skip_desorption_check:
        warn_skip_desorption_check(logger)

    if not config.skip_topology_check and not already_topology_checked:
        prefix = len(slab)
        effective_smiles = _normalize_reference_smiles(reference_smiles)
        ref_fp: _ReferenceFingerprint | None = None
        decomp_pred: Callable[[ScreeningResult], tuple[bool, str]]
        if effective_smiles is not None:
            ref_fp = compile_reference_fingerprint(effective_smiles)
            if ref_fp is None:
                unparseable_reason = _unparseable_smiles_reason(effective_smiles)

                def decomp_pred(_entry: ScreeningResult) -> tuple[bool, str]:
                    return False, unparseable_reason
            else:
                expected_suffix = sum(ref_fp.formula.values())
                for entry in results:
                    got = len(entry.atoms) - prefix
                    if got != expected_suffix:
                        raise ValueError(
                            "filter_results slab prefix contract violated for "
                            f"placement_id={entry.placement_id}: len(entry.atoms)="
                            f"{len(entry.atoms)} minus len(slab)={prefix} leaves {got} "
                            f"adsorbate atoms, but reference_smiles {effective_smiles!r} has "
                            f"{expected_suffix}. Pass the cumulative substrate prefix (bare "
                            "slab + all previously accepted adsorbates) as `slab`."
                        )
        if effective_smiles is None or ref_fp is not None:

            def decomp_pred(entry: ScreeningResult) -> tuple[bool, str]:
                return check_decomposition(
                    entry.atoms,
                    reference_smiles=effective_smiles,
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
    t0 = time.perf_counter()
    unique, deduplicated = _deduplicate_by_energy_and_rmsd(
        results,
        prefix_atoms=len(slab),
        material_type=material_type,
        energy_dedup_threshold=config.energy_dedup_threshold,
        rmsd_dedup_threshold=config.rmsd_dedup_threshold,
    )
    t_dedup = time.perf_counter() - t0

    dup_count = len(deduplicated)
    if dup_count:
        logger.info(
            "Filtered %d duplicate results (%d/%d remain, %.3fs)",
            dup_count,
            len(unique),
            len(unique) + dup_count,
            t_dedup,
        )
    if duplicate_results_out is not None and deduplicated:
        duplicate_results_out.extend(deduplicated)
    return unique
