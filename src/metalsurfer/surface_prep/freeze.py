"""Prep-time substrate freeze policy and FixAtoms helpers.

Freeze masks (which substrate atoms stay fixed during placement relaxation)
live here. Site-enumeration top-layer masks are separate — see
:func:`~metalsurfer.placement.site_coords.top_layer_mask_by_normal`.
"""

import logging
import math
from collections import Counter

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from scipy.spatial import KDTree

from .._geom_pbc import (
    _face_sign_for_height_bounds,
    _peel_sparse_height_clusters,
    minimum_image_cartesian_delta,
    slab_normal,
    wrap_cartesian,
)
from .._logging import log_context
from .._numeric_defaults import (
    DEFAULT_FROZEN_SUBSTRATE_DISPLACEMENT_TOL_ANG,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
    DEFAULT_TOP_LAYER_TOLERANCE,
)
from .._utils import cell_has_volume, check_positive
from ..config import _validate_freeze_policy
from ..exceptions import GeometryValidationError
from ..placement._material import material_aware_pbc, validate_material_type
from ..placement.site_coords import periodic_accessibility_tree
from ..placement.site_enumeration import get_unified_sites

logger = logging.getLogger(__name__)

_SURFACE_TIE_EPS_ANG: float = 1e-9

__all__ = [
    "check_frozen_substrate_displacement",
    "compute_frozen_indices",
    "frozen_indices_from_constraints",
    "identify_relaxable_surface_indices",
    "log_substrate_freeze_policy",
]


def _clip_frozen_indices(indices: list[int], n_atoms: int, context: str) -> list[int]:
    """Filter *indices* to ``[0, n_atoms)`` and warn once if any fall out of range."""
    dropped = [idx for idx in indices if idx < 0 or idx >= n_atoms]
    if dropped:
        logger.warning(
            "%s: omitting %d FixAtoms index(es) outside this %d-atom reference "
            "(range [%d, %d])",
            context,
            len(dropped),
            n_atoms,
            min(dropped),
            max(dropped),
        )
        return [idx for idx in indices if 0 <= idx < n_atoms]
    return indices


def _identify_slab_top_layer_indices(
    slab: Atoms, positions: np.ndarray, tol: float
) -> list[int]:
    """Identify outermost slab layer plus any sparse or chemically distinct overlayers."""
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_hat = slab_normal(cell)
    raw_heights = positions @ n_hat
    clusters, sparse_lo, sparse_hi = _peel_sparse_height_clusters(
        raw_heights, gap_tol=tol
    )
    symbols = slab.get_chemical_symbols()
    counts = [len(c) for c in clusters]
    cluster_elems = [{symbols[int(i)] for i in c} for c in clusters]
    sparse_max = 0.5 * float(np.median(counts))

    def _peel_two_sided(lo: int, hi: int) -> tuple[int, int]:
        while hi - lo >= 3:
            interior = set().union(*cluster_elems[lo + 1 : hi])
            if (
                cluster_elems[lo].isdisjoint(interior)
                and cluster_elems[hi].isdisjoint(interior)
                and not cluster_elems[lo].isdisjoint(cluster_elems[hi])
            ):
                lo += 1
                hi -= 1
            else:
                break
        return lo, hi

    def _peel(lo: int, hi: int, *, from_top: bool) -> tuple[int, int]:
        while True:
            prev = (lo, hi)
            while hi - lo >= 2:
                edge = hi if from_top else lo
                other_elems = set().union(
                    *(
                        cluster_elems[lo:hi]
                        if from_top
                        else cluster_elems[lo + 1 : hi + 1]
                    )
                )
                if counts[edge] <= sparse_max or cluster_elems[edge].isdisjoint(
                    other_elems
                ):
                    if from_top:
                        hi -= 1
                    else:
                        lo += 1
                else:
                    break
            lo, hi = _peel_two_sided(lo, hi)
            if (lo, hi) == prev:
                return lo, hi

    lo, hi = _peel(sparse_lo, sparse_hi, from_top=True)
    face_sign = _face_sign_for_height_bounds(
        float(raw_heights[clusters[lo][0]]),
        float(raw_heights[clusters[hi][-1]]),
        cell,
        n_hat,
    )
    if face_sign < 0.0:
        lo, hi = _peel(sparse_lo, sparse_hi, from_top=False)
    heights = raw_heights * face_sign
    h_top_substrate = (
        float(heights[clusters[hi][-1]])
        if face_sign > 0.0
        else float(heights[clusters[lo][0]])
    )
    return [
        int(i)
        for i in np.flatnonzero(heights >= h_top_substrate - tol - _SURFACE_TIE_EPS_ANG)
    ]


def _identify_porous_wall_indices(
    slab: Atoms, positions: np.ndarray, tol: float
) -> list[int]:
    """Identify framework atoms on porous pore walls via Voronoi pore sites."""
    n_atoms = len(positions)
    sites = get_unified_sites(
        slab,
        material_type="porous",
        site_generator="voronoi",
        void_min_clearance=float(DEFAULT_SITE_VOID_MIN_CLEARANCE),
        void_max_distance=None,
        top_layer_tolerance=tol,
    )
    pore_sites = [site for site in sites if site.site_type == "pore"]
    if not pore_sites:
        logger.warning(
            "relax_top_layer=True on porous substrate identified no pore-boundary "
            "atoms; freezing entire substrate during placement relaxation"
        )
        return []

    pbc = np.asarray(material_aware_pbc("porous"), dtype=bool)
    cell = np.asarray(slab.get_cell(), dtype=float)
    raw_site_pts = np.asarray([site.xyz for site in pore_sites], dtype=float).reshape(
        -1, 3
    )
    if cell_has_volume(cell):
        site_pts = wrap_cartesian(raw_site_pts, cell, pbc)
        nn_dists = [
            float(site.nn_distance)
            for site in pore_sites
            if site.nn_distance is not None
        ]
        if len(nn_dists) == len(pore_sites):
            max_distance = max(nn_dists) + tol
        else:
            wrapped_pos = wrap_cartesian(positions, cell, pbc)
            primary_dists, _ = KDTree(wrapped_pos).query(site_pts, k=1)
            max_distance = float(np.max(primary_dists)) + tol
        neighbor_tree = periodic_accessibility_tree(
            positions, cell, pbc, max_distance=max_distance
        )
    else:
        site_pts = raw_site_pts
        neighbor_tree = periodic_accessibility_tree(
            positions, cell, pbc, max_distance=0.0
        )

    d_raw_all, _ = neighbor_tree.query(site_pts, k=1)
    d_min_all = np.asarray(d_raw_all, dtype=float).reshape(-1)
    boundary: set[int] = {
        int(raw_idx)
        for site in pore_sites
        for raw_idx in site.slab_indices
        if 0 <= int(raw_idx) < n_atoms
    }
    query_mask = np.isfinite(d_min_all)
    if np.any(query_mask):
        hit_lists = neighbor_tree.query_ball_point(
            site_pts[query_mask],
            r=d_min_all[query_mask] + tol + _SURFACE_TIE_EPS_ANG,
        )
        boundary.update(int(hit) % n_atoms for hits in hit_lists for hit in hits)

    if not boundary:
        logger.warning(
            "relax_top_layer=True on porous substrate identified no pore-boundary "
            "atoms; freezing entire substrate during placement relaxation"
        )
    return sorted(boundary)


def identify_relaxable_surface_indices(
    slab: Atoms,
    *,
    material_type: str,
    tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
) -> list[int]:
    """Return atom indices left free when ``relax_top_layer=True``.

    - **slab:** outermost substrate layer band plus any sparse decorations or
      chemically distinct adsorbate overlayers above it.
    - **nanoparticle:** outermost shell (within *tolerance* of the maximum
      distance from the geometric centroid).
    - **porous:** framework atoms on pore walls — closest neighbour of each
      pore-classified Voronoi void site (minimum-image query from the site
      position when the catalog keeps empty pore supports).

    Parameters
    ----------
    slab
        ASE Atoms object.
    material_type
        Type of material: ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    tolerance
        Distance tolerance in Å.
    """
    validate_material_type(material_type)
    check_positive("tolerance", tolerance)

    positions = slab.get_positions()
    if len(positions) == 0:
        return []
    if not np.all(np.isfinite(positions)):
        raise GeometryValidationError("Substrate contains non-finite atomic positions")

    tol = float(tolerance)
    if material_type == "slab":
        return _identify_slab_top_layer_indices(slab, positions, tol)
    if material_type == "nanoparticle":
        com = np.mean(positions, axis=0)
        dists = np.linalg.norm(positions - com, axis=1)
        r_max = float(np.max(dists))
        return [
            int(i) for i in np.flatnonzero(dists >= r_max - tol - _SURFACE_TIE_EPS_ANG)
        ]
    return _identify_porous_wall_indices(slab, positions, tol)


def compute_frozen_indices(
    slab: Atoms,
    *,
    relax_top_layer: bool = False,
    freeze_symbols: list[str] | None = None,
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
    material_type: str,
) -> list[int]:
    """Determine which slab atom indices should be frozen during optimisation.

    Prep-time policy helper used by :func:`~metalsurfer.surface_prep.apply_surface_constraints`.
    Default policy: freeze the entire substrate (``relax_top_layer=False``).
    If ``relax_top_layer`` is ``True``, only the interior is frozen; which atoms
    remain free depends on *material_type* (see
    :func:`identify_relaxable_surface_indices`).
    If ``freeze_symbols`` is a non-empty list, only atoms whose symbol is in
    that list are frozen (regardless of layer); combining non-empty
    ``freeze_symbols`` with ``relax_top_layer=True`` raises :class:`ValueError`.
    ``None`` and ``[]`` both mean "use the default layer policy" (freeze
    everything when ``relax_top_layer=False``).

    Parameters
    ----------
    slab
        ASE Atoms object.
    relax_top_layer
        If True, leave the top layer free.
    freeze_symbols
        Chemical symbols to freeze. Empty or ``None`` → layer policy.
    top_layer_tolerance
        Height tolerance for the top layer in Å.
    material_type
        Type of material.
    """
    validate_material_type(material_type)
    check_positive("top_layer_tolerance", top_layer_tolerance)
    _validate_freeze_policy(freeze_symbols, relax_top_layer)
    n_slab = len(slab)

    if freeze_symbols:
        syms = slab.get_chemical_symbols()
        slab_symbol_set = set(syms)
        requested = set(freeze_symbols)
        unmatched = sorted(requested - slab_symbol_set)
        if unmatched:
            logger.warning(
                "freeze_symbols %s not present on substrate (symbols on slab: %s)",
                unmatched,
                sorted(slab_symbol_set),
            )
        frozen = [i for i, s in enumerate(syms) if s in requested]
        if not frozen:
            raise GeometryValidationError(
                f"freeze_symbols {sorted(requested)!r} matched no atoms on "
                f"substrate with symbols {sorted(slab_symbol_set)!r}"
            )
        return frozen

    if not relax_top_layer:
        return list(range(n_slab))

    free_indices = set(
        identify_relaxable_surface_indices(
            slab,
            material_type=material_type,
            tolerance=top_layer_tolerance,
        )
    )
    return [i for i in range(n_slab) if i not in free_indices]


def frozen_indices_from_constraints(atoms: Atoms) -> list[int]:
    """Return frozen atom indices from ASE ``FixAtoms`` constraints on *atoms*.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    """
    indices: list[int] = []
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            indices.extend(int(i) for i in np.atleast_1d(constraint.index))
    return sorted(set(indices))


def max_frozen_substrate_displacement(
    optimized: Atoms,
    reference_slab: Atoms,
    *,
    slab_size: int | None = None,
    frozen_indices: list[int] | None = None,
) -> float:
    """Maximum Cartesian displacement (Å) among constrained substrate atoms.

    Parameters
    ----------
    optimized
        Optimized ASE Atoms structure.
    reference_slab
        Reference slab ASE Atoms.
    slab_size
        Number of atoms in the substrate. Defaults to length of *reference_slab*.
    frozen_indices
        Indices of frozen atoms. Defaults to constraints on *reference_slab*.
    """
    if slab_size is None:
        slab_size = len(reference_slab)
    if frozen_indices is None:
        frozen_indices = frozen_indices_from_constraints(reference_slab)
    if not frozen_indices:
        return 0.0
    ref_pos = reference_slab.get_positions()
    opt_pos = optimized.get_positions()
    if len(opt_pos) < slab_size:
        raise GeometryValidationError(
            f"optimized structure has {len(opt_pos)} atoms, expected at least "
            f"{slab_size} (slab_size)"
        )
    if len(ref_pos) < slab_size:
        raise GeometryValidationError(
            f"reference slab has {len(ref_pos)} atoms, expected at least "
            f"{slab_size} (slab_size)"
        )
    kept = _clip_frozen_indices(
        frozen_indices, slab_size, "max_frozen_substrate_displacement"
    )
    if not kept:
        return 0.0
    deltas = opt_pos[kept] - ref_pos[kept]
    ref_pbc = reference_slab.get_pbc()
    opt_pbc = optimized.get_pbc()
    pbc = [bool(r) or bool(o) for r, o in zip(ref_pbc, opt_pbc, strict=True)]
    cell = np.asarray(reference_slab.get_cell(), dtype=float)
    if any(pbc) and cell_has_volume(cell):
        deltas = minimum_image_cartesian_delta(deltas, cell, pbc)
    return float(np.linalg.norm(deltas, axis=1).max())


def check_frozen_substrate_displacement(
    optimized: Atoms,
    reference_slab: Atoms,
    *,
    slab_size: int | None = None,
    tolerance_ang: float = DEFAULT_FROZEN_SUBSTRATE_DISPLACEMENT_TOL_ANG,
    frozen_indices: list[int] | None = None,
) -> tuple[bool, str]:
    """Return whether *optimized* kept FixAtoms substrate indices fixed.

    Parameters
    ----------
    optimized
        Optimized ASE Atoms structure.
    reference_slab
        Reference slab ASE Atoms.
    slab_size
        Number of atoms in the substrate. Defaults to length of *reference_slab*.
    tolerance_ang
        Displacement tolerance in Å.
    frozen_indices
        Optional precomputed frozen atom indices from *reference_slab*.
    """
    frozen = (
        frozen_indices
        if frozen_indices is not None
        else frozen_indices_from_constraints(reference_slab)
    )
    if not frozen:
        return True, "no FixAtoms constraints on reference slab"
    max_disp = max_frozen_substrate_displacement(
        optimized,
        reference_slab,
        slab_size=slab_size,
        frozen_indices=frozen,
    )
    if not math.isfinite(max_disp):
        return False, "non-finite frozen substrate displacement"
    if max_disp > tolerance_ang:
        return (
            False,
            f"frozen substrate atoms displaced up to {max_disp:.4f} A "
            f"(tolerance {tolerance_ang:.4f} A)",
        )
    return True, f"frozen substrate displacement {max_disp:.6f} A"


def format_atom_index_ranges(indices: list[int]) -> str:
    """Format sorted atom indices as compact ranges (e.g. ``0-31, 40-47``).

    Parameters
    ----------
    indices
        List of atom indices.
    """
    if not indices:
        return "(none)"
    sorted_idx = sorted(set(indices))
    parts: list[str] = []
    start = prev = sorted_idx[0]
    for idx in sorted_idx[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        parts.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = idx
    parts.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(parts)


def _symbol_count_label(indices: list[int], symbols: list[str]) -> str:
    counts = Counter(symbols[i] for i in indices)
    return ", ".join(f"{sym}×{n}" for sym, n in sorted(counts.items()))


def log_substrate_freeze_policy(
    substrate: Atoms,
    *,
    context: str = "Substrate",
) -> None:
    """Log which substrate atoms are frozen vs free during placement relaxation.

    Parameters
    ----------
    substrate
        ASE Atoms object.
    context
        Prefix string for log messages.
    """
    phase = context.strip().rstrip(" |:")
    ctx_cm = log_context(phase=phase) if phase else log_context()
    with ctx_cm:
        n_substrate = len(substrate)
        symbols = substrate.get_chemical_symbols()
        frozen = _clip_frozen_indices(
            frozen_indices_from_constraints(substrate), n_substrate, "freeze policy"
        )
        frozen_set = set(frozen)
        moving = [i for i in range(n_substrate) if i not in frozen_set]

        if not frozen:
            logger.info(
                "freeze policy: no FixAtoms on %d substrate atoms — all substrate "
                "atoms free to move during placement relaxation",
                n_substrate,
            )
            return

        if not moving:
            logger.info(
                "freeze policy: all %d substrate atoms frozen during placement "
                "relaxation (%s; indices %s)",
                n_substrate,
                _symbol_count_label(frozen, symbols),
                format_atom_index_ranges(frozen),
            )
            return

        logger.info(
            "freeze policy: %d/%d substrate atoms frozen, %d free to move during "
            "placement relaxation",
            len(frozen),
            n_substrate,
            len(moving),
        )
        logger.info(
            "frozen (%s): indices %s",
            _symbol_count_label(frozen, symbols),
            format_atom_index_ranges(frozen),
        )
        logger.info(
            "moving (%s): indices %s",
            _symbol_count_label(moving, symbols),
            format_atom_index_ranges(moving),
        )
