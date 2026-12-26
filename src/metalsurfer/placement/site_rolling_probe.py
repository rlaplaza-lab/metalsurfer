"""Exact rolling-probe (Connolly / SAS) wall-near adsorption-site candidates.

A probe sphere of radius ``probe_radius`` (radius-subtracted from each
framework atom's covalent radius: expanded sphere ``R_i = r_i + probe_radius``)
sits tangent to one, two, or three+ framework spheres:

- **Order 1 (atop)**: connected clash-free caps on a uniform Fibonacci sphere
  around each exposed atom, represented by each cap's rotation-invariant
  normalized centroid.
- **Order 2 (bridge)**: contiguous clash-free arcs on the two-sphere tangent
  circle of canonical overlapping pairs, represented by each arc's exact
  angular midpoint.
- **Order 3+ (hollow)**: exact analytical three-sphere (Apollonius)
  intersections for canonical overlapping triplets.

Every clash-free contact undergoes **support-shell completion** within
``contact_tolerance`` so co-tangent 4-fold (and higher-order) hollows—such as
fcc(100) / bcc(100) squares and cuboctahedron (100) facets—automatically merge
into a single multi-atom motif and diagonal pseudo-bridges collapse cleanly
into those hollows. Multi-atom candidates also pass a non-support covalent-sphere
sightline check between anchor and probe so buried bonds occluded by an overhead
atom (e.g. Ti–Ti beneath bridging O on rutile TiO2) are never emitted.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.spatial import KDTree

from .._geom_pbc import slab_normal
from .._numeric_defaults import (
    AXIS_ALIGNMENT_SWITCH_DOT,
    DEFAULT_SITE_CONTACT_TOLERANCE,
    DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    DEFAULT_SITE_PROBE_RADIUS,
)
from .._utils import cell_has_volume
from ._constants import (
    _BRIDGE_REPULSION_BALANCE_FRAC,
    _DISTANCE_ZERO_EPS,
    _DISTINCT_NORMAL_DOT_MAX,
    _GEOM_TOL_FINE,
    _GEOM_TOL_H2,
    _GEOM_TOL_TIGHT,
    _GEOM_TOL_TINY,
    _NEWTON_ARMIJO_EPS,
    _NEWTON_DET_EPS,
    _NEWTON_GRAD_TOL,
    _ROLLING_PROBE_CLASH_TOL,
    _SITE_COORD_SHELL_BASE_K,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _VECTOR_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ._parallel import DEFAULT_N_JOBS, parallel_map
from .geometry import _normalize_rows, framework_radii_from_symbols, unit_normal
from .site_coords import (
    SidePolicy,
    _is_3d_pbc,
    _periodic_axis_count,
    _require_side_policy,
    _slab_cell_for_2d_pbc,
    _slab_side_policy_mask,
    batch_clearances,
    clearance_monotonic_mask,
    deduplicate_points_hemisphere_aware,
    k_for_radii,
    periodic_accessibility_tree_with_shifts,
    project_anchor_to_support_plane,
    wrap_if_periodic,
)
from .site_types import SiteCandidateBatch, empty_candidate_batch

_SOURCE_HINT = "rolling_probe"

# Default sampling resolution for order-1 (atop) spherical caps. High enough to
# resolve narrow pores/crevices and linear M-O-M equatorial bands (~20 deg)
# while exact cap centers eliminate discretization jitter on symmetric lattices.
_ATOP_SPHERE_SAMPLES: int = 256
_EXPOSURE_STEPS_OPEN: int = 4
_EXPOSURE_STEPS_POROUS: int = 2
_EXPOSURE_STEP_SKIN_FRACTION: float = 0.25
_OPENNESS_STEP_MIN_ANGSTROM: float = 0.35
_OPENNESS_SCORE_WEIGHT: float = 1e-2
_CANDIDATE_CLEARANCE_SLOP_ANGSTROM: float = 1e-3
_COPLANAR_RING_TOL_ANGSTROM: float = 1e-3
_SIGHTLINE_AHEAD_T_MIN: float = 0.05
_SIGHTLINE_AT_SURFACE_ALONG_MIN_ANGSTROM: float = -0.15
_SIGHTLINE_CLEARANCE_SLOP_ANGSTROM: float = 1e-3
_TREE_MARGIN_EXTRA_PAD_ANGSTROM: float = 0.5


@dataclass(frozen=True)
class CandidateSite:
    """Internal wall-contact candidate before shared Site construction."""

    position: np.ndarray
    clearance: float
    support_indices: tuple[int, ...]
    support_image_shifts: tuple[tuple[int, int, int], ...]
    normal: np.ndarray
    score: float
    probe_position: np.ndarray | None = None
    support_positions: np.ndarray | None = None


@dataclass(frozen=True)
class WallFrameworkSetup:
    """Shared radii / periodic accessibility tree for exact wall-contact sites."""

    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    side_policy: SidePolicy
    n_atoms: int
    framework_radii: np.ndarray
    probe_radius: float
    tree: KDTree
    tree_margin: float
    tree_image_shifts: np.ndarray
    empty: SiteCandidateBatch
    max_framework_radius: float = -1.0

    def __post_init__(self) -> None:
        """Populate ``max_framework_radius`` when omitted by direct callers."""
        if self.max_framework_radius < 0.0:
            max_r = float(np.max(self.framework_radii)) if self.n_atoms else 0.0
            object.__setattr__(self, "max_framework_radius", max_r)


def build_wall_framework_setup(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    probe_radius: float,
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE,
    framework_radii: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    side_policy: SidePolicy = "positive",
) -> WallFrameworkSetup:
    """Prepare wrapped positions, per-element covalent radii, and periodic KDTree."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = (
        np.asarray(pbc, dtype=bool).reshape(3)
        if cell_has_volume(cell_arr)
        else np.zeros(3, dtype=bool)
    )
    _require_side_policy(side_policy)
    r_probe = float(probe_radius)
    if not np.isfinite(r_probe) or r_probe <= 0.0:
        raise ValueError(f"probe_radius must be finite and > 0, got {probe_radius!r}")
    n_atoms = len(pos)
    pos = wrap_if_periodic(pos, cell_arr, pbc_arr)
    if framework_radii is None:
        if symbols is not None:
            if len(symbols) != n_atoms:
                raise ValueError(f"symbols length {len(symbols)} != n_atoms {n_atoms}")
            radii = framework_radii_from_symbols(symbols)
        else:
            radii = np.full(
                n_atoms, float(_SURFACE_COVALENT_RADIUS_FALLBACK), dtype=float
            )
    else:
        radii = np.asarray(framework_radii, dtype=float).reshape(-1)
        if len(radii) != n_atoms:
            raise ValueError(
                f"framework_radii length {len(radii)} != n_atoms {n_atoms}"
            )
    max_r = float(np.max(radii)) if n_atoms else 0.0
    tol = max(0.0, float(contact_tolerance))
    open_reach = 3.0 * max(0.5 * r_probe, _OPENNESS_STEP_MIN_ANGSTROM)
    tree_dist = (
        max(
            2.0 * max_r + 3.0 * r_probe,
            max_r + 2.0 * r_probe + tol,
            max_r + r_probe + open_reach,
        )
        + _TREE_MARGIN_EXTRA_PAD_ANGSTROM
    )
    tree, tree_image_shifts = periodic_accessibility_tree_with_shifts(
        pos, cell_arr, pbc_arr, tree_dist
    )
    tree_margin = tree_dist + _VORONOI_DEDUP_TOLERANCE
    return WallFrameworkSetup(
        positions=pos,
        cell=cell_arr,
        pbc=pbc_arr,
        side_policy=side_policy,
        n_atoms=n_atoms,
        framework_radii=radii,
        probe_radius=r_probe,
        tree=tree,
        tree_margin=float(tree_margin),
        tree_image_shifts=tree_image_shifts,
        empty=empty_candidate_batch(
            accessibility_tree=tree,
            accessibility_tree_margin=float(tree_margin),
        ),
        max_framework_radius=max_r,
    )


def support_positions_for_candidate(
    support_indices: tuple[int, ...],
    support_shifts: tuple[tuple[int, int, int], ...],
    positions: np.ndarray,
    cell: np.ndarray,
) -> np.ndarray:
    """Reconstruct shifted Cartesian coordinates of a candidate's support atoms."""
    if not support_indices:
        return np.empty((0, 3), dtype=float)
    shifts_arr = np.asarray(support_shifts, dtype=float)
    return positions[list(support_indices)] + shifts_arr @ np.asarray(cell, dtype=float)


def local_surface_normal(
    probe_pos: np.ndarray,
    support_positions: np.ndarray,
) -> np.ndarray:
    """Outward unit normal from support geometry oriented toward *probe_pos*."""
    supp = np.asarray(support_positions, dtype=float).reshape(-1, 3)
    n = len(supp)
    if n == 0:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    probe = np.asarray(probe_pos, dtype=float).reshape(3)
    if n == 1:
        return unit_normal(probe - supp[0], eps=_VECTOR_NORM_EPS)
    centroid = np.mean(supp, axis=0)
    outward = probe - centroid
    if n == 2:
        bond = supp[1] - supp[0]
        b_nrm = float(np.linalg.norm(bond))
        if b_nrm > _VECTOR_NORM_EPS:
            b_hat = bond / b_nrm
            perp = outward - float(np.dot(outward, b_hat)) * b_hat
            hat = unit_normal(perp, fallback=None, eps=_VECTOR_NORM_EPS)
            if float(np.linalg.norm(hat)) >= _VECTOR_NORM_EPS:
                return hat
        return unit_normal(outward, eps=_VECTOR_NORM_EPS)
    centered = supp - centroid
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    if float(eigvals[1]) <= max(_GEOM_TOL_H2, _GEOM_TOL_FINE * float(eigvals[2])):
        axis = eigvecs[:, 2]
        perp = outward - float(np.dot(outward, axis)) * axis
        hat = unit_normal(perp, fallback=None, eps=_VECTOR_NORM_EPS)
        if float(np.linalg.norm(hat)) >= _VECTOR_NORM_EPS:
            return hat
        return unit_normal(outward, eps=_VECTOR_NORM_EPS)
    # Non-planar 3D support pockets (e.g. tetrahedral MOF nooks) have no unique
    # support plane; fall back to the SO(3)-equivariant outward vector.
    if n >= 4 and float(eigvals[0]) > 0.5 * float(eigvals[1]):
        return unit_normal(outward, eps=_VECTOR_NORM_EPS)
    normal = np.asarray(eigvecs[:, 0], dtype=float)
    if float(np.dot(normal, outward)) < 0.0:
        normal = -normal
    return unit_normal(normal, eps=_VECTOR_NORM_EPS)


def _side_policy_mask(
    normals: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Apply face policy from validated atoms PBC (2D slab only; 0D/3D unfiltered).

    On 0D clusters/nanoparticles, ``wall_exposure_mask`` already rejects buried
    bulk cavities without destroying open nanotube interiors or concave dents.
    """
    _require_side_policy(side_policy)
    n = len(normals)
    if n == 0:
        return np.ones(0, dtype=bool)
    normal_arr = np.asarray(normals, dtype=float).reshape(n, 3)
    unit_normals = _normalize_rows(normal_arr)
    valid_normals = np.linalg.norm(unit_normals, axis=1) > _VECTOR_NORM_EPS
    keep = valid_normals.copy()
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    n_periodic = _periodic_axis_count(pbc_arr)

    if n_periodic == 2 and cell_has_volume(cell):
        if positions is None:
            raise ValueError("slab side_policy requires framework positions")
        return _slab_side_policy_mask(
            unit_normals,
            valid_normals,
            positions=positions,
            cell=cell,
            pbc=pbc_arr,
            side_policy=side_policy,
        )
    return keep


def wall_exposure_mask(
    probe_positions: np.ndarray,
    normals: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    step: float,
    n_steps: int,
    side_policy: SidePolicy = "positive",
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Ray-exposure check along *normals* plus PBC-aware face policy."""
    n = len(probe_positions)
    if n == 0:
        return np.ones(0, dtype=bool)
    n_steps_i = max(1, int(n_steps))
    steps = np.arange(0, n_steps_i + 1, dtype=float)
    pts = wrap_if_periodic(
        (
            np.asarray(probe_positions, dtype=float)[:, None, :]
            + steps[None, :, None]
            * float(step)
            * np.asarray(normals, dtype=float)[:, None, :]
        ).reshape(-1, 3),
        cell,
        pbc,
    )
    clear = batch_clearances(pts, tree, framework_radii, n_atoms).reshape(
        n, n_steps_i + 1
    )
    keep = clearance_monotonic_mask(clear)
    if np.any(keep):
        keep &= _side_policy_mask(
            normals,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
            positions=positions,
        )
    return keep


def _support_key(
    indices: tuple[int, ...],
    shifts: tuple[tuple[int, int, int], ...],
) -> frozenset[tuple[int, tuple[int, int, int]]]:
    return frozenset(zip(indices, shifts, strict=True))


def _best_per_support_key(
    candidates: list[CandidateSite],
    *,
    rank_scores: Sequence[float] | None = None,
) -> list[CandidateSite]:
    """Keep the highest-score candidate per distinct open pocket on each support.

    Distinct blocked arcs/caps on the same support (e.g. symmetric tilted oxide
    bridge twins ~58° apart, orthogonal/trigonal MOF pore faces, or opposing
    2D faces) are retained whenever their normals are separated by >= 45°.
    Continuous unblocked 360° bridge rings represent a single axisymmetric
    band, so only the most open direction (and its opposite if opposing) is kept.
    """
    groups: dict[
        frozenset[tuple[int, tuple[int, int, int]]], list[tuple[CandidateSite, float]]
    ] = {}
    for idx, c in enumerate(candidates):
        key = _support_key(c.support_indices, c.support_image_shifts)
        r_score = float(rank_scores[idx]) if rank_scores is not None else float(c.score)
        groups.setdefault(key, []).append((c, r_score))
    picked_all: list[CandidateSite] = []
    for group in groups.values():
        group_sorted = [c for c, _ in sorted(group, key=lambda item: -item[1])]
        is_atop = len(group_sorted[0].support_indices) == 1
        # Atop caps come from S^2 sampling; require >= 90° separation so
        # narrow single-face crevices never split into rotation-dependent twins
        # while still keeping opposite 2D sheet / nanotube / MOF faces.
        dot_limit = 0.0 if is_atop else _DISTINCT_NORMAL_DOT_MAX
        accepted: list[CandidateSite] = []
        for cand in group_sorted:
            c_nrm = np.asarray(cand.normal, dtype=float).reshape(3)
            if all(
                float(np.dot(c_nrm, np.asarray(prev.normal, dtype=float).reshape(3)))
                < dot_limit
                for prev in accepted
            ):
                accepted.append(cand)
        picked_all.extend(accepted)
    return picked_all


@dataclass(frozen=True)
class _Contact:
    """Clash-free rolling-probe contact with seed support KDTree image indices."""

    position: np.ndarray
    support_images: tuple[int, ...]


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Return unit vectors approximately uniform on the sphere (Fibonacci lattice)."""
    n = max(1, int(n))
    if n == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=float)
    i = np.arange(n, dtype=float)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * i
    return np.column_stack([r * np.cos(theta), y, r * np.sin(theta)])


def _fibonacci_covering_chord_scale(dirs: np.ndarray) -> float:
    """Conservative upper bound on unit-sphere chord distance to nearest *dirs* ray."""
    if len(dirs) <= 1:
        return 2.0
    dots = dirs @ dirs.T
    np.fill_diagonal(dots, -2.0)
    min_nn_cos = float(np.min(np.max(dots, axis=1)))
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - min_nn_cos))))


@lru_cache(maxsize=4)
def _cached_sphere_lattice(
    n: int,
) -> tuple[np.ndarray, float, tuple[tuple[int, ...], ...]]:
    """Precompute Fibonacci directions, covering chord, and cap adjacency graph."""
    dirs = _fibonacci_sphere(n)
    dirs.flags.writeable = False
    chord = _fibonacci_covering_chord_scale(dirs)
    adj_chord = 1.6 * chord
    adj_cos = 1.0 - 0.5 * min(adj_chord * adj_chord, 4.0)
    dots = dirs @ dirs.T
    adj: list[tuple[int, ...]] = []
    for i in range(len(dirs)):
        nbrs = tuple(
            int(j) for j in range(len(dirs)) if j != i and float(dots[i, j]) >= adj_cos
        )
        adj.append(nbrs)
    return dirs, chord, tuple(adj)


def _connected_sphere_caps(
    free_indices: np.ndarray,
    adj: tuple[tuple[int, ...], ...],
) -> list[list[int]]:
    """Partition clash-free sphere direction indices into connected caps."""
    if len(free_indices) == 0:
        return []
    free_set = {int(i) for i in free_indices}
    visited: set[int] = set()
    caps: list[list[int]] = []
    for seed in sorted(free_set):
        if seed in visited:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([seed])
        visited.add(seed)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt in free_set and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        caps.append(comp)
    return caps


def _fast_tangent_basis(
    dx: float, dy: float, dz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fast scalar orthonormal basis orthogonal to ``(dx, dy, dz)``."""
    inv_n = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
    nx, ny, nz = dx * inv_n, dy * inv_n, dz * inv_n
    if abs(nx) <= AXIS_ALIGNMENT_SWITCH_DOT:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = 0.0, 1.0, 0.0
    # u = normalize(r - (r.n) n)
    dot = rx * nx + ry * ny + rz * nz
    ux, uy, uz = rx - dot * nx, ry - dot * ny, rz - dot * nz
    inv_u = 1.0 / math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux * inv_u, uy * inv_u, uz * inv_u
    # v = n x u
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    return np.array([ux, uy, uz], dtype=float), np.array([vx, vy, vz], dtype=float)


def _three_sphere_intersections(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
    c3: np.ndarray,
    r3: float,
) -> list[np.ndarray]:
    """Return 0–2 points at distance *ri* from centre *ci* (Apollonius)."""
    p1x, p1y, p1z = float(c1[0]), float(c1[1]), float(c1[2])
    d12x = float(c2[0]) - p1x
    d12y = float(c2[1]) - p1y
    d12z = float(c2[2]) - p1z
    d2 = d12x * d12x + d12y * d12y + d12z * d12z
    if d2 < _VECTOR_NORM_EPS * _VECTOR_NORM_EPS:
        return []
    d = math.sqrt(d2)
    if d > r1 + r2 + _GEOM_TOL_TINY or d < abs(r1 - r2) - _GEOM_TOL_TINY:
        return []
    a = (r1 * r1 - r2 * r2 + d2) / (2.0 * d)
    h2 = r1 * r1 - a * a
    if h2 < -_GEOM_TOL_H2:
        return []
    h = math.sqrt(h2) if h2 > 0.0 else 0.0
    inv_d = 1.0 / d
    exx, exy, exz = d12x * inv_d, d12y * inv_d, d12z * inv_d
    mx, my, mz = p1x + a * exx, p1y + a * exy, p1z + a * exz

    d13x = float(c3[0]) - p1x
    d13y = float(c3[1]) - p1y
    d13z = float(c3[2]) - p1z
    x3 = d13x * exx + d13y * exy + d13z * exz
    eyrx = d13x - x3 * exx
    eyry = d13y - x3 * exy
    eyrz = d13z - x3 * exz
    ey2 = eyrx * eyrx + eyry * eyry + eyrz * eyrz
    if ey2 < _VECTOR_NORM_EPS * _VECTOR_NORM_EPS:
        dx3 = mx - float(c3[0])
        dy3 = my - float(c3[1])
        dz3 = mz - float(c3[2])
        dist3 = math.sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3)
        if abs(dist3 - r3) <= _GEOM_TOL_FINE and h <= _GEOM_TOL_TIGHT:
            return [np.array([mx, my, mz], dtype=float)]
        return []
    y3 = math.sqrt(ey2)
    inv_y3 = 1.0 / y3
    eyx, eyy, eyz = eyrx * inv_y3, eyry * inv_y3, eyrz * inv_y3
    # ez = ex x ey
    ezx = exy * eyz - exz * eyy
    ezy = exz * eyx - exx * eyz
    ezz = exx * eyy - exy * eyx

    denom = 2.0 * h * y3
    if abs(denom) < _VECTOR_NORM_EPS:
        lhs = (a - x3) * (a - x3) + ey2 + h * h
        if abs(lhs - r3 * r3) > _GEOM_TOL_FINE:
            return []
        if h < _VECTOR_NORM_EPS:
            return [np.array([mx, my, mz], dtype=float)]
        return [
            np.array([mx + h * ezx, my + h * ezy, mz + h * ezz], dtype=float),
            np.array([mx - h * ezx, my - h * ezy, mz - h * ezz], dtype=float),
        ]
    cos_t = ((a - x3) * (a - x3) + h * h + ey2 - r3 * r3) / denom
    if abs(cos_t) > 1.0 + _GEOM_TOL_TIGHT:
        return []
    cos_t = max(-1.0, min(1.0, cos_t))
    sin2 = 1.0 - cos_t * cos_t
    sin_t = math.sqrt(sin2) if sin2 > 0.0 else 0.0
    y = h * cos_t
    hz = h * sin_t
    bx, by, bz = mx + y * eyx, my + y * eyy, mz + y * eyz
    out = [np.array([bx + hz * ezx, by + hz * ezy, bz + hz * ezz], dtype=float)]
    if sin_t > _GEOM_TOL_TIGHT:
        out.append(np.array([bx - hz * ezx, by - hz * ezy, bz - hz * ezz], dtype=float))
    return out


def _two_sphere_circle_geometry(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """Return ``(center, radius, u, v)`` of the two-sphere intersection circle."""
    p1x, p1y, p1z = float(c1[0]), float(c1[1]), float(c1[2])
    dx = float(c2[0]) - p1x
    dy = float(c2[1]) - p1y
    dz = float(c2[2]) - p1z
    d2 = dx * dx + dy * dy + dz * dz
    if d2 < _VECTOR_NORM_EPS * _VECTOR_NORM_EPS:
        return None
    d = math.sqrt(d2)
    if d > r1 + r2 + _GEOM_TOL_TINY or d < abs(r1 - r2) - _GEOM_TOL_TINY:
        return None
    a = (r1 * r1 - r2 * r2 + d2) / (2.0 * d)
    h2 = r1 * r1 - a * a
    if h2 < -_GEOM_TOL_H2:
        return None
    h = math.sqrt(h2) if h2 > 0.0 else 0.0
    scale = a / d
    mid = np.array([p1x + scale * dx, p1y + scale * dy, p1z + scale * dz], dtype=float)
    u, v = _fast_tangent_basis(dx, dy, dz)
    return mid, h, u, v


def _point_clash_free_local(
    point: np.ndarray,
    nbr_pos: np.ndarray,
    nbr_r_tol_sq: np.ndarray,
    *,
    ignore_local: tuple[int, ...] = (),
) -> bool:
    """Squared-distance clash check against local overlapping neighbors."""
    if len(nbr_pos) == 0:
        return True
    diff = nbr_pos - point
    d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
    clashing = d2 < nbr_r_tol_sq
    for ig in ignore_local:
        clashing[ig] = False
    return not bool(np.any(clashing))


def _refine_atop_cap_direction(
    u_init: np.ndarray,
    v_nbr: np.ndarray,
    c_nbr: np.ndarray,
) -> np.ndarray:
    """Analytic center of an open spherical cap on S^2 via damped 2x2 Newton.

    Maximizes ``sum_m log(c_m - u · v_m)`` over ``u ∈ S^2`` starting from the
    strictly feasible unit seed *u_init*. Eliminates Fibonacci-grid angular bias
    so symmetric slabs/clusters recover exact outward normals to ~1e-13.
    """
    u = np.asarray(u_init, dtype=float)
    nrm = math.sqrt(float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]))
    if nrm < _VECTOR_NORM_EPS or len(v_nbr) == 0:
        return u
    u = u / nrm
    s = c_nbr - v_nbr @ u
    if float(np.min(s)) <= _DISTANCE_ZERO_EPS:
        return u
    phi = float(np.sum(np.log(s)))
    for _ in range(16):
        inv_s = 1.0 / s
        g = -(inv_s @ v_nbr)
        gu = float(g[0] * u[0] + g[1] * u[1] + g[2] * u[2])
        gt = g - gu * u
        gt_norm = math.sqrt(float(gt[0] * gt[0] + gt[1] * gt[1] + gt[2] * gt[2]))
        if gt_norm < _NEWTON_GRAD_TOL:
            break
        e1, e2 = _fast_tangent_basis(float(u[0]), float(u[1]), float(u[2]))
        g1 = float(gt[0] * e1[0] + gt[1] * e1[1] + gt[2] * e1[2])
        g2 = float(gt[0] * e2[0] + gt[1] * e2[1] + gt[2] * e2[2])
        v1 = v_nbr @ e1
        v2 = v_nbr @ e2
        w = inv_s * inv_s
        curv = (gu if gu > 0.0 else 0.0) + _GEOM_TOL_TINY
        h11 = float(np.dot(w, v1 * v1)) + curv
        h12 = float(np.dot(w, v1 * v2))
        h22 = float(np.dot(w, v2 * v2)) + curv
        det = h11 * h22 - h12 * h12
        if det <= _NEWTON_DET_EPS:
            step_vec = (0.1 / max(gt_norm, 1.0)) * gt
        else:
            dt1 = (h22 * g1 - h12 * g2) / det
            dt2 = (h11 * g2 - h12 * g1) / det
            dt_len = math.hypot(dt1, dt2)
            if dt_len > 0.5:
                scale = 0.5 / dt_len
                dt1 *= scale
                dt2 *= scale
            step_vec = dt1 * e1 + dt2 * e2
        alpha = 1.0
        accepted = False
        for _bt in range(12):
            u_try = u + alpha * step_vec
            un = math.sqrt(float(u_try[0] ** 2 + u_try[1] ** 2 + u_try[2] ** 2))
            if un > _VECTOR_NORM_EPS:
                u_try = u_try / un
                s_try = c_nbr - v_nbr @ u_try
                if float(np.min(s_try)) > _DISTANCE_ZERO_EPS:
                    phi_try = float(np.sum(np.log(s_try)))
                    if phi_try >= phi - _NEWTON_ARMIJO_EPS:
                        u = u_try
                        s = s_try
                        phi = phi_try
                        accepted = True
                        break
            alpha *= 0.5
        if not accepted:
            break
    return u


def _exact_bridge_arc_midpoints(
    mid: np.ndarray,
    h: float,
    u: np.ndarray,
    v: np.ndarray,
    nbr_pos: np.ndarray,
    nbr_r: np.ndarray,
    ignore_idx: int,
) -> list[float]:
    """Closed-form midpoints of all clash-free open arcs on the 2-sphere circle.

    Computes the exact complement on ``[0, 2π)`` of the union of spherical-cap
    blocked angular intervals ``a*cos(θ) + b*sin(θ) > c`` for every neighbor
    sphere ``m != ignore_idx``, eliminating circle discretization and ensuring
    SO(3) rotation-invariant bridge discovery even for narrow crevices.
    """
    two_pi = 2.0 * math.pi
    h2 = h * h
    two_h = 2.0 * h
    w = nbr_pos - mid
    a_arr = w @ u
    b_arr = w @ v
    w2 = w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1] + w[:, 2] * w[:, 2]
    c_arr = (w2 + h2 - nbr_r * nbr_r) / two_h
    blocked: list[tuple[float, float]] = []
    for m in range(len(nbr_pos)):
        if m == ignore_idx:
            continue
        am = float(a_arr[m])
        bm = float(b_arr[m])
        cm = float(c_arr[m])
        amp = math.hypot(am, bm)
        if amp <= _DISTANCE_ZERO_EPS:
            if cm < 0.0:
                return []
            continue
        if cm <= -amp:
            return []
        if cm >= amp:
            continue
        ratio = cm / amp
        if ratio > 1.0:
            ratio = 1.0
        elif ratio < -1.0:
            ratio = -1.0
        delta = math.acos(ratio)
        phi = math.atan2(bm, am)
        lo = (phi - delta) % two_pi
        hi = (phi + delta) % two_pi
        if lo < hi:
            blocked.append((lo, hi))
        else:
            blocked.append((lo, two_pi))
            blocked.append((0.0, hi))

    if not blocked:
        if len(nbr_pos) <= 1:
            return [0.0]
        # Analytical, SO(3)-invariant direction(s) for an unblocked 360° ring:
        # 1) inverse-cube repulsion away from all other framework neighbors;
        # 2) if neighbors balance in-plane (2D sheet/flake), minor eigenvector
        #    of the in-plane neighbor covariance gives the two opposing faces.
        other = np.arange(len(nbr_pos)) != ignore_idx
        if np.any(other):
            w_o = w[other]
            d_o = np.linalg.norm(w_o, axis=1)
            valid = d_o > _GEOM_TOL_TINY
            if np.any(valid):
                w_v = w_o[valid]
                d_v = d_o[valid]
                rep = -np.sum(w_v / (d_v * d_v * d_v)[:, None], axis=0)
                rep_scale = float(np.sum(1.0 / (d_v * d_v)))
                rx = float(np.dot(rep, u))
                ry = float(np.dot(rep, v))
                if math.hypot(rx, ry) > _BRIDGE_REPULSION_BALANCE_FRAC * max(
                    rep_scale, _DISTANCE_ZERO_EPS
                ):
                    return [math.atan2(ry, rx) % two_pi]
                a_v = a_arr[other][valid]
                b_v = b_arr[other][valid]
                wt = 1.0 / np.maximum(d_v**4, _DISTANCE_ZERO_EPS)
                c_uu = float(np.sum(wt * a_v * a_v))
                c_uv = float(np.sum(wt * a_v * b_v))
                c_vv = float(np.sum(wt * b_v * b_v))
                tr = c_uu + c_vv
                disc = math.hypot(c_uu - c_vv, 2.0 * c_uv)
                if tr > _DISTANCE_ZERO_EPS and disc > _GEOM_TOL_FINE * tr:
                    # Minor eigenvector of [[c_uu, c_uv], [c_uv, c_vv]].
                    lam_min = 0.5 * (tr - disc)
                    vx = c_uv
                    vy = lam_min - c_uu
                    if math.hypot(vx, vy) < _DISTANCE_ZERO_EPS:
                        vx = lam_min - c_vv
                        vy = c_uv
                    th = math.atan2(vy, vx) % two_pi
                    return [th, (th + math.pi) % two_pi]
        return [0.0]

    blocked.sort()
    merged: list[list[float]] = [[blocked[0][0], blocked[0][1]]]
    for lo, hi in blocked[1:]:
        if lo <= merged[-1][1] + _DISTANCE_ZERO_EPS:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])

    midpoints: list[float] = []
    for k in range(len(merged) - 1):
        start = merged[k][1]
        end = merged[k + 1][0]
        if end - start > _GEOM_TOL_FINE:
            midpoints.append(0.5 * (start + end))
    wrap_start = merged[-1][1]
    wrap_end = merged[0][0] + two_pi
    if wrap_end - wrap_start > _GEOM_TOL_FINE:
        midpoints.append((0.5 * (wrap_start + wrap_end)) % two_pi)
    return midpoints


def _atom_contacts(
    atom_i: int,
    *,
    setup: WallFrameworkSetup,
    atop_dirs: np.ndarray,
    covering_chord_scale: float,
    atop_adj: tuple[tuple[int, ...], ...],
) -> list[_Contact]:
    """Collect exact clash-free 1/2/3-sphere contacts seeded from *atom_i*."""
    positions = setup.positions
    radii = setup.framework_radii
    skin = setup.probe_radius
    tree = setup.tree
    n_atoms = setup.n_atoms
    tree_data = np.asarray(tree.data, dtype=float)
    pos_i = np.asarray(positions[atom_i], dtype=float)
    r_i = float(radii[atom_i]) + skin
    max_r = setup.max_framework_radius
    ball_radius = float(radii[atom_i]) + max_r + 2.0 * skin + _GEOM_TOL_FINE
    ball_hits = tree.query_ball_point(pos_i, r=ball_radius)

    self_imgs: set[int] = set()
    nbrs_raw: list[tuple[float, int, int, tuple[int, int, int], np.ndarray, float]] = []
    px, py, pz = float(pos_i[0]), float(pos_i[1]), float(pos_i[2])
    for img in ball_hits:
        img_n = int(img)
        base = img_n % n_atoms
        img_pos = tree_data[img_n]
        dx = float(img_pos[0]) - px
        dy = float(img_pos[1]) - py
        dz = float(img_pos[2]) - pz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if base == atom_i and d < _GEOM_TOL_FINE:
            self_imgs.add(img_n)
            continue
        r_m = float(radii[base]) + skin
        if d <= r_i + r_m + _GEOM_TOL_FINE:
            row_sh = setup.tree_image_shifts[img_n // n_atoms]
            shift = (int(row_sh[0]), int(row_sh[1]), int(row_sh[2]))
            nbrs_raw.append((d, img_n, base, shift, img_pos.copy(), r_m))

    nbrs_raw.sort(key=lambda item: (item[0], item[2], item[3], item[1]))
    if self_imgs:
        self_img = min(self_imgs)
    else:
        zero_shift_rows = np.flatnonzero(np.all(setup.tree_image_shifts == 0, axis=1))
        self_img = (
            int(zero_shift_rows[0]) * n_atoms + atom_i
            if len(zero_shift_rows) > 0
            else atom_i
        )

    def _unblocked_atop_contacts() -> list[_Contact]:
        if _periodic_axis_count(setup.pbc) == 2 and cell_has_volume(setup.cell):
            n_slab = slab_normal(_slab_cell_for_2d_pbc(setup.cell, setup.pbc))
            return [
                _Contact(position=pos_i + r_i * n_slab, support_images=(self_img,)),
                _Contact(position=pos_i - r_i * n_slab, support_images=(self_img,)),
            ]
        return [
            _Contact(
                position=pos_i + r_i * np.array([0.0, 0.0, 1.0], dtype=float),
                support_images=(self_img,),
            )
        ]

    m_nbrs = len(nbrs_raw)
    if m_nbrs == 0:
        return _unblocked_atop_contacts()

    nbr_img = [item[1] for item in nbrs_raw]
    nbr_base = [item[2] for item in nbrs_raw]
    nbr_shift = [item[3] for item in nbrs_raw]
    nbr_pos = np.asarray([item[4] for item in nbrs_raw], dtype=float)
    nbr_r = np.asarray([item[5] for item in nbrs_raw], dtype=float)
    nbr_r_tol = np.maximum(0.0, nbr_r - float(_ROLLING_PROBE_CLASH_TOL))
    nbr_r_tol_sq = nbr_r_tol * nbr_r_tol

    # Order-1 (atop) + exact spherical-cap burial pruning.
    atop_pts = pos_i + r_i * atop_dirs
    diff_a = atop_pts[:, None, :] - nbr_pos[None, :, :]
    d_atop = np.sqrt(diff_a[:, :, 0] ** 2 + diff_a[:, :, 1] ** 2 + diff_a[:, :, 2] ** 2)
    pen = nbr_r_tol[None, :] - d_atop
    max_pen = np.max(pen, axis=1)
    if float(np.min(max_pen)) > r_i * float(covering_chord_scale):
        return []

    contacts: list[_Contact] = []
    free_atop = np.flatnonzero(max_pen <= 0.0)
    if len(free_atop) == len(atop_dirs):
        contacts.extend(_unblocked_atop_contacts())
    elif len(free_atop) > 0:
        # Precompute unit neighbor directions and blocking cosines once for atom i.
        vec_nbr = nbr_pos - pos_i
        d_nbr = np.sqrt(vec_nbr[:, 0] ** 2 + vec_nbr[:, 1] ** 2 + vec_nbr[:, 2] ** 2)
        valid_n = d_nbr > _VECTOR_NORM_EPS
        v_all = np.zeros_like(vec_nbr)
        v_all[valid_n] = vec_nbr[valid_n] / d_nbr[valid_n, None]
        c_exact_all = np.where(
            valid_n,
            (r_i * r_i + d_nbr * d_nbr - nbr_r * nbr_r)
            / np.maximum(2.0 * r_i * d_nbr, _VECTOR_NORM_EPS),
            2.0,
        )
        clip_exact = valid_n & (c_exact_all > -1.0) & (c_exact_all < 1.0)
        v_exact = v_all[clip_exact]
        c_exact = c_exact_all[clip_exact]
        v_tol: np.ndarray | None = None
        c_tol: np.ndarray | None = None

        for cap in _connected_sphere_caps(free_atop, atop_adj):
            centroid = np.mean(atop_dirs[cap], axis=0)
            c_nrm = math.sqrt(
                float(centroid[0] ** 2 + centroid[1] ** 2 + centroid[2] ** 2)
            )
            seed_u: np.ndarray | None = None
            if c_nrm > _VECTOR_NORM_EPS:
                u_cand = centroid / c_nrm
                if _point_clash_free_local(pos_i + r_i * u_cand, nbr_pos, nbr_r_tol_sq):
                    seed_u = u_cand
            if seed_u is None:
                best_i = cap[int(np.argmin(max_pen[cap]))]
                seed_u = atop_dirs[best_i].copy()
            # Refine seed direction to the exact analytic center of the open cap.
            if (
                len(v_exact) > 0
                and float(np.min(c_exact - v_exact @ seed_u)) > _GEOM_TOL_TINY
            ):
                u_opt = _refine_atop_cap_direction(seed_u, v_exact, c_exact)
            else:
                if v_tol is None:
                    c_tol_all = np.where(
                        valid_n,
                        (r_i * r_i + d_nbr * d_nbr - nbr_r_tol * nbr_r_tol)
                        / np.maximum(2.0 * r_i * d_nbr, _VECTOR_NORM_EPS),
                        2.0,
                    )
                    clip_tol = valid_n & (c_tol_all > -1.0) & (c_tol_all < 1.0)
                    v_tol = v_all[clip_tol]
                    c_tol = c_tol_all[clip_tol]
                assert c_tol is not None
                if (
                    len(v_tol) > 0
                    and float(np.min(c_tol - v_tol @ seed_u)) > _GEOM_TOL_TINY
                ):
                    u_opt = _refine_atop_cap_direction(seed_u, v_tol, c_tol)
                else:
                    u_opt = seed_u
            chosen = pos_i + r_i * u_opt
            if not _point_clash_free_local(chosen, nbr_pos, nbr_r_tol_sq):
                chosen = pos_i + r_i * seed_u
            contacts.append(_Contact(position=chosen, support_images=(self_img,)))

    canon = [
        idx
        for idx in range(m_nbrs)
        if (nbr_base[idx] > atom_i)
        or (nbr_base[idx] == atom_i and nbr_shift[idx] > (0, 0, 0))
    ]

    # Order-2 (bridge): exact closed-form clash-free circular arc midpoints.
    for idx_j in canon:
        geom = _two_sphere_circle_geometry(
            pos_i, r_i, nbr_pos[idx_j], float(nbr_r[idx_j])
        )
        if geom is None:
            continue
        mid, h, u, v = geom
        if h < _VECTOR_NORM_EPS:
            if _point_clash_free_local(
                mid, nbr_pos, nbr_r_tol_sq, ignore_local=(idx_j,)
            ):
                contacts.append(
                    _Contact(
                        position=mid.copy(),
                        support_images=(self_img, nbr_img[idx_j]),
                    )
                )
            continue
        arc_thetas = _exact_bridge_arc_midpoints(mid, h, u, v, nbr_pos, nbr_r, idx_j)
        if not arc_thetas:
            arc_thetas = _exact_bridge_arc_midpoints(
                mid, h, u, v, nbr_pos, nbr_r_tol, idx_j
            )
        for theta in arc_thetas:
            p_mid = mid + h * (math.cos(theta) * u + math.sin(theta) * v)
            if _point_clash_free_local(
                p_mid, nbr_pos, nbr_r_tol_sq, ignore_local=(idx_j,)
            ):
                contacts.append(
                    _Contact(
                        position=p_mid,
                        support_images=(self_img, nbr_img[idx_j]),
                    )
                )

    # Order-3+ (hollow): exact analytical 3-sphere (Apollonius) intersections.
    n_canon = len(canon)
    if n_canon >= 2:
        canon_pos = nbr_pos[canon]
        canon_r = nbr_r[canon]
        diff_cc = canon_pos[:, None, :] - canon_pos[None, :, :]
        d2_cc = diff_cc[:, :, 0] ** 2 + diff_cc[:, :, 1] ** 2 + diff_cc[:, :, 2] ** 2
        rsum_cc = canon_r[:, None] + canon_r[None, :] + _GEOM_TOL_FINE
        pair_ok = d2_cc <= rsum_cc * rsum_cc
        for a in range(n_canon):
            idx_j = canon[a]
            pos_j = canon_pos[a]
            r_j = float(canon_r[a])
            row_ok = pair_ok[a]
            for b in range(a + 1, n_canon):
                if not bool(row_ok[b]):
                    continue
                idx_k = canon[b]
                sols = _three_sphere_intersections(
                    pos_i, r_i, pos_j, r_j, canon_pos[b], float(canon_r[b])
                )
                if not sols:
                    continue
                for sol in sols:
                    if _point_clash_free_local(
                        sol, nbr_pos, nbr_r_tol_sq, ignore_local=(idx_j, idx_k)
                    ):
                        contacts.append(
                            _Contact(
                                position=sol.copy(),
                                support_images=(
                                    self_img,
                                    nbr_img[idx_j],
                                    nbr_img[idx_k],
                                ),
                            )
                        )

    return contacts


def _contacts_to_candidates(
    contacts: list[_Contact],
    setup: WallFrameworkSetup,
    *,
    contact_tolerance: float,
) -> list[CandidateSite]:
    """Complete co-tangent support shells and construct CandidateSites."""
    if not contacts:
        return []
    positions, cell, pbc = setup.positions, setup.cell, setup.pbc
    n_atoms, radii, tree = setup.n_atoms, setup.framework_radii, setup.tree
    skin = setup.probe_radius
    tol = max(0.0, float(contact_tolerance))
    tree_data = np.asarray(tree.data, dtype=float)
    periodic = bool(np.any(pbc) and cell_has_volume(cell))
    cell_inv = np.linalg.inv(cell) if periodic else None
    shifts_table = setup.tree_image_shifts

    raw_verts = np.asarray([c.position for c in contacts], dtype=float).reshape(-1, 3)
    wrapped_verts = wrap_if_periodic(raw_verts, cell, pbc, inv_cell=cell_inv)
    wrap_shifts = (
        np.where(
            pbc[None, :], np.rint((raw_verts - wrapped_verts) @ cell_inv), 0
        ).astype(int)
        if periodic and cell_inv is not None
        else np.zeros((len(contacts), 3), dtype=int)
    )

    k_shell = k_for_radii(radii, len(tree_data), base_k=_SITE_COORD_SHELL_BASE_K)
    dists_raw, imgs_raw = tree.query(
        np.asarray(wrapped_verts, dtype=np.float64), k=k_shell
    )
    dists_mat = np.asarray(dists_raw, dtype=float).reshape(len(contacts), -1)
    imgs_mat = np.asarray(imgs_raw, dtype=int).reshape(len(contacts), -1)
    bases_mat = imgs_mat % n_atoms
    eff_mat = dists_mat - radii[bases_mat]
    shell_cutoff = skin + tol + _GEOM_TOL_FINE
    in_shell = eff_mat <= shell_cutoff
    max_r = float(np.max(radii))
    ball_cutoff = max_r + shell_cutoff
    can_truncate = len(tree_data) > k_shell

    out: list[CandidateSite] = []
    seen: set[
        tuple[tuple[int, ...], tuple[tuple[int, int, int], ...], tuple[float, ...]]
    ] = set()

    for c_idx, contact in enumerate(contacts):
        raw_vert = raw_verts[c_idx]
        vert = wrapped_verts[c_idx]
        ws0, ws1, ws2 = (
            int(wrap_shifts[c_idx, 0]),
            int(wrap_shifts[c_idx, 1]),
            int(wrap_shifts[c_idx, 2]),
        )

        shell_by_key: dict[tuple[int, tuple[int, int, int]], float] = {}
        if can_truncate and float(dists_mat[c_idx, -1]) <= ball_cutoff:
            ball_hits = tree.query_ball_point(vert, r=ball_cutoff)
            if ball_hits:
                hit_arr = np.asarray(ball_hits, dtype=int)
                hit_bases = hit_arr % n_atoms
                hit_eff = (
                    np.linalg.norm(tree_data[hit_arr] - vert, axis=1) - radii[hit_bases]
                )
                keep_h = hit_eff <= shell_cutoff
                cand_imgs = hit_arr[keep_h].tolist()
                cand_bases = hit_bases[keep_h].tolist()
                cand_effs = hit_eff[keep_h].tolist()
            else:
                cand_imgs, cand_bases, cand_effs = [], [], []
        else:
            hit_cols = np.flatnonzero(in_shell[c_idx])
            cand_imgs = imgs_mat[c_idx, hit_cols].astype(int).tolist()
            cand_bases = bases_mat[c_idx, hit_cols].astype(int).tolist()
            cand_effs = eff_mat[c_idx, hit_cols].astype(float).tolist()
        for img_id, base, eff in zip(cand_imgs, cand_bases, cand_effs, strict=True):
            row_sh = shifts_table[img_id // n_atoms]
            key_bs = (base, (int(row_sh[0]), int(row_sh[1]), int(row_sh[2])))
            prev = shell_by_key.get(key_bs)
            if prev is None or eff < prev:
                shell_by_key[key_bs] = eff

        for seed_img in contact.support_images:
            s_img = int(seed_img)
            base = s_img % n_atoms
            row_sh = shifts_table[s_img // n_atoms]
            adj_shift = (
                int(row_sh[0]) - ws0,
                int(row_sh[1]) - ws1,
                int(row_sh[2]) - ws2,
            )
            diff = raw_vert - tree_data[s_img]
            eff = math.sqrt(float(diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2)) - float(
                radii[base]
            )
            key_bs = (base, adj_shift)
            prev = shell_by_key.get(key_bs)
            if prev is None or eff < prev:
                shell_by_key[key_bs] = eff

        if not shell_by_key:
            continue
        # Anchor support image shifts relative to the lexicographically smallest
        # (base, shift) key (not floating-point clearance) so symmetric hollows
        # seeded from different triplets canonicalize identically.
        s0 = min(shell_by_key.keys())[1]
        items = sorted(shell_by_key.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
        bases_t = tuple(int(k[0]) for k, _ in items)
        raw_shifts_t = tuple(k[1] for k, _ in items)
        shifts_t = tuple(
            (sh[0] - s0[0], sh[1] - s0[1], sh[2] - s0[2]) for sh in raw_shifts_t
        )
        dists_t = tuple(float(v) for _, v in items)
        clearance = float(dists_t[0])
        if clearance < skin - _CANDIDATE_CLEARANCE_SLOP_ANGSTROM:
            continue

        # Shift vertex consistently with the canonicalized support frame.
        vert_shifted = (
            vert - np.asarray(s0, dtype=float) @ cell
            if periodic and s0 != (0, 0, 0)
            else vert
        )
        supp_pos = support_positions_for_candidate(bases_t, shifts_t, positions, cell)
        normal = local_surface_normal(vert_shifted, supp_pos)
        # When a multi-atom probe lies in the plane of its supports (e.g. a
        # coplanar ring or vacancy window), the sign of local_surface_normal is
        # numerically ill-conditioned; emit both ±normal so wall_exposure_mask
        # and side_policy deterministically select the exposed face(s).
        normals_to_emit = [normal]
        if len(supp_pos) >= 3:
            d_plane = abs(
                float(np.dot(vert_shifted - np.mean(supp_pos, axis=0), normal))
            )
            if d_plane < _COPLANAR_RING_TOL_ANGSTROM:
                normals_to_emit.append(-normal)

        spread = float(np.std(dists_t)) if len(dists_t) > 1 else 0.0
        score = -abs(clearance - skin) - 0.5 * spread
        for emit_normal in normals_to_emit:
            dedup_key = (
                bases_t,
                shifts_t,
                (
                    round(float(vert_shifted[0]), 3),
                    round(float(vert_shifted[1]), 3),
                    round(float(vert_shifted[2]), 3),
                    round(float(emit_normal[0]), 2),
                    round(float(emit_normal[1]), 2),
                    round(float(emit_normal[2]), 2),
                ),
            )
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            out.append(
                CandidateSite(
                    position=vert.copy(),
                    clearance=clearance,
                    support_indices=bases_t,
                    support_image_shifts=shifts_t,
                    normal=emit_normal.copy(),
                    score=float(score),
                    probe_position=vert_shifted.copy(),
                    support_positions=supp_pos,
                )
            )
    return out


def _sightline_clear_mask(
    anchors: np.ndarray,
    probes: np.ndarray,
    normals: np.ndarray,
    supports: Sequence[tuple[int, ...]],
    support_positions: Sequence[np.ndarray],
    setup: WallFrameworkSetup,
) -> np.ndarray:
    """Reject multi-atom sites occluded by a non-support atom at or above the anchor.

    *anchors*, *probes*, and *support_positions* must be in the wrapped primary
    cell frame so queries against ``setup.tree`` never drift outside its replica
    cloud and supports are excluded by exact coordinate match (handling 1×1 cells
    where periodic images share base atom index ``0``).
    """
    n = len(anchors)
    keep = np.ones(n, dtype=bool)
    multi = [i for i in range(n) if len(supports[i]) >= 2]
    if not multi:
        return keep
    tree_data = np.asarray(setup.tree.data, dtype=float)
    radii = setup.framework_radii
    n_atoms = setup.n_atoms
    m_idx = np.asarray(multi, dtype=int)
    a_pts = anchors[m_idx]
    p_pts = probes[m_idx]
    mids = 0.5 * (a_pts + p_pts)
    k = k_for_radii(radii, len(tree_data), base_k=_SITE_COORD_SHELL_BASE_K)
    _, imgs_mid = setup.tree.query(np.asarray(mids, dtype=np.float64), k=k)
    _, imgs_anc = setup.tree.query(np.asarray(a_pts, dtype=np.float64), k=k)
    imgs_mid_mat = np.asarray(imgs_mid, dtype=int).reshape(len(multi), -1)
    imgs_anc_mat = np.asarray(imgs_anc, dtype=int).reshape(len(multi), -1)

    for row, cand_i in enumerate(multi):
        a = a_pts[row]
        n_hat = normals[cand_i]
        seg = p_pts[row] - a
        seg_len_sq = float(seg[0] ** 2 + seg[1] ** 2 + seg[2] ** 2)
        if seg_len_sq <= _VECTOR_NORM_EPS * _VECTOR_NORM_EPS:
            continue
        supp_pts = support_positions[cand_i]
        supp_r = radii[list(supports[cand_i])]
        supp_anchor_clear = float(np.min(np.linalg.norm(supp_pts - a, axis=1) - supp_r))
        cand_imgs = np.unique(np.concatenate([imgs_mid_mat[row], imgs_anc_mat[row]]))
        cand_pos = tree_data[cand_imgs]
        cand_bases = cand_imgs % n_atoms
        # Exclude exact support image positions (not base index alone) so 1×1
        # periodic images of atom 0 are still checked as occluders.
        d2_to_supp = np.sum((cand_pos[:, None, :] - supp_pts[None, :, :]) ** 2, axis=-1)
        non_supp_mask = np.min(d2_to_supp, axis=1) > _GEOM_TOL_FINE
        if not np.any(non_supp_mask):
            continue
        obs_pos = cand_pos[non_supp_mask]
        obs_r = radii[cand_bases[non_supp_mask]]
        rel = obs_pos - a
        # 1. Overhead sightline occlusion.
        t = (rel @ seg) / seg_len_sq
        ahead = (t > _SIGHTLINE_AHEAD_T_MIN) & (t < 1.0)
        if np.any(ahead):
            t_a = t[ahead]
            closest = a + t_a[:, None] * seg[None, :]
            diff = obs_pos[ahead] - closest
            d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
            if bool(np.any(d2 < (obs_r[ahead] ** 2))):
                keep[cand_i] = False
                continue
        # 2. In-plane / at-surface intervening non-support atom closer than supports.
        along = rel @ n_hat
        at_surface = along >= _SIGHTLINE_AT_SURFACE_ALONG_MIN_ANGSTROM
        if np.any(at_surface):
            obs_d = np.sqrt(
                rel[at_surface, 0] ** 2
                + rel[at_surface, 1] ** 2
                + rel[at_surface, 2] ** 2
            )
            obs_clear = obs_d - obs_r[at_surface]
            if bool(
                np.any(
                    obs_clear < supp_anchor_clear - _SIGHTLINE_CLEARANCE_SLOP_ANGSTROM
                )
            ):
                keep[cand_i] = False
    return keep


def generate_rolling_probe_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    probe_radius: float = DEFAULT_SITE_PROBE_RADIUS,
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE,
    equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    n_jobs: int = DEFAULT_N_JOBS,
    framework_radii: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    side_policy: SidePolicy = "positive",
    source_hint: str = _SOURCE_HINT,
) -> SiteCandidateBatch:
    """Enumerate exact rolling-probe wall-near adsorption sites."""
    setup = build_wall_framework_setup(
        positions,
        cell,
        pbc,
        probe_radius=float(probe_radius),
        contact_tolerance=float(contact_tolerance),
        framework_radii=framework_radii,
        symbols=symbols,
        side_policy=side_policy,
    )
    if setup.n_atoms == 0:
        return setup.empty

    skin = setup.probe_radius
    atop_dirs, chord_scale, atop_adj = _cached_sphere_lattice(_ATOP_SPHERE_SAMPLES)

    chunks = parallel_map(
        lambda atom_i: _atom_contacts(
            atom_i,
            setup=setup,
            atop_dirs=atop_dirs,
            covering_chord_scale=chord_scale,
            atop_adj=atop_adj,
        ),
        range(setup.n_atoms),
        n_jobs=n_jobs,
        min_tasks=4,
    )
    contacts = [c for chunk in chunks for c in chunk]
    if not contacts:
        return setup.empty

    candidates = _contacts_to_candidates(
        contacts, setup, contact_tolerance=float(contact_tolerance)
    )
    if not candidates:
        return setup.empty

    probe_pos = np.asarray([c.position for c in candidates], dtype=float).reshape(-1, 3)
    cand_normals = np.asarray([c.normal for c in candidates], dtype=float).reshape(
        -1, 3
    )
    is_porous = _is_3d_pbc(setup.pbc)
    exp_step = _EXPOSURE_STEP_SKIN_FRACTION * skin
    exp_steps = _EXPOSURE_STEPS_POROUS if is_porous else _EXPOSURE_STEPS_OPEN
    keep = wall_exposure_mask(
        probe_pos,
        cand_normals,
        setup.tree,
        setup.framework_radii,
        setup.n_atoms,
        cell=setup.cell,
        pbc=setup.pbc,
        step=exp_step,
        n_steps=exp_steps,
        side_policy=setup.side_policy,
        positions=setup.positions,
    )
    candidates = [c for c, ok in zip(candidates, keep, strict=True) if ok]
    if not candidates:
        return setup.empty

    # Use outward openness only to break ties among candidates sharing a support
    # motif in _best_per_support_key; keep base c.score unmutated so downstream
    # coincident-anchor deduplication compares motifs on an even scale.
    support_keys = [
        _support_key(c.support_indices, c.support_image_shifts) for c in candidates
    ]
    support_counts = Counter(support_keys)
    rank_idx = [
        idx for idx, skey in enumerate(support_keys) if support_counts[skey] > 1
    ]
    rank_scores = [float(c.score) for c in candidates]
    if rank_idx:
        rank_pos = np.asarray(
            [candidates[i].position for i in rank_idx], dtype=float
        ).reshape(-1, 3)
        rank_norms = np.asarray(
            [candidates[i].normal for i in rank_idx], dtype=float
        ).reshape(-1, 3)
        open_step = max(0.5 * skin, _OPENNESS_STEP_MIN_ANGSTROM)
        ray_pts = wrap_if_periodic(
            (
                rank_pos[:, None, :]
                + np.array([1.0, 2.0, 3.0], dtype=float)[None, :, None]
                * open_step
                * rank_norms[:, None, :]
            ).reshape(-1, 3),
            setup.cell,
            setup.pbc,
        )
        openness = np.mean(
            batch_clearances(
                ray_pts,
                setup.tree,
                setup.framework_radii,
                setup.n_atoms,
            ).reshape(len(rank_idx), 3),
            axis=1,
        )
        for local_i, cand_i in enumerate(rank_idx):
            rank_scores[cand_i] += _OPENNESS_SCORE_WEIGHT * float(openness[local_i])

    unique_contacts = _best_per_support_key(candidates, rank_scores=rank_scores)

    raw_anchors: list[np.ndarray] = []
    raw_probes: list[np.ndarray] = []
    raw_supp_pos: list[np.ndarray] = []
    for c in unique_contacts:
        assert c.support_positions is not None and c.probe_position is not None
        supp_pos = c.support_positions
        probe_local = np.asarray(c.probe_position, dtype=float)
        if len(supp_pos) == 1:
            anchor_unwrapped = supp_pos[0].copy()
        elif len(supp_pos) == 2:
            anchor_unwrapped = 0.5 * (supp_pos[0] + supp_pos[1])
        else:
            anchor_unwrapped = project_anchor_to_support_plane(
                probe_local, c.normal, supp_pos
            )
            centroid = np.mean(supp_pos, axis=0)
            if (
                float(np.linalg.norm(anchor_unwrapped - centroid)) < _GEOM_TOL_FINE
                and float(np.max(np.abs((supp_pos - centroid) @ c.normal)))
                < _GEOM_TOL_FINE
            ):
                anchor_unwrapped = centroid
        raw_anchors.append(anchor_unwrapped)
        raw_probes.append(probe_local.copy())
        raw_supp_pos.append(supp_pos)

    anchors_arr = np.asarray(raw_anchors, dtype=float).reshape(-1, 3)
    wrapped_anchors = wrap_if_periodic(anchors_arr, setup.cell, setup.pbc)
    wrap_deltas = wrapped_anchors - anchors_arr
    wrapped_probes = np.asarray(raw_probes, dtype=float).reshape(-1, 3) + wrap_deltas
    wrapped_supp_pos = [
        supp + wrap_deltas[idx] for idx, supp in enumerate(raw_supp_pos)
    ]
    projected = [
        replace(
            c,
            position=wrapped_anchors[idx].copy(),
            probe_position=wrapped_probes[idx].copy(),
        )
        for idx, c in enumerate(unique_contacts)
    ]

    # Drop multi-atom sites occluded at or above their anchor (in wrapped primary frame).
    if projected:
        clear_sight = _sightline_clear_mask(
            wrapped_anchors,
            wrapped_probes,
            np.asarray([c.normal for c in projected], dtype=float),
            [c.support_indices for c in projected],
            wrapped_supp_pos,
            setup,
        )
        projected = [c for c, ok in zip(projected, clear_sight, strict=True) if ok]
        wrapped_supp_pos = [
            s for s, ok in zip(wrapped_supp_pos, clear_sight, strict=True) if ok
        ]

    # Thin only numerically coincident anchors inside the plugin; full
    # chemistry-aware clustering at equivalence_tolerance runs in site_enumeration.
    coincident_tol = min(
        float(_VORONOI_DEDUP_TOLERANCE),
        float(equivalence_tolerance) if float(equivalence_tolerance) > 0.0 else 0.0,
    )
    if len(projected) > 1 and coincident_tol > 0.0:
        proj_verts = np.asarray([c.position for c in projected], dtype=float)
        proj_norms = np.asarray([c.normal for c in projected], dtype=float)
        order = sorted(range(len(projected)), key=lambda i: -float(projected[i].score))
        ordered = [projected[i] for i in order]
        ordered_supp = [wrapped_supp_pos[i] for i in order]
        keep_dedup = deduplicate_points_hemisphere_aware(
            proj_verts[order],
            coincident_tol,
            cell=setup.cell,
            pbc=setup.pbc,
            normals=proj_norms[order],
            group_keys=[tuple(sorted(c.support_indices)) for c in ordered],
        )
        projected = [c for c, ok in zip(ordered, keep_dedup, strict=True) if ok]
        wrapped_supp_pos = [
            s for s, ok in zip(ordered_supp, keep_dedup, strict=True) if ok
        ]

    if not projected:
        return setup.empty
    return SiteCandidateBatch(
        vertices=np.asarray([c.position for c in projected], dtype=float),
        source_hints=[source_hint] * len(projected),
        atom_indices=[c.support_indices for c in projected],
        normals=np.asarray([c.normal for c in projected], dtype=float),
        clearances=np.asarray([c.clearance for c in projected], dtype=float),
        accessibility_tree=setup.tree,
        accessibility_tree_margin=setup.tree_margin,
        support_positions=wrapped_supp_pos,
    )
