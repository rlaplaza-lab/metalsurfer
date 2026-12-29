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
from dataclasses import dataclass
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
    _EXPOSURE_STEP_SKIN_FRACTION,
    _EXPOSURE_STEPS_OPEN,
    _GEOM_TOL_FINE,
    _GEOM_TOL_H2,
    _GEOM_TOL_TIGHT,
    _GEOM_TOL_TINY,
    _NEWTON_ARMIJO_EPS,
    _NEWTON_DET_EPS,
    _NEWTON_GRAD_TOL,
    _PERIODIC_IMAGE_MARGIN_PAD_ANG,
    _ROLLING_PROBE_CLASH_TOL,
    _SITE_COORD_SHELL_BASE_K,
    _SITE_DEDUP_TOLERANCE_ANG,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _VECTOR_NORM_EPS,
)
from ._parallel import DEFAULT_N_JOBS, parallel_map
from .geometry import _normalize_rows, framework_radii_from_symbols, unit_normal
from .site_coords import (
    SidePolicy,
    _as_pts64,
    _is_3d_pbc,
    _periodic_axis_count,
    _reduced_basis_tree_for_cell,
    _reduced_cell_for_pbc,
    _require_side_policy,
    _slab_cell_for_2d_pbc,
    _slab_side_policy_mask,
    anchor_wall_vertex,
    batch_clearances,
    clearance_monotonic_mask,
    deduplicate_points_hemisphere_aware,
    k_for_radii,
    periodic_accessibility_tree_with_shifts,
    wrap_anchors_with_supports,
    wrap_if_periodic,
)
from .site_types import SiteCandidateBatch, empty_candidate_batch

_SOURCE_HINT = "rolling_probe"

# Default sampling resolution for order-1 (atop) spherical caps. High enough to
# resolve narrow pores/crevices and linear M-O-M equatorial bands (~20 deg)
# while exact cap centers eliminate discretization jitter on symmetric lattices.
_ATOP_SPHERE_SAMPLES: int = 256
_ATOP_CAP_ADJ_CHORD_SCALE: float = 1.6
_EXPOSURE_STEPS_POROUS: int = 2
_NONPLANAR_POCKET_EIG_RATIO: float = 0.5
_DUAL_FACE_CAP_POLE_DOT: float = 0.5
_DUAL_FACE_CAP_CENTROID_DOT_MAX: float = 0.1
_OPENNESS_RAY_STEPS: tuple[float, ...] = (1.0, 2.0, 3.0)
_OPENNESS_STEP_SKIN_FRACTION: float = 0.5
_OPENNESS_STEP_MIN_ANGSTROM: float = 0.35
_OPENNESS_SCORE_WEIGHT: float = 1e-2
_NEWTON_MAX_ITERS: int = 16
_NEWTON_BACKTRACK_MAX_ITERS: int = 12
_NEWTON_FALLBACK_STEP_SCALE: float = 0.1
_NEWTON_MAX_TANGENT_STEP: float = 0.5
_CANDIDATE_CLEARANCE_SLOP_ANGSTROM: float = 1e-3
_CANDIDATE_SPREAD_SCORE_WEIGHT: float = 0.5
_CANDIDATE_DEDUP_POS_DECIMALS: int = 3
_CANDIDATE_DEDUP_NORM_DECIMALS: int = 2
_COPLANAR_RING_TOL_ANGSTROM: float = 1e-3
_SIGHTLINE_AHEAD_T_MIN: float = 0.05
_SIGHTLINE_AT_SURFACE_ALONG_MIN_ANGSTROM: float = -0.15
_SIGHTLINE_CLEARANCE_SLOP_ANGSTROM: float = 1e-3
_TREE_MARGIN_EXTRA_PAD_ANGSTROM: float = 0.5
_ROLLING_PROBE_PARALLEL_MIN_ATOMS: int = 4


@dataclass(frozen=True)
class CandidateSite:
    """Internal wall-contact candidate before shared Site construction."""

    position: np.ndarray
    clearance: float
    support_indices: tuple[int, ...]
    support_image_shifts: tuple[tuple[int, int, int], ...]
    normal: np.ndarray
    score: float
    probe_position: np.ndarray
    support_positions: np.ndarray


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
    original_cell: np.ndarray | None = None
    return_tree: KDTree | None = None
    slab_n: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Populate ``max_framework_radius`` and cached 2D ``slab_n``."""
        if self.max_framework_radius < 0.0:
            max_r = float(np.max(self.framework_radii)) if self.n_atoms else 0.0
            object.__setattr__(self, "max_framework_radius", max_r)
        if (
            self.slab_n is None
            and _periodic_axis_count(self.pbc) == 2
            and cell_has_volume(self.cell)
        ):
            object.__setattr__(
                self,
                "slab_n",
                slab_normal(_slab_cell_for_2d_pbc(self.cell, self.pbc)),
            )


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
    eff_cell, cell_changed = _reduced_cell_for_pbc(cell_arr, pbc_arr)
    work_cell = eff_cell if cell_changed else cell_arr
    pos = wrap_if_periodic(pos, work_cell, pbc_arr)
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
    open_reach = float(_OPENNESS_RAY_STEPS[-1]) * max(
        _OPENNESS_STEP_SKIN_FRACTION * r_probe, _OPENNESS_STEP_MIN_ANGSTROM
    )
    tree_dist = (
        max(
            2.0 * max_r + 3.0 * r_probe,
            max_r + 2.0 * r_probe + tol,
            max_r + r_probe + open_reach + tol,
        )
        + _TREE_MARGIN_EXTRA_PAD_ANGSTROM
    )
    tree, tree_image_shifts = periodic_accessibility_tree_with_shifts(
        pos, work_cell, pbc_arr, tree_dist
    )
    tree_margin = tree_dist + _PERIODIC_IMAGE_MARGIN_PAD_ANG
    ret_tree = (
        _reduced_basis_tree_for_cell(
            pos, work_cell, cell_arr, pbc_arr, float(tree_margin)
        )
        if cell_changed and n_atoms > 0
        else None
    )
    return WallFrameworkSetup(
        positions=pos,
        cell=work_cell,
        pbc=pbc_arr,
        side_policy=side_policy,
        n_atoms=n_atoms,
        framework_radii=radii,
        probe_radius=r_probe,
        tree=tree,
        tree_margin=float(tree_margin),
        tree_image_shifts=tree_image_shifts,
        empty=empty_candidate_batch(
            accessibility_tree=ret_tree if ret_tree is not None else tree,
            accessibility_tree_margin=float(tree_margin),
        ),
        max_framework_radius=max_r,
        original_cell=cell_arr if cell_changed else None,
        return_tree=ret_tree,
    )


def _surface_normal_and_collinear_axis(
    probe_pos: np.ndarray,
    support_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(outward_unit_normal, collinear_axis_or_None)`` in one eigen-pass."""
    supp = np.asarray(support_positions, dtype=float).reshape(-1, 3)
    n = len(supp)
    if n == 0:
        return np.array([0.0, 0.0, 1.0], dtype=float), None
    probe = np.asarray(probe_pos, dtype=float).reshape(3)
    if n == 1:
        return unit_normal(probe - supp[0], eps=_VECTOR_NORM_EPS), None
    centroid = np.mean(supp, axis=0)
    outward = probe - centroid
    if n == 2:
        axis = unit_normal(supp[1] - supp[0], fallback=None, eps=_VECTOR_NORM_EPS)
    else:
        centered = supp - centroid
        eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
        if float(eigvals[1]) <= max(_GEOM_TOL_H2, _GEOM_TOL_FINE * float(eigvals[2])):
            axis = np.asarray(eigvecs[:, 2], dtype=float)
        else:
            # Non-planar 3D support pockets (e.g. tetrahedral MOF nooks) have no unique
            # support plane; fall back to the SO(3)-equivariant outward vector.
            if n >= 4 and float(eigvals[0]) > _NONPLANAR_POCKET_EIG_RATIO * float(
                eigvals[1]
            ):
                return unit_normal(outward, eps=_VECTOR_NORM_EPS), None
            normal = np.asarray(eigvecs[:, 0], dtype=float)
            if float(np.dot(normal, outward)) < 0.0:
                normal = -normal
            return unit_normal(normal, eps=_VECTOR_NORM_EPS), None
    if float(np.linalg.norm(axis)) > _VECTOR_NORM_EPS:
        perp = outward - float(np.dot(outward, axis)) * axis
        hat = unit_normal(perp, fallback=None, eps=_VECTOR_NORM_EPS)
        if float(np.linalg.norm(hat)) >= _VECTOR_NORM_EPS:
            return hat, None
        t1, _ = _fast_tangent_basis(float(axis[0]), float(axis[1]), float(axis[2]))
        return t1, axis
    return unit_normal(outward, eps=_VECTOR_NORM_EPS), None


def _repulsion_or_minor_plane_dirs(
    w_o: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    a_o: np.ndarray | None = None,
    b_o: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Return 0, 1, or 2 unit ``(cx, cy)`` directions in the ``(u, v)`` plane.

    Uses inverse-cube neighbor repulsion when asymmetric, or the ``1/d^4``-weighted
    2x2 covariance minor eigenvector (as opposing ``±`` directions) when neighbors
    are balanced in-plane (e.g. 2D sheets/flakes).
    """
    d_o = np.linalg.norm(w_o, axis=1)
    valid = d_o > _GEOM_TOL_TINY
    if not np.any(valid):
        return []
    w_v, d_v = w_o[valid], d_o[valid]
    rep = -np.sum(w_v / (d_v * d_v * d_v)[:, None], axis=0)
    rep_scale = float(np.sum(1.0 / (d_v * d_v)))
    rx, ry = float(np.dot(rep, u)), float(np.dot(rep, v))
    r_len = math.hypot(rx, ry)
    if r_len > _BRIDGE_REPULSION_BALANCE_FRAC * max(rep_scale, _DISTANCE_ZERO_EPS):
        return [(rx / r_len, ry / r_len)]
    a_v = w_v @ u if a_o is None else a_o[valid]
    b_v = w_v @ v if b_o is None else b_o[valid]
    wt = 1.0 / np.maximum(d_v**4, _DISTANCE_ZERO_EPS)
    c_uu = float(np.sum(wt * a_v * a_v))
    c_uv = float(np.sum(wt * a_v * b_v))
    c_vv = float(np.sum(wt * b_v * b_v))
    tr = c_uu + c_vv
    disc = math.hypot(c_uu - c_vv, 2.0 * c_uv)
    if tr > _DISTANCE_ZERO_EPS and disc > _GEOM_TOL_FINE * tr:
        lam_min = 0.5 * (tr - disc)
        vx, vy = c_uv, lam_min - c_uu
        if math.hypot(vx, vy) < _DISTANCE_ZERO_EPS:
            vx, vy = lam_min - c_vv, c_uv
        v_len = math.hypot(vx, vy)
        if v_len > _DISTANCE_ZERO_EPS:
            ux, uy = vx / v_len, vy / v_len
            return [(ux, uy), (-ux, -uy)]
    return []


def _resolve_collinear_normals(
    vert: np.ndarray,
    supp_pos: np.ndarray,
    s0: tuple[int, int, int],
    axis: np.ndarray,
    setup: WallFrameworkSetup,
    tree_data: np.ndarray,
) -> list[np.ndarray]:
    """Resolve outward unit normal(s) perpendicular to a collinear support *axis*."""
    if setup.slab_n is not None:
        n_slab = setup.slab_n
        n_perp = n_slab - float(np.dot(n_slab, axis)) * axis
        n_norm = float(np.linalg.norm(n_perp))
        if n_norm > _VECTOR_NORM_EPS:
            n_hat = n_perp / n_norm
            return [n_hat, -n_hat]

    u, v = _fast_tangent_basis(float(axis[0]), float(axis[1]), float(axis[2]))
    if len(tree_data) > len(supp_pos):
        supp_primary = (
            supp_pos + np.asarray(s0, dtype=float) @ setup.cell
            if s0 != (0, 0, 0)
            else supp_pos
        )
        k_nbr = min(
            len(tree_data),
            max(_SITE_COORD_SHELL_BASE_K * 2, len(supp_pos) + _SITE_COORD_SHELL_BASE_K),
        )
        _, nbr_imgs = setup.tree.query(_as_pts64(vert), k=k_nbr)
        nbr_pts = tree_data[np.asarray(nbr_imgs, dtype=int).ravel()]
        d2_supp = np.sum((nbr_pts[:, None, :] - supp_primary[None, :, :]) ** 2, axis=-1)
        non_supp = np.min(d2_supp, axis=1) > _GEOM_TOL_FINE
        if np.any(non_supp):
            dirs_2d = _repulsion_or_minor_plane_dirs(nbr_pts[non_supp] - vert, u, v)
            if dirs_2d:
                out_dirs: list[np.ndarray] = []
                for cx, cy in dirs_2d:
                    n_hat = cx * u + cy * v
                    out_dirs.append(n_hat / float(np.linalg.norm(n_hat)))
                return out_dirs
    return [u]


def _side_policy_mask(
    normals: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Apply face policy from validated atoms PBC (2D slab only; 0D/3D unfiltered)."""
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
    keep = _side_policy_mask(
        normals,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        positions=positions,
    )
    surviving = np.flatnonzero(keep)
    if len(surviving) == 0:
        return keep
    n_steps_i = max(1, int(n_steps))
    steps = np.arange(0, n_steps_i + 1, dtype=float)
    pos_arr = np.asarray(probe_positions, dtype=float)[surviving]
    norm_arr = np.asarray(normals, dtype=float)[surviving]
    pts = wrap_if_periodic(
        (
            pos_arr[:, None, :]
            + steps[None, :, None] * float(step) * norm_arr[:, None, :]
        ).reshape(-1, 3),
        cell,
        pbc,
    )
    clear = batch_clearances(pts, tree, framework_radii, n_atoms).reshape(
        len(surviving), n_steps_i + 1
    )
    keep[surviving] = clearance_monotonic_mask(clear)
    return keep


def _support_key(
    indices: tuple[int, ...],
    shifts: tuple[tuple[int, int, int], ...],
) -> frozenset[tuple[int, tuple[int, int, int]]]:
    return frozenset(zip(indices, shifts, strict=True))


def _select_best_per_support(
    candidates: list[CandidateSite],
    setup: WallFrameworkSetup,
) -> list[CandidateSite]:
    """Break ties with outward openness and keep highest-score candidate per pocket."""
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
        open_step = max(
            _OPENNESS_STEP_SKIN_FRACTION * setup.probe_radius,
            _OPENNESS_STEP_MIN_ANGSTROM,
        )
        ray_steps = np.asarray(_OPENNESS_RAY_STEPS, dtype=float)
        ray_pts = wrap_if_periodic(
            (
                rank_pos[:, None, :]
                + ray_steps[None, :, None] * open_step * rank_norms[:, None, :]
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
            ).reshape(len(rank_idx), len(_OPENNESS_RAY_STEPS)),
            axis=1,
        )
        for local_i, cand_i in enumerate(rank_idx):
            rank_scores[cand_i] += _OPENNESS_SCORE_WEIGHT * float(openness[local_i])

    groups: dict[
        frozenset[tuple[int, tuple[int, int, int]]], list[tuple[CandidateSite, float]]
    ] = {}
    for skey, cand, r_score in zip(support_keys, candidates, rank_scores, strict=True):
        groups.setdefault(skey, []).append((cand, r_score))

    picked_all: list[CandidateSite] = []
    for group in groups.values():
        group_sorted = [c for c, _ in sorted(group, key=lambda item: -item[1])]
        # Atop caps come from S^2 sampling; require >= 90° separation so
        # narrow single-face crevices never split into rotation-dependent twins
        # while still keeping opposite 2D sheet / nanotube / MOF faces.
        dot_limit = (
            0.0
            if len(group_sorted[0].support_indices) == 1
            else _DISTINCT_NORMAL_DOT_MAX
        )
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


@lru_cache(maxsize=4)
def _cached_sphere_lattice(
    n: int,
) -> tuple[np.ndarray, float, tuple[tuple[int, ...], ...]]:
    """Precompute Fibonacci directions, covering chord, and cap adjacency graph."""
    dirs = _fibonacci_sphere(n)
    dirs.flags.writeable = False
    if len(dirs) <= 1:
        return dirs, 2.0, ((),) if len(dirs) == 1 else ()
    dots = dirs @ dirs.T
    np.fill_diagonal(dots, -2.0)
    min_nn_cos = float(np.min(np.max(dots, axis=1)))
    chord = float(np.sqrt(max(0.0, 2.0 * (1.0 - min_nn_cos))))
    adj_chord = _ATOP_CAP_ADJ_CHORD_SCALE * chord
    adj_cos = 1.0 - 0.5 * min(adj_chord * adj_chord, 4.0)
    adj = tuple(
        tuple(int(j) for j in np.flatnonzero(dots[i] >= adj_cos))
        for i in range(len(dirs))
    )
    return dirs, chord, adj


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
            nxt_nodes = [
                nxt for nxt in adj[cur] if nxt in free_set and nxt not in visited
            ]
            visited.update(nxt_nodes)
            queue.extend(nxt_nodes)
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


def _sphere_pair_circle(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
) -> tuple[float, float, float, float, float, float, float, float] | None:
    """Return ``(mx, my, mz, h, a, exx, exy, exz)`` for two intersecting spheres."""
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
    h2_tol = max(_GEOM_TOL_H2, 4.0 * max(1.0, r1 + r2) * _GEOM_TOL_TINY)
    if h2 < -h2_tol:
        return None
    h = math.sqrt(h2) if h2 > 0.0 else 0.0
    inv_d = 1.0 / d
    exx, exy, exz = dx * inv_d, dy * inv_d, dz * inv_d
    return p1x + a * exx, p1y + a * exy, p1z + a * exz, h, a, exx, exy, exz


def _three_sphere_intersections(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
    c3: np.ndarray,
    r3: float,
) -> list[np.ndarray]:
    """Return 0–2 points at distance *ri* from centre *ci* (Apollonius)."""
    circle = _sphere_pair_circle(c1, r1, c2, r2)
    if circle is None:
        return []
    mx, my, mz, h, a, exx, exy, exz = circle
    d13x = float(c3[0]) - float(c1[0])
    d13y = float(c3[1]) - float(c1[1])
    d13z = float(c3[2]) - float(c1[2])
    x3 = d13x * exx + d13y * exy + d13z * exz
    eyrx = d13x - x3 * exx
    eyry = d13y - x3 * exy
    eyrz = d13z - x3 * exz
    ey2 = eyrx * eyrx + eyry * eyry + eyrz * eyrz
    if ey2 < _VECTOR_NORM_EPS * _VECTOR_NORM_EPS:
        dist3 = math.sqrt(
            (mx - float(c3[0])) ** 2
            + (my - float(c3[1])) ** 2
            + (mz - float(c3[2])) ** 2
        )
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
    circle = _sphere_pair_circle(c1, r1, c2, r2)
    if circle is None:
        return None
    mx, my, mz, h, _, exx, exy, exz = circle
    u, v = _fast_tangent_basis(exx, exy, exz)
    return np.array([mx, my, mz], dtype=float), h, u, v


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
    """Find analytic center of an open spherical cap on S^2 via damped 2x2 Newton."""
    u = np.asarray(u_init, dtype=float)
    nrm = math.sqrt(float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]))
    if nrm < _VECTOR_NORM_EPS or len(v_nbr) == 0:
        return u
    u = u / nrm
    s = c_nbr - v_nbr @ u
    if float(np.min(s)) <= _DISTANCE_ZERO_EPS:
        return u
    phi = float(np.sum(np.log(s)))
    for _ in range(_NEWTON_MAX_ITERS):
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
            step_vec = (_NEWTON_FALLBACK_STEP_SCALE / max(gt_norm, 1.0)) * gt
        else:
            dt1 = (h22 * g1 - h12 * g2) / det
            dt2 = (h11 * g2 - h12 * g1) / det
            dt_len = math.hypot(dt1, dt2)
            if dt_len > _NEWTON_MAX_TANGENT_STEP:
                scale = _NEWTON_MAX_TANGENT_STEP / dt_len
                dt1 *= scale
                dt2 *= scale
            step_vec = dt1 * e1 + dt2 * e2
        alpha = 1.0
        accepted = False
        for _bt in range(_NEWTON_BACKTRACK_MAX_ITERS):
            u_try = u + alpha * step_vec
            un = math.sqrt(float(u_try[0] ** 2 + u_try[1] ** 2 + u_try[2] ** 2))
            alpha *= 0.5
            if un <= _VECTOR_NORM_EPS:
                continue
            u_try = u_try / un
            s_try = c_nbr - v_nbr @ u_try
            if float(np.min(s_try)) <= _DISTANCE_ZERO_EPS:
                continue
            phi_try = float(np.sum(np.log(s_try)))
            if phi_try >= phi - _NEWTON_ARMIJO_EPS:
                u, s, phi, accepted = u_try, s_try, phi_try, True
                break
        if not accepted:
            break
    return u


def _unblocked_bridge_angles(
    w: np.ndarray,
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    ignore_idx: int,
    *,
    slab_n: np.ndarray | None = None,
) -> list[float]:
    """SO(3)-invariant angle(s) on an unblocked 360° two-sphere circle."""
    two_pi = 2.0 * math.pi

    def _fallback_angles() -> list[float]:
        if slab_n is not None:
            sx, sy = float(np.dot(slab_n, u)), float(np.dot(slab_n, v))
            if math.hypot(sx, sy) > _VECTOR_NORM_EPS:
                th = math.atan2(sy, sx) % two_pi
                return [th, (th + math.pi) % two_pi]
        return [0.0]

    if len(w) <= 1:
        return _fallback_angles()
    other = np.arange(len(w)) != ignore_idx
    if not np.any(other):
        return _fallback_angles()
    dirs_2d = _repulsion_or_minor_plane_dirs(
        w[other], u, v, a_o=a_arr[other], b_o=b_arr[other]
    )
    if dirs_2d:
        return [math.atan2(cy, cx) % two_pi for cx, cy in dirs_2d]
    return _fallback_angles()


def _exact_bridge_arc_midpoints(
    mid: np.ndarray,
    h: float,
    u: np.ndarray,
    v: np.ndarray,
    nbr_pos: np.ndarray,
    nbr_r: np.ndarray,
    ignore_idx: int,
    *,
    slab_n: np.ndarray | None = None,
) -> list[float]:
    """Return closed-form midpoints of all clash-free open arcs on the 2-sphere circle."""
    two_pi = 2.0 * math.pi
    w = nbr_pos - mid
    a_arr = w @ u
    b_arr = w @ v
    w2 = w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1] + w[:, 2] * w[:, 2]
    c_arr = (w2 + h * h - nbr_r * nbr_r) / (2.0 * h)
    blocked: list[tuple[float, float]] = []
    for m in range(len(nbr_pos)):
        if m == ignore_idx:
            continue
        am, bm, cm = float(a_arr[m]), float(b_arr[m]), float(c_arr[m])
        amp = math.hypot(am, bm)
        if amp <= _DISTANCE_ZERO_EPS:
            if cm < 0.0:
                return []
            continue
        if cm <= -amp:
            return []
        if cm >= amp:
            continue
        delta = math.acos(max(-1.0, min(1.0, cm / amp)))
        phi = math.atan2(bm, am)
        lo, hi = (phi - delta) % two_pi, (phi + delta) % two_pi
        if lo < hi:
            blocked.append((lo, hi))
        else:
            blocked.extend(((lo, two_pi), (0.0, hi)))

    if not blocked:
        return _unblocked_bridge_angles(
            w, a_arr, b_arr, u, v, ignore_idx, slab_n=slab_n
        )

    blocked.sort()
    merged: list[list[float]] = [[blocked[0][0], blocked[0][1]]]
    for lo, hi in blocked[1:]:
        if lo <= merged[-1][1] + _DISTANCE_ZERO_EPS:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    midpoints = [
        0.5 * (merged[k][1] + merged[k + 1][0])
        for k in range(len(merged) - 1)
        if merged[k + 1][0] - merged[k][1] > _GEOM_TOL_FINE
    ]
    wrap_start = merged[-1][1]
    wrap_end = merged[0][0] + two_pi
    if wrap_end - wrap_start > _GEOM_TOL_FINE:
        midpoints.append((0.5 * (wrap_start + wrap_end)) % two_pi)
    return midpoints


@dataclass(frozen=True)
class _AtomNeighborhood:
    """Local overlapping sphere neighborhood around a single seed atom."""

    pos_i: np.ndarray
    r_i: float
    self_img: int
    nbr_pos: np.ndarray
    nbr_r: np.ndarray
    nbr_r_tol: np.ndarray
    nbr_r_tol_sq: np.ndarray
    nbr_img: list[int]


def _unblocked_atop_contacts(
    pos_i: np.ndarray,
    r_i: float,
    self_img: int,
    setup: WallFrameworkSetup,
    tree_data: np.ndarray,
    local_nbr_pos: np.ndarray | None = None,
) -> list[_Contact]:
    """Deterministic atop contact(s) for an atom with no blocking neighbors."""
    if setup.slab_n is not None:
        n_slab = setup.slab_n
        return [
            _Contact(position=pos_i + r_i * n_slab, support_images=(self_img,)),
            _Contact(position=pos_i - r_i * n_slab, support_images=(self_img,)),
        ]
    u_away = np.array([0.0, 0.0, 1.0], dtype=float)
    if len(tree_data) > 1:
        if local_nbr_pos is not None and len(local_nbr_pos) > 0:
            cand_vecs = local_nbr_pos - pos_i
        else:
            k_nn = min(len(tree_data), _SITE_COORD_SHELL_BASE_K)
            _, nn_imgs = setup.tree.query(_as_pts64(pos_i), k=k_nn)
            cand_vecs = tree_data[np.asarray(nn_imgs, dtype=int).ravel()] - pos_i
        cand_d = np.linalg.norm(cand_vecs, axis=1)
        non_self = cand_d > _GEOM_TOL_FINE
        if np.any(non_self):
            nz_vecs, nz_d = cand_vecs[non_self], cand_d[non_self]
            nearest_mask = nz_d <= float(np.min(nz_d)) + _GEOM_TOL_FINE
            mean_nbr = np.mean(nz_vecs[nearest_mask] / nz_d[nearest_mask, None], axis=0)
            u_away = unit_normal(-mean_nbr, fallback=None, eps=_GEOM_TOL_FINE)
            if float(np.linalg.norm(u_away)) <= _GEOM_TOL_FINE:
                first_dir = nz_vecs[nearest_mask][0]
                u_away, _ = _fast_tangent_basis(
                    float(first_dir[0]), float(first_dir[1]), float(first_dir[2])
                )
    return [_Contact(position=pos_i + r_i * u_away, support_images=(self_img,))]


def _order1_atop_contacts(
    nb: _AtomNeighborhood,
    setup: WallFrameworkSetup,
    tree_data: np.ndarray,
    atop_dirs: np.ndarray,
    covering_chord_scale: float,
    atop_adj: tuple[tuple[int, ...], ...],
) -> list[_Contact] | None:
    """Order-1 atop contacts for *nb*; returns ``None`` if atom is fully buried."""
    pos_i, r_i = nb.pos_i, nb.r_i
    vec_nbr = nb.nbr_pos - pos_i
    d_nbr_sq = np.einsum("ij,ij->i", vec_nbr, vec_nbr)
    d_atop = np.sqrt(
        np.maximum(
            0.0,
            (r_i * r_i + d_nbr_sq)[None, :] - (2.0 * r_i) * (atop_dirs @ vec_nbr.T),
        )
    )
    max_pen = np.max(nb.nbr_r_tol[None, :] - d_atop, axis=1)
    if float(np.min(max_pen)) > r_i * float(covering_chord_scale):
        return None
    free_atop = np.flatnonzero(max_pen <= 0.0)
    if len(free_atop) == len(atop_dirs):
        return _unblocked_atop_contacts(
            pos_i, r_i, nb.self_img, setup, tree_data, nb.nbr_pos
        )
    if len(free_atop) == 0:
        return []

    d_nbr = np.sqrt(d_nbr_sq)
    valid_n = d_nbr > _VECTOR_NORM_EPS
    v_all = np.zeros_like(vec_nbr)
    v_all[valid_n] = vec_nbr[valid_n] / d_nbr[valid_n, None]

    def _blocking_cones(r_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c_all = np.where(
            valid_n,
            (r_i * r_i + d_nbr_sq - r_vec * r_vec)
            / np.maximum(2.0 * r_i * d_nbr, _VECTOR_NORM_EPS),
            2.0,
        )
        clip = valid_n & (c_all > -1.0) & (c_all < 1.0)
        return v_all[clip], c_all[clip]

    slab_n = setup.slab_n
    v_exact, c_exact = _blocking_cones(nb.nbr_r)
    v_tol: np.ndarray | None = None
    c_tol: np.ndarray | None = None
    contacts: list[_Contact] = []
    for cap in _connected_sphere_caps(free_atop, atop_adj):
        centroid = np.mean(atop_dirs[cap], axis=0)
        c_nrm = math.sqrt(float(centroid[0] ** 2 + centroid[1] ** 2 + centroid[2] ** 2))
        if slab_n is not None:
            cap_dots = atop_dirs[cap] @ slab_n
            if (
                float(np.max(cap_dots)) > _DUAL_FACE_CAP_POLE_DOT
                and float(np.min(cap_dots)) < -_DUAL_FACE_CAP_POLE_DOT
                and abs(float(np.dot(centroid, slab_n)))
                <= _DUAL_FACE_CAP_CENTROID_DOT_MAX
                and _point_clash_free_local(
                    pos_i + r_i * slab_n, nb.nbr_pos, nb.nbr_r_tol_sq
                )
                and _point_clash_free_local(
                    pos_i - r_i * slab_n, nb.nbr_pos, nb.nbr_r_tol_sq
                )
            ):
                contacts.append(
                    _Contact(
                        position=pos_i + r_i * slab_n, support_images=(nb.self_img,)
                    )
                )
                contacts.append(
                    _Contact(
                        position=pos_i - r_i * slab_n, support_images=(nb.self_img,)
                    )
                )
                continue
        seed_u: np.ndarray | None = None
        if c_nrm > _VECTOR_NORM_EPS:
            u_cand = centroid / c_nrm
            if _point_clash_free_local(
                pos_i + r_i * u_cand, nb.nbr_pos, nb.nbr_r_tol_sq
            ):
                seed_u = u_cand
        if seed_u is None:
            seed_u = atop_dirs[cap[int(np.argmin(max_pen[cap]))]].copy()

        u_opt = seed_u
        if (
            len(v_exact) > 0
            and float(np.min(c_exact - v_exact @ seed_u)) > _GEOM_TOL_TINY
        ):
            u_opt = _refine_atop_cap_direction(seed_u, v_exact, c_exact)
        else:
            if v_tol is None:
                v_tol, c_tol = _blocking_cones(nb.nbr_r_tol)
            if (
                c_tol is not None
                and len(v_tol) > 0
                and float(np.min(c_tol - v_tol @ seed_u)) > _GEOM_TOL_TINY
            ):
                u_opt = _refine_atop_cap_direction(seed_u, v_tol, c_tol)
        chosen = pos_i + r_i * u_opt
        if not _point_clash_free_local(chosen, nb.nbr_pos, nb.nbr_r_tol_sq):
            chosen = pos_i + r_i * seed_u
        contacts.append(_Contact(position=chosen, support_images=(nb.self_img,)))
    return contacts


def _order3_hollow_contacts(nb: _AtomNeighborhood, canon: list[int]) -> list[_Contact]:
    """Order-3+ hollow contacts from analytical three-sphere intersections."""
    if len(canon) < 2:
        return []
    canon_pos, canon_r = nb.nbr_pos[canon], nb.nbr_r[canon]
    diff_cc = canon_pos[:, None, :] - canon_pos[None, :, :]
    d2_cc = diff_cc[:, :, 0] ** 2 + diff_cc[:, :, 1] ** 2 + diff_cc[:, :, 2] ** 2
    rsum_cc = canon_r[:, None] + canon_r[None, :] + _GEOM_TOL_FINE
    a_arr, b_arr = np.nonzero(np.triu(d2_cc <= rsum_cc * rsum_cc, k=1))
    contacts: list[_Contact] = []
    for a, b in zip(a_arr.tolist(), b_arr.tolist(), strict=True):
        idx_j, idx_k = canon[a], canon[b]
        for sol in _three_sphere_intersections(
            nb.pos_i,
            nb.r_i,
            canon_pos[a],
            float(canon_r[a]),
            canon_pos[b],
            float(canon_r[b]),
        ):
            if _point_clash_free_local(
                sol, nb.nbr_pos, nb.nbr_r_tol_sq, ignore_local=(idx_j, idx_k)
            ):
                contacts.append(
                    _Contact(
                        sol.copy(),
                        (nb.self_img, nb.nbr_img[idx_j], nb.nbr_img[idx_k]),
                    )
                )
    return contacts


def _atom_contacts(
    atom_i: int,
    setup: WallFrameworkSetup,
    atop_dirs: np.ndarray,
    covering_chord_scale: float,
    atop_adj: tuple[tuple[int, ...], ...],
) -> list[_Contact]:
    """Collect exact clash-free 1/2/3-sphere contacts seeded from *atom_i*."""
    radii, skin, n_atoms = setup.framework_radii, setup.probe_radius, setup.n_atoms
    tree_data = np.asarray(setup.tree.data, dtype=float)
    pos_i = np.asarray(setup.positions[atom_i], dtype=float)
    r_i = float(radii[atom_i]) + skin
    ball_radius = (
        float(radii[atom_i]) + setup.max_framework_radius + 2.0 * skin + _GEOM_TOL_FINE
    )

    hit_imgs = np.asarray(setup.tree.query_ball_point(pos_i, r=ball_radius), dtype=int)
    hit_bases = hit_imgs % n_atoms
    hit_pos = tree_data[hit_imgs]
    hit_d = np.linalg.norm(hit_pos - pos_i, axis=1)
    is_self = (hit_bases == atom_i) & (hit_d < _GEOM_TOL_FINE)
    self_img = int(np.min(hit_imgs[is_self]))
    hit_r_m = radii[hit_bases] + skin
    keep_nbr = (~is_self) & (hit_d <= r_i + hit_r_m + _GEOM_TOL_FINE)
    nbrs_raw: list[tuple[float, int, int, tuple[int, int, int], np.ndarray, float]] = []
    for k in np.flatnonzero(keep_nbr).tolist():
        img_n = int(hit_imgs[k])
        row_sh = setup.tree_image_shifts[img_n // n_atoms]
        nbrs_raw.append(
            (
                float(hit_d[k]),
                img_n,
                int(hit_bases[k]),
                (int(row_sh[0]), int(row_sh[1]), int(row_sh[2])),
                hit_pos[k],
                float(hit_r_m[k]),
            )
        )
    nbrs_raw.sort(key=lambda item: (item[0], item[2], item[3], item[1]))

    if not nbrs_raw:
        return _unblocked_atop_contacts(pos_i, r_i, self_img, setup, tree_data)

    nbr_pos = np.asarray([item[4] for item in nbrs_raw], dtype=float)
    nbr_r = np.asarray([item[5] for item in nbrs_raw], dtype=float)
    nbr_r_tol = np.maximum(0.0, nbr_r - float(_ROLLING_PROBE_CLASH_TOL))
    nbr_r_tol_sq = nbr_r_tol * nbr_r_tol
    nbr_img = [item[1] for item in nbrs_raw]
    nb = _AtomNeighborhood(
        pos_i, r_i, self_img, nbr_pos, nbr_r, nbr_r_tol, nbr_r_tol_sq, nbr_img
    )
    contacts = _order1_atop_contacts(
        nb, setup, tree_data, atop_dirs, covering_chord_scale, atop_adj
    )
    if contacts is None:
        return []

    slab_n = setup.slab_n
    canon = [
        idx
        for idx, item in enumerate(nbrs_raw)
        if item[2] > atom_i or (item[2] == atom_i and item[3] > (0, 0, 0))
    ]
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
                contacts.append(_Contact(mid.copy(), (self_img, nbr_img[idx_j])))
            continue
        arc_thetas = _exact_bridge_arc_midpoints(
            mid, h, u, v, nbr_pos, nbr_r, idx_j, slab_n=slab_n
        ) or _exact_bridge_arc_midpoints(
            mid, h, u, v, nbr_pos, nbr_r_tol, idx_j, slab_n=slab_n
        )
        for theta in arc_thetas:
            p_mid = mid + h * (math.cos(theta) * u + math.sin(theta) * v)
            if _point_clash_free_local(
                p_mid, nbr_pos, nbr_r_tol_sq, ignore_local=(idx_j,)
            ):
                contacts.append(_Contact(p_mid, (self_img, nbr_img[idx_j])))

    return contacts + _order3_hollow_contacts(nb, canon)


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
    n_atoms, radii, tree, skin = (
        setup.n_atoms,
        setup.framework_radii,
        setup.tree,
        setup.probe_radius,
    )
    shifts_table = setup.tree_image_shifts
    tree_data = np.asarray(tree.data, dtype=float)
    cell_inv = np.linalg.inv(cell) if np.any(pbc) and cell_has_volume(cell) else None

    raw_verts = np.asarray([c.position for c in contacts], dtype=float).reshape(-1, 3)
    wrapped_verts = wrap_if_periodic(raw_verts, cell, pbc, inv_cell=cell_inv)
    wrap_shifts = (
        np.where(
            pbc[None, :], np.rint((raw_verts - wrapped_verts) @ cell_inv), 0
        ).astype(int)
        if cell_inv is not None
        else np.zeros((len(contacts), 3), dtype=int)
    )

    k_shell = k_for_radii(radii, len(tree_data), base_k=_SITE_COORD_SHELL_BASE_K)
    dists_raw, imgs_raw = tree.query(_as_pts64(wrapped_verts), k=k_shell)
    dists_mat = np.asarray(dists_raw, dtype=float).reshape(len(contacts), -1)
    imgs_mat = np.asarray(imgs_raw, dtype=int).reshape(len(contacts), -1)
    bases_mat = imgs_mat % n_atoms
    eff_mat = dists_mat - radii[bases_mat]
    shell_cutoff = skin + max(0.0, float(contact_tolerance)) + _GEOM_TOL_FINE
    in_shell = eff_mat <= shell_cutoff
    ball_cutoff = setup.max_framework_radius + shell_cutoff
    can_truncate = len(tree_data) > k_shell

    out: list[CandidateSite] = []
    seen: set[tuple[frozenset[tuple[int, tuple[int, int, int]]], tuple[float, ...]]] = (
        set()
    )

    for c_idx, contact in enumerate(contacts):
        vert, raw_vert = wrapped_verts[c_idx], raw_verts[c_idx]
        if can_truncate and float(dists_mat[c_idx, -1]) <= ball_cutoff:
            hit_arr = np.asarray(tree.query_ball_point(vert, r=ball_cutoff), dtype=int)
            hit_bases = hit_arr % n_atoms
            hit_eff = (
                np.linalg.norm(tree_data[hit_arr] - vert, axis=1) - radii[hit_bases]
            )
            keep_h = hit_eff <= shell_cutoff
            cand_triples = zip(
                hit_arr[keep_h].tolist(),
                hit_bases[keep_h].tolist(),
                hit_eff[keep_h].tolist(),
                strict=True,
            )
        else:
            hit_cols = np.flatnonzero(in_shell[c_idx])
            cand_triples = zip(
                imgs_mat[c_idx, hit_cols].astype(int).tolist(),
                bases_mat[c_idx, hit_cols].astype(int).tolist(),
                eff_mat[c_idx, hit_cols].astype(float).tolist(),
                strict=True,
            )

        shell_by_key: dict[tuple[int, tuple[int, int, int]], float] = {}
        for img_id, base, eff in cand_triples:
            row_sh = shifts_table[img_id // n_atoms]
            key_bs = (base, (int(row_sh[0]), int(row_sh[1]), int(row_sh[2])))
            if eff < shell_by_key.get(key_bs, float("inf")):
                shell_by_key[key_bs] = eff

        ws0, ws1, ws2 = (
            int(wrap_shifts[c_idx, 0]),
            int(wrap_shifts[c_idx, 1]),
            int(wrap_shifts[c_idx, 2]),
        )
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
            if eff < shell_by_key.get(key_bs, float("inf")):
                shell_by_key[key_bs] = eff

        # Anchor support image shifts relative to the lexicographically smallest
        # (base, shift) key (not floating-point clearance) so symmetric hollows
        # seeded from different triplets canonicalize identically.
        s0 = min(shell_by_key)[1]
        items = sorted(shell_by_key.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
        bases_t = tuple(int(k[0]) for k, _ in items)
        shifts_t = tuple(
            (sh[0] - s0[0], sh[1] - s0[1], sh[2] - s0[2]) for (_, sh), _ in items
        )
        dists_arr = np.fromiter(
            (float(v) for _, v in items), dtype=float, count=len(items)
        )
        clearance = float(dists_arr[0])
        if clearance < skin - _CANDIDATE_CLEARANCE_SLOP_ANGSTROM:
            continue

        vert_shifted = (
            vert - np.asarray(s0, dtype=float) @ cell if s0 != (0, 0, 0) else vert
        )
        supp_pos = positions[list(bases_t)] + np.asarray(shifts_t, dtype=float) @ cell
        normal, collinear_axis = _surface_normal_and_collinear_axis(
            vert_shifted, supp_pos
        )
        if collinear_axis is not None:
            normals_to_emit = _resolve_collinear_normals(
                vert, supp_pos, s0, collinear_axis, setup, tree_data
            )
        else:
            # Emit both ±normal for coplanar multi-atom pockets so exposure selects faces.
            normals_to_emit = [normal]
            if (
                len(supp_pos) >= 3
                and abs(float(np.dot(vert_shifted - np.mean(supp_pos, axis=0), normal)))
                < _COPLANAR_RING_TOL_ANGSTROM
            ):
                normals_to_emit.append(-normal)

        score = -abs(clearance - skin) - _CANDIDATE_SPREAD_SCORE_WEIGHT * float(
            np.std(dists_arr)
        )
        pos_key = (
            round(float(vert_shifted[0]), _CANDIDATE_DEDUP_POS_DECIMALS),
            round(float(vert_shifted[1]), _CANDIDATE_DEDUP_POS_DECIMALS),
            round(float(vert_shifted[2]), _CANDIDATE_DEDUP_POS_DECIMALS),
        )
        supp_set = frozenset(zip(bases_t, shifts_t, strict=True))
        for emit_normal in normals_to_emit:
            dedup_key = (
                supp_set,
                (
                    *pos_key,
                    round(float(emit_normal[0]), _CANDIDATE_DEDUP_NORM_DECIMALS),
                    round(float(emit_normal[1]), _CANDIDATE_DEDUP_NORM_DECIMALS),
                    round(float(emit_normal[2]), _CANDIDATE_DEDUP_NORM_DECIMALS),
                ),
            )
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            out.append(
                CandidateSite(
                    vert.copy(),
                    clearance,
                    bases_t,
                    shifts_t,
                    emit_normal.copy(),
                    float(score),
                    vert_shifted.copy(),
                    supp_pos,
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
    """Reject multi-atom sites occluded by a non-support atom at or above the anchor."""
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
    dists_mid, imgs_mid = setup.tree.query(_as_pts64(mids), k=k)
    dists_anc, imgs_anc = setup.tree.query(_as_pts64(a_pts), k=k)
    dists_mid_mat = np.asarray(dists_mid, dtype=float).reshape(len(multi), -1)
    imgs_mid_mat = np.asarray(imgs_mid, dtype=int).reshape(len(multi), -1)
    dists_anc_mat = np.asarray(dists_anc, dtype=float).reshape(len(multi), -1)
    imgs_anc_mat = np.asarray(imgs_anc, dtype=int).reshape(len(multi), -1)
    max_r = setup.max_framework_radius
    can_truncate = len(tree_data) > k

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
        mid_need = 0.5 * math.sqrt(seg_len_sq) + max_r + _GEOM_TOL_FINE
        mid_hits = (
            np.asarray(setup.tree.query_ball_point(mids[row], r=mid_need), dtype=int)
            if can_truncate and float(dists_mid_mat[row, -1]) <= mid_need
            else imgs_mid_mat[row]
        )
        anc_need = supp_anchor_clear + max_r + _GEOM_TOL_FINE
        anc_hits = (
            np.asarray(setup.tree.query_ball_point(a, r=anc_need), dtype=int)
            if can_truncate
            and anc_need > 0.0
            and float(dists_anc_mat[row, -1]) <= anc_need
            else imgs_anc_mat[row]
        )
        cand_imgs = np.unique(np.concatenate([mid_hits, anc_hits]))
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


def _project_and_filter_candidates(
    unique_contacts: list[CandidateSite],
    setup: WallFrameworkSetup,
    equivalence_tolerance: float,
) -> SiteCandidateBatch:
    """Anchor, wrap, sightline-filter, and coincident-deduplicate candidates."""
    raw_anchors = np.asarray(
        [
            anchor_wall_vertex(
                c.probe_position,
                c.normal,
                c.support_positions,
                snap_planar_centroid=True,
            )
            for c in unique_contacts
        ],
        dtype=float,
    )
    raw_probes = np.asarray(
        [c.probe_position for c in unique_contacts], dtype=float
    ).reshape(-1, 3)
    verts, supp_pos, wrap_deltas = wrap_anchors_with_supports(
        raw_anchors,
        [c.support_positions for c in unique_contacts],
        setup.cell,
        setup.pbc,
    )
    norms = np.asarray([c.normal for c in unique_contacts], dtype=float).reshape(-1, 3)
    supp_ids = [c.support_indices for c in unique_contacts]
    clearances = np.asarray([c.clearance for c in unique_contacts], dtype=float)
    scores = [float(c.score) for c in unique_contacts]

    # Drop multi-atom sites occluded at or above their anchor (in wrapped primary frame).
    keep_idx = np.flatnonzero(
        _sightline_clear_mask(
            verts, raw_probes + wrap_deltas, norms, supp_ids, supp_pos, setup
        )
    ).tolist()
    if not keep_idx:
        return setup.empty
    verts, norms, clearances = verts[keep_idx], norms[keep_idx], clearances[keep_idx]
    supp_ids = [supp_ids[i] for i in keep_idx]
    supp_pos = [supp_pos[i] for i in keep_idx]
    scores = [scores[i] for i in keep_idx]

    # Thin only numerically coincident anchors inside the plugin; full
    # chemistry-aware clustering at equivalence_tolerance runs in site_enumeration.
    coincident_tol = min(
        float(_SITE_DEDUP_TOLERANCE_ANG), max(0.0, float(equivalence_tolerance))
    )
    if len(verts) > 1 and coincident_tol > 0.0:
        order = sorted(range(len(verts)), key=lambda i: -scores[i])
        keep_dedup = deduplicate_points_hemisphere_aware(
            verts[order],
            coincident_tol,
            cell=setup.cell,
            pbc=setup.pbc,
            normals=norms[order],
            group_keys=[tuple(sorted(supp_ids[i])) for i in order],
        )
        kept = [order[k] for k in np.flatnonzero(keep_dedup).tolist()]
        verts, norms, clearances = verts[kept], norms[kept], clearances[kept]
        supp_ids = [supp_ids[i] for i in kept]
        supp_pos = [supp_pos[i] for i in kept]

    if setup.original_cell is not None:
        verts, supp_pos, _ = wrap_anchors_with_supports(
            verts, supp_pos, setup.original_cell, setup.pbc
        )
    out_tree = setup.return_tree if setup.return_tree is not None else setup.tree

    return SiteCandidateBatch(
        vertices=verts,
        source_hints=[_SOURCE_HINT] * len(verts),
        atom_indices=supp_ids,
        normals=norms,
        clearances=clearances,
        accessibility_tree=out_tree,
        accessibility_tree_margin=setup.tree_margin,
        support_positions=supp_pos,
    )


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

    atop_dirs, chord_scale, atop_adj = _cached_sphere_lattice(_ATOP_SPHERE_SAMPLES)
    chunks = parallel_map(
        lambda atom_i: _atom_contacts(atom_i, setup, atop_dirs, chord_scale, atop_adj),
        range(setup.n_atoms),
        n_jobs=n_jobs,
        min_tasks=_ROLLING_PROBE_PARALLEL_MIN_ATOMS,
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
    exp_steps = (
        _EXPOSURE_STEPS_POROUS if _is_3d_pbc(setup.pbc) else _EXPOSURE_STEPS_OPEN
    )
    keep = wall_exposure_mask(
        probe_pos,
        cand_normals,
        setup.tree,
        setup.framework_radii,
        setup.n_atoms,
        cell=setup.cell,
        pbc=setup.pbc,
        step=_EXPOSURE_STEP_SKIN_FRACTION * setup.probe_radius,
        n_steps=exp_steps,
        side_policy=setup.side_policy,
        positions=setup.positions,
    )
    candidates = [c for c, ok in zip(candidates, keep, strict=True) if ok]
    if not candidates:
        return setup.empty

    return _project_and_filter_candidates(
        _select_best_per_support(candidates, setup), setup, equivalence_tolerance
    )
