"""Coordinate frame, PBC images, deduplication, and radii helpers for site detection.

The cell-frame primitives (fractional conversion, wrapping, minimum image, slab
frame) live in :mod:`metalsurfer._geom_pbc` so :mod:`metalsurfer.symmetry` can use
them without importing the ``placement`` package. They are re-exported here under
their historical underscore names for existing call sites.
"""

import logging
from collections.abc import Callable, Sequence
from typing import Literal, overload

import numpy as np
from scipy.spatial import KDTree

from .._geom_pbc import (
    _cached_reduced_periodic_basis,
)
from .._geom_pbc import (
    cart_to_frac as _cart_to_frac,
)
from .._geom_pbc import (
    height_along_slab_normal as _height_along_slab_normal,
)
from .._geom_pbc import (
    minimum_image_cartesian_delta as _minimum_image_cartesian_delta,
)
from .._geom_pbc import (
    reciprocal_plane_spacings as _reciprocal_plane_spacings,
)
from .._geom_pbc import (
    slab_normal as _slab_normal,
)
from .._geom_pbc import (
    slab_outward_normal as _slab_outward_normal,
)
from .._geom_pbc import (
    slab_vacuum_face_sign as _slab_vacuum_face_sign,
)
from .._geom_pbc import (
    wrap_cartesian as _wrap_cartesian,
)
from .._geom_pbc import (
    wrap_fractional as _wrap_fractional,
)
from .._utils import cell_has_volume
from .._utils import union_find_cluster as _union_find_cluster
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _DISTINCT_NORMAL_DOT_MAX,
    _EXPOSED_SHADOW_NN_SCALE,
    _GEOM_TOL_FINE,
    _GEOM_TOL_TINY,
    _MIC_NN_DIRECT_MAX_POINTS,
    _STEP_TERRACE_MAX_GAP_ANGSTROM,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VECTOR_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ._material import MATERIAL_PBC

logger = logging.getLogger(__name__)

# Periodic image-shell limits by periodicity dimension.
_MAX_PERIODIC_IMAGES_3D: int = 8
_MAX_PERIODIC_IMAGES_2D: int = 16
_MAX_PERIODIC_IMAGES_1D: int = 64
# Adaptive k-NN expansion thresholds for heterogeneous framework covalent radii.
_K_FOR_RADII_WIDE_SPREAD: float = 0.5
_K_FOR_RADII_MED_SPREAD: float = 0.25
_K_FOR_RADII_WIDE_K: int = 24
_K_FOR_RADII_MED_K: int = 12
_SUPPORT_PLANE_CONVERGE_EPS: float = 1e-10
_RAY_EXPOSURE_MARGIN_MIN_ANG: float = 6.0
_RAY_EXPOSURE_K_PAD: int = 4
_RAY_EXPOSURE_MAX_PAIRS: int = 262_144

SidePolicy = Literal["all", "positive", "negative", "external"]


def _require_side_policy(side_policy: str) -> None:
    """Raise unless *side_policy* is a known slab / wall-contact value."""
    if side_policy not in ("all", "positive", "negative", "external"):
        raise ValueError(f"Unknown side_policy {side_policy!r}")


def _slab_cell_for_2d_pbc(cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Permute *cell* rows so the unique non-periodic axis sits in row 2."""
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    non_p = next(i for i in range(3) if not bool(pbc_arr[i]))
    perm = [(non_p + 1) % 3, (non_p + 2) % 3, non_p]
    return np.asarray(cell, dtype=float)[perm]


def _slab_side_policy_mask(
    unit_normals: np.ndarray,
    valid_normals: np.ndarray,
    *,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
) -> np.ndarray:
    """Boolean face-policy mask for 2D-periodic slabs."""
    keep = valid_normals.copy()
    if side_policy in ("external", "all"):
        return keep
    n_hat = _slab_outward_normal(positions, _slab_cell_for_2d_pbc(cell, pbc))
    dots = np.zeros(len(unit_normals), dtype=float)
    dots[valid_normals] = np.einsum("ij,j->i", unit_normals[valid_normals], n_hat)
    tol = -_VECTOR_NORM_EPS
    if side_policy == "positive":
        keep &= dots >= tol
    elif side_policy == "negative":
        keep &= dots <= -tol
    return keep


__all__ = [
    # Re-exported cell-frame geometry (see metalsurfer._geom_pbc).
    "_cart_to_frac",
    "_height_along_slab_normal",
    "_minimum_image_cartesian_delta",
    "_reciprocal_plane_spacings",
    "_slab_normal",
    "_slab_outward_normal",
    "_slab_vacuum_face_sign",
    "_wrap_cartesian",
    "_wrap_fractional",
    # Defined here.
    "SidePolicy",
    "_require_side_policy",
    "_slab_cell_for_2d_pbc",
    "_slab_side_policy_mask",
    "_normals_distinct",
    "k_for_radii",
    "batch_clearances",
    "deduplicate_points_hemisphere_aware",
    "_build_periodic_images",
    "_deduplicate_points",
    "_pbc_merge_pair_set",
    "_pbc_pair_min_distances",
    "_periodic_image_offsets",
    "_wrapped_slab_fractional",
    "framework_median_nn",
    "median_nn_or_fallback",
    "mic_nn_distances",
    "mic_support_positions",
    "periodic_accessibility_tree",
    "periodic_accessibility_tree_with_shifts",
    "periodic_image_shifts",
    "wrap_if_periodic",
    "_is_3d_pbc",
    "_periodic_axis_count",
    "top_layer_mask_by_normal",
]


def _periodic_axis_count(pbc: np.ndarray) -> int:
    """Count periodic axes in a length-3 PBC mask."""
    return int(np.count_nonzero(np.asarray(pbc, dtype=bool).reshape(3)))


def _is_3d_pbc(pbc: np.ndarray) -> bool:
    """Return whether *pbc* is periodic on all three axes."""
    return _periodic_axis_count(pbc) == 3


def _primary_height_band_mask(
    heights: np.ndarray,
    tolerance: float,
    *,
    face_sign: float = 1.0,
) -> np.ndarray:
    """Boolean mask for atoms within *tolerance* of the vacuum-exposed extreme.

    ``face_sign`` is :func:`slab_vacuum_face_sign` (``+1`` max-height, ``-1`` min).
    """
    hout = np.asarray(heights, dtype=float) * float(face_sign)
    return hout >= (float(np.max(hout)) - float(tolerance))


def top_layer_mask_by_normal(
    positions: np.ndarray,
    cell: np.ndarray,
    tolerance: float,
    *,
    include_terrace: bool = True,
    face_sign_override: float | None = None,
) -> np.ndarray:
    """Return mask of atoms on the selected exposed slab face.

    By default selects the vacuum-richer face via :func:`slab_vacuum_face_sign`
    (``+1`` max-height, ``-1`` min-height); pass *face_sign_override* (``+1.0``
    or ``-1.0``) to target a specific face explicitly.
    """
    positions = np.asarray(positions, dtype=float)
    if positions.size == 0:
        return np.zeros(0, dtype=bool)

    heights = _height_along_slab_normal(positions, cell)
    face_sign = (
        float(face_sign_override)
        if face_sign_override is not None
        else _slab_vacuum_face_sign(positions, cell)
    )
    tol = float(tolerance)
    hout = heights * face_sign
    primary = _primary_height_band_mask(heights, tol, face_sign=face_sign)
    if not include_terrace:
        return primary

    # Steps already inside the primary band (e.g. Δh ≤ tol) stay in primary.
    inward = ~primary
    if not np.any(inward):
        return primary

    h_max = float(np.max(hout))
    terrace_ext = float(np.max(hout[inward]))
    gap = float(np.min(hout[primary])) - terrace_ext
    if gap <= _STEP_TERRACE_MAX_GAP_ANGSTROM:
        depth_floor = max(
            terrace_ext - tol,
            h_max - tol - _STEP_TERRACE_MAX_GAP_ANGSTROM,
        )
        terrace = hout >= depth_floor
        return primary | terrace
    return primary


# ---------------------------------------------------------------------------
# Periodic image generation
# ---------------------------------------------------------------------------


def wrap_if_periodic(
    points: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
    *,
    inv_cell: np.ndarray | None = None,
) -> np.ndarray:
    """Wrap *points* into the unit cell on periodic axes when *cell* has volume."""
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return pts
    pbc_arr = np.asarray(pbc, dtype=bool)
    cell_arr = np.asarray(cell, dtype=float)
    if not np.any(pbc_arr) or not cell_has_volume(cell_arr):
        return pts
    return _wrap_cartesian(pts, cell_arr, pbc_arr, inv_cell=inv_cell)


def periodic_image_shifts(
    cell: np.ndarray,
    pbc: np.ndarray,
    margin: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return integer lattice shifts ``(n_images, 3)`` covering *margin*.

    *margin* may be a scalar (applied to every periodic axis) or a length-3
    sequence of per-axis Cartesian margins.
    """
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    cell_arr = np.asarray(cell, dtype=float)
    if not np.any(pbc_arr) or not cell_has_volume(cell_arr):
        return np.zeros((1, 3), dtype=int)

    n_periodic = int(np.count_nonzero(pbc_arr))
    max_n_img = (
        _MAX_PERIODIC_IMAGES_3D
        if n_periodic >= 3
        else (_MAX_PERIODIC_IMAGES_2D if n_periodic == 2 else _MAX_PERIODIC_IMAGES_1D)
    )
    spacings = _reciprocal_plane_spacings(cell_arr)
    m_raw = np.asarray(margin, dtype=float)
    m_arr = (
        np.full(3, float(m_raw), dtype=float) if m_raw.ndim == 0 else m_raw.reshape(3)
    )
    ranges: list[list[int]] = []
    for dim in range(3):
        if bool(pbc_arr[dim]):
            spacing = float(spacings[dim])
            eff_m = max(0.0, float(m_arr[dim])) if np.isfinite(m_arr[dim]) else 0.0
            if not np.isfinite(spacing) or spacing <= 0.0:
                n_img = 1
            else:
                raw_n = int(np.ceil((eff_m + _VORONOI_DEDUP_TOLERANCE) / spacing))
                n_img = min(max(1, raw_n), max_n_img)
            ranges.append(list(range(-n_img, n_img + 1)))
        else:
            ranges.append([0])

    return np.asarray(
        [[i, j, k] for i in ranges[0] for j in ranges[1] for k in ranges[2]],
        dtype=int,
    )


def _directional_mic_half_span(
    directions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | Sequence[bool],
) -> np.ndarray:
    """Exact Wigner-Seitz half-span along each direction before crossing a PBC facet.

    Uses Gauss-reduced periodic lattice vectors ``v`` from
    :func:`~metalsurfer._geom_pbc._cached_reduced_periodic_basis` and computes
    ``min_{v != 0, |u·v| > eps * ||v||} (0.5 * ||v||^2) / |u · v|`` for each
    unit direction ``u``. Basis-invariant under unimodular shears and ignores
    non-periodic axes (e.g. tilted ``c`` on 2D slabs). Returns ``inf`` when
    non-periodic or perpendicular to the periodic subspace.
    """
    dirs = np.asarray(directions, dtype=float).reshape(-1, 3)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    cell_arr = np.asarray(cell, dtype=float)
    out = np.full(len(dirs), float("inf"), dtype=float)
    if (
        not bool(np.any(pbc_arr))
        or cell_arr.shape != (3, 3)
        or not np.all(np.isfinite(cell_arr))
        or len(dirs) == 0
    ):
        return out
    basis_entry = _cached_reduced_periodic_basis(cell_arr, pbc_arr)
    if basis_entry is None:
        return out
    _, _, corr_cart, corr_norm_sq = basis_entry
    nz = corr_norm_sq > _DISTANCE_ZERO_EPS
    if not np.any(nz):
        return out
    vecs = corr_cart[nz]
    half_sq = 0.5 * corr_norm_sq[nz]
    vec_norms = np.sqrt(corr_norm_sq[nz])
    dir_norms = np.linalg.norm(dirs, axis=1)
    valid = dir_norms > _DISTANCE_ZERO_EPS
    if not np.any(valid):
        return out
    u = dirs[valid] / dir_norms[valid, None]
    proj = np.abs(u @ vecs.T)
    active = proj > (_DISTANCE_ZERO_EPS * vec_norms[None, :])
    safe_proj = np.where(active, proj, 1.0)
    spans = np.where(active, half_sq[None, :] / safe_proj, float("inf"))
    out[valid] = np.min(spans, axis=1)
    return out


def _periodic_image_offsets(
    cell: np.ndarray,
    pbc: np.ndarray,
    margin: float | Sequence[float] | np.ndarray,
) -> list[np.ndarray]:
    """Return enough image offsets to cover a Cartesian margin around the cell."""
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    if not np.any(pbc_arr):
        return [np.zeros(3, dtype=float)]
    cell_arr = np.asarray(cell, dtype=float)
    shifts = periodic_image_shifts(cell_arr, pbc_arr, margin)
    cart = shifts.astype(float) @ cell_arr
    return [cart[i] for i in range(len(cart))]


def k_for_radii(
    framework_radii: np.ndarray,
    n_data: int,
    base_k: int = 8,
) -> int:
    """Expand k on wide covalent-radius spreads (e.g. H + heavy metal MOFs)."""
    r_spread = float(np.ptp(framework_radii)) if len(framework_radii) > 1 else 0.0
    k_need = (
        _K_FOR_RADII_WIDE_K
        if r_spread > _K_FOR_RADII_WIDE_SPREAD
        else max(
            _K_FOR_RADII_MED_K if r_spread > _K_FOR_RADII_MED_SPREAD else int(base_k),
            int(base_k),
        )
    )
    return min(max(1, k_need), int(n_data))


@overload
def batch_clearances(
    points: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    *,
    return_nn: Literal[False] = False,
) -> np.ndarray: ...


@overload
def batch_clearances(
    points: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    *,
    return_nn: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def batch_clearances(
    points: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    *,
    return_nn: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Atom-aware clearances ``min_i (||x - R_i|| - r_i)`` for a batch of points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        empty = np.empty(0, dtype=float)
        return (empty, empty.copy()) if return_nn else empty
    radii_arr = np.asarray(framework_radii, dtype=float)
    r_spread = float(np.ptp(radii_arr)) if len(radii_arr) > 1 else 0.0
    if r_spread <= _DISTANCE_ZERO_EPS:
        r0 = float(radii_arr[0]) if len(radii_arr) else 0.0
        dists_1, _ = tree.query(pts, k=1)
        nn = np.asarray(dists_1, dtype=float).ravel()
        clear = nn - r0
        return (clear, nn) if return_nn else clear
    k = k_for_radii(radii_arr, len(tree.data))
    dists_raw, idxs_raw = tree.query(pts, k=k)
    dists = np.asarray(dists_raw, dtype=float).reshape(len(pts), -1)
    idxs = np.asarray(idxs_raw, dtype=int).reshape(len(pts), -1)
    clear = np.min(dists - radii_arr[idxs % n_atoms], axis=1)
    if len(tree.data) > k:
        max_r = float(np.max(radii_arr))
        maybe_truncated = np.flatnonzero((dists[:, -1] - max_r) < clear)
        if len(maybe_truncated) > 0:
            tree_data = np.asarray(tree.data, dtype=float)
            for row in maybe_truncated:
                radius = float(clear[row]) + max_r + _DISTANCE_ZERO_EPS
                if radius <= 0.0:
                    continue
                hits = tree.query_ball_point(pts[row], r=radius)
                if hits:
                    hit_arr = np.asarray(hits, dtype=int)
                    d_hits = np.linalg.norm(tree_data[hit_arr] - pts[row], axis=1)
                    clear[row] = min(
                        float(clear[row]),
                        float(np.min(d_hits - radii_arr[hit_arr % n_atoms])),
                    )
    if return_nn:
        return clear, dists[:, 0].copy()
    return clear


def _normals_distinct(
    n_a: np.ndarray,
    n_b: np.ndarray,
) -> bool:
    """Return True when both normals are valid and separated by >= 45 deg."""
    a = np.asarray(n_a, dtype=float).reshape(3)
    b = np.asarray(n_b, dtype=float).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= _VECTOR_NORM_EPS or nb <= _VECTOR_NORM_EPS:
        return False
    return float(np.dot(a / na, b / nb)) < _DISTINCT_NORMAL_DOT_MAX


def deduplicate_points_hemisphere_aware(
    points: np.ndarray,
    tolerance: float,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    normals: np.ndarray | None = None,
    group_keys: Sequence[object] | None = None,
    pair_compatible: Callable[[int, int], bool] | None = None,
) -> np.ndarray:
    """Non-transitive greedy spatial dedup preserving opposing normals.

    Optionally accepts *group_keys* (exact equality) or a *pair_compatible*
    predicate ``(i, j) -> bool`` (e.g. ±1 distance-bin fingerprint matching).
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    if n <= 1:
        return np.ones(n, dtype=bool)
    tol = float(tolerance)
    if tol <= 0.0:
        return np.ones(n, dtype=bool)
    normals_arr = (
        None if normals is None else np.asarray(normals, dtype=float).reshape(n, 3)
    )
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    is_periodic = bool(np.any(pbc_arr) and cell_has_volume(cell_arr))
    if is_periodic:
        pts = wrap_if_periodic(pts, cell_arr, pbc_arr)
    offsets = _periodic_image_offsets(cell_arr, pbc_arr, tol) if is_periodic else None
    merge_pairs = _pbc_merge_pair_set(
        pts,
        tol + _DISTANCE_ZERO_EPS,
        image_offsets=offsets,
    )
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for ii, jj in merge_pairs:
        if group_keys is not None and group_keys[ii] != group_keys[jj]:
            continue
        if pair_compatible is not None and not pair_compatible(ii, jj):
            continue
        neighbors[ii].append(jj)
        neighbors[jj].append(ii)
    suppressed = np.zeros(n, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    for i in range(n):
        if suppressed[i]:
            continue
        keep[i] = True
        for j in neighbors[i]:
            if j <= i or suppressed[j]:
                continue
            if normals_arr is not None and _normals_distinct(
                normals_arr[i], normals_arr[j]
            ):
                continue
            suppressed[j] = True
    return keep


def _build_periodic_images(
    positions: np.ndarray,
    offsets: Sequence[np.ndarray] | np.ndarray,
) -> np.ndarray:
    """Return extended positions shifted by each Cartesian offset in *offsets*."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    off_arr = np.asarray(offsets, dtype=float).reshape(-1, 3)
    if len(pos) == 0 or len(off_arr) == 0:
        return np.empty((0, 3), dtype=float)
    return (pos[None, :, :] + off_arr[:, None, :]).reshape(-1, 3)


def mic_nn_distances(
    points: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    *,
    margin: float | None = None,
    min_distance: float = 0.0,
) -> np.ndarray:
    """Nearest-neighbour distance per point under the minimum image convention.

    Unresolved points carry ``inf`` rather than raising so callers can apply
    their own fallback. Fewer than two non-periodic points return an empty array.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    min_d = float(min_distance)
    pbc_arr = (
        np.zeros(3, dtype=bool)
        if pbc is None
        else np.asarray(pbc, dtype=bool).reshape(3)
    )
    has_pbc = (
        cell is not None
        and bool(np.any(pbc_arr))
        and cell_has_volume(np.asarray(cell, dtype=float))
    )
    if n == 0 or (n < 2 and not has_pbc):
        return np.empty(0, dtype=float)

    if not has_pbc:
        tree = KDTree(pts)
        pts64 = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if min_d <= 0.0:
            dists_raw, _ = tree.query(pts64, k=2)
            return np.asarray(dists_raw, dtype=float).reshape(n, 2)[:, 1]
        k = min(n, 8)
        dists_raw, idxs_raw = tree.query(pts64, k=k)
        dists = np.asarray(dists_raw, dtype=float).reshape(n, -1)
        idxs = np.asarray(idxs_raw, dtype=int).reshape(n, -1)
        valid = (idxs != np.arange(n, dtype=int)[:, None]) & (dists > min_d)
        out = np.where(valid, dists, np.inf).min(axis=1)
        missing = np.flatnonzero(~np.isfinite(out))
        if len(missing) > 0 and k < n:
            deltas = pts[missing, None, :] - pts[None, :, :]
            d_sq = np.einsum("ijk,ijk->ij", deltas, deltas)
            d_sq[np.arange(len(missing)), missing] = np.inf
            d_sq = np.where(d_sq > min_d * min_d, d_sq, np.inf)
            out[missing] = np.sqrt(np.min(d_sq, axis=1))
        return out

    assert cell is not None
    cell_arr = np.asarray(cell, dtype=float)
    pts = _wrap_cartesian(pts, cell_arr, pbc_arr)
    if n == 1:
        basis_entry = _cached_reduced_periodic_basis(cell_arr, pbc_arr)
        if basis_entry is None:
            return np.array([np.inf], dtype=float)
        _, _, _, corr_norm_sq = basis_entry
        min_eff = max(_DISTANCE_ZERO_EPS, min_d)
        positive = corr_norm_sq[corr_norm_sq > min_eff * min_eff]
        if positive.size == 0:
            return np.array([np.inf], dtype=float)
        return np.array([float(np.sqrt(np.min(positive)))], dtype=float)

    if margin is None and n <= _MIC_NN_DIRECT_MAX_POINTS:
        deltas = _minimum_image_cartesian_delta(
            pts[:, None, :] - pts[None, :, :], cell_arr, pbc_arr
        )
        d_sq = np.einsum("ijk,ijk->ij", deltas, deltas)
        np.fill_diagonal(d_sq, np.inf)
        if min_d > 0.0:
            d_sq = np.where(d_sq > min_d * min_d, d_sq, np.inf)
        return np.sqrt(np.min(d_sq, axis=1))

    if margin is None:
        intra_d, _ = KDTree(pts).query(
            np.asarray(pts, dtype=np.float64).reshape(-1, 3),
            k=min(n, 4 if min_d > 0.0 else 2),
        )
        intra_arr = np.asarray(intra_d, dtype=float).reshape(n, -1)[:, 1:]
        if min_d > 0.0:
            finite_intra = intra_arr[intra_arr > min_d]
            resolved_margin = (
                float(np.max(finite_intra))
                if finite_intra.size > 0
                else float(np.max(intra_arr))
            )
        else:
            resolved_margin = float(np.max(intra_arr[:, 0]))
    else:
        resolved_margin = float(margin)
    offsets = _periodic_image_offsets(cell_arr, pbc_arr, resolved_margin)
    short_self_images = sum(
        1
        for off in offsets
        if float(np.linalg.norm(off)) <= resolved_margin + _GEOM_TOL_TINY
    )
    ext = _build_periodic_images(pts, offsets)
    tree = KDTree(ext)
    k = min(len(ext), max(4 if min_d > 0.0 else 2, short_self_images + 1))
    dists_raw, idxs_raw = tree.query(
        np.asarray(pts, dtype=np.float64).reshape(-1, 3), k=k
    )
    dists = np.asarray(dists_raw, dtype=float).reshape(n, -1)
    idxs = np.asarray(idxs_raw, dtype=int).reshape(n, -1)
    valid = (idxs % n) != np.arange(n, dtype=int)[:, None]
    if min_d > 0.0:
        valid &= dists > min_d
    out = np.where(valid, dists, np.inf).min(axis=1)
    # If an explicit small margin left self-images exhausting k, widen k on those rows.
    missing = np.flatnonzero(~np.isfinite(out))
    if len(missing) > 0 and k < len(ext):
        k_full = min(len(ext), len(offsets) + 1)
        if k_full > k:
            d_m, i_m = tree.query(
                np.asarray(pts[missing], dtype=np.float64).reshape(-1, 3), k=k_full
            )
            d_m_arr = np.asarray(d_m, dtype=float).reshape(len(missing), -1)
            i_m_arr = np.asarray(i_m, dtype=int).reshape(len(missing), -1)
            valid_m = (i_m_arr % n) != missing[:, None]
            if min_d > 0.0:
                valid_m &= d_m_arr > min_d
            out[missing] = np.where(valid_m, d_m_arr, np.inf).min(axis=1)
    still_missing = np.flatnonzero(~np.isfinite(out))
    if len(still_missing) > 0 and min_d > 0.0:
        deltas = _minimum_image_cartesian_delta(
            pts[still_missing, None, :] - pts[None, :, :], cell_arr, pbc_arr
        )
        d_sq = np.einsum("ijk,ijk->ij", deltas, deltas)
        d_sq[np.arange(len(still_missing)), still_missing] = np.inf
        d_sq = np.where(d_sq > min_d * min_d, d_sq, np.inf)
        out[still_missing] = np.sqrt(np.min(d_sq, axis=1))
    return out


def median_nn_or_fallback(
    nn_dists: np.ndarray,
    *,
    reference_positions: np.ndarray | None = None,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> float:
    """Median nearest-neighbour distance, or top-layer / covalent fallback.

    An empty *nn_dists* (planar slabs that skip Voronoi) falls back to the
    median MIC spacing of *reference_positions*.
    """
    if len(nn_dists) > 0:
        arr = np.asarray(nn_dists, dtype=float)
        valid = arr[np.isfinite(arr) & (arr > _DISTANCE_ZERO_EPS)]
        if len(valid) > 0:
            return float(np.median(valid))
    if (
        reference_positions is not None
        and len(reference_positions) >= 1
        and cell is not None
        and pbc is not None
    ):
        pts = np.asarray(reference_positions, dtype=float)
        pbc_arr = np.asarray(pbc, dtype=bool)
        cell_arr = np.asarray(cell, dtype=float)
        if cell_has_volume(cell_arr) and np.any(pbc_arr):
            nn = mic_nn_distances(pts, cell_arr, pbc_arr)
        else:
            nn = mic_nn_distances(pts)
        finite = nn[np.isfinite(nn) & (nn > _DISTANCE_ZERO_EPS)]
        if len(finite) > 0:
            return float(np.median(finite))
    return 2.0 * _SURFACE_COVALENT_RADIUS_FALLBACK


def framework_median_nn(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> float:
    """Return the MIC median nearest-neighbour spacing of *positions*."""
    return float(
        median_nn_or_fallback(
            np.empty(0, dtype=float),
            reference_positions=positions,
            cell=cell,
            pbc=pbc,
        )
    )


def periodic_accessibility_tree_with_shifts(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    max_distance: float,
) -> tuple[KDTree, np.ndarray]:
    """Return ``(KDTree, image_shifts)`` over periodic images covering *max_distance*.

    ``image_shifts`` has shape ``(n_images, 3)`` so ``image_shifts[img // n]``
    gives the exact integer lattice shift of KDTree row ``img`` in O(1).
    """
    pos = np.asarray(positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    if not np.any(pbc_arr) or not cell_has_volume(cell_arr) or len(pos) == 0:
        return KDTree(pos), np.zeros((1, 3), dtype=int)
    wrapped = _wrap_cartesian(pos, cell_arr, pbc_arr)
    shifts = periodic_image_shifts(cell_arr, pbc_arr, float(max_distance))
    cart_offsets = shifts.astype(float) @ cell_arr
    extended = _build_periodic_images(wrapped, cart_offsets)
    return KDTree(extended), shifts


def periodic_accessibility_tree(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    max_distance: float,
) -> KDTree:
    """KDTree over periodic images, for candidate-to-framework distance gating.

    The image margin covers ``max_distance`` so boundary candidates that would
    pass the accessibility window are still found.
    """
    tree, _ = periodic_accessibility_tree_with_shifts(
        positions, cell, pbc, max_distance
    )
    return tree


# ---------------------------------------------------------------------------
# Deduplication helpers
# ---------------------------------------------------------------------------


def _half_space_offsets(image_offsets: list[np.ndarray]) -> list[np.ndarray]:
    """Drop redundant ``-off`` when ``+off`` is also present (undirected pairs)."""
    out: list[np.ndarray] = []
    seen: set[tuple[float, float, float]] = set()
    for off in image_offsets:
        v = np.asarray(off, dtype=float).reshape(3)
        key = (round(float(v[0]), 9), round(float(v[1]), 9), round(float(v[2]), 9))
        neg = (-key[0] + 0.0, -key[1] + 0.0, -key[2] + 0.0)
        if neg in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def _pbc_ball_hits(
    pts: np.ndarray,
    radius: float,
    image_offsets: list[np.ndarray],
) -> tuple[np.ndarray, list[list[int]]]:
    """Query primary points against periodic replica images within *radius*."""
    reduced = _half_space_offsets(image_offsets)
    all_pts = _build_periodic_images(pts, reduced)
    return all_pts, KDTree(pts).query_ball_tree(KDTree(all_pts), r=float(radius))


def _pbc_origin_pair_arrays(
    coords: np.ndarray,
    radius: float,
    *,
    image_offsets: list[np.ndarray] | None = None,
    return_dists: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(lo, hi, dists_or_none)`` origin-index pairs within *radius*."""
    pts = np.asarray(coords, dtype=float)
    n = len(pts)
    if n < 2:
        empty = np.empty(0, dtype=int)
        return empty, empty, (np.empty(0, dtype=float) if return_dists else None)
    r = float(radius)
    if not image_offsets or len(image_offsets) <= 1:
        raw_pairs = KDTree(pts).query_pairs(r=r, output_type="ndarray")
        if len(raw_pairs) == 0:
            empty = np.empty(0, dtype=int)
            return empty, empty, (np.empty(0, dtype=float) if return_dists else None)
        a, b = raw_pairs[:, 0], raw_pairs[:, 1]
        dists = np.linalg.norm(pts[a] - pts[b], axis=1) if return_dists else None
        return a, b, dists
    all_pts, hits = _pbc_ball_hits(pts, r, image_offsets)
    pairs_ij = [(i, k) for i, nbrs in enumerate(hits) for k in nbrs if (k % n) != i]
    if not pairs_ij:
        empty = np.empty(0, dtype=int)
        return empty, empty, (np.empty(0, dtype=float) if return_dists else None)
    src = np.fromiter((p[0] for p in pairs_ij), dtype=int, count=len(pairs_ij))
    dst = np.fromiter((p[1] for p in pairs_ij), dtype=int, count=len(pairs_ij))
    origin_b = dst % n
    dists = np.linalg.norm(pts[src] - all_pts[dst], axis=1) if return_dists else None
    return np.minimum(src, origin_b), np.maximum(src, origin_b), dists


def _pbc_pair_min_distances(
    coords: np.ndarray,
    radius: float,
    *,
    image_offsets: list[np.ndarray] | None = None,
) -> dict[tuple[int, int], float]:
    """Undirected origin pairs within *radius*, with their minimum image distance."""
    lo, hi, dists = _pbc_origin_pair_arrays(coords, radius, image_offsets=image_offsets)
    assert dists is not None
    out: dict[tuple[int, int], float] = {}
    for a, b, d in zip(lo.tolist(), hi.tolist(), dists.tolist(), strict=True):
        key = (a, b)
        prev = out.get(key)
        if prev is None or d < prev:
            out[key] = d
    return out


def _pbc_merge_pair_set(
    coords: np.ndarray,
    radius: float,
    *,
    image_offsets: list[np.ndarray] | None = None,
) -> set[tuple[int, int]]:
    """Origin-index pairs within *radius*, PBC-aware when *image_offsets* given."""
    lo, hi, _ = _pbc_origin_pair_arrays(
        coords, radius, image_offsets=image_offsets, return_dists=False
    )
    return set(zip(lo.tolist(), hi.tolist(), strict=True))


def _deduplicate_points(
    points: np.ndarray,
    tolerance: float,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    image_offsets: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Return a boolean keep-mask that removes near-duplicate points.

    When *cell* and *pbc* are provided, periodic duplicates across the unit-cell
    boundary are also merged. Pass *image_offsets* to reuse a precomputed
    offset list for the same ``(cell, pbc, tolerance)`` margin.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.ones(0, dtype=bool)

    offsets = image_offsets
    if cell is not None and pbc is not None:
        cell_arr = np.asarray(cell, dtype=float)
        pbc_arr = np.asarray(pbc, dtype=bool)
        if np.any(pbc_arr) and cell_has_volume(cell_arr):
            pts = wrap_if_periodic(pts, cell_arr, pbc_arr)
            if offsets is None:
                offsets = _periodic_image_offsets(cell_arr, pbc_arr, tolerance)
    merge_set = _pbc_merge_pair_set(pts, tolerance, image_offsets=offsets)
    components = _union_find_cluster(n, list(merge_set))
    keep = np.zeros(n, dtype=bool)
    for comp in components:
        keep[min(comp)] = True
    return keep


def _wrapped_slab_fractional(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Fractional coordinates with *a*/*b* in ``[0, 1)`` and *c* unchanged."""
    return _wrap_fractional(_cart_to_frac(points, cell), MATERIAL_PBC["slab"])


def mic_support_positions(
    vertex: np.ndarray,
    positions: np.ndarray,
    support: Sequence[int] | np.ndarray,
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | np.ndarray | None = None,
) -> np.ndarray:
    """Support atom coordinates as MIC images of *vertex* (primary if no PBC)."""
    vert = np.asarray(vertex, dtype=float).reshape(3)
    pos = np.asarray(positions, dtype=float)
    raw_idx = np.asarray(support, dtype=int).ravel()
    idx = raw_idx[(raw_idx >= 0) & (raw_idx < len(pos))]
    if idx.size == 0:
        return np.empty((0, 3), dtype=float)
    primary = pos[idx]
    if cell is None or pbc is None:
        return primary
    pbc_arr = np.asarray(pbc, dtype=bool)
    cell_arr = np.asarray(cell, dtype=float)
    if not np.any(pbc_arr) or not cell_has_volume(cell_arr):
        return primary
    return vert + _minimum_image_cartesian_delta(primary - vert, cell_arr, pbc_arr)


def project_anchor_to_support_plane(
    xyz: np.ndarray,
    normal: np.ndarray,
    support_positions: np.ndarray,
) -> np.ndarray:
    """Drop *xyz* onto the max-support plane along *normal*.

    Empty supports and a degenerate normal leave *xyz* unchanged.
    """
    vert = np.asarray(xyz, dtype=float).reshape(3).copy()
    supp = np.asarray(support_positions, dtype=float).reshape(-1, 3)
    if len(supp) == 0:
        return vert
    n_hat = np.asarray(normal, dtype=float).reshape(3)
    nrm = float(np.linalg.norm(n_hat))
    if nrm <= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return vert
    n_unit = np.asarray(n_hat / nrm, dtype=float)
    support_h = float(np.max(supp @ n_unit))
    delta = float(np.dot(vert, n_unit)) - support_h
    return np.asarray(vert - delta * n_unit, dtype=float)


def project_supported_anchor_with_supports(
    xyz: np.ndarray,
    normal: np.ndarray,
    positions: np.ndarray,
    support: np.ndarray | list[int] | tuple[int, ...],
    *,
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | np.ndarray | None = None,
    max_iters: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Project *xyz* onto its MIC support plane and return ``(anchor, supp)``."""
    vert = np.asarray(xyz, dtype=float).reshape(3).copy()
    pos = np.asarray(positions, dtype=float)
    supp = np.empty((0, 3), dtype=float)
    for _ in range(int(max_iters)):
        supp = mic_support_positions(vert, pos, support, cell=cell, pbc=pbc)
        if len(supp) == 0:
            return vert, supp
        updated = project_anchor_to_support_plane(vert, normal, supp)
        if float(np.linalg.norm(updated - vert)) <= _SUPPORT_PLANE_CONVERGE_EPS:
            return updated, supp
        vert = updated
    return vert, supp


def _periodic_delta(
    delta: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
) -> np.ndarray:
    if (
        cell is None
        or pbc is None
        or not np.any(pbc)
        or not cell_has_volume(np.asarray(cell, dtype=float))
    ):
        return delta
    return _minimum_image_cartesian_delta(
        delta, np.asarray(cell, dtype=float), np.asarray(pbc, dtype=bool)
    )


def clearance_monotonic_mask(
    clear: np.ndarray,
    *,
    tolerance: float = _SURFACE_NORMAL_FALLBACK_NORM_EPS,
) -> np.ndarray:
    """Row-wise exposure policy: clearance never decreases along the ray.

    *clear* has shape ``(n_origins, n_steps + 1)`` — the nearest other
    framework atom's distance minus its radius at each sampled ray step. A
    ray is exposed when every consecutive difference is at least
    ``-tolerance``. This is the single definition of the exposure policy;
    the KDTree-image backend (rolling probe) and the pairwise periodic
    backend (site_np / site_ligands) both feed their clearance matrices
    through it.
    """
    clear_arr = np.asarray(clear, dtype=float)
    if clear_arr.ndim != 2 or clear_arr.shape[1] <= 1:
        if clear_arr.ndim == 2:
            return np.all(~np.isnan(clear_arr), axis=1)
        return np.ones(len(clear_arr), dtype=bool)
    prev = clear_arr[:, :-1]
    curr = clear_arr[:, 1:]
    with np.errstate(invalid="ignore"):
        diffs = curr - prev
    step_ok = (diffs >= -float(tolerance)) | (np.isposinf(curr) & np.isposinf(prev))
    step_ok &= ~np.isnan(curr) & ~np.isnan(prev)
    return np.all(step_ok, axis=1)


def ray_exposure_mask(
    origins: np.ndarray,
    normals: np.ndarray,
    framework: np.ndarray,
    radii: np.ndarray,
    *,
    exclude_indices: np.ndarray | None = None,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    step: float = 0.25,
    n_steps: int = 4,
    tolerance: float = _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    tree: KDTree | None = None,
    tree_margin: float | None = None,
) -> np.ndarray:
    """Return whether clearance along *normals* is non-decreasing.

    Clearance is the nearest other framework atom's distance minus that atom's
    radius. *exclude_indices[i]* is omitted for origin *i* (the atom itself).
    """
    origins_arr = np.asarray(origins, dtype=float).reshape(-1, 3)
    n = len(origins_arr)
    if n == 0:
        return np.ones(0, dtype=bool)
    normals_arr = np.asarray(normals, dtype=float).reshape(n, 3)
    framework_arr = np.asarray(framework, dtype=float).reshape(-1, 3)
    radii_arr = np.asarray(radii, dtype=float).reshape(-1)
    if len(framework_arr) == 0:
        return np.ones(n, dtype=bool)
    n_steps_i = int(n_steps)
    steps = np.arange(0, n_steps_i + 1, dtype=float)
    n_fw = len(framework_arr)
    excluded = (
        None
        if exclude_indices is None
        else np.asarray(exclude_indices, dtype=int).reshape(n, -1)
    )
    if n_fw > _MIC_NN_DIRECT_MAX_POINTS:
        cell_arr = (
            np.zeros((3, 3), dtype=float)
            if cell is None
            else np.asarray(cell, dtype=float)
        )
        pbc_arr = (
            np.zeros(3, dtype=bool)
            if pbc is None
            else np.asarray(pbc, dtype=bool).reshape(3)
        )
        has_pbc = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
        max_r = float(np.max(radii_arr))
        ray_span = float(n_steps_i) * float(step)
        req_margin = max(2.0 * max_r + ray_span + 2.0, _RAY_EXPOSURE_MARGIN_MIN_ANG)
        if tree is not None and (
            not has_pbc
            or (
                tree_margin is not None
                and float(tree_margin) >= req_margin - _DISTANCE_ZERO_EPS
            )
        ):
            use_tree = tree
            margin = float(tree_margin) if tree_margin is not None else req_margin
        else:
            margin = req_margin
            use_tree = periodic_accessibility_tree(
                framework_arr, cell_arr, pbc_arr, margin
            )
        n_ex_cols = 0 if excluded is None else int(excluded.shape[1])
        # Periodic self-images + heterogeneity buffer for excluded atoms.
        k_query = min(
            len(use_tree.data),
            k_for_radii(radii_arr, len(use_tree.data))
            + n_ex_cols
            + _RAY_EXPOSURE_K_PAD,
        )
        all_pts = (
            origins_arr[:, None, :]
            + steps[None, :, None] * float(step) * normals_arr[:, None, :]
        )
        flat_pts = (
            wrap_if_periodic(all_pts.reshape(-1, 3), cell_arr, pbc_arr)
            if has_pbc
            else all_pts.reshape(-1, 3)
        )
        d_raw, i_raw = use_tree.query(np.asarray(flat_pts, dtype=np.float64), k=k_query)
        d_arr = np.asarray(d_raw, dtype=float).reshape(n, n_steps_i + 1, k_query)
        i_arr = np.asarray(i_raw, dtype=int).reshape(n, n_steps_i + 1, k_query)
        base_idx = i_arr % n_fw
        c_arr = d_arr - radii_arr[base_idx]
        if excluded is not None:
            ex_ok = (excluded >= 0) & (excluded < n_fw)
            is_ex = np.any(
                (base_idx[..., None] == excluded[:, None, None, :])
                & ex_ok[:, None, None, :],
                axis=-1,
            )
            c_arr = np.where(is_ex, np.inf, c_arr)
        clear = np.min(c_arr, axis=-1)
        if (
            np.all(np.isfinite(clear))
            and np.all(clear <= d_arr[..., -1] - max_r + _DISTANCE_ZERO_EPS)
            and (not has_pbc or np.all(clear <= margin - max_r + _DISTANCE_ZERO_EPS))
        ):
            return clearance_monotonic_mask(clear, tolerance=tolerance)
    denom = max(1, (n_steps_i + 1) * n_fw)
    chunk_size = max(1, _RAY_EXPOSURE_MAX_PAIRS // denom)
    clear = np.empty((n, n_steps_i + 1), dtype=float)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        pts = (
            origins_arr[start:stop, None, :]
            + steps[None, :, None] * float(step) * normals_arr[start:stop, None, :]
        )
        delta = _periodic_delta(
            pts[:, :, None, :] - framework_arr[None, None, :, :], cell, pbc
        )
        dist = np.linalg.norm(delta, axis=-1) - radii_arr.reshape(1, 1, -1)
        if excluded is not None:
            for local_i, row in enumerate(excluded[start:stop]):
                for ex in row:
                    if 0 <= int(ex) < n_fw:
                        dist[local_i, :, int(ex)] = np.inf
        clear[start:stop] = np.min(dist, axis=-1)
    return clearance_monotonic_mask(clear, tolerance=tolerance)


def shadowed_by_higher_mask(
    candidate_indices: np.ndarray,
    higher_indices: np.ndarray,
    positions: np.ndarray,
    normal: np.ndarray,
    median_nn: float,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Return whether a higher atom lies inside the lateral shadow of *median_nn*.

    The shadow radius is ``_EXPOSED_SHADOW_NN_SCALE × median_nn``. It hides a
    covered subsurface hollow and leaves a monatomic step edge.
    """
    cand = np.asarray(candidate_indices, dtype=int).reshape(-1)
    higher = np.asarray(higher_indices, dtype=int).reshape(-1)
    if len(cand) == 0:
        return np.ones(0, dtype=bool)
    if len(higher) == 0 or not np.isfinite(median_nn) or median_nn <= 0.0:
        return np.zeros(len(cand), dtype=bool)
    direction = np.asarray(normal, dtype=float).reshape(3)
    nrm = float(np.linalg.norm(direction))
    if nrm <= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return np.zeros(len(cand), dtype=bool)
    n_hat = direction / nrm
    pos = np.asarray(positions, dtype=float)
    radius = _EXPOSED_SHADOW_NN_SCALE * float(median_nn)
    delta = _periodic_delta(pos[cand][:, None, :] - pos[higher][None, :, :], cell, pbc)
    along = np.einsum("ijk,k->ij", delta, n_hat)
    lateral = delta - along[:, :, None] * n_hat.reshape(1, 1, 3)
    lat = np.linalg.norm(lateral, axis=-1)
    # Candidate minus higher: a higher atom has a negative normal component.
    above = along < -_SURFACE_NORMAL_FALLBACK_NORM_EPS
    return np.any((lat <= radius) & above, axis=1)


def exposed_lower_band_indices(
    positions: np.ndarray,
    primary_indices: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    median_nn: float,
    *,
    face_sign_override: float | None = None,
) -> np.ndarray:
    """Atoms within one nearest-neighbour below *primary_indices* that are open.

    Covered second-layer atoms (shadowed by the primary band) are excluded.
    A flat multilayer therefore adds nothing. A step or vacancy floor does not.
    """
    pos = np.asarray(positions, dtype=float)
    primary = np.asarray(primary_indices, dtype=int).reshape(-1)
    if (
        len(pos) == 0
        or len(primary) == 0
        or not np.isfinite(median_nn)
        or float(median_nn) <= 0.0
    ):
        return np.zeros(0, dtype=int)
    heights = _height_along_slab_normal(pos, cell)
    face_sign = (
        float(face_sign_override)
        if face_sign_override is not None
        else _slab_vacuum_face_sign(pos, cell)
    )
    hout = heights * face_sign
    h_ext = float(np.max(hout[primary]))
    band = (hout >= h_ext - float(median_nn)) & (hout < h_ext - _GEOM_TOL_FINE)
    band[primary] = False
    cand = np.nonzero(band)[0]
    if len(cand) == 0:
        return cand
    n_hat = face_sign * _slab_normal(cell)
    higher_indices = np.concatenate([primary, cand])
    shadow = shadowed_by_higher_mask(
        cand,
        higher_indices,
        pos,
        n_hat,
        float(median_nn),
        cell=cell,
        pbc=pbc,
    )
    return cand[~shadow]
