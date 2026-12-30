"""Coordinate frame, PBC images, deduplication, and radii helpers for site detection.

The cell-frame primitives (fractional conversion, wrapping, minimum image, slab
frame) live in :mod:`metalsurfer._geom_pbc` so :mod:`metalsurfer.symmetry` can use
them without importing the ``placement`` package. They are re-exported here under
their historical underscore names for existing call sites.
"""

import logging
from collections.abc import Callable, Sequence
from itertools import product
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from scipy.spatial import KDTree

if TYPE_CHECKING:
    from .site_types import Site

from .._geom_pbc import (
    _invert_gram,
    oriented_slab_heights,
    resolve_reduced_periodic_basis,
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
from .._numeric_defaults import PERIODIC_OFFSET_DEDUP_DECIMALS
from .._utils import cell_has_volume
from .._utils import union_find_cluster as _union_find_cluster
from ..site_plugin_ids import SIDE_POLICY_OPTIONS, SidePolicy
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _DISTINCT_NORMAL_DOT_MAX,
    _EXPOSED_SHADOW_NN_SCALE,
    _EXPOSURE_STEP_SKIN_FRACTION,
    _EXPOSURE_STEPS_OPEN,
    _GEOM_TOL_FINE,
    _GEOM_TOL_TINY,
    _MIC_NN_DIRECT_MAX_POINTS,
    _PERIODIC_IMAGE_MARGIN_PAD_ANG,
    _SITE_COORD_SHELL_BASE_K,
    _STEP_TERRACE_MAX_GAP_ANGSTROM,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VECTOR_NORM_EPS,
)
from ._material import MATERIAL_PBC

logger = logging.getLogger(__name__)

# Maximum periodic image shells k per periodic axis (yielding at most
# (2*k + 1)**d total images for d periodic dimensions: 17**3 = 4,913 in 3D,
# 33**2 = 1,089 in 2D, and 129 in 1D).
_MAX_IMAGE_SHELLS_PER_AXIS_3D: int = 8
_MAX_IMAGE_SHELLS_PER_AXIS_2D: int = 16
_MAX_IMAGE_SHELLS_PER_AXIS_1D: int = 64
# Adaptive k-NN expansion thresholds for heterogeneous framework covalent radii.
_K_FOR_RADII_WIDE_SPREAD: float = 0.5
_K_FOR_RADII_MED_SPREAD: float = 0.25
_K_FOR_RADII_WIDE_K: int = 24
_K_FOR_RADII_MED_K: int = 12
_K_FOR_RADII_BASE_K: int = 8
_MIC_NN_MIN_DIST_INIT_K: int = 8
_MIC_NN_PBC_MIN_DIST_INIT_K: int = 4
_REDUCED_TREE_PRUNE_MIN_SHIFTS: int = 64
_SUPPORT_PLANE_MAX_ITERS: int = 5
_SUPPORT_PLANE_CONVERGE_EPS: float = 1e-10
_RAY_EXPOSURE_MARGIN_MIN_ANG: float = 6.0
_RAY_EXPOSURE_MARGIN_PAD_ANG: float = 2.0
_RAY_EXPOSURE_K_PAD: int = 4
_RAY_EXPOSURE_MAX_PAIRS: int = 262_144


def _as_pts64(points: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Coerce *points* to a 2D ``(n, 3)`` float64 array for KDTree queries."""
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)


def _ray_exposure_tree_margin(
    radii: np.ndarray,
    *,
    ray_span: float = _EXPOSURE_STEPS_OPEN * _EXPOSURE_STEP_SKIN_FRACTION,
) -> float:
    """Periodic tree margin needed for ray-exposure queries."""
    r_arr = np.asarray(radii, dtype=float)
    max_r = float(np.max(r_arr)) if len(r_arr) > 0 else 0.0
    return max(
        2.0 * max_r + float(ray_span) + _RAY_EXPOSURE_MARGIN_PAD_ANG,
        _RAY_EXPOSURE_MARGIN_MIN_ANG,
    )


def dedup_normals_for_sites(sites: Sequence["Site"]) -> np.ndarray:
    """Return ``(n, 3)`` normals for hemisphere-aware dedup (zeros for voids)."""
    if not sites:
        return np.empty((0, 3), dtype=float)
    return np.asarray(
        [
            np.zeros(3, dtype=float)
            if s.kind == "void"
            else np.asarray(s.normal, dtype=float).reshape(3)
            for s in sites
        ],
        dtype=float,
    ).reshape(-1, 3)


def _require_side_policy(side_policy: str) -> SidePolicy:
    """Validate and return *side_policy* as a narrowed :data:`SidePolicy`."""
    if isinstance(side_policy, str) and side_policy in SIDE_POLICY_OPTIONS:
        return cast(SidePolicy, side_policy)
    raise ValueError(f"Unknown side_policy {side_policy!r}")


def _slab_cell_for_2d_pbc(cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Permute *cell* rows so the unique non-periodic axis sits in row 2."""
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    non_p_idx = np.flatnonzero(~pbc_arr)
    if len(non_p_idx) != 1:
        raise ValueError(
            "_slab_cell_for_2d_pbc requires exactly one non-periodic axis, "
            f"got pbc={tuple(bool(x) for x in pbc_arr)}"
        )
    non_p = int(non_p_idx[0])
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
    policy = _require_side_policy(side_policy)
    keep = valid_normals.copy()
    if policy == "all":
        return keep
    n_hat = _slab_outward_normal(positions, _slab_cell_for_2d_pbc(cell, pbc))
    dots = np.zeros(len(unit_normals), dtype=float)
    dots[valid_normals] = np.einsum("ij,j->i", unit_normals[valid_normals], n_hat)
    tol = -_VECTOR_NORM_EPS
    if policy == "positive":
        keep &= dots >= tol
    elif policy == "negative":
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
    "_as_pts64",
    "_ray_exposure_tree_margin",
    "_require_side_policy",
    "_slab_cell_for_2d_pbc",
    "_slab_side_policy_mask",
    "_normals_distinct",
    "anchor_wall_vertex",
    "clearance_monotonic_mask",
    "dedup_normals_for_sites",
    "exposed_lower_band_indices",
    "project_anchor_to_support_plane",
    "project_supported_anchor_with_supports",
    "ray_exposure_mask",
    "shadowed_by_higher_mask",
    "wrap_anchors_with_supports",
    "k_for_radii",
    "batch_clearances",
    "deduplicate_points_hemisphere_aware",
    "_build_periodic_images",
    "_deduplicate_points",
    "_pbc_merge_pair_set",
    "_pbc_pair_min_distances",
    "_periodic_image_offsets",
    "_reduced_basis_tree_for_cell",
    "_reduced_cell_for_pbc",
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

    hout, _ = oriented_slab_heights(positions, cell, face_sign=face_sign_override)
    tol = float(tolerance)
    h_max = float(np.max(hout))
    primary = hout >= (h_max - tol)
    if not include_terrace:
        return primary

    # Steps already inside the primary band (e.g. Δh ≤ tol) stay in primary.
    inward = ~primary
    if not np.any(inward):
        return primary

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


def _image_shell_count(
    spacing: float,
    margin: float,
    *,
    max_n_img: int,
    axis_label: int,
    n_periodic: int,
    caller: str = "_image_shell_count",
) -> int:
    """Return clamped image-shell count for one periodic axis, warning on clamp."""
    eff_m = max(0.0, float(margin)) if np.isfinite(margin) else 0.0
    if not np.isfinite(spacing) or spacing <= 0.0:
        return 1
    raw_n = int(np.ceil((eff_m + _PERIODIC_IMAGE_MARGIN_PAD_ANG) / spacing))
    if raw_n > max_n_img:
        logger.warning(
            "%s clamped axis %d image shell count from %d to %d "
            "(margin=%.3f Å, spacing=%.3f Å, n_periodic=%d)",
            caller,
            axis_label,
            raw_n,
            max_n_img,
            eff_m,
            spacing,
            n_periodic,
        )
    return min(max(1, raw_n), max_n_img)


def _max_image_shells_for_dim(n_periodic: int) -> int:
    """Per-axis image-shell half-width cap for *n_periodic* periodic axes."""
    if n_periodic >= 3:
        return _MAX_IMAGE_SHELLS_PER_AXIS_3D
    if n_periodic == 2:
        return _MAX_IMAGE_SHELLS_PER_AXIS_2D
    return _MAX_IMAGE_SHELLS_PER_AXIS_1D


def _basis_image_offsets(basis_rows: np.ndarray, margin: float) -> np.ndarray:
    """Return Cartesian image offsets ``(n_images, 3)`` for a ``(d, 3)`` periodic basis."""
    b_arr = np.asarray(basis_rows, dtype=float)
    d = int(b_arr.shape[0])
    max_n = _max_image_shells_for_dim(d)
    spacings = _reciprocal_plane_spacings(b_arr)
    n_imgs = [
        _image_shell_count(
            float(sp),
            margin,
            max_n_img=max_n,
            axis_label=dim,
            n_periodic=d,
            caller="_basis_image_offsets",
        )
        for dim, sp in enumerate(spacings)
    ]
    shifts = np.asarray(list(product(*(range(-k, k + 1) for k in n_imgs))), dtype=float)
    return shifts @ b_arr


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
    max_n_img = _max_image_shells_for_dim(n_periodic)
    if n_periodic == 3:
        spacings = _reciprocal_plane_spacings(cell_arr)
    else:
        p_dims = np.flatnonzero(pbc_arr)
        spacings = np.full(3, np.nan, dtype=float)
        spacings[p_dims] = _reciprocal_plane_spacings(cell_arr[p_dims])
    m_raw = np.asarray(margin, dtype=float)
    m_arr = (
        np.full(3, float(m_raw), dtype=float) if m_raw.ndim == 0 else m_raw.reshape(3)
    )
    ranges: list[list[int]] = []
    for dim in range(3):
        if bool(pbc_arr[dim]):
            n_img = _image_shell_count(
                float(spacings[dim]),
                float(m_arr[dim]),
                max_n_img=max_n_img,
                axis_label=dim,
                n_periodic=n_periodic,
                caller="periodic_image_shifts",
            )
            ranges.append(list(range(-n_img, n_img + 1)))
        else:
            ranges.append([0])

    return np.asarray(
        [[i, j, k] for i in ranges[0] for j in ranges[1] for k in ranges[2]],
        dtype=int,
    )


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
    base_k: int = _K_FOR_RADII_BASE_K,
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
    pts = _as_pts64(points)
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
    min_distance: float = 0.0,
    exclude_self_image: bool = False,
) -> np.ndarray:
    """Nearest-neighbour distance per point under the minimum image convention.

    Unresolved points carry ``inf`` rather than raising so callers can apply
    their own fallback. Fewer than two non-periodic points (or fewer than two
    points when ``exclude_self_image=True``) return an empty array.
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
    if n == 0 or (n < 2 and (not has_pbc or exclude_self_image)):
        return np.empty(0, dtype=float)

    if not has_pbc:
        tree = KDTree(pts)
        pts64 = _as_pts64(pts)
        if min_d <= 0.0:
            dists_raw, _ = tree.query(pts64, k=2)
            return np.asarray(dists_raw, dtype=float).reshape(n, 2)[:, 1]
        k = min(n, _MIC_NN_MIN_DIST_INIT_K)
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
    min_self_img = np.inf
    if not exclude_self_image:
        basis_entry = resolve_reduced_periodic_basis(cell_arr, pbc_arr)
        if basis_entry is not None:
            _, _, _, corr_norm_sq = basis_entry
            min_eff = max(_DISTANCE_ZERO_EPS, min_d)
            positive = corr_norm_sq[corr_norm_sq > min_eff * min_eff]
            if positive.size > 0:
                min_self_img = float(np.sqrt(np.min(positive)))

    if n == 1:
        return np.array([min_self_img], dtype=float)

    if n <= _MIC_NN_DIRECT_MAX_POINTS:
        deltas = _minimum_image_cartesian_delta(
            pts[:, None, :] - pts[None, :, :], cell_arr, pbc_arr
        )
        d_sq = np.einsum("ijk,ijk->ij", deltas, deltas)
        np.fill_diagonal(d_sq, np.inf)
        if min_d > 0.0:
            d_sq = np.where(d_sq > min_d * min_d, d_sq, np.inf)
        out = np.sqrt(np.min(d_sq, axis=1))
        if np.isfinite(min_self_img):
            out = np.minimum(out, min_self_img)
        return out

    eff_cell, _ = _reduced_cell_for_pbc(cell_arr, pbc_arr)
    pts = _wrap_cartesian(pts, eff_cell, pbc_arr)
    pbc_init_k = _MIC_NN_PBC_MIN_DIST_INIT_K if min_d > 0.0 else 2
    pts64 = _as_pts64(pts)
    intra_d, _ = KDTree(pts).query(pts64, k=min(n, pbc_init_k))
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
    offsets = _periodic_image_offsets(eff_cell, pbc_arr, resolved_margin)
    short_self_images = sum(
        1
        for off in offsets
        if float(np.linalg.norm(off)) <= resolved_margin + _GEOM_TOL_TINY
    )
    ext = _build_periodic_images(pts, offsets)
    tree = KDTree(ext)
    k = min(len(ext), max(pbc_init_k, short_self_images + 1))
    dists_raw, idxs_raw = tree.query(pts64, k=k)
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
            d_m, i_m = tree.query(_as_pts64(pts[missing]), k=k_full)
            d_m_arr = np.asarray(d_m, dtype=float).reshape(len(missing), -1)
            i_m_arr = np.asarray(i_m, dtype=int).reshape(len(missing), -1)
            valid_m = (i_m_arr % n) != missing[:, None]
            if min_d > 0.0:
                valid_m &= d_m_arr > min_d
            out[missing] = np.where(valid_m, d_m_arr, np.inf).min(axis=1)
    still_missing = np.flatnonzero(
        (~np.isfinite(out)) | (out > resolved_margin + _GEOM_TOL_TINY)
    )
    if len(still_missing) > 0:
        deltas = _minimum_image_cartesian_delta(
            pts[still_missing, None, :] - pts[None, :, :], cell_arr, pbc_arr
        )
        d_sq = np.einsum("ijk,ijk->ij", deltas, deltas)
        d_sq[np.arange(len(still_missing)), still_missing] = np.inf
        if min_d > 0.0:
            d_sq = np.where(d_sq > min_d * min_d, d_sq, np.inf)
        out[still_missing] = np.sqrt(np.min(d_sq, axis=1))
    if np.isfinite(min_self_img):
        out = np.minimum(out, min_self_img)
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


def _first_shell_outward_deltas(
    query_pts: np.ndarray,
    tree: KDTree,
    *,
    shell_tol: float,
    min_radii: np.ndarray | None = None,
    max_tree_radius: float | None = None,
    fallback_positions: np.ndarray | None = None,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``query_pts - mean(first_shell_neighbors)`` per row using *tree*."""
    pts = np.asarray(query_pts, dtype=float).reshape(-1, 3)
    n_pts = len(pts)
    out = np.zeros((n_pts, 3), dtype=float)
    tree_data = np.asarray(tree.data, dtype=float)
    if n_pts == 0 or len(tree_data) == 0:
        return out
    k_shell = min(_SITE_COORD_SHELL_BASE_K, len(tree_data))
    d_raw, idx_raw = tree.query(_as_pts64(pts), k=k_shell)
    d_mat = np.asarray(d_raw, dtype=float).reshape(n_pts, -1)
    idx_mat = np.asarray(idx_raw, dtype=int).reshape(n_pts, -1)
    tol = float(shell_tol)
    for row in range(n_pts):
        d0 = float(d_mat[row, 0])
        r_shell = (
            max(float(min_radii[row]), d0) if min_radii is not None else d0
        ) + tol
        if (
            max_tree_radius is not None
            and r_shell > float(max_tree_radius)
            and fallback_positions is not None
        ):
            deltas = _periodic_delta(pts[row : row + 1] - fallback_positions, cell, pbc)
            dists = np.linalg.norm(deltas, axis=1)
            d_min = float(np.min(dists))
            r_fb = (
                max(float(min_radii[row]), d_min) if min_radii is not None else d_min
            ) + tol
            shell_mask = dists <= r_fb
            out[row] = np.mean(deltas[shell_mask], axis=0)
            continue
        if len(tree_data) > k_shell and float(d_mat[row, -1]) <= r_shell:
            shell_idx = np.asarray(
                tree.query_ball_point(pts[row], r=r_shell), dtype=int
            )
        else:
            shell_idx = idx_mat[row, d_mat[row] <= r_shell]
        if len(shell_idx) > 0:
            out[row] = pts[row] - np.mean(tree_data[shell_idx], axis=0)
    return out


def _is_positive_row_permutation(eff_cell: np.ndarray, cell_arr: np.ndarray) -> bool:
    """Return True if *eff_cell* is a pure row permutation of *cell_arr*."""
    transform = eff_cell @ np.linalg.inv(cell_arr)
    rounded = np.rint(transform)
    if not bool(np.allclose(transform, rounded, atol=_GEOM_TOL_TINY, rtol=0.0)):
        return False
    return bool(
        np.all((rounded == 0.0) | (rounded == 1.0))
        and np.all(np.sum(rounded, axis=0) == 1.0)
        and np.all(np.sum(rounded, axis=1) == 1.0)
    )


def _reduced_cell_for_pbc(
    cell: np.ndarray,
    pbc: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Return ``(eff_cell, cell_changed)`` with Gauss/Minkowski-reduced periodic rows.

    Preserves 2D slab-normal orientation when reducing 2D-periodic cells.
    ``cell_changed`` is False when *eff_cell* is a pure positive row permutation
    of *cell* (so both cells share the exact same unit parallelepiped).
    """
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    if not np.any(pbc_arr) or not cell_has_volume(cell_arr):
        return cell_arr, False
    basis_entry = resolve_reduced_periodic_basis(cell_arr, pbc_arr)
    if basis_entry is None:
        return cell_arr, False
    b_red = basis_entry[0]
    n_periodic = int(np.count_nonzero(pbc_arr))
    if n_periodic == 3 and b_red.shape == (3, 3):
        eff_cell = b_red.copy()
    elif n_periodic == 2 and b_red.shape == (2, 3):
        eff_cell = cell_arr.copy()
        eff_cell[pbc_arr] = b_red
        n_orig = _slab_normal(_slab_cell_for_2d_pbc(cell_arr, pbc_arr))
        n_eff = _slab_normal(_slab_cell_for_2d_pbc(eff_cell, pbc_arr))
        if float(np.dot(n_eff, n_orig)) < 0.0:
            p_idx = np.flatnonzero(pbc_arr)
            eff_cell[int(p_idx[1])] = -eff_cell[int(p_idx[1])]
    else:
        return cell_arr, False
    return eff_cell, not _is_positive_row_permutation(eff_cell, cell_arr)


def _reduced_basis_tree_for_cell(
    pos_eff: np.ndarray,
    eff_cell: np.ndarray,
    target_cell: np.ndarray,
    pbc: np.ndarray,
    margin: float,
) -> KDTree:
    """Build KDTree of reduced-basis images covering *target_cell* + *margin*."""
    pos = np.asarray(pos_eff, dtype=float).reshape(-1, 3)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    eff_arr = np.asarray(eff_cell, dtype=float)
    tgt_arr = np.asarray(target_cell, dtype=float)
    if len(pos) == 0 or not np.any(pbc_arr) or not cell_has_volume(eff_arr):
        return KDTree(pos)
    # Project strictly onto the periodic subspace (matching wrap_cartesian) so a
    # tilted non-periodic axis never shifts periodic image ranges.
    p_dims = np.flatnonzero(pbc_arr)
    d = len(p_dims)
    eff_p = eff_arr[p_dims]
    tgt_p = tgt_arr[p_dims]
    inv_g_eff = _invert_gram(eff_p)
    if inv_g_eff is None:
        return KDTree(pos)
    pinv_eff = eff_p.T @ inv_g_eff
    spacings = _reciprocal_plane_spacings(eff_p)
    corners_p = np.asarray(list(product((0.0, 1.0), repeat=d)), dtype=float)
    corners_eff = (corners_p @ tgt_p) @ pinv_eff
    pos_eff_frac = pos @ pinv_eff
    eff_m = max(0.0, float(margin)) if np.isfinite(margin) else 0.0
    axis_ranges: list[range] = []
    for k in range(d):
        f_lo = float(np.min(corners_eff[:, k]))
        f_hi = float(np.max(corners_eff[:, k]))
        p_lo = float(np.min(pos_eff_frac[:, k]))
        p_hi = float(np.max(pos_eff_frac[:, k]))
        spacing = float(spacings[k])
        pad = (
            (eff_m + _PERIODIC_IMAGE_MARGIN_PAD_ANG) / spacing
            if np.isfinite(spacing) and spacing > 0.0
            else 1.0
        )
        axis_ranges.append(
            range(int(np.floor(f_lo - p_hi - pad)), int(np.ceil(f_hi - p_lo + pad)) + 1)
        )
    shifts_p = np.asarray(list(product(*axis_ranges)), dtype=int)
    if len(shifts_p) > _REDUCED_TREE_PRUNE_MIN_SHIFTS:
        inv_g_tgt = _invert_gram(tgt_p)
        if inv_g_tgt is not None:
            pinv_tgt = tgt_p.T @ inv_g_tgt
            tgt_spacings = _reciprocal_plane_spacings(tgt_p)
            t_inv = eff_p @ pinv_tgt
            pos_tgt_frac = pos @ pinv_tgt
            shift_tgt = shifts_p.astype(float) @ t_inv
            keep = np.ones(len(shifts_p), dtype=bool)
            for k in range(d):
                sp = float(tgt_spacings[k])
                if np.isfinite(sp) and sp > 0.0:
                    tgt_pad = (eff_m + _PERIODIC_IMAGE_MARGIN_PAD_ANG) / sp
                    pt_lo = float(np.min(pos_tgt_frac[:, k]))
                    pt_hi = float(np.max(pos_tgt_frac[:, k]))
                    keep &= (shift_tgt[:, k] + pt_hi >= -tgt_pad) & (
                        shift_tgt[:, k] + pt_lo <= 1.0 + tgt_pad
                    )
            if np.any(keep):
                shifts_p = shifts_p[keep]
    cart_offsets = shifts_p.astype(float) @ eff_p
    extended = _build_periodic_images(pos, cart_offsets)
    return KDTree(extended)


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

    Uses the Gauss/Minkowski-reduced periodic basis on sheared cells so
    boundary candidates never suffer image-shell clamping.
    """
    pos = np.asarray(positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    if not np.any(pbc_arr) or not cell_has_volume(cell_arr) or len(pos) == 0:
        return KDTree(pos)
    eff_cell, cell_changed = _reduced_cell_for_pbc(cell_arr, pbc_arr)
    if cell_changed:
        return _reduced_basis_tree_for_cell(
            _wrap_cartesian(pos, eff_cell, pbc_arr),
            eff_cell,
            cell_arr,
            pbc_arr,
            float(max_distance),
        )
    tree, _ = periodic_accessibility_tree_with_shifts(
        pos, cell_arr, pbc_arr, max_distance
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
        key = (
            round(float(v[0]), PERIODIC_OFFSET_DEDUP_DECIMALS),
            round(float(v[1]), PERIODIC_OFFSET_DEDUP_DECIMALS),
            round(float(v[2]), PERIODIC_OFFSET_DEDUP_DECIMALS),
        )
        neg = (-key[0] + 0.0, -key[1] + 0.0, -key[2] + 0.0)
        if neg in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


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
    all_pts = _build_periodic_images(pts, _half_space_offsets(image_offsets))
    hits = KDTree(pts).query_ball_tree(KDTree(all_pts), r=r)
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


def _prepare_periodic_dedup_pts(
    pts: np.ndarray,
    tol: float,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
) -> tuple[np.ndarray, list[np.ndarray] | None]:
    """Wrap *pts* into the Gauss-reduced cell and return covering image offsets if periodic."""
    if cell is not None and pbc is not None:
        cell_arr = np.asarray(cell, dtype=float)
        pbc_arr = np.asarray(pbc, dtype=bool)
        if np.any(pbc_arr) and cell_has_volume(cell_arr):
            eff_cell, _ = _reduced_cell_for_pbc(cell_arr, pbc_arr)
            return (
                wrap_if_periodic(pts, eff_cell, pbc_arr),
                _periodic_image_offsets(eff_cell, pbc_arr, tol),
            )
    return pts, None


def _deduplicate_points(
    points: np.ndarray,
    tolerance: float,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean keep-mask via transitive union-find spatial clustering.

    Merges connected components of points within *tolerance* (PBC-aware when
    *cell* and *pbc* define a periodic volume) and keeps the lowest-index
    representative in each component. Order-independent for pure spatial dedup;
    contrast with :func:`deduplicate_points_hemisphere_aware`, which uses
    non-transitive greedy suppression to preserve opposing surface normals and
    fingerprint/group distinctions.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.ones(0, dtype=bool)
    tol = float(tolerance)
    pts, offsets = _prepare_periodic_dedup_pts(pts, tol, cell, pbc)
    merge_set = _pbc_merge_pair_set(pts, tol, image_offsets=offsets)
    components = _union_find_cluster(n, list(merge_set))
    keep = np.zeros(n, dtype=bool)
    for comp in components:
        keep[min(comp)] = True
    return keep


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

    Walks points in input order, keeping each non-suppressed representative and
    suppressing later neighbours within *tolerance* whose normals are not
    distinct (see :func:`_normals_distinct`) and that satisfy optional
    *group_keys* (exact equality) or *pair_compatible* ``(i, j) -> bool``
    predicates (e.g. ±1 distance-bin fingerprint matching). Because normal
    separation and ±1-bin compatibility are non-transitive, this uses greedy
    suppression rather than the transitive union-find clustering in
    :func:`_deduplicate_points`.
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
    pts, offsets = _prepare_periodic_dedup_pts(pts, tol, cell, pbc)
    lo, hi, _ = _pbc_origin_pair_arrays(
        pts,
        tol + _DISTANCE_ZERO_EPS,
        image_offsets=offsets,
        return_dists=False,
    )
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for ii, jj in zip(lo.tolist(), hi.tolist(), strict=True):
        if group_keys is not None and group_keys[ii] != group_keys[jj]:
            continue
        if pair_compatible is not None and not pair_compatible(ii, jj):
            continue
        neighbors[ii].append(jj)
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


def anchor_wall_vertex(
    xyz: np.ndarray,
    normal: np.ndarray,
    support_positions: np.ndarray,
    *,
    snap_planar_centroid: bool = False,
) -> np.ndarray:
    """Anchor a wall site on its atom (1), midpoint (2), or max-support plane (>=3)."""
    supp = np.asarray(support_positions, dtype=float).reshape(-1, 3)
    if len(supp) == 0:
        return np.asarray(xyz, dtype=float).reshape(3).copy()
    if len(supp) == 1:
        return supp[0].copy()
    if len(supp) == 2:
        return 0.5 * (supp[0] + supp[1])
    anchor = project_anchor_to_support_plane(xyz, normal, supp)
    if snap_planar_centroid:
        centroid = np.mean(supp, axis=0)
        if (
            float(np.linalg.norm(anchor - centroid)) < _GEOM_TOL_FINE
            and float(
                np.max(np.abs((supp - centroid) @ np.asarray(normal, dtype=float)))
            )
            < _GEOM_TOL_FINE
        ):
            return centroid
    return anchor


def wrap_anchors_with_supports(
    anchors: np.ndarray,
    supports: Sequence[np.ndarray],
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Wrap *anchors* into the periodic cell and shift each support array by the same delta."""
    raw = np.asarray(anchors, dtype=float).reshape(-1, 3)
    wrapped = wrap_if_periodic(raw, cell, pbc)
    deltas = wrapped - raw
    shifted = [
        np.asarray(supp, dtype=float) + deltas[i] for i, supp in enumerate(supports)
    ]
    return wrapped, shifted, deltas


def project_supported_anchor_with_supports(
    xyz: np.ndarray,
    normal: np.ndarray,
    positions: np.ndarray,
    support: np.ndarray | list[int] | tuple[int, ...],
    *,
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project *xyz* onto its MIC support plane and return ``(anchor, supp)``."""
    vert = np.asarray(xyz, dtype=float).reshape(3).copy()
    pos = np.asarray(positions, dtype=float)
    supp = np.empty((0, 3), dtype=float)
    delta = 0.0
    for _ in range(_SUPPORT_PLANE_MAX_ITERS):
        supp = mic_support_positions(vert, pos, support, cell=cell, pbc=pbc)
        if len(supp) == 0:
            return vert, supp
        updated = project_anchor_to_support_plane(vert, normal, supp)
        delta = float(np.linalg.norm(updated - vert))
        if delta <= _SUPPORT_PLANE_CONVERGE_EPS:
            return updated, supp
        vert = updated
    logger.warning(
        "project_supported_anchor_with_supports did not converge within %d "
        "iterations (final residual=%.3e Å)",
        _SUPPORT_PLANE_MAX_ITERS,
        delta,
    )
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
    backend (site_topology / site_ligands) both feed their clearance matrices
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
    step: float = _EXPOSURE_STEP_SKIN_FRACTION,
    n_steps: int = _EXPOSURE_STEPS_OPEN,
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
        req_margin = _ray_exposure_tree_margin(radii_arr, ray_span=ray_span)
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
        d_raw, i_raw = use_tree.query(_as_pts64(flat_pts), k=k_query)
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
        row_ok = np.all(np.isfinite(clear), axis=1) & np.all(
            clear <= d_arr[..., -1] - max_r + _DISTANCE_ZERO_EPS, axis=1
        )
        if has_pbc:
            row_ok &= np.all(clear <= margin - max_r + _DISTANCE_ZERO_EPS, axis=1)
        if bool(np.all(row_ok)):
            return clearance_monotonic_mask(clear, tolerance=tolerance)
        bad_rows = np.flatnonzero(~row_ok)
    else:
        clear = np.empty((n, n_steps_i + 1), dtype=float)
        bad_rows = np.arange(n, dtype=int)
    denom = max(1, (n_steps_i + 1) * n_fw)
    chunk_size = max(1, _RAY_EXPOSURE_MAX_PAIRS // denom)
    for start in range(0, len(bad_rows), chunk_size):
        sel = bad_rows[start : start + chunk_size]
        pts = (
            origins_arr[sel, None, :]
            + steps[None, :, None] * float(step) * normals_arr[sel, None, :]
        )
        delta = _periodic_delta(
            pts[:, :, None, :] - framework_arr[None, None, :, :], cell, pbc
        )
        dist = np.linalg.norm(delta, axis=-1) - radii_arr.reshape(1, 1, -1)
        if excluded is not None:
            for local_i, row_idx in enumerate(sel):
                for ex in excluded[int(row_idx)]:
                    if 0 <= int(ex) < n_fw:
                        dist[local_i, :, int(ex)] = np.inf
        clear[sel] = np.min(dist, axis=-1)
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
    higher_pos = pos[higher]
    radius = _EXPOSED_SHADOW_NN_SCALE * float(median_nn)
    chunk_size = max(1, _RAY_EXPOSURE_MAX_PAIRS // max(1, len(higher)))
    out = np.zeros(len(cand), dtype=bool)
    for start in range(0, len(cand), chunk_size):
        stop = min(start + chunk_size, len(cand))
        delta = _periodic_delta(
            pos[cand[start:stop]][:, None, :] - higher_pos[None, :, :], cell, pbc
        )
        along = np.einsum("ijk,k->ij", delta, n_hat)
        lateral = delta - along[:, :, None] * n_hat.reshape(1, 1, 3)
        lat = np.linalg.norm(lateral, axis=-1)
        # Candidate minus higher: a higher atom has a negative normal component.
        above = along < -_SURFACE_NORMAL_FALLBACK_NORM_EPS
        out[start:stop] = np.any((lat <= radius) & above, axis=1)
    return out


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
    hout, face_sign = oriented_slab_heights(pos, cell, face_sign=face_sign_override)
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
