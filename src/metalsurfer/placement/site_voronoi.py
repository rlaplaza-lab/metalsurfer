"""3D periodic Voronoi free-volume voids for porous frameworks."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from scipy.spatial import KDTree, Voronoi

from .._numeric_defaults import (
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
)
from .._utils import cell_has_volume
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from .geometry import framework_radii_from_symbols
from .site_coords import (
    _build_periodic_images,
    _deduplicate_points,
    _periodic_image_offsets,
    _reciprocal_plane_spacings,
    batch_clearances,
    wrap_if_periodic,
)

logger = logging.getLogger(__name__)

_VOID_RIDGE_MAX_SUBDIVISIONS: int = 4
_VOID_PRIMARY_CELL_FRAC_PAD: float = 0.20


def generate_voronoi_void_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    symbols: Sequence[str],
    framework_radii: np.ndarray | None = None,
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE,
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    dedup_tolerance: float = _VORONOI_DEDUP_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, KDTree | None, float]:
    """Enumerate 3D periodic Voronoi free-volume pore centres.

    Returns ``(vertices, nn_dists, clearances, tree, margin)``. Every emitted
    vertex has per-element radius-subtracted clearance
    ``min_i (||x - R_i|| - r_i) >= void_min_clearance`` and (when
    *void_max_distance* is set) centre-to-centre nearest-atom distance
    ``<= void_max_distance``. Long channel ridges (> ``2 * void_min_clearance``)
    are subdivided directly along raw Voronoi ridge segments (handling
    periodic-boundary crossings and 1-vertex-per-cell channels without MIC
    folding).
    """
    empty = (
        np.empty((0, 3), dtype=float),
        np.empty(0, dtype=float),
        np.empty(0, dtype=float),
        None,
        0.0,
    )
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    if len(pos) == 0 or not bool(np.all(pbc_arr)) or not cell_has_volume(cell_arr):
        return empty

    min_clear = float(void_min_clearance)
    if not np.isfinite(min_clear) or min_clear <= 0.0:
        raise ValueError(
            f"void_min_clearance must be finite and > 0, got {void_min_clearance!r}"
        )

    pos = wrap_if_periodic(pos, cell_arr, pbc_arr)
    radii = (
        np.asarray(framework_radii, dtype=float)
        if framework_radii is not None
        else framework_radii_from_symbols(list(symbols))
    )
    max_r = float(np.max(radii))
    spacings = _reciprocal_plane_spacings(cell_arr)
    # Per-axis margins avoid quadratic/cubic replica blow-up on anisotropic MOFs.
    min_req = min_clear + max_r
    if void_max_distance is not None:
        min_req = max(min_req, float(void_max_distance))
    per_axis_margin = np.maximum(0.5 * spacings, min_req) + float(dedup_tolerance)
    # Guaranteed isotropic coverage across all 3 axes (smallest per-axis margin).
    extension_margin = float(np.min(per_axis_margin))
    image_offsets = _periodic_image_offsets(cell_arr, pbc_arr, per_axis_margin)
    extended = _build_periodic_images(pos, cell_arr, pbc_arr, offsets=image_offsets)
    if len(extended) < 4:
        return empty

    try:
        vor = Voronoi(extended)
    except (ValueError, RuntimeError) as exc:
        logger.debug("Voronoi computation failed (%s); returning no void sites", exc)
        return empty

    tree = KDTree(extended)
    raw_vertices = np.asarray(vor.vertices, dtype=float)
    if len(raw_vertices) == 0:
        return (*empty[:3], tree, extension_margin)

    finite_mask = np.all(np.isfinite(raw_vertices), axis=1)
    if not np.any(finite_mask):
        return (*empty[:3], tree, extension_margin)

    inv_cell = np.linalg.inv(cell_arr)
    finite_idx = np.nonzero(finite_mask)[0]
    finite_verts = raw_vertices[finite_mask]
    frac = finite_verts @ inv_cell
    pad = _VOID_PRIMARY_CELL_FRAC_PAD
    near_primary = np.all((frac >= -pad) & (frac <= 1.0 + pad), axis=1)
    if not np.any(near_primary):
        return (*empty[:3], tree, extension_margin)

    near_raw_idx = finite_idx[near_primary]
    near_frac = frac[near_primary]
    wrapped = wrap_if_periodic(
        finite_verts[near_primary], cell_arr, pbc_arr, inv_cell=inv_cell
    )
    clears, nn_cand = batch_clearances(wrapped, tree, radii, len(pos), return_nn=True)
    acc = clears >= min_clear - 1e-9
    if void_max_distance is not None:
        acc &= nn_cand <= float(void_max_distance) + 1e-9
    if not np.any(acc):
        return (*empty[:3], tree, extension_margin)

    acc_raw_idx = near_raw_idx[acc]
    acc_frac = near_frac[acc]
    wrapped = wrapped[acc]
    clears = clears[acc]
    nn_cand = nn_cand[acc]

    # Subdivide long raw Voronoi ridges touching accepted primary-cell vertices.
    # Operating directly on raw Voronoi vertex coordinates handles boundary-crossing
    # ridges, 1-vertex-per-cell channels (k0 == k1), and ridges > L/2 without MIC
    # folding.
    all_v = wrapped
    all_c = clears
    all_nn = nn_cand
    target_spacing = 2.0 * min_clear
    if target_spacing > _DISTANCE_ZERO_EPS:
        in_primary_acc = set(
            int(acc_raw_idx[i])
            for i in np.nonzero(
                np.all((acc_frac >= -1e-6) & (acc_frac <= 1.0 + 1e-6), axis=1)
            )[0]
        )
        if not in_primary_acc:
            in_primary_acc = {int(v) for v in acc_raw_idx}
        raw_edges: set[tuple[int, int]] = set()
        for ridge in vor.ridge_vertices:
            n_rv = len(ridge)
            if n_rv < 2 or not any(v in in_primary_acc for v in ridge):
                continue
            for idx_r in range(n_rv):
                r0 = int(ridge[idx_r])
                r1 = (
                    int(ridge[(idx_r + 1) % n_rv])
                    if (idx_r + 1 < n_rv or n_rv >= 3)
                    else -1
                )
                if r0 < 0 or r1 < 0 or r0 == r1:
                    continue
                if not (finite_mask[r0] and finite_mask[r1]):
                    continue
                if r0 not in in_primary_acc and r1 not in in_primary_acc:
                    continue
                raw_edges.add((r0, r1) if r0 < r1 else (r1, r0))

        # Require BOTH endpoints of a subdivided ridge to pass void acceptance
        # gates so ridges leading to rejected wall/outer vertices are skipped.
        accepted_endpoints: set[int] = {int(v) for v in acc_raw_idx}
        extra_endpoints = sorted(
            {ep for edge in raw_edges for ep in edge if ep not in accepted_endpoints}
        )
        if extra_endpoints:
            ep_wrapped = wrap_if_periodic(
                raw_vertices[extra_endpoints], cell_arr, pbc_arr, inv_cell=inv_cell
            )
            ep_clears, ep_nn = batch_clearances(
                ep_wrapped, tree, radii, len(pos), return_nn=True
            )
            ep_ok = ep_clears >= min_clear - 1e-9
            if void_max_distance is not None:
                ep_ok &= ep_nn <= float(void_max_distance) + 1e-9
            for ep_idx, ok in zip(extra_endpoints, ep_ok, strict=True):
                if bool(ok):
                    accepted_endpoints.add(ep_idx)

        mid_pts: list[np.ndarray] = []
        for r0, r1 in sorted(raw_edges):
            if r0 not in accepted_endpoints or r1 not in accepted_endpoints:
                continue
            v0 = raw_vertices[r0]
            edge_vec = raw_vertices[r1] - v0
            edge_len = float(np.linalg.norm(edge_vec))
            if edge_len <= target_spacing:
                continue
            n_sub = min(int(edge_len / target_spacing), _VOID_RIDGE_MAX_SUBDIVISIONS)
            for s in range(1, n_sub + 1):
                t = s / (n_sub + 1)
                mid_pts.append(v0 + t * edge_vec)
        if mid_pts:
            mid_arr = wrap_if_periodic(
                np.asarray(mid_pts, dtype=float), cell_arr, pbc_arr, inv_cell=inv_cell
            )
            mid_clears, mid_nn = batch_clearances(
                mid_arr, tree, radii, len(pos), return_nn=True
            )
            mid_ok = mid_clears >= min_clear - 1e-9
            if void_max_distance is not None:
                mid_ok &= mid_nn <= float(void_max_distance) + 1e-9
            if np.any(mid_ok):
                all_v = np.vstack([all_v, mid_arr[mid_ok]])
                all_c = np.concatenate([all_c, mid_clears[mid_ok]])
                all_nn = np.concatenate([all_nn, mid_nn[mid_ok]])

    order = np.argsort(-all_c, kind="stable")
    all_v = all_v[order]
    all_c = all_c[order]
    all_nn = all_nn[order]
    tol = float(dedup_tolerance)
    dedup_offsets = _periodic_image_offsets(cell_arr, pbc_arr, tol)
    keep = _deduplicate_points(
        all_v, tol, cell=cell_arr, pbc=pbc_arr, image_offsets=dedup_offsets
    )
    return all_v[keep], all_nn[keep], all_c[keep], tree, extension_margin
