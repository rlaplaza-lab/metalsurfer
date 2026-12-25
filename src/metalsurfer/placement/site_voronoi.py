"""3D periodic Voronoi free-volume voids for porous frameworks."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from scipy.spatial import KDTree, QhullError, Voronoi

from .._geom_pbc import _cached_reduced_periodic_basis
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
    periodic_accessibility_tree,
    wrap_if_periodic,
)

logger = logging.getLogger(__name__)

_VOID_RIDGE_MAX_SUBDIVISIONS: int = 4
_VOID_PRIMARY_CELL_FRAC_PAD: float = 0.20
_VOID_GATE_TOL_ANG: float = 1e-9
_VOID_PRIMARY_CELL_EPS: float = 1e-6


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

    basis_entry = _cached_reduced_periodic_basis(cell_arr, pbc_arr)
    eff_cell = (
        basis_entry[0]
        if basis_entry is not None and basis_entry[0].shape == (3, 3)
        else cell_arr
    )
    cell_changed = not bool(np.allclose(eff_cell, cell_arr))
    pos_orig = pos
    pos = wrap_if_periodic(pos_orig, eff_cell, pbc_arr)
    radii = (
        np.asarray(framework_radii, dtype=float)
        if framework_radii is not None
        else framework_radii_from_symbols(list(symbols))
    )
    if len(radii) != len(pos):
        raise ValueError(
            f"framework_radii length ({len(radii)}) must match positions length ({len(pos)})"
        )
    max_r = float(np.max(radii))
    spacings = _reciprocal_plane_spacings(eff_cell)
    # Per-axis margins avoid quadratic/cubic replica blow-up on anisotropic MOFs,
    # while using the reduced basis prevents missed images on sheared 3D cells.
    min_req = min_clear + max_r
    if void_max_distance is not None:
        min_req = max(min_req, float(void_max_distance))
    per_axis_margin = np.maximum(0.5 * spacings, min_req) + float(dedup_tolerance)
    # Guaranteed isotropic coverage across all 3 axes (smallest per-axis margin).
    extension_margin = float(np.min(per_axis_margin))
    image_offsets = _periodic_image_offsets(eff_cell, pbc_arr, per_axis_margin)
    extended = _build_periodic_images(pos, eff_cell, pbc_arr, offsets=image_offsets)
    if len(extended) < 4:
        return empty

    try:
        vor = Voronoi(extended)
    except QhullError as exc:
        logger.debug("Voronoi computation failed (%s); returning no void sites", exc)
        return empty

    tree = KDTree(extended)
    ret_tree = (
        periodic_accessibility_tree(
            pos_orig, cell_arr, pbc_arr, max_distance=extension_margin
        )
        if cell_changed
        else tree
    )
    ret_margin = extension_margin
    raw_vertices = np.asarray(vor.vertices, dtype=float)
    if len(raw_vertices) == 0:
        return (*empty[:3], ret_tree, ret_margin)

    finite_mask = np.all(np.isfinite(raw_vertices), axis=1)
    if not np.any(finite_mask):
        return (*empty[:3], ret_tree, ret_margin)

    inv_eff = np.linalg.inv(eff_cell)
    finite_idx = np.nonzero(finite_mask)[0]
    finite_verts = raw_vertices[finite_mask]
    frac = finite_verts @ inv_eff
    pad = _VOID_PRIMARY_CELL_FRAC_PAD
    near_primary = np.all((frac >= -pad) & (frac <= 1.0 + pad), axis=1)
    if not np.any(near_primary):
        return (*empty[:3], ret_tree, ret_margin)

    def _eval_void_gate(
        raw_pts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        wrapped_pts = wrap_if_periodic(raw_pts, eff_cell, pbc_arr, inv_cell=inv_eff)
        cand_clears, cand_nn = batch_clearances(
            wrapped_pts, tree, radii, len(pos), return_nn=True
        )
        ok = cand_clears >= min_clear - _VOID_GATE_TOL_ANG
        if void_max_distance is not None:
            ok &= cand_nn <= float(void_max_distance) + _VOID_GATE_TOL_ANG
        return wrapped_pts, cand_clears, cand_nn, ok

    near_raw_idx = finite_idx[near_primary]
    near_frac = frac[near_primary]
    wrapped, clears, nn_cand, acc = _eval_void_gate(finite_verts[near_primary])
    if not np.any(acc):
        return (*empty[:3], ret_tree, ret_margin)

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
                np.all(
                    (acc_frac >= -_VOID_PRIMARY_CELL_EPS)
                    & (acc_frac <= 1.0 + _VOID_PRIMARY_CELL_EPS),
                    axis=1,
                )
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
            _, _, _, ep_ok = _eval_void_gate(raw_vertices[extra_endpoints])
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
            mid_arr, mid_clears, mid_nn, mid_ok = _eval_void_gate(
                np.asarray(mid_pts, dtype=float)
            )
            if np.any(mid_ok):
                all_v = np.vstack([all_v, mid_arr[mid_ok]])
                all_c = np.concatenate([all_c, mid_clears[mid_ok]])
                all_nn = np.concatenate([all_nn, mid_nn[mid_ok]])

    order = np.argsort(-all_c, kind="stable")
    all_v = all_v[order]
    all_c = all_c[order]
    all_nn = all_nn[order]
    tol = float(dedup_tolerance)
    dedup_offsets = _periodic_image_offsets(eff_cell, pbc_arr, tol)
    keep = _deduplicate_points(
        all_v, tol, cell=eff_cell, pbc=pbc_arr, image_offsets=dedup_offsets
    )
    out_v = all_v[keep]
    if cell_changed:
        out_v = wrap_if_periodic(out_v, cell_arr, pbc_arr)
    return out_v, all_nn[keep], all_c[keep], ret_tree, ret_margin
