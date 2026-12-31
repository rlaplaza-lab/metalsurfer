"""3D periodic Voronoi free-volume voids for porous frameworks."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from itertools import chain

import numpy as np
from scipy.spatial import KDTree, QhullError, Voronoi

from .._geom_pbc import build_periodic_images, reciprocal_plane_spacings
from .._numeric_defaults import (
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
)
from .._utils import cell_has_volume
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _GEOM_TOL_FINE,
    _GEOM_TOL_TINY,
    _PERIODIC_IMAGE_MARGIN_PAD_ANG,
    _SITE_DEDUP_TOLERANCE_ANG,
    _SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
)
from .cutoffs import tabulated_radii
from .geometry import _normalize_rows
from .site_coords import (
    _deduplicate_points,
    _first_shell_outward_deltas,
    _periodic_image_offsets,
    _reduced_basis_tree_for_cell,
    _reduced_cell_for_pbc,
    batch_clearances,
    wrap_if_periodic,
)

logger = logging.getLogger(__name__)

_VOID_RIDGE_MAX_SUBDIVISIONS: int = 4
_VOID_PRIMARY_CELL_FRAC_PAD: float = 0.20


def _subdivide_void_ridges(
    vor: Voronoi,
    raw_vertices: np.ndarray,
    finite_mask: np.ndarray,
    acc_raw_idx: np.ndarray,
    acc_frac: np.ndarray,
    target_spacing: float,
    eval_void_gate: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Subdivide long raw Voronoi ridges touching accepted primary-cell vertices."""
    if target_spacing <= _DISTANCE_ZERO_EPS:
        return None
    in_primary_mask = np.all(
        (acc_frac >= -_GEOM_TOL_FINE) & (acc_frac <= 1.0 + _GEOM_TOL_FINE), axis=1
    )
    in_primary_acc: set[int] = set(acc_raw_idx[in_primary_mask].tolist()) or set(
        acc_raw_idx.tolist()
    )
    raw_edges: set[tuple[int, int]] = set()
    for ridge in vor.ridge_vertices:
        n_rv = len(ridge)
        if n_rv < 2 or in_primary_acc.isdisjoint(ridge):
            continue
        for idx_r in range(n_rv - (n_rv == 2)):
            r0, r1 = int(ridge[idx_r]), int(ridge[(idx_r + 1) % n_rv])
            if (
                min(r0, r1) < 0
                or r0 == r1
                or not (finite_mask[r0] and finite_mask[r1])
                or in_primary_acc.isdisjoint((r0, r1))
            ):
                continue
            raw_edges.add((min(r0, r1), max(r0, r1)))

    # Require BOTH endpoints of a subdivided ridge to pass void acceptance gates.
    accepted_endpoints: set[int] = set(acc_raw_idx.tolist())
    extra_endpoints = sorted(set(chain.from_iterable(raw_edges)) - accepted_endpoints)
    if extra_endpoints:
        _, _, _, ep_ok = eval_void_gate(raw_vertices[extra_endpoints])
        accepted_endpoints.update(
            np.asarray(extra_endpoints, dtype=int)[ep_ok].tolist()
        )

    mid_pts: list[np.ndarray] = []
    for r0, r1 in sorted(raw_edges):
        if not accepted_endpoints.issuperset((r0, r1)):
            continue
        v0 = raw_vertices[r0]
        edge_vec = raw_vertices[r1] - v0
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len <= target_spacing:
            continue
        n_sub = min(int(edge_len / target_spacing), _VOID_RIDGE_MAX_SUBDIVISIONS)
        mid_pts.extend(v0 + (s / (n_sub + 1)) * edge_vec for s in range(1, n_sub + 1))
    if not mid_pts:
        return None
    mid_arr, mid_clears, mid_nn, mid_ok = eval_void_gate(
        np.asarray(mid_pts, dtype=float)
    )
    if not np.any(mid_ok):
        return None
    return mid_arr[mid_ok], mid_clears[mid_ok], mid_nn[mid_ok]


def _voronoi_cage_shell_normals(
    verts: np.ndarray,
    nn_dists: np.ndarray,
    tree: KDTree | None,
) -> np.ndarray:
    """Compute deterministic first-coordination-shell normals in *tree*'s frame."""
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(verts), 1))
    if len(verts) == 0 or tree is None or len(tree.data) == 0:
        return normals
    raw = _first_shell_outward_deltas(
        verts,
        tree,
        shell_tol=_SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
        min_radii=nn_dists,
    )
    unit = _normalize_rows(raw, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS)
    valid = np.linalg.norm(unit, axis=1) > 0.0
    normals[valid] = unit[valid]
    return normals


def generate_voronoi_void_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    symbols: Sequence[str],
    framework_radii: np.ndarray | None = None,
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE,
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, KDTree | None, float]:
    """Enumerate 3D periodic Voronoi free-volume pore centres and cage normals.

    Returns ``(vertices, nn_dists, clearances, normals, tree, margin)``. Every
    emitted vertex has per-element radius-subtracted clearance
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
        np.empty((0, 3), dtype=float),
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

    eff_cell, cell_changed = _reduced_cell_for_pbc(cell_arr, pbc_arr)
    pos = wrap_if_periodic(pos, eff_cell, pbc_arr)
    if framework_radii is not None:
        radii = np.asarray(framework_radii, dtype=float)
        if radii.ndim != 1 or radii.shape[0] != len(pos):
            raise ValueError(
                f"framework_radii must be 1D with length {len(pos)}, "
                f"got shape {radii.shape}"
            )
    else:
        if len(symbols) != len(pos):
            raise ValueError(
                f"symbols length ({len(symbols)}) must match positions length ({len(pos)})"
            )
        radii = tabulated_radii(list(symbols), kind="covalent")
    max_r = float(np.max(radii))
    spacings = reciprocal_plane_spacings(eff_cell)
    # Per-axis margins avoid quadratic/cubic replica blow-up on anisotropic MOFs,
    # while using the reduced basis prevents missed images on sheared 3D cells.
    min_req = min_clear + max_r
    if void_max_distance is not None:
        min_req = max(min_req, float(void_max_distance))
    per_axis_margin = np.maximum(0.5 * spacings, min_req) + float(
        _PERIODIC_IMAGE_MARGIN_PAD_ANG
    )
    # Guaranteed isotropic coverage across all 3 axes (smallest per-axis margin).
    extension_margin = float(np.min(per_axis_margin))
    image_offsets = _periodic_image_offsets(eff_cell, pbc_arr, per_axis_margin)
    extended = build_periodic_images(pos, image_offsets)
    if len(extended) < 4:
        return empty

    try:
        vor = Voronoi(extended)
    except QhullError as exc:
        logger.debug("Voronoi computation failed (%s); returning no void sites", exc)
        return empty

    tree = KDTree(extended)

    def _build_return_tree(nn_vals: np.ndarray | None) -> tuple[KDTree, float]:
        if not cell_changed:
            return tree, extension_margin
        ret_margin = float(np.max(per_axis_margin))
        if nn_vals is not None and len(nn_vals) > 0:
            ret_margin = max(
                ret_margin,
                float(np.max(nn_vals)) + float(_SITE_NEIGHBOR_ABS_TOL_ANGSTROM),
            )
        return (
            _reduced_basis_tree_for_cell(pos, eff_cell, cell_arr, pbc_arr, ret_margin),
            ret_margin,
        )

    raw_vertices = np.asarray(vor.vertices, dtype=float).reshape(-1, 3)
    finite_mask = np.all(np.isfinite(raw_vertices), axis=1)
    if not np.any(finite_mask):
        ret_tree, ret_margin = _build_return_tree(None)
        return (*empty[:4], ret_tree, ret_margin)

    inv_eff = np.linalg.inv(eff_cell)
    finite_idx = np.nonzero(finite_mask)[0]
    finite_verts = raw_vertices[finite_mask]
    frac = finite_verts @ inv_eff
    pad = _VOID_PRIMARY_CELL_FRAC_PAD
    near_primary = np.all((frac >= -pad) & (frac <= 1.0 + pad), axis=1)
    if not np.any(near_primary):
        ret_tree, ret_margin = _build_return_tree(None)
        return (*empty[:4], ret_tree, ret_margin)

    def _eval_void_gate(
        raw_pts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        wrapped_pts = wrap_if_periodic(raw_pts, eff_cell, pbc_arr, inv_cell=inv_eff)
        cand_clears, cand_nn = batch_clearances(
            wrapped_pts, tree, radii, len(pos), return_nn=True
        )
        ok = cand_clears >= min_clear - _GEOM_TOL_TINY
        if void_max_distance is not None:
            ok &= cand_nn <= float(void_max_distance) + _GEOM_TOL_TINY
        return wrapped_pts, cand_clears, cand_nn, ok

    wrapped, clears, nn_cand, acc = _eval_void_gate(finite_verts[near_primary])
    if not np.any(acc):
        ret_tree, ret_margin = _build_return_tree(None)
        return (*empty[:4], ret_tree, ret_margin)

    all_v, all_c, all_nn = wrapped[acc], clears[acc], nn_cand[acc]
    subdivided = _subdivide_void_ridges(
        vor,
        raw_vertices,
        finite_mask,
        finite_idx[near_primary][acc],
        frac[near_primary][acc],
        2.0 * min_clear,
        _eval_void_gate,
    )
    if subdivided is not None:
        all_v = np.vstack([all_v, subdivided[0]])
        all_c = np.concatenate([all_c, subdivided[1]])
        all_nn = np.concatenate([all_nn, subdivided[2]])

    order = np.argsort(-all_c, kind="stable")
    all_v, all_c, all_nn = all_v[order], all_c[order], all_nn[order]
    keep = _deduplicate_points(
        all_v,
        float(_SITE_DEDUP_TOLERANCE_ANG),
        cell=eff_cell,
        pbc=pbc_arr,
    )
    out_v_eff = all_v[keep]
    out_nn = all_nn[keep]
    out_c = all_c[keep]
    out_normals = _voronoi_cage_shell_normals(out_v_eff, out_nn, tree)
    out_v = (
        wrap_if_periodic(out_v_eff, cell_arr, pbc_arr) if cell_changed else out_v_eff
    )
    ret_tree, ret_margin = _build_return_tree(out_nn)
    return out_v, out_nn, out_c, out_normals, ret_tree, ret_margin
