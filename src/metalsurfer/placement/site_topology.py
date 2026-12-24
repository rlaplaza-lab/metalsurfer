"""Fast topology site generation: 2D slab Delaunay and nanoparticle hull motifs.

Consolidates the slab Delaunay motif generator (formerly in ``site_voronoi.py``)
and the nanoparticle convex-hull + covalent-NN motif generator (formerly in
``site_np.py``) into one self-contained module for ``site_generator="topology"``.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, KDTree

from .._geom_pbc import _cached_reduced_periodic_basis
from .._numeric_defaults import (
    AXIS_ALIGNMENT_SWITCH_DOT,
    CONTACT_COVALENT_SCALE_DEFAULT,
)
from ._constants import (
    _NP_HULL_SURFACE_EPS,
    _NP_NN_BOND_MAX_SCALE,
    _NP_PLANAR_4RING_TOL_SCALE,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from .geometry import (
    _normalize_rows,
    framework_radii_from_symbols,
    tangent_basis_from_normal,
)
from .site_coords import (
    _deduplicate_points,
    _project_to_slab_plane,
    _slab_normal,
    _slab_plane_projectors,
    batch_clearances,
    deduplicate_points_hemisphere_aware,
    project_anchor_to_support_plane,
    ray_exposure_mask,
    wrap_if_periodic,
)
from .site_types import SiteCandidateBatch, empty_candidate_batch

logger = logging.getLogger(__name__)

# Slab Delaunay motif ratios (multiples of median nearest-neighbour spacing).
_SLAB_BRIDGE_CUTOFF_NN_SCALE: float = 1.65
_SLAB_EDGE_CUTOFF_NN_SCALE: float = 1.80
_SLAB_QUAD_ASPECT_MAX: float = 1.48
_SLAB_QUAD_DIAG_MIN_SCALE: float = 1.25
_SLAB_QUAD_DIAG_MAX_SCALE: float = 1.58
_SLAB_QUAD_DIAG_DIFF_MAX: float = 0.12
_SLAB_RING_PLANAR_TOL_SCALE: float = 0.20
_SLAB_HEX_BOND_CUTOFF_NN_SCALE: float = 1.25
_SLAB_HEX_OCCUPIED_CENTER_NN_SCALE: float = 0.5
_NP_BOND_MIN_COVALENT_SCALE: float = 0.5


def _try_qhull[T](
    points: np.ndarray,
    builder: Callable[[np.ndarray], T],
    *,
    min_points: int,
) -> T | None:
    """Return ``builder(points)``, or ``None`` when Qhull cannot build it."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < min_points:
        return None
    try:
        return builder(pts)
    except (ValueError, RuntimeError) as exc:
        logger.debug("%s failed (%s)", builder.__name__, exc)
        return None


def _try_convex_hull(positions: np.ndarray) -> ConvexHull | None:
    """Return a ConvexHull, or ``None`` if Qhull cannot build one."""
    return _try_qhull(positions, ConvexHull, min_points=4)


def try_delaunay(
    points: np.ndarray,
    *,
    delaunay_cls: type[Delaunay] = Delaunay,
) -> Delaunay | None:
    """Return a Delaunay triangulation, or ``None`` if Qhull cannot build one."""
    return _try_qhull(points, delaunay_cls, min_points=3)


def _hull_signed_distances(points: np.ndarray, hull: ConvexHull) -> np.ndarray:
    """``(n_points, n_facets)`` signed distances; interior points are ≤ 0."""
    eqs = np.asarray(hull.equations, dtype=float)
    pts = np.asarray(points, dtype=float)
    return pts @ eqs[:, :3].T + eqs[:, 3]


def _convex_hull_surface_mask(
    positions: np.ndarray,
    *,
    eps: float = _NP_HULL_SURFACE_EPS,
    hull: ConvexHull | None = None,
) -> np.ndarray:
    """Atoms on the hull skin (including face-centre / edge atoms)."""
    pts = np.asarray(positions, dtype=float)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    if hull is None:
        hull = _try_convex_hull(pts)
    if hull is None:
        return np.ones(len(pts), dtype=bool)
    return np.max(_hull_signed_distances(pts, hull), axis=1) > -float(eps)


def _surface_atom_normals(
    positions: np.ndarray,
    surf_idx: np.ndarray,
    hull: ConvexHull,
    *,
    eps: float = _NP_HULL_SURFACE_EPS,
) -> np.ndarray:
    """Outward normals for surface atoms from the hull facets they lie on."""
    eqs = np.asarray(hull.equations, dtype=float)
    signed = _hull_signed_distances(positions[surf_idx], hull)
    on_facet = np.abs(signed) <= float(eps)
    normals = _normalize_rows(
        on_facet.astype(float) @ eqs[:, :3], eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS
    )
    missing = np.linalg.norm(normals, axis=1) < _SURFACE_NORMAL_FALLBACK_NORM_EPS
    if np.any(missing):
        com = np.mean(positions, axis=0)
        normals[missing] = _normalize_rows(
            positions[surf_idx[missing]] - com, eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS
        )
    return normals


def _flip_outward(normal: np.ndarray, from_com: np.ndarray) -> np.ndarray:
    """Flip *normal* so it points away from the cluster interior."""
    n = np.asarray(normal, dtype=float)
    return -n if float(np.dot(n, from_com)) < 0.0 else n


def _is_planar_quad(pts: np.ndarray, *, tol: float) -> bool:
    p = np.asarray(pts, dtype=float).reshape(4, 3)
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    nrm = float(np.linalg.norm(normal))
    if nrm < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return False
    return abs(float(np.dot(p[3] - p[0], normal / nrm))) < float(tol)


def _is_planar_2d_cluster(positions: np.ndarray) -> tuple[bool, np.ndarray]:
    """Return ``(is_planar_2d, unit_plane_normal)`` for *positions*."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(pos) < 3:
        return False, np.array([0.0, 0.0, 1.0], dtype=float)
    centered = pos - np.mean(pos, axis=0)
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    top_eig = max(float(eigvals[2]), 1e-12)
    if float(eigvals[0]) <= 1e-6 * top_eig and float(eigvals[1]) > 1e-6 * top_eig:
        n_hat = np.asarray(eigvecs[:, 0], dtype=float)
        if (
            n_hat[2] < -1e-8
            or (abs(n_hat[2]) <= 1e-8 and n_hat[1] < -1e-8)
            or (abs(n_hat[2]) <= 1e-8 and abs(n_hat[1]) <= 1e-8 and n_hat[0] < 0.0)
        ):
            n_hat = -n_hat
        return True, n_hat
    return False, np.array([0.0, 0.0, 1.0], dtype=float)


def _fallback_cluster_normals(positions: np.ndarray) -> np.ndarray:
    """Outward unit normals when 3D ``ConvexHull`` fails (1D/2D/<4-atom clusters)."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    n = len(pos)
    if n == 0:
        return np.empty((0, 3), dtype=float)
    if n == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=float)
    is_planar, n_hat = _is_planar_2d_cluster(pos)
    if is_planar:
        return np.broadcast_to(n_hat.reshape(1, 3), (n, 3)).copy()
    centered = pos - np.mean(pos, axis=0)
    _, eigvecs = np.linalg.eigh(centered.T @ centered)
    out = _normalize_rows(centered, eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS)
    missing = np.linalg.norm(out, axis=1) < _SURFACE_NORMAL_FALLBACK_NORM_EPS
    if np.any(missing):
        axis = np.asarray(eigvecs[:, 2], dtype=float)
        ref = (
            np.array([0.0, 0.0, 1.0], dtype=float)
            if abs(float(axis[2])) <= AXIS_ALIGNMENT_SWITCH_DOT
            else np.array([1.0, 0.0, 0.0], dtype=float)
        )
        perp = np.cross(axis, ref)
        perp /= max(float(np.linalg.norm(perp)), _SURFACE_NORMAL_FALLBACK_NORM_EPS)
        out[missing] = perp
    return out


def _local_dent_normals(
    positions: np.ndarray,
    dent_idx: np.ndarray,
    *,
    neighbor_radius: float,
    com: np.ndarray,
    local_tree: KDTree | None = None,
) -> np.ndarray:
    """Outward unit normals for near-hull dent atoms from local missing-neighbour lift."""
    dent_arr = np.asarray(dent_idx, dtype=int).reshape(-1)
    if len(dent_arr) == 0:
        return np.empty((0, 3), dtype=float)
    pos = np.asarray(positions, dtype=float)
    out = np.zeros((len(dent_arr), 3), dtype=float)
    if float(neighbor_radius) > 0.0 and len(pos) >= 2:
        full_tree = local_tree if local_tree is not None else KDTree(pos)
        for row, ai in enumerate(dent_arr):
            hits = [
                int(h)
                for h in full_tree.query_ball_point(
                    pos[int(ai)], r=float(neighbor_radius)
                )
                if int(h) != int(ai)
            ]
            if hits:
                lift = pos[int(ai)] - np.mean(pos[hits], axis=0)
                nrm = float(np.linalg.norm(lift))
                if nrm >= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                    out[row] = lift / nrm
                    continue
            radial = pos[int(ai)] - com
            r_nrm = float(np.linalg.norm(radial))
            if r_nrm >= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                out[row] = radial / r_nrm
    else:
        out = _normalize_rows(
            pos[dent_arr] - com, eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS
        )
    return out


# ---------------------------------------------------------------------------
# 2D slab Delaunay topology motifs
# ---------------------------------------------------------------------------


def _ab_image_shifts_for_expanded(
    n_expanded: int,
    n_origin: int,
    pbc: np.ndarray | Sequence[bool] | None,
) -> list[tuple[int, int]] | None:
    """Per-expanded-point ``(ia, ib)`` shifts matching ``_expand_top_layer_ab_images``."""
    if pbc is None or n_origin <= 0 or n_expanded <= 0:
        return None
    ranges_a = (-1, 0, 1) if bool(pbc[0]) else (0,)
    ranges_b = (-1, 0, 1) if bool(pbc[1]) else (0,)
    img_shifts = [(ia, ib) for ia in ranges_a for ib in ranges_b]
    if len(img_shifts) * n_origin != n_expanded:
        return None
    return [shift for shift in img_shifts for _ in range(n_origin)]


def _expand_top_layer_ab_images(
    top_xy: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    top_positions_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int], np.ndarray | None]:
    """Expand top-layer 2D points by ±1 images along reduced periodic a/b vectors."""
    pbc_ab = np.array([bool(pbc[0]), bool(pbc[1]), False], dtype=bool)
    ranges_a = (-1, 0, 1) if pbc_ab[0] else (0,)
    ranges_b = (-1, 0, 1) if pbc_ab[1] else (0,)
    top_xy_arr = np.asarray(top_xy, dtype=float).reshape(-1, 2)
    n_top = len(top_xy_arr)
    if n_top == 0:
        empty_3d = (
            np.empty((0, 3), dtype=float) if top_positions_3d is not None else None
        )
        return np.empty((0, 2), dtype=float), [], empty_3d
    vec_a = np.asarray(cell[0], dtype=float)
    vec_b = np.asarray(cell[1], dtype=float)
    _, ortho_basis = _slab_plane_projectors(cell)
    pos3: np.ndarray | None = (
        np.asarray(top_positions_3d, dtype=float).reshape(-1, 3)
        if top_positions_3d is not None
        else None
    )
    if pbc_ab[0] and pbc_ab[1]:
        # Use Gauss-reduced 2D basis and wrap top-layer atoms into its
        # fundamental domain so sheared/skewed >=2x2 cells keep the full
        # first periodic neighbor ring inside (-1, 0, 1)^2.
        reduced = _cached_reduced_periodic_basis(np.asarray(cell, dtype=float), pbc_ab)
        if reduced is not None and len(reduced[0]) == 2:
            vec_a, vec_b = reduced[0][0], reduced[0][1]
            b_red_3d = np.vstack([vec_a, vec_b])
            b_red_2d = b_red_3d @ ortho_basis.T
            if abs(float(np.linalg.det(b_red_2d))) > 1e-12:
                shift_ab = np.floor(top_xy_arr @ np.linalg.inv(b_red_2d))
                top_xy_arr = top_xy_arr - shift_ab @ b_red_2d
                if pos3 is not None:
                    pos3 = pos3 - shift_ab @ b_red_3d
    offsets_3d = np.array(
        [ia * vec_a + ib * vec_b for ia in ranges_a for ib in ranges_b],
        dtype=float,
    )
    offsets_2d = offsets_3d @ ortho_basis.T
    exp_xy_arr = (top_xy_arr[None, :, :] + offsets_2d[:, None, :]).reshape(-1, 2)
    origin_local = list(range(n_top)) * len(offsets_3d)
    exp3d_arr: np.ndarray | None = None
    if pos3 is not None:
        exp3d_arr = (pos3[None, :, :] + offsets_3d[:, None, :]).reshape(-1, 3)
    return exp_xy_arr, origin_local, exp3d_arr


def _chordless_planar_6rings(
    adj: dict[int, set[int]],
    pts: np.ndarray,
    *,
    planar_tol: float,
    min_center_dist: float = 0.0,
    occ_tree: KDTree | None = None,
    primary_indices: set[int] | None = None,
) -> list[tuple[int, int, int, int, int, int]]:
    """Detect unoccupied chordless planar 6-membered rings (e.g. graphene / h-BN)."""
    rings: list[tuple[int, int, int, int, int, int]] = []
    seen: set[frozenset[int]] = set()
    sorted_adj = {u: sorted(nbrs) for u, nbrs in adj.items()}
    center_tree = (
        occ_tree
        if occ_tree is not None
        else (KDTree(pts) if min_center_dist > 0.0 and len(pts) > 0 else None)
    )
    for a in sorted(sorted_adj):
        adj_a = adj[a]
        for b in sorted_adj[a]:
            if b <= a:
                continue
            adj_b = adj[b]
            for c in sorted_adj[b]:
                if c <= a or c == b or c in adj_a:
                    continue
                adj_c = adj[c]
                for d in sorted_adj[c]:
                    if d <= a or d in (b, c) or d in adj_a or d in adj_b:
                        continue
                    adj_d = adj[d]
                    for e in sorted_adj[d]:
                        if (
                            e <= a
                            or e in (b, c, d)
                            or e in adj_a
                            or e in adj_b
                            or e in adj_c
                        ):
                            continue
                        # Reject cycles around an interior atom (e.g. (111) terrace)
                        # whose 6 neighbors form a chordless ring around it.
                        if adj_a & adj_c & adj[e]:
                            continue
                        adj_e = adj[e]
                        for f in sorted(adj_e & adj_a):
                            if (
                                f <= b
                                or f in (c, d, e)
                                or f in adj_b
                                or f in adj_c
                                or f in adj_d
                            ):
                                continue
                            if adj_b & adj_d & adj[f]:
                                continue
                            cycle = (a, b, c, d, e, f)
                            if primary_indices is not None and not any(
                                v in primary_indices for v in cycle
                            ):
                                continue
                            key = frozenset(cycle)
                            if key in seen:
                                continue
                            ring_pts = pts[list(cycle)]
                            centroid = np.mean(ring_pts, axis=0)
                            if (
                                center_tree is not None
                                and float(center_tree.query(centroid)[0])
                                < min_center_dist
                            ):
                                continue
                            if pts.shape[1] == 3:
                                centered = ring_pts - centroid
                                eigvals = np.linalg.eigvalsh(centered.T @ centered)
                                rms = float(np.sqrt(max(eigvals[0], 0.0) / len(cycle)))
                                if rms > planar_tol:
                                    continue
                            seen.add(key)
                            rings.append(cycle)
    return rings


def _iter_unique_simplex_sites(
    simplices: np.ndarray,
    origin_local: list[int],
    base_points: np.ndarray,
    *,
    points_3d: np.ndarray | None = None,
    max_edge_length: float | None = None,
    image_shifts: Sequence[tuple[int, int]] | None = None,
    primary_only: bool = False,
) -> Iterator[tuple[str, tuple[int, ...], np.ndarray, np.ndarray]]:
    """Yield unique bridge midpoints and 3-/4-/6-fold hollow centroids with supports."""
    simp_arr = np.asarray(simplices, dtype=int)
    if len(simp_arr) == 0:
        return
    base_arr = np.asarray(base_points, dtype=float)
    pts_metric = (
        np.asarray(points_3d, dtype=float) if points_3d is not None else base_arr
    )
    median_nn1: float | None = None
    metric_tree: KDTree | None = None
    if len(pts_metric) >= 2:
        dim = pts_metric.shape[1] if pts_metric.ndim == 2 else 3
        metric_tree = KDTree(pts_metric)
        nn_raw, _ = metric_tree.query(
            np.asarray(pts_metric, dtype=np.float64).reshape(-1, dim), k=2
        )
        nn1 = np.asarray(nn_raw, dtype=float).reshape(len(pts_metric), -1)[:, -1]
        pos_nn = nn1[np.isfinite(nn1) & (nn1 > 1e-8)]
        if len(pos_nn) > 0:
            median_nn1 = float(np.median(pos_nn))

    edge_cutoff = float(max_edge_length) if max_edge_length is not None else None
    bridge_cutoff = edge_cutoff
    if edge_cutoff is None and median_nn1 is not None:
        # Allow up to 1.80 * nn1 for triangulated rectangular 4-fold diagonals
        # (fcc(110) diagonal = sqrt(3) * nn1 = 1.732), while keeping bridges
        # bounded at 1.65 * nn1 so diagonals are never emitted as bridges.
        bridge_cutoff = _SLAB_BRIDGE_CUTOFF_NN_SCALE * median_nn1
        edge_cutoff = _SLAB_EDGE_CUTOFF_NN_SCALE * median_nn1

    def _edge_shift_key(a: int, b: int) -> tuple[int, int, int, int]:
        oa, ob = int(origin_local[a]), int(origin_local[b])
        if image_shifts is None:
            return (oa, ob, 0, 0)
        sa = image_shifts[a]
        sb = image_shifts[b]
        return (oa, ob, sb[0] - sa[0], sb[1] - sa[1])

    def _touches_primary(*verts: int) -> bool:
        if not primary_only or image_shifts is None:
            return True
        return any(image_shifts[v] == (0, 0) for v in verts)

    # Batch-compute all unique simplex edge lengths once in vectorized NumPy.
    raw_tris: list[tuple[int, int, int]] = []
    unique_edges_set: set[tuple[int, int]] = set()
    for raw_s in simp_arr:
        u, v, w = int(raw_s[0]), int(raw_s[1]), int(raw_s[2])
        if len({u, v, w}) != 3:
            continue
        raw_tris.append((u, v, w))
        unique_edges_set.add((u, v) if u < v else (v, u))
        unique_edges_set.add((v, w) if v < w else (w, v))
        unique_edges_set.add((u, w) if u < w else (w, u))
    if not unique_edges_set:
        return
    edge_list = list(unique_edges_set)
    ea_idx = np.fromiter((a for a, _ in edge_list), dtype=int, count=len(edge_list))
    eb_idx = np.fromiter((b for _, b in edge_list), dtype=int, count=len(edge_list))
    edge_dists = np.linalg.norm(pts_metric[ea_idx] - pts_metric[eb_idx], axis=1)
    all_edge_dists = {
        edge: float(d) for edge, d in zip(edge_list, edge_dists, strict=True)
    }

    valid_edges: dict[tuple[int, int], float] = {}
    valid_tris: list[tuple[int, int, int]] = []
    edge_to_tris: dict[tuple[int, int], list[tuple[int, int]]] = {}

    for u, v, w in raw_tris:
        tri_edges = (
            ((u, v) if u < v else (v, u), w),
            ((v, w) if v < w else (w, v), u),
            ((u, w) if u < w else (w, u), v),
        )
        all_short = True
        for e_pair, _opp in tri_edges:
            d_e = all_edge_dists[e_pair]
            if edge_cutoff is None or d_e <= edge_cutoff:
                valid_edges[e_pair] = d_e
            else:
                all_short = False
        if not all_short:
            continue
        t_idx = len(valid_tris)
        valid_tris.append((u, v, w))
        for e_pair, opp in tri_edges:
            edge_to_tris.setdefault(e_pair, []).append((t_idx, opp))

    merged_tris: set[int] = set()
    suppressed_diagonals: set[tuple[int, int]] = set()
    suppressed_diag_keys: set[tuple[int, int, int, int]] = set()
    merged_quads: list[tuple[int, int, int, int]] = []

    shared_candidates = [
        (valid_edges[edge], edge, adj)
        for edge, adj in edge_to_tris.items()
        if len(adj) == 2
    ]
    shared_candidates.sort(key=lambda item: (-item[0], item[1]))

    for d_uv, edge, adj in shared_candidates:
        (t1, w1), (t2, w2) = adj
        if t1 in merged_tris or t2 in merged_tris or w1 == w2:
            continue
        u, v = edge
        perim = (
            valid_edges[(u, w1) if u < w1 else (w1, u)],
            valid_edges[(w1, v) if w1 < v else (v, w1)],
            valid_edges[(v, w2) if v < w2 else (w2, v)],
            valid_edges[(w2, u) if w2 < u else (u, w2)],
        )
        p_min = min(perim)
        p_max = max(perim)
        p_mean = 0.25 * sum(perim)
        # Aspect ratio <= 1.48 supports both square fcc(100) (1.0) and
        # rectangular fcc(110) (sqrt(2) ≈ 1.414) 4-fold hollows.
        if (
            p_min <= _SURFACE_NORMAL_FALLBACK_NORM_EPS
            or p_max / p_min > _SLAB_QUAD_ASPECT_MAX
        ):
            continue
        if bridge_cutoff is not None and p_max > bridge_cutoff:
            continue
        d_w = float(np.linalg.norm(pts_metric[w1] - pts_metric[w2]))
        d_diag_max = max(d_uv, d_w)
        if (
            d_uv < _SLAB_QUAD_DIAG_MIN_SCALE * p_mean
            or d_uv > _SLAB_QUAD_DIAG_MAX_SCALE * p_mean
        ):
            continue
        if abs(d_uv - d_w) > _SLAB_QUAD_DIAG_DIFF_MAX * d_diag_max:
            continue
        if pts_metric.shape[1] == 3:
            quad_3d = np.stack(
                [pts_metric[u], pts_metric[w1], pts_metric[v], pts_metric[w2]]
            )
            if not _is_planar_quad(quad_3d, tol=_SLAB_RING_PLANAR_TOL_SCALE * p_mean):
                continue
        merged_tris.add(t1)
        merged_tris.add(t2)
        suppressed_diagonals.add(edge)
        suppressed_diag_keys.add(_edge_shift_key(u, v))
        suppressed_diag_keys.add(_edge_shift_key(v, u))
        merged_quads.append((u, w1, v, w2))

    # Build nearest-neighbor bond graph for chordless 6-rings (graphene / h-BN).
    hex_rings: list[tuple[int, int, int, int, int, int]] = []
    hex_interior_keys: set[tuple[int, int, int, int]] = set()
    if median_nn1 is not None:
        bond_cut = _SLAB_HEX_BOND_CUTOFF_NN_SCALE * median_nn1
        nn_adj: dict[int, set[int]] = defaultdict(set)
        for (i_exp, j_exp), d_e in valid_edges.items():
            if d_e <= bond_cut:
                nn_adj[i_exp].add(j_exp)
                nn_adj[j_exp].add(i_exp)
        if nn_adj:
            primary_idx_set = (
                {i for i, sh in enumerate(image_shifts) if sh == (0, 0)}
                if primary_only and image_shifts is not None
                else None
            )
            hex_rings = _chordless_planar_6rings(
                nn_adj,
                pts_metric,
                planar_tol=_SLAB_RING_PLANAR_TOL_SCALE * median_nn1,
                min_center_dist=_SLAB_HEX_OCCUPIED_CENTER_NN_SCALE * median_nn1,
                occ_tree=metric_tree,
                primary_indices=primary_idx_set,
            )
            for ring in hex_rings:
                for ri in range(6):
                    for rj in range(ri + 2, 6):
                        if ri == 0 and rj == 5:
                            continue
                        hex_interior_keys.add(_edge_shift_key(ring[ri], ring[rj]))
                        hex_interior_keys.add(_edge_shift_key(ring[rj], ring[ri]))

    seen_edges: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    seen_hollows: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()

    for i_exp, j_exp in sorted(valid_edges):
        if bridge_cutoff is not None and valid_edges[(i_exp, j_exp)] > bridge_cutoff:
            continue
        if not _touches_primary(i_exp, j_exp):
            continue
        if (i_exp, j_exp) in suppressed_diagonals:
            continue
        ekey = _edge_shift_key(i_exp, j_exp)
        if ekey in suppressed_diag_keys or ekey in hex_interior_keys:
            continue
        li = origin_local[i_exp]
        lj = origin_local[j_exp]
        if li <= lj:
            pair: tuple[int, ...] = (li, lj)
            supp_pts = base_arr[[i_exp, j_exp]]
        else:
            pair = (lj, li)
            supp_pts = base_arr[[j_exp, i_exp]]
        mid = 0.5 * (base_arr[i_exp] + base_arr[j_exp])
        edge_key = (pair, tuple(round(float(v), 5) for v in mid))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        yield "bridge", pair, mid, supp_pts

    for t_idx, (u, v, w) in enumerate(valid_tris):
        if t_idx in merged_tris or not _touches_primary(u, v, w):
            continue
        if bridge_cutoff is not None and any(
            valid_edges[(min(a, b), max(a, b))] > bridge_cutoff
            for a, b in ((u, v), (v, w), (u, w))
        ):
            continue
        if (
            _edge_shift_key(u, v) in suppressed_diag_keys
            or _edge_shift_key(v, w) in suppressed_diag_keys
            or _edge_shift_key(u, w) in suppressed_diag_keys
            or _edge_shift_key(u, v) in hex_interior_keys
            or _edge_shift_key(v, w) in hex_interior_keys
            or _edge_shift_key(u, w) in hex_interior_keys
        ):
            continue
        exp_ordered = sorted((u, v, w), key=lambda idx: origin_local[idx])
        local_ids = tuple(origin_local[idx] for idx in exp_ordered)
        centroid = (base_arr[u] + base_arr[v] + base_arr[w]) / 3.0
        tri_key = (local_ids, tuple(round(float(v_c), 5) for v_c in centroid))
        if tri_key in seen_hollows:
            continue
        seen_hollows.add(tri_key)
        yield "hollow", local_ids, centroid, base_arr[exp_ordered]

    for u, w1, v, w2 in merged_quads:
        if not _touches_primary(u, w1, v, w2):
            continue
        exp_ordered = sorted((u, w1, v, w2), key=lambda idx: origin_local[idx])
        local_ids = tuple(origin_local[idx] for idx in exp_ordered)
        centroid = 0.25 * (base_arr[u] + base_arr[w1] + base_arr[v] + base_arr[w2])
        quad_key = (local_ids, tuple(round(float(v_c), 5) for v_c in centroid))
        if quad_key in seen_hollows:
            continue
        seen_hollows.add(quad_key)
        yield "hollow", local_ids, centroid, base_arr[exp_ordered]

    for ring in hex_rings:
        if not _touches_primary(*ring):
            continue
        exp_ordered = sorted(ring, key=lambda idx: origin_local[idx])
        local_ids = tuple(origin_local[idx] for idx in exp_ordered)
        centroid = np.mean(base_arr[list(ring)], axis=0)
        ring_key = (local_ids, tuple(round(float(v_c), 5) for v_c in centroid))
        if ring_key in seen_hollows:
            continue
        seen_hollows.add(ring_key)
        yield "hollow", local_ids, centroid, base_arr[exp_ordered]


def _generate_slab_topology_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    top_atom_indices: np.ndarray,
    accessibility_tree: KDTree,
    *,
    symbols: Sequence[str],
    probe_radius: float,
    face_sign: float,
    framework_radii: np.ndarray | None = None,
    accessibility_tree_margin: float | None = None,
) -> SiteCandidateBatch:
    """Generate slab atop/bridge/hollow motifs on one exposed slab face."""
    empty = empty_candidate_batch(
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
    )
    if len(top_atom_indices) == 0:
        return empty

    n_hat = float(face_sign) * _slab_normal(cell)
    top_atom_indices = np.asarray(top_atom_indices, dtype=int)
    top_positions = positions[top_atom_indices]
    radii = (
        framework_radii
        if framework_radii is not None
        else framework_radii_from_symbols(list(symbols))
    )
    max_r = float(np.max(radii[top_atom_indices]))
    lift_vec = (max_r + float(probe_radius)) * n_hat

    candidates: list[np.ndarray] = []
    candidate_sources: list[str] = []
    candidate_atoms: list[tuple[int, ...]] = []
    candidate_supports: list[np.ndarray] = []

    def _add_batch(
        anchors: np.ndarray,
        source: str,
        atom_ids: Sequence[tuple[int, ...]],
        supports: Sequence[np.ndarray],
    ) -> None:
        if len(anchors) == 0:
            return
        raw_pts = np.asarray(anchors, dtype=float)
        pts = wrap_if_periodic(raw_pts, cell, pbc)
        wrap_deltas = pts - raw_pts
        candidates.append(pts)
        candidate_sources.extend([source] * len(pts))
        candidate_atoms.extend(atom_ids)
        candidate_supports.extend(
            np.asarray(supp, dtype=float) + wrap_deltas[i]
            for i, supp in enumerate(supports)
        )

    _add_batch(
        top_positions,
        "topology_atop",
        [(int(ai),) for ai in top_atom_indices],
        [top_positions[i : i + 1] for i in range(len(top_atom_indices))],
    )

    top_positions_2d = _project_to_slab_plane(top_positions, cell)
    exp2d, expanded_origin_local_index, exp3d = _expand_top_layer_ab_images(
        top_positions_2d,
        cell=cell,
        pbc=pbc,
        top_positions_3d=top_positions,
    )
    if exp3d is not None and len(exp2d) >= 3:
        exp_tri = try_delaunay(exp2d, delaunay_cls=Delaunay)
        if exp_tri is not None:
            bridge_points: list[np.ndarray] = []
            bridge_atoms: list[tuple[int, ...]] = []
            bridge_supports: list[np.ndarray] = []
            hollow_points: list[np.ndarray] = []
            hollow_atoms: list[tuple[int, ...]] = []
            hollow_supports: list[np.ndarray] = []
            exp_shifts = _ab_image_shifts_for_expanded(
                len(exp3d), len(top_atom_indices), pbc
            )
            for kind, ids, pt, supp_3d in _iter_unique_simplex_sites(
                exp_tri.simplices,
                expanded_origin_local_index,
                exp3d,
                points_3d=exp3d,
                image_shifts=exp_shifts,
                primary_only=True,
            ):
                global_ids = tuple(int(top_atom_indices[i]) for i in ids)
                if kind == "bridge":
                    bridge_points.append(np.asarray(pt, dtype=float))
                    bridge_atoms.append(global_ids)
                    bridge_supports.append(np.asarray(supp_3d, dtype=float))
                else:
                    supp_arr = np.asarray(supp_3d, dtype=float)
                    hollow_points.append(
                        project_anchor_to_support_plane(
                            np.asarray(pt, dtype=float), n_hat, supp_arr
                        )
                    )
                    hollow_atoms.append(global_ids)
                    hollow_supports.append(supp_arr)
            if bridge_points:
                _add_batch(
                    np.asarray(bridge_points, dtype=float),
                    "topology_bridge",
                    bridge_atoms,
                    bridge_supports,
                )
            if hollow_points:
                _add_batch(
                    np.asarray(hollow_points, dtype=float),
                    "topology_hollow",
                    hollow_atoms,
                    hollow_supports,
                )

    if not candidates:
        return empty

    cand_arr = np.vstack(candidates)
    keep = _deduplicate_points(cand_arr, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc)
    kept_idx = np.nonzero(keep)[0]
    verts = cand_arr[keep]
    sources = [candidate_sources[i] for i in kept_idx]
    atoms = [candidate_atoms[i] for i in kept_idx]
    supports = [candidate_supports[i] for i in kept_idx]
    probe_pts = wrap_if_periodic(verts + lift_vec, cell, pbc)
    clears = batch_clearances(probe_pts, accessibility_tree, radii, len(positions))
    normals = np.tile(n_hat.reshape(1, 3), (len(verts), 1))
    return SiteCandidateBatch(
        vertices=verts,
        source_hints=sources,
        atom_indices=atoms,
        normals=normals,
        clearances=clears,
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
        support_positions=supports,
    )


# ---------------------------------------------------------------------------
# Nanoparticle convex-hull + NN topology motifs
# ---------------------------------------------------------------------------


def _generate_nanoparticle_topology_sites(
    positions: np.ndarray,
    accessibility_tree: KDTree,
    probe_radius: float,
    *,
    metal_nn: float,
    cell: np.ndarray,
    pbc: np.ndarray,
    symbols: list[str],
    hull: ConvexHull | None = None,
    hull_surface_indices: np.ndarray | None = None,
    framework_radii: np.ndarray | None = None,
    accessibility_tree_margin: float | None = None,
) -> SiteCandidateBatch:
    """Atop / bridge / hollow sites on the outer hull skin + exposed dents."""
    empty = empty_candidate_batch(
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
    )
    positions = np.asarray(positions, dtype=float)
    if len(positions) == 0:
        return empty

    if hull is None:
        hull = _try_convex_hull(positions)
    is_planar_2d = False
    if hull is None:
        surf_idx = np.arange(len(positions), dtype=int)
        is_planar_2d, _ = _is_planar_2d_cluster(positions)
    else:
        surf_idx = (
            np.asarray(hull_surface_indices, dtype=int)
            if hull_surface_indices is not None
            else np.nonzero(_convex_hull_surface_mask(positions, hull=hull))[0].astype(
                int
            )
        )
        if len(surf_idx) == 0:
            return empty

    radii = (
        framework_radii
        if framework_radii is not None
        else framework_radii_from_symbols(symbols)
    )
    max_r = float(np.max(radii)) if len(radii) else _SURFACE_COVALENT_RADIUS_FALLBACK
    com = np.mean(positions, axis=0)
    hull_idx = np.asarray(surf_idx, dtype=int)
    not_hull = np.ones(len(positions), dtype=bool)
    not_hull[hull_idx] = False
    near_idx = np.nonzero(not_hull)[0]
    bond_scale = float(CONTACT_COVALENT_SCALE_DEFAULT)
    max_pair_bond = bond_scale * 2.0 * max_r
    dent_radius = max(float(metal_nn) * _NP_NN_BOND_MAX_SCALE, max_pair_bond)
    planar_tol = float(metal_nn) * _NP_PLANAR_4RING_TOL_SCALE

    if len(near_idx) > 0 and dent_radius > 0.0:
        hull_tree = KDTree(positions[hull_idx])
        near_dist, _ = hull_tree.query(
            np.asarray(positions[near_idx], dtype=np.float64).reshape(-1, 3), k=1
        )
        near_idx = near_idx[np.asarray(near_dist, dtype=float).ravel() <= dent_radius]
    extra_normals = np.empty((0, 3), dtype=float)
    if len(near_idx) > 0:
        outward = _local_dent_normals(
            positions,
            near_idx,
            neighbor_radius=dent_radius,
            com=com,
            local_tree=accessibility_tree,
        )
        alive = np.linalg.norm(outward, axis=1) > _SURFACE_NORMAL_FALLBACK_NORM_EPS
        near_idx = near_idx[alive]
        outward = outward[alive]
        exposed = ray_exposure_mask(
            positions[near_idx],
            outward,
            positions,
            radii,
            exclude_indices=near_idx,
            cell=cell,
            pbc=pbc,
        )
        extra_idx = near_idx[exposed]
        extra_normals = outward[exposed]
    else:
        extra_idx = np.zeros(0, dtype=int)
    base_normals = (
        _fallback_cluster_normals(positions)[hull_idx]
        if hull is None
        else _surface_atom_normals(positions, hull_idx, hull)
    )
    if len(extra_idx) > 0:
        surf_idx = np.concatenate([hull_idx, np.asarray(extra_idx, dtype=int)])
        atom_out = np.vstack([base_normals, extra_normals])
    else:
        surf_idx = hull_idx
        atom_out = base_normals
    surf_pos = positions[surf_idx]
    surf_radii = radii[surf_idx]
    local_to_global = {int(i): int(g) for i, g in enumerate(surf_idx)}

    adj: dict[int, set[int]] = defaultdict(set)
    edges: list[tuple[int, int]] = []
    if len(surf_pos) >= 2:
        raw_pairs = sorted(KDTree(surf_pos).query_pairs(r=max_pair_bond))
        if raw_pairs:
            pair_arr = np.asarray(raw_pairs, dtype=int)
            pair_d = np.linalg.norm(
                surf_pos[pair_arr[:, 0]] - surf_pos[pair_arr[:, 1]], axis=1
            )
            for (i, j), d in zip(raw_pairs, pair_d, strict=True):
                r_sum = float(surf_radii[i] + surf_radii[j])
                if (
                    float(d) < _NP_BOND_MIN_COVALENT_SCALE * r_sum
                    or float(d) > bond_scale * r_sum
                ):
                    continue
                adj[i].add(j)
                adj[j].add(i)
                edges.append((i, j))

    pending_pts: list[np.ndarray] = []
    pending_probes: list[np.ndarray] = []
    pending_sources: list[str] = []
    pending_atoms: list[tuple[int, ...]] = []
    pending_normals: list[np.ndarray] = []
    height = max_r + float(probe_radius)

    def _add(
        anchor: np.ndarray,
        source: str,
        atoms: tuple[int, ...],
        *,
        normal: np.ndarray,
    ) -> None:
        n_vec = np.asarray(normal, dtype=float).copy()
        pending_pts.append(np.asarray(anchor, dtype=float))
        pending_probes.append(np.asarray(anchor, dtype=float) + height * n_vec)
        pending_sources.append(source)
        pending_atoms.append(atoms)
        pending_normals.append(n_vec)
        if is_planar_2d:
            # Planar 2D nanoflakes expose both faces symmetrically.
            pending_pts.append(np.asarray(anchor, dtype=float))
            pending_probes.append(np.asarray(anchor, dtype=float) - height * n_vec)
            pending_sources.append(source)
            pending_atoms.append(atoms)
            pending_normals.append(-n_vec)

    for i, ai in enumerate(surf_idx):
        n_hat = atom_out[i]
        if float(np.linalg.norm(n_hat)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
            continue
        _add(positions[int(ai)], "topology_atop", (int(ai),), normal=n_hat)

    for i, j in edges:
        n_hat = _normalize_rows(
            (atom_out[i] + atom_out[j]).reshape(1, 3),
            eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS,
        )[0]
        if float(np.linalg.norm(n_hat)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
            n_hat = tangent_basis_from_normal(surf_pos[j] - surf_pos[i])[0]
        mid = 0.5 * (surf_pos[i] + surf_pos[j])
        _add(
            mid,
            "topology_bridge",
            (local_to_global[i], local_to_global[j]),
            normal=n_hat,
        )

    seen_tris: set[tuple[int, ...]] = set()
    for i, j in edges:
        for k in sorted(adj[i] & adj[j]):
            tri = tuple(sorted((i, j, k)))
            if tri in seen_tris:
                continue
            seen_tris.add(tri)
            pts = surf_pos[list(tri)]
            centroid = np.mean(pts, axis=0)
            n_hat = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            nrm = float(np.linalg.norm(n_hat))
            if nrm < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                continue
            ref_out = np.sum(atom_out[list(tri)], axis=0)
            if float(np.linalg.norm(ref_out)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                ref_out = centroid - com
            n_hat = _flip_outward(n_hat / nrm, ref_out)
            _add(
                centroid,
                "topology_hollow",
                tuple(local_to_global[m] for m in tri),
                normal=n_hat,
            )

    seen_quads: set[tuple[int, ...]] = set()
    for i, j in edges:
        for a in sorted(adj[i]):
            if a <= i or a == j:
                continue
            for b in sorted(adj[j]):
                if b <= i or b == a or b not in adj[a]:
                    continue
                if b in adj[i] or a in adj[j]:
                    continue
                quad = tuple(sorted((i, a, b, j)))
                if quad in seen_quads:
                    continue
                ordered = (i, a, b, j)
                pts = surf_pos[list(ordered)]
                if not _is_planar_quad(pts, tol=planar_tol):
                    continue
                seen_quads.add(quad)
                centroid = np.mean(pts, axis=0)
                n_hat = np.cross(pts[1] - pts[0], pts[3] - pts[0])
                nrm = float(np.linalg.norm(n_hat))
                if nrm < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                    continue
                ref_out = np.sum(atom_out[list(ordered)], axis=0)
                if float(np.linalg.norm(ref_out)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                    ref_out = centroid - com
                n_hat = _flip_outward(n_hat / nrm, ref_out)
                _add(
                    centroid,
                    "topology_hollow",
                    tuple(local_to_global[m] for m in ordered),
                    normal=n_hat,
                )

    for ring in _chordless_planar_6rings(
        adj,
        surf_pos,
        planar_tol=planar_tol,
        min_center_dist=_SLAB_HEX_OCCUPIED_CENTER_NN_SCALE * float(metal_nn),
    ):
        pts = surf_pos[list(ring)]
        centroid = np.mean(pts, axis=0)
        centered = pts - centroid
        _, eigvecs = np.linalg.eigh(centered.T @ centered)
        n_hat = np.asarray(eigvecs[:, 0], dtype=float)
        ref_out = np.sum(atom_out[list(ring)], axis=0)
        if float(np.linalg.norm(ref_out)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
            ref_out = centroid - com
        n_hat = _flip_outward(n_hat, ref_out)
        _add(
            centroid,
            "topology_hollow",
            tuple(sorted(local_to_global[m] for m in ring)),
            normal=n_hat,
        )

    if not pending_pts:
        return empty

    cand_arr = np.asarray(pending_pts, dtype=float)
    probe_arr = np.asarray(pending_probes, dtype=np.float64).reshape(-1, 3)
    cand_normals = np.asarray(pending_normals, dtype=float)
    clears = batch_clearances(probe_arr, accessibility_tree, radii, len(positions))
    if is_planar_2d:
        # Preserve opposing normals on both faces of planar 2D clusters.
        keep = deduplicate_points_hemisphere_aware(
            cand_arr,
            _VORONOI_DEDUP_TOLERANCE,
            cell=cell,
            pbc=pbc,
            normals=cand_normals,
        )
    else:
        keep = _deduplicate_points(
            cand_arr, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc
        )
    kept = np.nonzero(keep)[0]
    return SiteCandidateBatch(
        vertices=cand_arr[keep],
        source_hints=[pending_sources[i] for i in kept],
        atom_indices=[pending_atoms[i] for i in kept],
        normals=cand_normals[keep],
        clearances=clears[keep],
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
    )
