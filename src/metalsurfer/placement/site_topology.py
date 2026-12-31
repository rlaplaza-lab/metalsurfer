"""Fast topology site generation: 2D slab Delaunay and nanoparticle hull motifs.

Self-contained module implementing ``site_generator="topology"`` for periodic
slabs (2D Delaunay motifs) and nanoparticles (convex-hull + covalent-NN motifs).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, KDTree, QhullError

from .._geom_pbc import (
    _slab_ortho_basis,
    principal_axes,
    project_out_normal,
    resolve_reduced_periodic_basis,
    slab_normal,
    slab_vacuum_face_sign,
)
from .._numeric_defaults import (
    CONTACT_COVALENT_SCALE_DEFAULT,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
)
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _GEOM_TOL_TIGHT,
    _GEOM_TOL_TINY,
    _GRID_AXIS_KEY_DECIMALS,
    _NP_BOND_MIN_COVALENT_SCALE,
    _NP_HULL_SURFACE_EPS,
    _NP_NN_BOND_MAX_SCALE,
    _NP_PLANAR_4RING_TOL_SCALE,
    _PERIODIC_IMAGE_MARGIN_PAD_ANG,
    _SITE_DEDUP_TOLERANCE_ANG,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
)
from .cutoffs import tabulated_radii
from .geometry import (
    _normalize_rows,
    tangent_basis_from_normal,
    unit_normal,
)
from .site_coords import (
    SidePolicy,
    _as_pts64,
    _deduplicate_points,
    _require_side_policy,
    anchor_wall_vertex,
    batch_clearances,
    deduplicate_points_hemisphere_aware,
    exposed_lower_band_indices,
    framework_median_nn,
    periodic_accessibility_tree,
    project_anchor_to_support_plane,
    ray_exposure_mask,
    top_layer_mask_by_normal,
    wrap_anchors_with_supports,
    wrap_if_periodic,
)
from .site_types import (
    SiteCandidateBatch,
    concat_candidate_batches,
    empty_candidate_batch,
)

_TOPOLOGY_TREE_MARGIN_PAD_ANG: float = 1.0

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
_HEX_CHORD_PAIRS = (
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 4),
    (2, 5),
    (3, 5),
)


def _canon_edge(u: int, v: int) -> tuple[int, int]:
    """Return canonical undirected edge ``(min, max)``."""
    return (u, v) if u < v else (v, u)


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
    except QhullError as exc:
        logger.debug("%s failed (%s)", builder.__name__, exc)
        return None


def _try_convex_hull(positions: np.ndarray) -> ConvexHull | None:
    """Return a ConvexHull, or ``None`` if Qhull cannot build one."""
    return _try_qhull(positions, ConvexHull, min_points=4)


def try_delaunay(points: np.ndarray) -> Delaunay | None:
    """Return a Delaunay triangulation, or ``None`` if Qhull cannot build one."""
    return _try_qhull(points, Delaunay, min_points=3)


def _hull_signed_distances(points: np.ndarray, hull: ConvexHull) -> np.ndarray:
    """``(n_points, n_facets)`` signed distances; interior points are ≤ 0."""
    eqs = np.asarray(hull.equations, dtype=float)
    pts = np.asarray(points, dtype=float)
    return pts @ eqs[:, :3].T + eqs[:, 3]


def _convex_hull_surface_mask(
    positions: np.ndarray,
    *,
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
    return np.max(_hull_signed_distances(pts, hull), axis=1) > -_NP_HULL_SURFACE_EPS


def _surface_atom_normals(
    positions: np.ndarray,
    surf_idx: np.ndarray,
    hull: ConvexHull,
) -> np.ndarray:
    """Outward normals for surface atoms from the hull facets they lie on."""
    eqs = np.asarray(hull.equations, dtype=float)
    signed = _hull_signed_distances(positions[surf_idx], hull)
    on_facet = np.abs(signed) <= _NP_HULL_SURFACE_EPS
    normals = _normalize_rows(
        on_facet.astype(float) @ eqs[:, :3], eps=SURFACE_NORMAL_FALLBACK_NORM_EPS
    )
    missing = np.linalg.norm(normals, axis=1) < SURFACE_NORMAL_FALLBACK_NORM_EPS
    if np.any(missing):
        com = np.mean(positions, axis=0)
        normals[missing] = _normalize_rows(
            positions[surf_idx[missing]] - com, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS
        )
    return normals


def _is_planar_quad(pts: np.ndarray, *, tol: float) -> bool:
    p = np.asarray(pts, dtype=float).reshape(4, 3)
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    nrm = float(np.linalg.norm(normal))
    if nrm < SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return False
    return abs(float(np.dot(p[3] - p[0], normal / nrm))) < float(tol)


def _is_planar_2d_cluster(positions: np.ndarray) -> tuple[bool, np.ndarray]:
    """Return ``(is_planar_2d, unit_plane_normal)`` for *positions*."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(pos) < 3:
        return False, np.array([0.0, 0.0, 1.0], dtype=float)
    eigvals, eigvecs = principal_axes(pos)
    top_eig = max(float(eigvals[2]), _DISTANCE_ZERO_EPS)
    if (
        float(eigvals[0]) <= _NP_HULL_SURFACE_EPS * top_eig
        and float(eigvals[1]) > _NP_HULL_SURFACE_EPS * top_eig
    ):
        return True, np.asarray(eigvecs[:, 0], dtype=float)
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
    out = _normalize_rows(centered, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS)
    missing = np.linalg.norm(out, axis=1) < SURFACE_NORMAL_FALLBACK_NORM_EPS
    if np.any(missing):
        _, eigvecs = principal_axes(pos)
        out[missing] = tangent_basis_from_normal(
            np.asarray(eigvecs[:, 2], dtype=float)
        )[0]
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
    out = _normalize_rows(pos[dent_arr] - com, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS)
    if float(neighbor_radius) <= 0.0 or len(pos) < 2:
        return out
    full_tree = local_tree if local_tree is not None else KDTree(pos)
    for row, ai in enumerate(dent_arr):
        ai_i = int(ai)
        hits = [
            int(h)
            for h in full_tree.query_ball_point(pos[ai_i], r=float(neighbor_radius))
            if int(h) != ai_i
        ]
        if hits:
            lift = pos[ai_i] - np.mean(pos[hits], axis=0)
            nrm = float(np.linalg.norm(lift))
            if nrm >= SURFACE_NORMAL_FALLBACK_NORM_EPS:
                out[row] = lift / nrm
    return out


# ---------------------------------------------------------------------------
# 2D slab Delaunay topology motifs
# ---------------------------------------------------------------------------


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
    ortho_basis = _slab_ortho_basis(cell)
    pos3: np.ndarray | None = (
        np.asarray(top_positions_3d, dtype=float).reshape(-1, 3)
        if top_positions_3d is not None
        else None
    )
    if pbc_ab[0] and pbc_ab[1]:
        # Use Gauss-reduced 2D basis and wrap top-layer atoms into its
        # fundamental domain so sheared/skewed >=2x2 cells keep the full
        # first periodic neighbor ring inside (-1, 0, 1)^2.
        reduced = resolve_reduced_periodic_basis(np.asarray(cell, dtype=float), pbc_ab)
        if reduced is not None and len(reduced[0]) == 2:
            vec_a, vec_b = reduced[0][0], reduced[0][1]
            b_red_3d = np.vstack([vec_a, vec_b])
            b_red_2d = b_red_3d @ ortho_basis.T
            if abs(float(np.linalg.det(b_red_2d))) > _DISTANCE_ZERO_EPS:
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


def _chordless_3step_half_paths(
    a: int,
    adj: dict[int, set[int]],
    primary_indices: set[int] | None,
) -> dict[int, list[tuple[int, int]]]:
    """Collect chordless 3-step paths ``a-b-c-d`` grouped by endpoint ``d``."""
    adj_a = adj[a]
    paths_to_d: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for b in sorted(adj_a):
        if b <= a and (primary_indices is None or b in primary_indices):
            continue
        adj_b = adj[b]
        for c in sorted(adj_b - adj_a):
            if c == b or (c <= a and (primary_indices is None or c in primary_indices)):
                continue
            for d in sorted(adj[c] - adj_a - adj_b):
                if d != c and (
                    d > a or (primary_indices is not None and d not in primary_indices)
                ):
                    paths_to_d[d].append((b, c))
    return paths_to_d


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
    center_tree = (
        occ_tree
        if occ_tree is not None
        else (KDTree(pts) if min_center_dist > 0.0 and len(pts) > 0 else None)
    )
    roots = (
        sorted(primary_indices & adj.keys())
        if primary_indices is not None
        else sorted(adj)
    )
    for a in roots:
        adj_a = adj[a]
        for d, half_paths in _chordless_3step_half_paths(
            a, adj, primary_indices
        ).items():
            adj_d = adj[d]
            for (b, c), (f, e) in combinations(half_paths, 2):
                adj_b, adj_c = adj[b], adj[c]
                if (
                    f <= b
                    or b == e
                    or c in (e, f)
                    or not adj_b.isdisjoint((e, f))
                    or not adj_c.isdisjoint((e, f))
                    or (adj_a & adj_c & adj[e])
                    or (adj_b & adj_d & adj[f])
                ):
                    continue
                cycle = (a, b, c, d, e, f)
                key = frozenset(cycle)
                if key in seen:
                    continue
                ring_pts = pts[list(cycle)]
                centroid = np.mean(ring_pts, axis=0)
                if (
                    center_tree is not None
                    and float(center_tree.query(centroid)[0]) < min_center_dist
                ):
                    continue
                centered = ring_pts - centroid
                eigvals = np.linalg.eigvalsh(centered.T @ centered)
                if float(np.sqrt(max(eigvals[0], 0.0) / len(ring_pts))) > planar_tol:
                    continue
                seen.add(key)
                rings.append(cycle)
    rings.sort()
    return rings


type _SimplexGraph = tuple[
    float | None,
    KDTree | None,
    dict[tuple[int, int], float],
    list[tuple[int, int, int]],
    dict[tuple[int, int], list[tuple[int, int]]],
]


def _build_simplex_edge_graph(
    simp_arr: np.ndarray, base_arr: np.ndarray
) -> _SimplexGraph | None:
    """Compute NN spacing and filter Delaunay simplices/edges by edge cutoff."""
    median_nn1: float | None = None
    metric_tree: KDTree | None = None
    if len(base_arr) >= 2:
        dim = base_arr.shape[1] if base_arr.ndim == 2 else 3
        metric_tree = KDTree(base_arr)
        nn_raw, _ = metric_tree.query(
            np.asarray(base_arr, dtype=np.float64).reshape(-1, dim), k=2
        )
        nn1 = np.asarray(nn_raw, dtype=float).reshape(len(base_arr), -1)[:, -1]
        pos_nn = nn1[np.isfinite(nn1) & (nn1 > _GEOM_TOL_TIGHT)]
        if len(pos_nn) > 0:
            median_nn1 = float(np.median(pos_nn))
    edge_cutoff = (
        _SLAB_EDGE_CUTOFF_NN_SCALE * median_nn1 if median_nn1 is not None else None
    )
    raw_tris: list[tuple[int, int, int]] = []
    unique_edges_set: set[tuple[int, int]] = set()
    for raw_s in simp_arr:
        u, v, w = int(raw_s[0]), int(raw_s[1]), int(raw_s[2])
        if len({u, v, w}) == 3:
            raw_tris.append((u, v, w))
            unique_edges_set.update(
                (_canon_edge(u, v), _canon_edge(v, w), _canon_edge(u, w))
            )
    if not unique_edges_set:
        return None
    edge_list = list(unique_edges_set)
    ea_idx = np.fromiter((a for a, _ in edge_list), dtype=int, count=len(edge_list))
    eb_idx = np.fromiter((b for _, b in edge_list), dtype=int, count=len(edge_list))
    all_edge_dists = dict(
        zip(
            edge_list,
            np.linalg.norm(base_arr[ea_idx] - base_arr[eb_idx], axis=1).tolist(),
            strict=True,
        )
    )
    valid_edges: dict[tuple[int, int], float] = {}
    valid_tris: list[tuple[int, int, int]] = []
    edge_to_tris: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for u, v, w in raw_tris:
        tri_edges = (
            (_canon_edge(u, v), w),
            (_canon_edge(v, w), u),
            (_canon_edge(u, w), v),
        )
        all_short = True
        for e_pair, _ in tri_edges:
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
    return median_nn1, metric_tree, valid_edges, valid_tris, edge_to_tris


def _merge_delaunay_quads(
    edge_to_tris: dict[tuple[int, int], list[tuple[int, int]]],
    valid_edges: dict[tuple[int, int], float],
    pts_metric: np.ndarray,
    bridge_cutoff: float | None,
) -> tuple[set[int], list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    """Merge shared-diagonal Delaunay triangles into planar 4-fold quads."""
    merged_tris: set[int] = set()
    suppressed_diags: list[tuple[int, int]] = []
    merged_quads: list[tuple[int, int, int, int]] = []
    shared_candidates = sorted(
        (
            (valid_edges[edge], edge, adj)
            for edge, adj in edge_to_tris.items()
            if len(adj) == 2
        ),
        key=lambda item: (-item[0], item[1]),
    )
    for d_uv, (u, v), ((t1, w1), (t2, w2)) in shared_candidates:
        if t1 in merged_tris or t2 in merged_tris or w1 == w2:
            continue
        perim = (
            valid_edges[_canon_edge(u, w1)],
            valid_edges[_canon_edge(w1, v)],
            valid_edges[_canon_edge(v, w2)],
            valid_edges[_canon_edge(w2, u)],
        )
        p_min, p_max, p_mean = min(perim), max(perim), 0.25 * sum(perim)
        # Aspect ratio <= 1.48 supports both square fcc(100) (1.0) and
        # rectangular fcc(110) (sqrt(2) ≈ 1.414) 4-fold hollows.
        if (
            p_min <= SURFACE_NORMAL_FALLBACK_NORM_EPS
            or p_max / p_min > _SLAB_QUAD_ASPECT_MAX
            or (bridge_cutoff is not None and p_max > bridge_cutoff)
        ):
            continue
        d_w = float(np.linalg.norm(pts_metric[w1] - pts_metric[w2]))
        if not (
            _SLAB_QUAD_DIAG_MIN_SCALE * p_mean
            <= d_uv
            <= _SLAB_QUAD_DIAG_MAX_SCALE * p_mean
        ) or abs(d_uv - d_w) > _SLAB_QUAD_DIAG_DIFF_MAX * max(d_uv, d_w):
            continue
        if pts_metric.shape[1] == 3 and not _is_planar_quad(
            np.stack([pts_metric[u], pts_metric[w1], pts_metric[v], pts_metric[w2]]),
            tol=_SLAB_RING_PLANAR_TOL_SCALE * p_mean,
        ):
            continue
        merged_tris.update((t1, t2))
        suppressed_diags.append((u, v))
        merged_quads.append((u, w1, v, w2))
    return merged_tris, suppressed_diags, merged_quads


def _coord_key(pt: np.ndarray) -> tuple[float, ...]:
    return tuple(round(float(v), _GRID_AXIS_KEY_DECIMALS) for v in pt)


def _detect_slab_hex_rings(
    valid_edges: dict[tuple[int, int], float],
    pts_metric: np.ndarray,
    primary_set: set[int] | None,
    median_nn1: float | None,
    metric_tree: KDTree | None,
) -> tuple[list[tuple[int, int, int, int, int, int]], list[tuple[int, int]]]:
    """Detect chordless 6-rings (graphene / h-BN) and their interior chord pairs."""
    if median_nn1 is None:
        return [], []
    bond_cut = _SLAB_HEX_BOND_CUTOFF_NN_SCALE * median_nn1
    nn_adj: dict[int, set[int]] = defaultdict(set)
    for (i_exp, j_exp), d_e in valid_edges.items():
        if d_e <= bond_cut:
            nn_adj[i_exp].add(j_exp)
            nn_adj[j_exp].add(i_exp)
    if not nn_adj:
        return [], []
    rings = _chordless_planar_6rings(
        nn_adj,
        pts_metric,
        planar_tol=_SLAB_RING_PLANAR_TOL_SCALE * median_nn1,
        min_center_dist=_SLAB_HEX_OCCUPIED_CENTER_NN_SCALE * median_nn1,
        occ_tree=metric_tree,
        primary_indices=primary_set,
    )
    chords = [(ring[ri], ring[rj]) for ring in rings for ri, rj in _HEX_CHORD_PAIRS]
    return rings, chords


def _iter_unique_simplex_sites(
    simplices: np.ndarray,
    origin_local: list[int],
    base_points: np.ndarray,
    *,
    image_shifts: Sequence[tuple[int, int]] | None = None,
) -> Iterator[tuple[str, tuple[int, ...], np.ndarray, np.ndarray]]:
    """Yield unique bridge midpoints and 3-/4-/6-fold hollow centroids with supports."""
    simp_arr = np.asarray(simplices, dtype=int)
    if len(simp_arr) == 0:
        return
    base_arr = np.asarray(base_points, dtype=float)
    graph = _build_simplex_edge_graph(simp_arr, base_arr)
    if graph is None:
        return
    median_nn1, metric_tree, valid_edges, valid_tris, edge_to_tris = graph
    # Allow up to 1.80 * nn1 for triangulated rectangular 4-fold diagonals
    # (fcc(110) diagonal = sqrt(3) * nn1 = 1.732), while keeping bridges
    # bounded at 1.65 * nn1 so diagonals are never emitted as bridges.
    bridge_cutoff = (
        _SLAB_BRIDGE_CUTOFF_NN_SCALE * median_nn1 if median_nn1 is not None else None
    )
    primary_set = (
        {i for i, sh in enumerate(image_shifts) if sh == (0, 0)}
        if image_shifts is not None
        else None
    )

    def _ek(a: int, b: int) -> tuple[int, int, int, int]:
        oa, ob = int(origin_local[a]), int(origin_local[b])
        if image_shifts is None:
            return (oa, ob, 0, 0)
        sa, sb = image_shifts[a], image_shifts[b]
        return (oa, ob, sb[0] - sa[0], sb[1] - sa[1])

    merged_tris, quad_diags, merged_quads = _merge_delaunay_quads(
        edge_to_tris, valid_edges, base_arr, bridge_cutoff
    )
    hex_rings, hex_chords = _detect_slab_hex_rings(
        valid_edges, base_arr, primary_set, median_nn1, metric_tree
    )
    suppressed_edge_keys: set[tuple[int, int, int, int]] = set()
    for u, v in (*quad_diags, *hex_chords):
        suppressed_edge_keys.add(_ek(u, v))
        suppressed_edge_keys.add(_ek(v, u))

    seen_edges: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    for i_exp, j_exp in sorted(valid_edges):
        if (
            (bridge_cutoff is not None and valid_edges[(i_exp, j_exp)] > bridge_cutoff)
            or (primary_set is not None and primary_set.isdisjoint((i_exp, j_exp)))
            or _ek(i_exp, j_exp) in suppressed_edge_keys
        ):
            continue
        li, lj = origin_local[i_exp], origin_local[j_exp]
        pair, supp_pts = (
            ((li, lj), base_arr[[i_exp, j_exp]])
            if li <= lj
            else ((lj, li), base_arr[[j_exp, i_exp]])
        )
        mid = 0.5 * (base_arr[i_exp] + base_arr[j_exp])
        edge_key = (pair, _coord_key(mid))
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            yield "bridge", pair, mid, supp_pts

    hollow_polys: list[tuple[int, ...]] = [*merged_quads, *hex_rings]
    for t_idx, (u, v, w) in enumerate(valid_tris):
        if t_idx in merged_tris or any(
            (
                bridge_cutoff is not None
                and valid_edges[_canon_edge(a, b)] > bridge_cutoff
            )
            or _ek(a, b) in suppressed_edge_keys
            for a, b in ((u, v), (v, w), (u, w))
        ):
            continue
        hollow_polys.append((u, v, w))
    seen_hollows: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    for poly in hollow_polys:
        if primary_set is not None and primary_set.isdisjoint(poly):
            continue
        exp_ordered = sorted(poly, key=lambda idx: origin_local[idx])
        local_ids = tuple(origin_local[idx] for idx in exp_ordered)
        centroid = np.mean(base_arr[list(poly)], axis=0)
        poly_key = (local_ids, _coord_key(centroid))
        if poly_key not in seen_hollows:
            seen_hollows.add(poly_key)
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

    n_hat = float(face_sign) * slab_normal(cell)
    top_atom_indices = np.asarray(top_atom_indices, dtype=int)
    top_positions = positions[top_atom_indices]
    radii = (
        framework_radii
        if framework_radii is not None
        else tabulated_radii(list(symbols), kind="covalent")
    )
    max_r = float(np.max(radii[top_atom_indices]))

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
        pts, shifted_supports, _ = wrap_anchors_with_supports(
            anchors, supports, cell, pbc
        )
        candidates.append(pts)
        candidate_sources.extend([source] * len(pts))
        candidate_atoms.extend(atom_ids)
        candidate_supports.extend(shifted_supports)

    _add_batch(
        top_positions,
        "topology_atop",
        [(int(ai),) for ai in top_atom_indices],
        [top_positions[i : i + 1] for i in range(len(top_atom_indices))],
    )

    top_positions_2d = top_positions @ _slab_ortho_basis(cell).T
    exp2d, expanded_origin_local_index, exp3d = _expand_top_layer_ab_images(
        top_positions_2d,
        cell=cell,
        pbc=pbc,
        top_positions_3d=top_positions,
    )
    if len(exp2d) >= 3:
        assert exp3d is not None
        exp_tri = try_delaunay(exp2d)
        if exp_tri is not None:
            by_kind: dict[
                str, tuple[list[np.ndarray], list[tuple[int, ...]], list[np.ndarray]]
            ] = {"bridge": ([], [], []), "hollow": ([], [], [])}
            ranges_a = (-1, 0, 1) if bool(pbc[0]) else (0,)
            ranges_b = (-1, 0, 1) if bool(pbc[1]) else (0,)
            exp_shifts = [
                (ia, ib)
                for ia in ranges_a
                for ib in ranges_b
                for _ in range(len(top_atom_indices))
            ]
            for kind, ids, pt, supp_3d in _iter_unique_simplex_sites(
                exp_tri.simplices,
                expanded_origin_local_index,
                exp3d,
                image_shifts=exp_shifts,
            ):
                supp_arr = np.asarray(supp_3d, dtype=float)
                pt_arr = np.asarray(pt, dtype=float)
                if kind == "hollow":
                    pt_arr = project_anchor_to_support_plane(pt_arr, n_hat, supp_arr)
                pts_k, atoms_k, supps_k = by_kind[kind]
                pts_k.append(pt_arr)
                atoms_k.append(tuple(int(top_atom_indices[i]) for i in ids))
                supps_k.append(supp_arr)
            for kind, (pts_k, atoms_k, supps_k) in by_kind.items():
                if pts_k:
                    _add_batch(
                        np.asarray(pts_k, dtype=float),
                        f"topology_{kind}",
                        atoms_k,
                        supps_k,
                    )

    cand_arr = np.vstack(candidates)
    keep = _deduplicate_points(cand_arr, _SITE_DEDUP_TOLERANCE_ANG, cell=cell, pbc=pbc)
    kept_idx = np.nonzero(keep)[0]
    verts = cand_arr[keep]
    sources = [candidate_sources[i] for i in kept_idx]
    atoms = [candidate_atoms[i] for i in kept_idx]
    supports = [candidate_supports[i] for i in kept_idx]
    probe_pts = np.empty_like(verts)
    for k in range(len(verts)):
        site_r = float(np.max(radii[list(atoms[k])])) if atoms[k] else max_r
        lift_dir = n_hat
        if sources[k] == "topology_bridge" and len(supports[k]) == 2:
            bond = supports[k][1] - supports[k][0]
            b_norm = float(np.linalg.norm(bond))
            if b_norm > SURFACE_NORMAL_FALLBACK_NORM_EPS:
                b_hat = bond / b_norm
                n_perp = project_out_normal(n_hat, b_hat)
                perp_norm = float(np.linalg.norm(n_perp))
                if perp_norm > SURFACE_NORMAL_FALLBACK_NORM_EPS:
                    lift_dir = n_perp / perp_norm
        probe_pts[k] = verts[k] + (site_r + float(probe_radius)) * lift_dir
    probe_pts = wrap_if_periodic(probe_pts, cell, pbc)
    clears = batch_clearances(probe_pts, accessibility_tree, radii, len(positions))
    keep_acc = clears >= float(probe_radius) - _GEOM_TOL_TINY
    if not np.any(keep_acc):
        return empty
    acc_idx = np.nonzero(keep_acc)[0]
    verts = verts[keep_acc]
    sources = [sources[i] for i in acc_idx]
    atoms = [atoms[i] for i in acc_idx]
    supports = [supports[i] for i in acc_idx]
    clears = clears[keep_acc]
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


def _collect_np_hollow_motifs(
    edges: list[tuple[int, int]],
    adj: dict[int, set[int]],
    surf_pos: np.ndarray,
    atom_out: np.ndarray,
    local_to_global: dict[int, int],
    com: np.ndarray,
    planar_tol: float,
    metal_nn: float,
    surf_tree: KDTree | None = None,
) -> list[tuple[np.ndarray, tuple[int, ...], np.ndarray]]:
    """Collect 3-, 4-, and 6-fold nanoparticle hollow ``(centroid, global_ids, normal)``."""
    motifs: list[tuple[np.ndarray, tuple[int, ...], np.ndarray]] = []

    def _append_hollow(
        idxs: Sequence[int], raw_normal: np.ndarray, centroid: np.ndarray
    ) -> None:
        nrm = float(np.linalg.norm(raw_normal))
        if nrm < SURFACE_NORMAL_FALLBACK_NORM_EPS:
            return
        ref_out = np.sum(atom_out[list(idxs)], axis=0)
        if float(np.linalg.norm(ref_out)) < SURFACE_NORMAL_FALLBACK_NORM_EPS:
            ref_out = centroid - com
        n_hat = raw_normal / nrm
        if float(np.dot(n_hat, ref_out)) < 0.0:
            n_hat = -n_hat
        motifs.append(
            (centroid, tuple(sorted(local_to_global[m] for m in idxs)), n_hat)
        )

    seen_tris: set[tuple[int, ...]] = set()
    for i, j in edges:
        for k in sorted(adj[i] & adj[j]):
            tri = tuple(sorted((i, j, k)))
            if tri not in seen_tris:
                seen_tris.add(tri)
                pts = surf_pos[list(tri)]
                _append_hollow(
                    tri,
                    np.cross(pts[1] - pts[0], pts[2] - pts[0]),
                    np.mean(pts, axis=0),
                )

    seen_quads: set[tuple[int, ...]] = set()
    for i, j in edges:
        adj_i, adj_j = adj[i], adj[j]
        for a in [v for v in sorted(adj_i) if v > i and v != j and v not in adj_j]:
            for b in sorted((adj_j & adj[a]) - adj_i):
                if b <= i:
                    continue
                quad = tuple(sorted((i, a, b, j)))
                if quad in seen_quads:
                    continue
                ordered = (i, a, b, j)
                pts = surf_pos[list(ordered)]
                if _is_planar_quad(pts, tol=planar_tol):
                    seen_quads.add(quad)
                    _append_hollow(
                        ordered,
                        np.cross(pts[1] - pts[0], pts[3] - pts[0]),
                        np.mean(pts, axis=0),
                    )

    for ring in _chordless_planar_6rings(
        adj,
        surf_pos,
        planar_tol=planar_tol,
        min_center_dist=_SLAB_HEX_OCCUPIED_CENTER_NN_SCALE * float(metal_nn),
        occ_tree=surf_tree,
    ):
        pts = surf_pos[list(ring)]
        centroid = np.mean(pts, axis=0)
        _, eigvecs = principal_axes(pts)
        _append_hollow(ring, np.asarray(eigvecs[:, 0], dtype=float), centroid)
    return motifs


def _nanoparticle_surface_skin(
    positions: np.ndarray,
    radii: np.ndarray,
    hull: ConvexHull | None,
    *,
    hull_surface_indices: np.ndarray | None,
    dent_radius: float,
    com: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    accessibility_tree: KDTree,
    accessibility_tree_margin: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(surf_idx, atom_out)`` for outer hull atoms plus exposed interior dents."""
    if hull is None:
        return np.arange(len(positions), dtype=int), _fallback_cluster_normals(
            positions
        )
    surf_idx = (
        np.asarray(hull_surface_indices, dtype=int)
        if hull_surface_indices is not None
        else np.nonzero(_convex_hull_surface_mask(positions, hull=hull))[0].astype(int)
    )
    if len(surf_idx) == 0:
        return surf_idx, np.empty((0, 3), dtype=float)
    atom_out = _surface_atom_normals(positions, surf_idx, hull)
    not_hull = np.ones(len(positions), dtype=bool)
    not_hull[surf_idx] = False
    near_idx = np.nonzero(not_hull)[0]
    if len(near_idx) > 0 and dent_radius > 0.0:
        near_dist, _ = KDTree(positions[surf_idx]).query(
            _as_pts64(positions[near_idx]), k=1
        )
        near_idx = near_idx[np.asarray(near_dist, dtype=float).ravel() <= dent_radius]
    if len(near_idx) > 0:
        outward = _local_dent_normals(
            positions,
            near_idx,
            neighbor_radius=dent_radius,
            com=com,
            local_tree=accessibility_tree,
        )
        alive = np.linalg.norm(outward, axis=1) > SURFACE_NORMAL_FALLBACK_NORM_EPS
        near_idx, outward = near_idx[alive], outward[alive]
        exposed = ray_exposure_mask(
            positions[near_idx],
            outward,
            positions,
            radii,
            exclude_indices=near_idx,
            cell=cell,
            pbc=pbc,
            tree=accessibility_tree,
            tree_margin=accessibility_tree_margin,
        )
        if np.any(exposed):
            surf_idx = np.concatenate([surf_idx, near_idx[exposed].astype(int)])
            atom_out = np.vstack([atom_out, outward[exposed]])
    return surf_idx, atom_out


def _nanoparticle_surface_graph(
    surf_pos: np.ndarray,
    surf_radii: np.ndarray,
    *,
    bond_scale: float,
    max_pair_bond: float,
) -> tuple[dict[int, set[int]], list[tuple[int, int]], KDTree | None]:
    """Build covalent adjacency graph and KDTree over nanoparticle surface atoms."""
    adj: dict[int, set[int]] = defaultdict(set)
    edges: list[tuple[int, int]] = []
    if len(surf_pos) < 2:
        return adj, edges, None
    surf_tree = KDTree(surf_pos)
    raw_pairs = sorted(surf_tree.query_pairs(r=max_pair_bond))
    if raw_pairs:
        pair_arr = np.asarray(raw_pairs, dtype=int)
        pair_d = np.linalg.norm(
            surf_pos[pair_arr[:, 0]] - surf_pos[pair_arr[:, 1]], axis=1
        )
        r_sum = surf_radii[pair_arr[:, 0]] + surf_radii[pair_arr[:, 1]]
        keep_bond = (pair_d >= _NP_BOND_MIN_COVALENT_SCALE * r_sum) & (
            pair_d <= bond_scale * r_sum
        )
        for i, j in pair_arr[keep_bond].tolist():
            adj[i].add(j)
            adj[j].add(i)
            edges.append((i, j))
    return adj, edges, surf_tree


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
    is_planar_2d = hull is None and _is_planar_2d_cluster(positions)[0]

    radii = (
        framework_radii
        if framework_radii is not None
        else tabulated_radii(symbols, kind="covalent")
    )
    max_r = float(np.max(radii)) if len(radii) else _SURFACE_COVALENT_RADIUS_FALLBACK
    com = np.mean(positions, axis=0)
    bond_scale = float(CONTACT_COVALENT_SCALE_DEFAULT)
    max_pair_bond = bond_scale * 2.0 * max_r
    dent_radius = max(float(metal_nn) * _NP_NN_BOND_MAX_SCALE, max_pair_bond)
    planar_tol = float(metal_nn) * _NP_PLANAR_4RING_TOL_SCALE

    surf_idx, atom_out = _nanoparticle_surface_skin(
        positions,
        radii,
        hull,
        hull_surface_indices=hull_surface_indices,
        dent_radius=dent_radius,
        com=com,
        cell=cell,
        pbc=pbc,
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
    )
    if len(surf_idx) == 0:
        return empty

    surf_pos = positions[surf_idx]
    local_to_global = {int(i): int(g) for i, g in enumerate(surf_idx)}
    adj, edges, surf_tree = _nanoparticle_surface_graph(
        surf_pos, radii[surf_idx], bond_scale=bond_scale, max_pair_bond=max_pair_bond
    )

    pending_pts: list[np.ndarray] = []
    pending_probes: list[np.ndarray] = []
    pending_sources: list[str] = []
    pending_atoms: list[tuple[int, ...]] = []
    pending_normals: list[np.ndarray] = []
    # Planar 2D nanoflakes expose both faces symmetrically.
    face_signs = (1.0, -1.0) if is_planar_2d else (1.0,)

    def _add(
        anchor: np.ndarray,
        source: str,
        atoms: tuple[int, ...],
        *,
        normal: np.ndarray,
    ) -> None:
        anchor_arr = np.asarray(anchor, dtype=float)
        n_vec = np.asarray(normal, dtype=float).copy()
        site_r = float(np.max(radii[list(atoms)])) if atoms else max_r
        site_height = site_r + float(probe_radius)
        for sign in face_signs:
            pending_pts.append(anchor_arr)
            pending_probes.append(anchor_arr + (sign * site_height) * n_vec)
            pending_sources.append(source)
            pending_atoms.append(atoms)
            pending_normals.append(sign * n_vec)

    for i, ai in enumerate(surf_idx):
        n_hat = atom_out[i]
        if float(np.linalg.norm(n_hat)) >= SURFACE_NORMAL_FALLBACK_NORM_EPS:
            _add(positions[int(ai)], "topology_atop", (int(ai),), normal=n_hat)

    for i, j in edges:
        bond = surf_pos[j] - surf_pos[i]
        b_norm = float(np.linalg.norm(bond))
        raw_sum = atom_out[i] + atom_out[j]
        if b_norm > SURFACE_NORMAL_FALLBACK_NORM_EPS:
            b_hat = bond / b_norm
            perp = project_out_normal(raw_sum, b_hat)
            n_hat = unit_normal(
                perp, fallback=None, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS
            )
            if float(np.linalg.norm(n_hat)) < SURFACE_NORMAL_FALLBACK_NORM_EPS:
                n_hat = tangent_basis_from_normal(b_hat)[0]
        else:
            n_hat = unit_normal(
                raw_sum,
                fallback=np.array([0.0, 0.0, 1.0], dtype=float),
                eps=SURFACE_NORMAL_FALLBACK_NORM_EPS,
            )
        _add(
            0.5 * (surf_pos[i] + surf_pos[j]),
            "topology_bridge",
            (local_to_global[i], local_to_global[j]),
            normal=n_hat,
        )

    for centroid, global_ids, n_hat in _collect_np_hollow_motifs(
        edges,
        adj,
        surf_pos,
        atom_out,
        local_to_global,
        com,
        planar_tol,
        metal_nn,
        surf_tree=surf_tree,
    ):
        supp_pts = positions[list(global_ids)]
        anchored = anchor_wall_vertex(centroid, n_hat, supp_pts)
        _add(anchored, "topology_hollow", global_ids, normal=n_hat)

    if not pending_pts:
        return empty

    cand_arr = np.asarray(pending_pts, dtype=float)
    probe_arr = _as_pts64(pending_probes)
    cand_normals = np.asarray(pending_normals, dtype=float)
    clears = batch_clearances(probe_arr, accessibility_tree, radii, len(positions))
    keep_acc = clears >= float(probe_radius) - _GEOM_TOL_TINY
    if not np.any(keep_acc):
        return empty
    acc_idx = np.nonzero(keep_acc)[0]
    cand_arr = cand_arr[keep_acc]
    cand_normals = cand_normals[keep_acc]
    clears = clears[keep_acc]
    acc_sources = [pending_sources[i] for i in acc_idx]
    acc_atoms = [pending_atoms[i] for i in acc_idx]
    # Preserve opposing normals on thin/planar 2D clusters and hollow cages.
    keep = deduplicate_points_hemisphere_aware(
        cand_arr,
        _SITE_DEDUP_TOLERANCE_ANG,
        cell=cell,
        pbc=pbc,
        normals=cand_normals,
    )
    kept = np.nonzero(keep)[0]
    kept_atoms = [acc_atoms[i] for i in kept]
    return SiteCandidateBatch(
        vertices=cand_arr[keep],
        source_hints=[acc_sources[i] for i in kept],
        atom_indices=kept_atoms,
        normals=cand_normals[keep],
        clearances=clears[keep],
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
        support_positions=[positions[list(a)] for a in kept_atoms],
    )


def _topology_tree_margin(radii: np.ndarray, probe_radius: float) -> float:
    """Return accessibility tree margin covering framework radii plus probe."""
    max_r = float(np.max(radii)) if len(radii) else _SURFACE_COVALENT_RADIUS_FALLBACK
    return 2.0 * max_r + 2.0 * float(probe_radius) + _TOPOLOGY_TREE_MARGIN_PAD_ANG


def generate_topology_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    symbols: list[str],
    material_type: str,
    probe_radius: float,
    top_layer_tolerance: float,
    side_policy: SidePolicy = "positive",
    framework_radii: np.ndarray | None = None,
) -> SiteCandidateBatch:
    """Enumerate slab or nanoparticle topology candidates."""
    radii = (
        framework_radii
        if framework_radii is not None
        else tabulated_radii(symbols, kind="covalent")
    )
    tree_margin = _topology_tree_margin(radii, probe_radius)
    if material_type == "nanoparticle":
        local_tree = KDTree(positions)
        hull = _try_convex_hull(positions)
        surface_idx: np.ndarray | None = None
        if hull is not None:
            surface_idx = np.nonzero(_convex_hull_surface_mask(positions, hull=hull))[0]
            ref_positions = (
                positions[surface_idx] if len(surface_idx) >= 2 else positions
            )
        else:
            ref_positions = positions
        metal_nn = framework_median_nn(ref_positions, cell, pbc)
        return _generate_nanoparticle_topology_sites(
            positions,
            local_tree,
            float(probe_radius),
            metal_nn=metal_nn,
            cell=cell,
            pbc=pbc,
            symbols=symbols,
            hull=hull,
            hull_surface_indices=surface_idx,
            framework_radii=radii,
            accessibility_tree_margin=tree_margin,
        )

    policy = _require_side_policy(side_policy)
    accessibility_tree = periodic_accessibility_tree(positions, cell, pbc, tree_margin)
    effective_margin = tree_margin + _PERIODIC_IMAGE_MARGIN_PAD_ANG
    vac_sign = float(slab_vacuum_face_sign(positions, cell))
    face_signs: tuple[float, ...] = {
        "positive": (vac_sign,),
        "negative": (-vac_sign,),
        "all": (vac_sign, -vac_sign),
    }[policy]
    all_nn = framework_median_nn(positions, cell, pbc)
    face_batches: list[SiteCandidateBatch] = []
    for sign in face_signs:
        top_mask = top_layer_mask_by_normal(
            positions,
            cell,
            float(top_layer_tolerance),
            face_sign_override=sign,
        )
        top_idx = np.nonzero(top_mask)[0]
        if len(top_idx) == 0:
            continue
        metal_nn = (
            min(framework_median_nn(positions[top_idx], cell, pbc), all_nn)
            if len(top_idx) >= 2
            else all_nn
        )
        extra_idx = exposed_lower_band_indices(
            positions,
            top_idx,
            cell,
            pbc,
            float(metal_nn),
            face_sign_override=sign,
        )
        mesh_idx = (
            np.concatenate([top_idx, extra_idx]) if len(extra_idx) > 0 else top_idx
        )
        batch = _generate_slab_topology_sites(
            positions,
            cell,
            pbc,
            mesh_idx,
            accessibility_tree,
            symbols=symbols,
            probe_radius=float(probe_radius),
            face_sign=sign,
            framework_radii=radii,
            accessibility_tree_margin=effective_margin,
        )
        if len(batch.vertices) > 0:
            face_batches.append(batch)
    if not face_batches:
        return empty_candidate_batch(
            accessibility_tree=accessibility_tree,
            accessibility_tree_margin=effective_margin,
        )
    return concat_candidate_batches(face_batches)
