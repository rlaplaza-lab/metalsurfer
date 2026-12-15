"""Voronoi site generation, topology candidates, ridge enrichment, and classification."""

import logging
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
from scipy.spatial import Delaunay, KDTree, Voronoi

from .._utils import cell_has_volume
from ._constants import (
    _ATOP_RATIO,
    _BRIDGE_EQ_TOL,
    _BRIDGE_FAR_RATIO,
    _DISTANCE_RATIO_FLOOR_EPS,
    _DISTANCE_ZERO_EPS,
    _ENRICHMENT_MAX_SUBDIVISIONS,
    _ENRICHMENT_SPACING_BETA,
    _HOLLOW_EQ_TOL,
    _PORE_THRESHOLD_MIN_ANGSTROM,
    _SITE_CLASSIFICATION_NEIGHBOURS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ._parallel import DEFAULT_N_JOBS, parallel_map, resolve_materialize_workers
from .site_coords import (
    _build_periodic_images,
    _deduplicate_points,
    _deduplicate_points_with_mapping,
    _derive_voronoi_distance_window,
    _minimum_image_cartesian_delta,
    _periodic_image_offsets,
    _project_to_slab_plane,
    _slab_outward_normal,
    _slab_plane_projectors,
    _wrap_cartesian,
    derive_pore_threshold,
)
from .site_np import _is_planar_quad, try_delaunay

logger = logging.getLogger(__name__)


def _expand_top_layer_ab_images(
    top_xy: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    top_positions_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int], np.ndarray | None]:
    """Expand top-layer 2D points by ±1 images along periodic a/b.

    Returns ``(exp_xy, origin_local, exp_3d_or_None)``.
    """
    ranges_a = (-1, 0, 1) if bool(pbc[0]) else (0,)
    ranges_b = (-1, 0, 1) if bool(pbc[1]) else (0,)
    top_xy_arr = np.asarray(top_xy, dtype=float).reshape(-1, 2)
    n_top = len(top_xy_arr)
    if n_top == 0:
        empty_3d = (
            np.empty((0, 3), dtype=float) if top_positions_3d is not None else None
        )
        return np.empty((0, 2), dtype=float), [], empty_3d
    _, ortho_basis = _slab_plane_projectors(cell)
    offsets_3d = np.array(
        [ia * cell[0] + ib * cell[1] for ia in ranges_a for ib in ranges_b],
        dtype=float,
    )
    offsets_2d = offsets_3d @ ortho_basis.T
    exp_xy_arr = (top_xy_arr[None, :, :] + offsets_2d[:, None, :]).reshape(-1, 2)
    origin_local = list(range(n_top)) * len(offsets_3d)
    exp3d_arr: np.ndarray | None = None
    if top_positions_3d is not None:
        pos3 = np.asarray(top_positions_3d, dtype=float).reshape(-1, 3)
        exp3d_arr = (pos3[None, :, :] + offsets_3d[:, None, :]).reshape(-1, 3)
    return exp_xy_arr, origin_local, exp3d_arr


def _iter_unique_simplex_sites(
    simplices: np.ndarray,
    origin_local: list[int],
    base_points: np.ndarray,
    *,
    points_3d: np.ndarray | None = None,
    max_edge_length: float | None = None,
) -> Iterator[tuple[str, tuple[int, ...], np.ndarray]]:
    """Yield unique bridge midpoints and hollow centroids over Delaunay simplices.

    Yields ``(kind, local_ids, point)`` where *kind* is ``"bridge"`` or
    ``"hollow"``, *local_ids* are the origin-cell indices contributing to the
    candidate, and *point* is computed from *base_points*. Long chords exceeding
    the nearest-neighbour bond cutoff are filtered out, and cocircular ``(100)``
    square right-triangle pairs are merged into 4-fold hollows while suppressing
    the shared diagonal pseudo-bridge.
    """
    simp_arr = np.asarray(simplices, dtype=int)
    if len(simp_arr) == 0:
        return
    base_arr = np.asarray(base_points, dtype=float)
    pts_metric = (
        np.asarray(points_3d, dtype=float) if points_3d is not None else base_arr
    )
    edge_cutoff = float(max_edge_length) if max_edge_length is not None else None
    if edge_cutoff is None and len(pts_metric) >= 2:
        dim = pts_metric.shape[1] if pts_metric.ndim == 2 else 3
        nn_raw, _ = KDTree(pts_metric).query(
            np.asarray(pts_metric, dtype=np.float64).reshape(-1, dim), k=2
        )
        nn1 = np.asarray(nn_raw, dtype=float).reshape(len(pts_metric), -1)[:, -1]
        pos_nn = nn1[np.isfinite(nn1) & (nn1 > 1e-8)]
        if len(pos_nn) > 0:
            edge_cutoff = 1.65 * float(np.median(pos_nn))

    def _metric_dist(a: int, b: int) -> float:
        return float(np.linalg.norm(pts_metric[a] - pts_metric[b]))

    def _edge_vec_key(a: int, b: int) -> tuple[int, int, tuple[float, ...]]:
        oa, ob = int(origin_local[a]), int(origin_local[b])
        vec = base_arr[b] - base_arr[a]
        return (oa, ob, tuple(round(float(v), 4) for v in vec))

    valid_edges: dict[tuple[int, int], float] = {}
    valid_tris: list[tuple[int, int, int]] = []
    edge_to_tris: dict[tuple[int, int], list[tuple[int, int]]] = {}

    for raw_s in simp_arr:
        u, v, w = int(raw_s[0]), int(raw_s[1]), int(raw_s[2])
        if len({u, v, w}) != 3:
            continue
        tri_edges = (
            ((min(u, v), max(u, v)), w),
            ((min(v, w), max(v, w)), u),
            ((min(u, w), max(u, w)), v),
        )
        all_short = True
        for (ea, eb), _opp in tri_edges:
            d_e = valid_edges.get((ea, eb))
            if d_e is None:
                d_e = _metric_dist(ea, eb)
                if edge_cutoff is None or d_e <= edge_cutoff:
                    valid_edges[(ea, eb)] = d_e
                else:
                    all_short = False
                    continue
            elif edge_cutoff is not None and d_e > edge_cutoff:
                all_short = False
        if not all_short:
            continue
        t_idx = len(valid_tris)
        valid_tris.append((u, v, w))
        for e_pair, opp in tri_edges:
            edge_to_tris.setdefault(e_pair, []).append((t_idx, opp))

    merged_tris: set[int] = set()
    suppressed_diagonals: set[tuple[int, int]] = set()
    suppressed_diag_vecs: set[tuple[int, int, tuple[float, ...]]] = set()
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
            _metric_dist(u, w1),
            _metric_dist(w1, v),
            _metric_dist(v, w2),
            _metric_dist(w2, u),
        )
        p_min = min(perim)
        p_max = max(perim)
        p_mean = 0.25 * sum(perim)
        if p_min <= 1e-8 or p_max / p_min > 1.20:
            continue
        d_w = _metric_dist(w1, w2)
        d_diag_max = max(d_uv, d_w)
        if d_uv < 1.25 * p_mean or d_uv > 1.58 * p_mean:
            continue
        if abs(d_uv - d_w) > 0.12 * d_diag_max:
            continue
        if pts_metric.shape[1] == 3:
            quad_3d = np.stack(
                [pts_metric[u], pts_metric[w1], pts_metric[v], pts_metric[w2]]
            )
            if not _is_planar_quad(quad_3d, tol=0.20 * p_mean):
                continue
        merged_tris.add(t1)
        merged_tris.add(t2)
        suppressed_diagonals.add(edge)
        suppressed_diag_vecs.add(_edge_vec_key(u, v))
        suppressed_diag_vecs.add(_edge_vec_key(v, u))
        merged_quads.append((u, w1, v, w2))

    seen_edges: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    seen_hollows: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()

    for i_exp, j_exp in sorted(valid_edges):
        if (i_exp, j_exp) in suppressed_diagonals:
            continue
        if _edge_vec_key(i_exp, j_exp) in suppressed_diag_vecs:
            continue
        li = origin_local[i_exp]
        lj = origin_local[j_exp]
        pair: tuple[int, ...] = (li,) if li == lj else (min(li, lj), max(li, lj))
        mid = 0.5 * (base_arr[i_exp] + base_arr[j_exp])
        edge_key = (pair, tuple(round(float(v), 5) for v in mid))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        yield "bridge", pair, mid

    for t_idx, (u, v, w) in enumerate(valid_tris):
        if t_idx in merged_tris:
            continue
        if (
            _edge_vec_key(u, v) in suppressed_diag_vecs
            or _edge_vec_key(v, w) in suppressed_diag_vecs
            or _edge_vec_key(u, w) in suppressed_diag_vecs
        ):
            continue
        local_ids = tuple(sorted({origin_local[u], origin_local[v], origin_local[w]}))
        centroid = (base_arr[u] + base_arr[v] + base_arr[w]) / 3.0
        tri_key = (local_ids, tuple(round(float(v_c), 5) for v_c in centroid))
        if tri_key in seen_hollows:
            continue
        seen_hollows.add(tri_key)
        yield "hollow", local_ids, centroid

    for u, w1, v, w2 in merged_quads:
        local_ids = tuple(
            sorted(
                {
                    origin_local[u],
                    origin_local[w1],
                    origin_local[v],
                    origin_local[w2],
                }
            )
        )
        centroid = 0.25 * (base_arr[u] + base_arr[w1] + base_arr[v] + base_arr[w2])
        quad_key = (local_ids, tuple(round(float(v_c), 5) for v_c in centroid))
        if quad_key in seen_hollows:
            continue
        seen_hollows.add(quad_key)
        yield "hollow", local_ids, centroid


def _empty_voronoi_result() -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """Empty vertices / nn distances / support-atom tuples."""
    return (
        np.empty((0, 3), dtype=float),
        np.empty(0, dtype=float),
        [],
    )


def _voronoi_primary_supports(
    vertices: np.ndarray,
    framework_tree: KDTree,
    *,
    n_origin: int,
    pore_threshold: float,
) -> list[tuple[int, ...]]:
    """Primary-cell support atoms per vertex (empty for pore centres)."""
    n = len(vertices)
    n_tree = len(np.asarray(framework_tree.data))
    if n == 0 or n_origin <= 0 or n_tree == 0:
        return []
    k = min(_SITE_CLASSIFICATION_NEIGHBOURS, n_tree)
    dists, idx = framework_tree.query(
        np.asarray(vertices, dtype=np.float64).reshape(-1, 3), k=k
    )
    dists_arr = np.asarray(dists, dtype=float).reshape(n, -1)
    idx_arr = np.asarray(idx, dtype=int).reshape(n, -1)
    out: list[tuple[int, ...]] = []
    for i in range(n):
        _site_type, support = _classify_voronoi_site_from_neighbors(
            dists_arr[i],
            idx_arr[i],
            pore_threshold=pore_threshold,
        )
        out.append(tuple(dict.fromkeys(int(j) % int(n_origin) for j in support)))
    return out


def _voronoi_sites_with_tree(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    probe_radius: float | None = None,
    max_distance: float | None = None,
    enrich: bool = True,
    *,
    symbols: list[str],
    n_jobs: int = DEFAULT_N_JOBS,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[tuple[int, ...]],
    KDTree | None,
    float,
]:
    """Like :func:`_voronoi_sites`, also returning ``(periodic_tree, margin)``."""
    positions = np.asarray(positions, dtype=float)
    if len(positions) == 0:
        v, d, a = _empty_voronoi_result()
        return v, d, a, None, 0.0

    cell = np.asarray(cell, dtype=float)
    pbc = np.asarray(pbc, dtype=bool)
    if not cell_has_volume(cell):
        logger.debug(
            "Degenerate cell for Voronoi generation; falling back to no-PBC enumeration"
        )
        pbc = np.zeros(3, dtype=bool)
    elif np.any(pbc):
        positions = _wrap_cartesian(positions, cell, pbc)

    if probe_radius is None or max_distance is None:
        derived_probe, derived_max = _derive_voronoi_distance_window(
            positions, symbols, pbc, cell
        )
        probe_radius = derived_probe if probe_radius is None else probe_radius
        max_distance = derived_max if max_distance is None else max_distance

    extension_margin = float(max_distance) + _VORONOI_DEDUP_TOLERANCE
    image_offsets = _periodic_image_offsets(cell, pbc, extension_margin)
    extended = _build_periodic_images(
        positions, cell, pbc, margin=extension_margin, offsets=image_offsets
    )
    if len(extended) < 4:
        v, d, a = _empty_voronoi_result()
        return v, d, a, None, 0.0

    try:
        vor = Voronoi(extended)
    except (ValueError, RuntimeError) as exc:
        logger.debug("Voronoi computation failed (%s); returning no vertices", exc)
        v, d, a = _empty_voronoi_result()
        return v, d, a, None, 0.0

    tree = KDTree(extended)
    raw_vertices = np.asarray(vor.vertices, dtype=float)
    if len(raw_vertices) == 0:
        v, d, a = _empty_voronoi_result()
        return v, d, a, tree, extension_margin
    finite_mask = np.all(np.isfinite(raw_vertices), axis=1)
    if not np.any(finite_mask):
        v, d, a = _empty_voronoi_result()
        return v, d, a, tree, extension_margin
    finite_raw_indices = np.nonzero(finite_mask)[0]
    finite_vertices = raw_vertices[finite_mask]

    inv_cell = np.linalg.inv(cell) if np.any(pbc) else None
    wrapped_vertices = _wrap_cartesian(finite_vertices, cell, pbc, inv_cell=inv_cell)

    nn_dists_raw, _ = tree.query(
        np.asarray(wrapped_vertices, dtype=np.float64).reshape(-1, 3), k=1
    )
    nn_dists: np.ndarray = np.asarray(nn_dists_raw, dtype=float).ravel()

    accessible = (nn_dists >= probe_radius) & (nn_dists <= max_distance)
    wrapped_vertices = wrapped_vertices[accessible]
    nn_dists = nn_dists[accessible]
    raw_accessible_indices = finite_raw_indices[accessible]

    if len(wrapped_vertices) == 0:
        v, d, a = _empty_voronoi_result()
        return v, d, a, tree, extension_margin

    dedup_offsets = (
        _periodic_image_offsets(cell, pbc, _VORONOI_DEDUP_TOLERANCE)
        if np.any(pbc)
        else None
    )
    keep, acc_to_kept = _deduplicate_points_with_mapping(
        wrapped_vertices,
        _VORONOI_DEDUP_TOLERANCE,
        cell=cell,
        pbc=pbc,
        image_offsets=dedup_offsets,
    )
    vertices = wrapped_vertices[keep]
    nn_dists = nn_dists[keep]

    if len(vertices) == 0:
        v, d, a = _empty_voronoi_result()
        return v, d, a, tree, extension_margin

    n_origin = len(positions)
    if enrich and len(vertices) >= 2:
        raw_to_kept = {
            int(raw_idx): int(kept_idx)
            for raw_idx, kept_idx in zip(
                raw_accessible_indices, acc_to_kept, strict=True
            )
        }
        vertices, nn_dists = _enrich_along_ridges(
            vertices,
            nn_dists,
            vor.ridge_vertices,
            raw_to_kept,
            extended,
            tree,
            probe_radius,
            max_distance,
            cell=cell,
            pbc=pbc,
            n_origin=n_origin,
            inv_cell=inv_cell,
            dedup_offsets=dedup_offsets,
            n_jobs=n_jobs,
        )

    atom_indices = _voronoi_primary_supports(
        vertices,
        tree,
        n_origin=n_origin,
        pore_threshold=derive_pore_threshold(list(symbols)),
    )
    return vertices, nn_dists, atom_indices, tree, extension_margin


def _voronoi_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    probe_radius: float | None = None,
    max_distance: float | None = None,
    enrich: bool = True,
    *,
    symbols: list[str],
    n_jobs: int = DEFAULT_N_JOBS,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """Voronoi vertices accessible for adsorption, optionally enriched."""
    vertices, nn_dists, atom_indices, _tree, _margin = _voronoi_sites_with_tree(
        positions,
        cell,
        pbc,
        probe_radius=probe_radius,
        max_distance=max_distance,
        enrich=enrich,
        symbols=symbols,
        n_jobs=n_jobs,
    )
    return vertices, nn_dists, atom_indices


# ---------------------------------------------------------------------------
# Topology-derived slab sites
# ---------------------------------------------------------------------------


class _SlabTopologyResult(NamedTuple):
    """Output of :func:`_generate_slab_topology_sites`.

    *atom_indices* are primary-cell support atoms for each kept vertex.
    *exp_xy* / *exp_origin* / *exp_tri* are the ±1 a/b expanded scratchpad
    (for classification reuse), or ``None`` when unavailable.
    """

    vertices: np.ndarray
    nn_dists: np.ndarray
    sources: list[str]
    atom_indices: list[tuple[int, ...]]
    primary_delaunay: Delaunay | None
    exp_xy: np.ndarray | None
    exp_origin: list[int] | None
    exp_tri: Delaunay | None


def _generate_slab_topology_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    top_atom_indices: np.ndarray,
    accessibility_tree: KDTree,
    site_height: float,
    probe_radius: float,
    max_distance: float,
    *,
    primary_delaunay: Delaunay | None = None,
    exp2d: np.ndarray | None = None,
    expanded_origin_local_index: list[int] | None = None,
    exp_tri: Delaunay | None = None,
    reuse_delaunay: bool = False,
) -> _SlabTopologyResult:
    """Generate slab atop/bridge/hollow candidates from the top layer.

    Candidates are created in an orientation-aware way and wrapped back into the
    reference cell on periodic axes. *accessibility_tree* must be MIC-aware
    under PBC (see :func:`metalsurfer.placement.site_coords.periodic_accessibility_tree`).

    When *reuse_delaunay* is True, the provided primary/expanded Delaunay objects
    are reused (planar auto-widen) instead of rebuilding Qhull.
    """
    empty_vertices = np.empty((0, 3), dtype=float)
    empty_dists = np.empty(0, dtype=float)
    empty_atoms: list[tuple[int, ...]] = []
    if len(top_atom_indices) == 0:
        return _SlabTopologyResult(
            empty_vertices, empty_dists, [], empty_atoms, None, None, None, None
        )

    n_hat = _slab_outward_normal(positions, cell)
    top_atom_indices = np.asarray(top_atom_indices, dtype=int)
    top_positions = positions[top_atom_indices]

    candidates: list[np.ndarray] = []
    candidate_dists: list[np.ndarray] = []
    candidate_sources: list[str] = []
    candidate_atoms: list[tuple[int, ...]] = []

    def _add_candidates_batch(
        anchors: np.ndarray,
        source: str,
        atom_ids: Sequence[tuple[int, ...]],
        *,
        probe_points: np.ndarray | None = None,
    ) -> None:
        """Gate accessibility on *probe_points*; store *anchors* as catalog xyz.

        *site_height* lift is probe-only. Catalog identity is the support-plane
        (or simplex) anchor so placement lifts once in the contact solve.
        """
        if len(anchors) == 0:
            return
        pts = np.asarray(anchors, dtype=float)
        if np.any(pbc):
            pts = _wrap_cartesian(pts, cell, pbc)
        probe = pts if probe_points is None else np.asarray(probe_points, dtype=float)
        if probe_points is not None and np.any(pbc):
            probe = _wrap_cartesian(probe, cell, pbc)
        dists_raw, _ = accessibility_tree.query(
            np.asarray(probe, dtype=np.float64).reshape(-1, 3), k=1
        )
        dists = np.asarray(dists_raw, dtype=float).ravel()
        keep = (probe_radius <= dists) & (dists <= max_distance)
        if not np.any(keep):
            return
        kept = np.nonzero(keep)[0]
        candidates.append(pts[keep])
        candidate_dists.append(dists[keep])
        candidate_sources.extend([source] * len(kept))
        candidate_atoms.extend(atom_ids[int(i)] for i in kept)

    # Single exit: assemble the (deduplicated) result from everything gathered.
    def _finalize() -> _SlabTopologyResult:
        if not candidates:
            return _SlabTopologyResult(
                empty_vertices,
                empty_dists,
                [],
                empty_atoms,
                primary_delaunay,
                exp2d,
                expanded_origin_local_index,
                exp_tri,
            )
        cand_arr = np.vstack(candidates)
        cand_dist = np.concatenate(candidate_dists)
        keep = _deduplicate_points(
            cand_arr, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc
        )
        kept_idx = np.nonzero(keep)[0]
        return _SlabTopologyResult(
            cand_arr[keep],
            cand_dist[keep],
            [candidate_sources[i] for i in kept_idx],
            [candidate_atoms[i] for i in kept_idx],
            primary_delaunay,
            exp2d,
            expanded_origin_local_index,
            exp_tri,
        )

    # Atop: catalog = atom positions; probe at site_height along the slab normal.
    atop_atoms = [(int(ai),) for ai in top_atom_indices]
    atop_probe = top_positions + float(site_height) * n_hat
    _add_candidates_batch(
        top_positions, "topology_atop", atop_atoms, probe_points=atop_probe
    )

    top_positions_2d = _project_to_slab_plane(top_positions, cell)
    if not reuse_delaunay:
        primary_delaunay = try_delaunay(top_positions_2d, delaunay_cls=Delaunay)

        exp2d, expanded_origin_local_index, exp3d = _expand_top_layer_ab_images(
            top_positions_2d,
            cell=cell,
            pbc=pbc,
            top_positions_3d=top_positions,
        )
        if exp3d is None:
            raise ValueError("3D image expansion failed for top-layer sites")
        if len(exp2d) < 3:
            exp_tri = None
            return _finalize()
        exp_tri = try_delaunay(exp2d, delaunay_cls=Delaunay)
    else:
        # Reuse Qhull; only rebuild image expansion for 3D lift coordinates.
        if exp2d is None or expanded_origin_local_index is None:
            raise ValueError("reuse_delaunay requires exp2d and origin indices")
        _, _, exp3d = _expand_top_layer_ab_images(
            top_positions_2d,
            cell=cell,
            pbc=pbc,
            top_positions_3d=top_positions,
        )
        if exp3d is None:
            raise ValueError("3D image expansion failed for top-layer sites")

    if exp_tri is not None:
        bridge_points: list[np.ndarray] = []
        bridge_atoms: list[tuple[int, ...]] = []
        hollow_points: list[np.ndarray] = []
        hollow_atoms: list[tuple[int, ...]] = []
        if expanded_origin_local_index is None:
            raise ValueError("expanded origin indices required for bridge/hollow")
        for kind, ids, pt in _iter_unique_simplex_sites(
            exp_tri.simplices,
            expanded_origin_local_index,
            exp3d,
            points_3d=exp3d,
        ):
            # Catalog = simplex point on the support plane; lift is probe-only.
            global_ids = tuple(int(top_atom_indices[i]) for i in ids)
            if kind == "bridge":
                bridge_points.append(np.asarray(pt, dtype=float))
                bridge_atoms.append(global_ids)
            else:
                hollow_points.append(np.asarray(pt, dtype=float))
                hollow_atoms.append(global_ids)
        if bridge_points:
            bridge_arr = np.asarray(bridge_points, dtype=float)
            _add_candidates_batch(
                bridge_arr,
                "topology_bridge",
                bridge_atoms,
                probe_points=bridge_arr + float(site_height) * n_hat,
            )
        if hollow_points:
            hollow_arr = np.asarray(hollow_points, dtype=float)
            _add_candidates_batch(
                hollow_arr,
                "topology_hollow",
                hollow_atoms,
                probe_points=hollow_arr + float(site_height) * n_hat,
            )

    return _finalize()


# ---------------------------------------------------------------------------
# Ridge-based geodesic enrichment
# ---------------------------------------------------------------------------


def _enrich_edge_candidates(
    edge_chunk: Sequence[tuple[int, int]],
    *,
    vertices: np.ndarray,
    support_sets: list[set[int]],
    target_spacing: float,
    cell: np.ndarray,
    pbc: np.ndarray,
    inv_cell: np.ndarray | None,
) -> list[np.ndarray]:
    """Subdivide a chunk of Voronoi edges into enrichment sample points."""
    candidate_pts: list[np.ndarray] = []
    for k0, k1 in edge_chunk:
        if not support_sets[k0] & support_sets[k1]:
            continue

        v0, v1 = vertices[k0], vertices[k1]
        edge_vec = np.asarray(v1, dtype=float) - np.asarray(v0, dtype=float)
        if np.any(pbc):
            edge_vec = _minimum_image_cartesian_delta(
                edge_vec, cell, pbc, inv_cell=inv_cell
            )

        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len <= target_spacing:
            continue

        n_subdivisions = min(
            int(edge_len / target_spacing), _ENRICHMENT_MAX_SUBDIVISIONS
        )
        if n_subdivisions < 1:
            continue

        for s in range(1, n_subdivisions + 1):
            t = s / (n_subdivisions + 1)
            candidate = v0 + t * edge_vec
            if np.any(pbc):
                candidate = _wrap_cartesian(
                    candidate.reshape(1, 3), cell, pbc, inv_cell=inv_cell
                )[0]
            candidate_pts.append(candidate)
    return candidate_pts


def _enrich_along_ridges(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    ridge_vertices: list[list[int]],
    raw_to_kept: dict[int, int],
    extended_positions: np.ndarray,
    framework_tree: KDTree,
    probe_radius: float,
    max_distance: float,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    n_origin: int | None = None,
    inv_cell: np.ndarray | None = None,
    dedup_offsets: list[np.ndarray] | None = None,
    n_jobs: int = DEFAULT_N_JOBS,
) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide long admissible Voronoi edges and re-check accessibility."""
    n_kept = len(vertices)
    if n_kept < 2:
        return vertices, nn_dists

    n_ext = len(extended_positions)
    if n_origin is None:
        n_origin = n_ext

    k_support = min(_SITE_CLASSIFICATION_NEIGHBOURS, n_ext)
    _, support_indices_raw = framework_tree.query(
        np.asarray(vertices, dtype=np.float64).reshape(-1, 3), k=k_support
    )
    support_indices = np.asarray(support_indices_raw, dtype=int).reshape(n_kept, -1)
    support_sets = [{int(j) % n_origin for j in row} for row in support_indices]

    median_nn = float(np.median(nn_dists)) if len(nn_dists) else float(probe_radius)
    target_spacing = _ENRICHMENT_SPACING_BETA * median_nn

    edges: set[tuple[int, int]] = set()
    for ridge in ridge_vertices:
        verts = [int(v) for v in ridge]
        if len(verts) < 2:
            continue
        # 3D Voronoi ridges are polygonal faces; walk consecutive finite
        # vertex pairs (and close the loop when the ridge is bounded).
        pair_indices: list[tuple[int, int]] = []
        for i in range(len(verts) - 1):
            pair_indices.append((verts[i], verts[i + 1]))
        if len(verts) >= 3 and all(v >= 0 for v in verts):
            pair_indices.append((verts[-1], verts[0]))
        for r0, r1 in pair_indices:
            if r0 < 0 or r1 < 0:
                continue
            if r0 in raw_to_kept and r1 in raw_to_kept:
                k0, k1 = raw_to_kept[r0], raw_to_kept[r1]
                if k0 != k1:
                    edges.add((min(k0, k1), max(k0, k1)))

    if not edges:
        return vertices, nn_dists

    if np.any(pbc) and inv_cell is None:
        inv_cell = np.linalg.inv(cell)

    edge_list = sorted(edges)
    n_edges = len(edge_list)
    n_workers = resolve_materialize_workers(n_jobs, n_tasks=n_edges)

    def _one(edge_chunk: Sequence[tuple[int, int]]) -> list[np.ndarray]:
        return _enrich_edge_candidates(
            edge_chunk,
            vertices=vertices,
            support_sets=support_sets,
            target_spacing=target_spacing,
            cell=cell,
            pbc=pbc,
            inv_cell=inv_cell,
        )

    if n_workers <= 1 or n_edges < 32:
        chunks: list[Sequence[tuple[int, int]]] = [edge_list]
    else:
        chunk = max(1, (n_edges + n_workers - 1) // n_workers)
        chunks = [edge_list[i : i + chunk] for i in range(0, n_edges, chunk)]
    parts = parallel_map(_one, chunks, n_jobs=n_jobs, min_tasks=32, n_tasks=n_edges)
    candidate_pts = [pt for part in parts for pt in part]

    if not candidate_pts:
        return vertices, nn_dists

    cand_arr = np.asarray(candidate_pts, dtype=np.float64).reshape(-1, 3)
    d_nn_all = np.asarray(framework_tree.query(cand_arr, k=1)[0], dtype=float).ravel()
    keep_acc = (d_nn_all >= probe_radius) & (d_nn_all <= max_distance)
    if not np.any(keep_acc):
        return vertices, nn_dists

    new_verts = cand_arr[keep_acc]
    new_dists = d_nn_all[keep_acc]

    all_verts = np.vstack([vertices, new_verts])
    all_dists = np.concatenate([nn_dists, new_dists])
    keep = _deduplicate_points(
        all_verts,
        _VORONOI_DEDUP_TOLERANCE,
        cell=cell,
        pbc=pbc,
        image_offsets=dedup_offsets,
    )
    return all_verts[keep], all_dists[keep]


# ---------------------------------------------------------------------------
# Site classification
# ---------------------------------------------------------------------------


def _classify_voronoi_site_from_neighbors(
    dists: np.ndarray,
    idx: np.ndarray,
    pore_threshold: float = _PORE_THRESHOLD_MIN_ANGSTROM,
) -> tuple[str, tuple[int, ...]]:
    """Classify a site from precomputed nearest-neighbour distances and indices."""
    dists = np.asarray(dists, dtype=float).ravel()
    idx = np.asarray(idx, dtype=int).ravel()
    if len(dists) == 0:
        return "atop", ()
    d1 = float(dists[0])
    if d1 < _DISTANCE_ZERO_EPS:
        return "atop", (int(idx[0]),)
    if d1 > pore_threshold:
        return "pore", ()
    if len(dists) >= 2 and dists[1] / d1 > _ATOP_RATIO:
        return "atop", (int(idx[0]),)
    if len(dists) >= 3 and all(
        abs(float(dists[i]) - d1) / max(d1, _DISTANCE_RATIO_FLOOR_EPS) < _HOLLOW_EQ_TOL
        for i in range(1, 3)
    ):
        return "hollow", tuple(dict.fromkeys(int(i) for i in idx[:3]))
    if (
        len(dists) >= 2
        and abs(float(dists[1]) - d1) / max(d1, _DISTANCE_RATIO_FLOOR_EPS)
        < _BRIDGE_EQ_TOL
    ):
        far3 = len(dists) < 3 or float(dists[2]) / d1 > _BRIDGE_FAR_RATIO
        if far3:
            return "bridge", tuple(dict.fromkeys(int(i) for i in idx[:2]))
    support = tuple(dict.fromkeys(int(i) for i in idx[:3]))
    if len(dists) >= 3:
        return "hollow", support
    if len(dists) == 2:
        return "bridge", support
    return "atop", support


def _build_delaunay_classification_index(
    top_positions_2d: np.ndarray,
    top_atom_indices: np.ndarray,
    triangulation: Delaunay | None = None,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    expanded_xy: np.ndarray | None = None,
    expanded_origin: list[int] | None = None,
    expanded_tri: Delaunay | None = None,
    top_positions_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str], list[tuple[int, ...]]]:
    """Precompute (atop, bridge midpoint, hollow centroid) XY candidates for KDTree classify.

    When *cell* and *pbc* are provided and a or b is periodic, the whole index is
    built from the ±1 a/b expanded top-layer point set: atop, bridge **and**
    hollow candidates are emitted for every simplex of the expanded
    triangulation. This is what makes cross-boundary bridges and hollows
    classifiable at all — the primary-cell triangulation has no simplices
    spanning the periodic cut, so sites there would otherwise fall back to the
    nearest interior candidate (usually an atop).

    When *expanded_xy* / *expanded_origin* / *expanded_tri* are provided (from
    topology generation), the expensive expansion + Delaunay rebuild is skipped.

    Candidate atom indices are always mapped back to primary-cell indices
    through the image origin, so the returned ``cand_indices`` reference
    ``top_atom_indices`` entries regardless of which image produced them.
    """
    top_xy = np.asarray(top_positions_2d, dtype=float)
    top_atom_indices = np.asarray(top_atom_indices, dtype=int)
    cand_xy: list[np.ndarray] = []
    cand_types: list[str] = []
    cand_indices: list[tuple[int, ...]] = []

    work_xy = top_xy
    origin_local = list(range(len(top_xy)))
    work_tri = triangulation
    work_3d = (
        np.asarray(top_positions_3d, dtype=float)
        if top_positions_3d is not None
        else None
    )

    use_pbc = cell is not None and pbc is not None and (bool(pbc[0]) or bool(pbc[1]))
    if use_pbc and cell is not None and pbc is not None:
        if (
            expanded_xy is not None
            and expanded_origin is not None
            and expanded_tri is not None
        ):
            work_xy = np.asarray(expanded_xy, dtype=float)
            origin_local = list(expanded_origin)
            work_tri = expanded_tri
            if top_positions_3d is not None:
                _, _, work_3d = _expand_top_layer_ab_images(
                    top_xy,
                    cell=cell,
                    pbc=pbc,
                    top_positions_3d=np.asarray(top_positions_3d, dtype=float),
                )
        else:
            exp_xy, exp_origin, exp_3d = _expand_top_layer_ab_images(
                top_xy,
                cell=cell,
                pbc=pbc,
                top_positions_3d=work_3d,
            )
            exp_tri = try_delaunay(exp_xy, delaunay_cls=Delaunay)
            if exp_tri is not None:
                work_xy = exp_xy
                origin_local = exp_origin
                work_tri = exp_tri
                work_3d = exp_3d

    for wi in range(len(work_xy)):
        cand_xy.append(work_xy[wi])
        cand_types.append("atop")
        cand_indices.append((int(top_atom_indices[origin_local[wi]]),))

    if work_tri is not None:
        # Shared candidate extraction with the topology generator (same dedup
        # keys and ordering); 2D points need no height offset.
        for kind, ids, pt in _iter_unique_simplex_sites(
            work_tri.simplices,
            origin_local,
            work_xy,
            points_3d=work_3d,
        ):
            cand_xy.append(pt)
            cand_types.append(kind)
            cand_indices.append(tuple(int(top_atom_indices[i]) for i in ids))

    if not cand_xy:
        return np.empty((0, 2), dtype=float), [], []
    return np.asarray(cand_xy, dtype=float), cand_types, cand_indices
