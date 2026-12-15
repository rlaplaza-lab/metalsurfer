"""Nanoparticle surface topology: convex-hull skin + nearest-neighbour graph.

Convex particles (symmetric or not) are handled the same way: atoms on the
hull skin, NN edges for bridges, chordless 3-/4-cycles for hollows, all lifted
along hull-facet normals. Atoms just inside the hull that still have an open
outward ray (a dent or a missing atom) join that mesh.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, KDTree

from ._constants import (
    _NP_HULL_SURFACE_EPS,
    _NP_NN_BOND_MAX_SCALE,
    _NP_NN_BOND_MIN_SCALE,
    _NP_PLANAR_4RING_TOL_SCALE,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from .geometry import framework_radii_from_symbols
from .site_coords import _deduplicate_points, ray_exposure_mask

logger = logging.getLogger(__name__)


class _NPTopologyResult(NamedTuple):
    """Output of :func:`_generate_nanoparticle_topology_sites`."""

    vertices: np.ndarray
    nn_dists: np.ndarray
    sources: list[str]
    atom_indices: list[tuple[int, ...]]
    hull: ConvexHull | None = None
    normals: np.ndarray | None = None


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
    """Return a Delaunay triangulation, or ``None`` if Qhull cannot build one.

    Fewer than three points are rejected up front; three non-collinear 2-D
    points form a valid single-simplex triangulation. *delaunay_cls* lets
    callers use a module-level binding (e.g. one patched in tests) without
    changing the failure semantics.
    """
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


def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
    """Row-wise unit vectors; zero rows stay zero."""
    out = np.asarray(vecs, dtype=float).copy()
    norms = np.linalg.norm(out, axis=1)
    ok = norms >= _SURFACE_NORMAL_FALLBACK_NORM_EPS
    out[ok] /= norms[ok, None]
    out[~ok] = 0.0
    return out


def _surface_atom_normals(
    positions: np.ndarray,
    surf_idx: np.ndarray,
    hull: ConvexHull,
    *,
    eps: float = _NP_HULL_SURFACE_EPS,
) -> np.ndarray:
    """Outward normals for surface atoms from the hull facets they lie on.

    Face-centre atoms are not Qhull vertices but still lie on facet planes;
    averaging those facet normals works for symmetric and lopsided convex clusters.
    """
    eqs = np.asarray(hull.equations, dtype=float)
    signed = _hull_signed_distances(positions[surf_idx], hull)
    on_facet = np.abs(signed) <= float(eps)
    normals = _normalize_rows(on_facet.astype(float) @ eqs[:, :3])
    missing = np.linalg.norm(normals, axis=1) < _SURFACE_NORMAL_FALLBACK_NORM_EPS
    if np.any(missing):
        com = np.mean(positions, axis=0)
        normals[missing] = _normalize_rows(positions[surf_idx[missing]] - com)
    return normals


def _flip_outward(normal: np.ndarray, from_com: np.ndarray) -> np.ndarray:
    """Flip *normal* so it points away from the cluster interior."""
    n = np.asarray(normal, dtype=float)
    if float(np.dot(n, from_com)) < 0.0:
        return -n
    return n


def _is_planar_quad(pts: np.ndarray, *, tol: float) -> bool:
    p = np.asarray(pts, dtype=float).reshape(4, 3)
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    nrm = float(np.linalg.norm(normal))
    if nrm < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return False
    return abs(float(np.dot(p[3] - p[0], normal / nrm))) < float(tol)


def _fallback_cluster_normals(positions: np.ndarray) -> np.ndarray:
    """Outward unit normals when 3D ``ConvexHull`` fails (1D/2D/<4-atom clusters)."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    n = len(pos)
    if n == 0:
        return np.empty((0, 3), dtype=float)
    if n == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=float)
    centered = pos - np.mean(pos, axis=0)
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    top_eig = max(float(eigvals[2]), 1e-12)
    # Planar 2D cluster (two in-plane principal axes, zero thickness): lift along plane normal.
    if float(eigvals[0]) <= 1e-6 * top_eig and float(eigvals[1]) > 1e-6 * top_eig:
        n_hat = np.asarray(eigvecs[:, 0], dtype=float)
        if n_hat[2] < 0.0 or (abs(n_hat[2]) < 1e-8 and n_hat[1] < 0.0):
            n_hat = -n_hat
        return np.broadcast_to(n_hat.reshape(1, 3), (n, 3)).copy()
    # 1D collinear wire / dimer: radial outward along axis, perpendicular for centre atom.
    out = _normalize_rows(centered)
    missing = np.linalg.norm(out, axis=1) < _SURFACE_NORMAL_FALLBACK_NORM_EPS
    if np.any(missing):
        axis = np.asarray(eigvecs[:, 2], dtype=float)
        ref = (
            np.array([0.0, 0.0, 1.0], dtype=float)
            if abs(float(axis[2])) <= 0.9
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
        out = _normalize_rows(pos[dent_arr] - com)
    return out


def _generate_nanoparticle_topology_sites(
    positions: np.ndarray,
    accessibility_tree: KDTree,
    site_height: float,
    probe_radius: float,
    max_distance: float,
    *,
    metal_nn: float,
    cell: np.ndarray,
    pbc: np.ndarray,
    symbols: list[str],
    hull: ConvexHull | None = None,
    local_tree: KDTree | None = None,
) -> _NPTopologyResult:
    """Atop / bridge / hollow sites on the outer hull skin.

    Returns empty when a hull cannot be built; the caller may then inject atops.
    Pass a precomputed *hull* to avoid a second Qhull build.
    """
    empty = _NPTopologyResult(
        np.empty((0, 3), dtype=float),
        np.empty(0, dtype=float),
        [],
        [],
        None,
        np.empty((0, 3), dtype=float),
    )
    positions = np.asarray(positions, dtype=float)
    if len(positions) == 0:
        return empty

    if hull is None:
        hull = _try_convex_hull(positions)
    surf_idx: np.ndarray
    if hull is None:
        surf_idx = np.arange(len(positions), dtype=int)
    else:
        surf_idx = np.nonzero(_convex_hull_surface_mask(positions, hull=hull))[
            0
        ].astype(int)
        if len(surf_idx) == 0:
            return empty._replace(hull=hull)

    com = np.mean(positions, axis=0)
    hull_idx = np.asarray(surf_idx, dtype=int)
    not_hull = np.ones(len(positions), dtype=bool)
    not_hull[hull_idx] = False
    near_idx = np.nonzero(not_hull)[0]
    min_bond = float(metal_nn) * _NP_NN_BOND_MIN_SCALE
    max_bond = float(metal_nn) * _NP_NN_BOND_MAX_SCALE
    planar_tol = float(metal_nn) * _NP_PLANAR_4RING_TOL_SCALE

    if len(near_idx) > 0 and float(metal_nn) > 0.0:
        hull_tree = KDTree(positions[hull_idx])
        near_dist, _ = hull_tree.query(
            np.asarray(positions[near_idx], dtype=np.float64).reshape(-1, 3), k=1
        )
        near_idx = near_idx[
            np.asarray(near_dist, dtype=float).ravel() <= float(metal_nn)
        ]
    extra_normals = np.empty((0, 3), dtype=float)
    if len(near_idx) > 0:
        outward = _local_dent_normals(
            positions,
            near_idx,
            neighbor_radius=max_bond,
            com=com,
            local_tree=local_tree,
        )
        # An atom at the centre of mass has no outward direction. A zero
        # ray is stationary and would look "exposed".
        alive = np.linalg.norm(outward, axis=1) > _SURFACE_NORMAL_FALLBACK_NORM_EPS
        near_idx = near_idx[alive]
        outward = outward[alive]
        exposed = ray_exposure_mask(
            positions[near_idx],
            outward,
            positions,
            framework_radii_from_symbols(symbols),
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
    local_to_global = {int(i): int(g) for i, g in enumerate(surf_idx)}

    adj: dict[int, set[int]] = defaultdict(set)
    edges: list[tuple[int, int]] = []
    if len(surf_pos) >= 2:
        raw_pairs = sorted(KDTree(surf_pos).query_pairs(r=max_bond))
        if raw_pairs:
            pair_arr = np.asarray(raw_pairs, dtype=int)
            pair_d = np.linalg.norm(
                surf_pos[pair_arr[:, 0]] - surf_pos[pair_arr[:, 1]], axis=1
            )
            for (i, j), d in zip(raw_pairs, pair_d, strict=True):
                if float(d) < min_bond:
                    continue
                adj[i].add(j)
                adj[j].add(i)
                edges.append((i, j))

    pending_pts: list[np.ndarray] = []
    pending_probes: list[np.ndarray] = []
    pending_sources: list[str] = []
    pending_atoms: list[tuple[int, ...]] = []
    pending_normals: list[np.ndarray] = []

    def _add(
        anchor: np.ndarray,
        source: str,
        atoms: tuple[int, ...],
        *,
        normal: np.ndarray,
        probe: np.ndarray | None = None,
    ) -> None:
        """Store support-plane *anchor*; accessibility uses *probe* (lifted)."""
        pending_pts.append(np.asarray(anchor, dtype=float))
        pending_probes.append(
            np.asarray(anchor if probe is None else probe, dtype=float)
        )
        pending_sources.append(source)
        pending_atoms.append(atoms)
        pending_normals.append(np.asarray(normal, dtype=float).copy())

    height = float(site_height)
    for i, ai in enumerate(surf_idx):
        n_hat = atom_out[i]
        if float(np.linalg.norm(n_hat)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
            continue
        atom_pos = positions[int(ai)]
        _add(
            atom_pos,
            "topology_atop",
            (int(ai),),
            normal=n_hat,
            probe=atom_pos + height * n_hat,
        )

    for i, j in edges:
        n_hat = _normalize_rows((atom_out[i] + atom_out[j]).reshape(1, 3))[0]
        if float(np.linalg.norm(n_hat)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
            n_hat = atom_out[i]
        mid = 0.5 * (surf_pos[i] + surf_pos[j])
        _add(
            mid,
            "topology_bridge",
            (local_to_global[i], local_to_global[j]),
            normal=n_hat,
            probe=mid + height * n_hat,
        )

    seen_tris: set[tuple[int, ...]] = set()
    for i, j in edges:
        for k in adj[i] & adj[j]:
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
                probe=centroid + height * n_hat,
            )

    seen_quads: set[tuple[int, ...]] = set()
    for i, j in edges:
        # Canonicalize on i == min(i, a, b, j) so each 4-cycle is visited at most twice.
        for a in adj[i]:
            if a <= i or a == j:
                continue
            for b in adj[j]:
                if b <= i or b == a or b not in adj[a]:
                    continue
                # Chordless 4-cycle i–a–b–j–i.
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
                    probe=centroid + height * n_hat,
                )

    if not pending_pts:
        return empty._replace(hull=hull)

    cand_arr = np.asarray(pending_pts, dtype=float)
    probe_arr = np.asarray(pending_probes, dtype=np.float64).reshape(-1, 3)
    cand_normals = np.asarray(pending_normals, dtype=float)
    dists_raw, _ = accessibility_tree.query(probe_arr, k=1)
    dists = np.asarray(dists_raw, dtype=float).ravel()
    keep_acc = (float(probe_radius) <= dists) & (dists <= float(max_distance))
    if not np.any(keep_acc):
        return empty._replace(hull=hull)
    kept_acc = np.nonzero(keep_acc)[0]
    cand_arr = cand_arr[keep_acc]
    cand_dist = dists[keep_acc]
    cand_normals = cand_normals[keep_acc]
    candidate_sources = [pending_sources[i] for i in kept_acc]
    candidate_atoms = [pending_atoms[i] for i in kept_acc]
    keep = _deduplicate_points(cand_arr, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc)
    kept = np.nonzero(keep)[0]
    return _NPTopologyResult(
        cand_arr[keep],
        cand_dist[keep],
        [candidate_sources[i] for i in kept],
        [candidate_atoms[i] for i in kept],
        hull,
        cand_normals[keep],
    )
