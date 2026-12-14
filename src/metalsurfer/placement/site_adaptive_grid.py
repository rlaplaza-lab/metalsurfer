"""Atom-centred adaptive Cartesian grid for adsorption-site candidates.

One PBC-aware pipeline for every material: shells around all atoms, atom-aware
clearance, exposure/side policy, one representative per support key snapped to
a target clearance above a lateral support anchor, and a ``merge_radius`` NMS so
the catalog does not oversample. This is wall-near sampling — not free-volume
/ pore-centre enumeration.

Lateral anchors are material-agnostic: single atom → atom; pair → midpoint;
triangle → circumcenter when it stays near the pocket (else centroid); larger
supports → centroid. Scoring rewards balanced multi-atom supports so hollow-
like pockets win NMS basins against denser near-atom shells without raising
catalog density.

Spacing is the exposed absolute ``adaptive_grid_spacing`` (Å) with optional
refine halvings; ``merge_radius`` tracks spacing and floors on framework
median NN. Site identity comes from support atoms, local normals, and
clearance — adsorbate size must not redefine the substrate surface.

Classify / cluster / symmetry / placement use the shared enumerator path —
this module returns candidate vertices plus support indices / clearances /
normals for :class:`~metalsurfer.placement.site_types.Site` construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import KDTree

from .._geom_pbc import mic_point_distance
from .._utils import cell_has_volume
from ._constants import (
    _ADAPTIVE_GRID_BIN_PRETHIN,
    _ADAPTIVE_GRID_CIRCUMCENTER_MAX_CENTROID_SCALE,
    _ADAPTIVE_GRID_DEFAULT_REFINE_LEVELS,
    _ADAPTIVE_GRID_DEFAULT_SPACING,
    _ADAPTIVE_GRID_EXPOSURE_N_STEPS,
    _ADAPTIVE_GRID_EXPOSURE_STEP,
    _ADAPTIVE_GRID_FINE_SCALE,
    _ADAPTIVE_GRID_H_MIN,
    _ADAPTIVE_GRID_MAX_SUPPORT,
    _ADAPTIVE_GRID_NMS_FRAMEWORK_SCALE,
    _ADAPTIVE_GRID_NMS_LENGTH_SCALE,
    _ADAPTIVE_GRID_NMS_SCALE,
    _ADAPTIVE_GRID_PRETHIN_BIN,
    _ADAPTIVE_GRID_REFINE_POS_TOL,
    _ADAPTIVE_GRID_REFINE_SCORE_TOL,
    _ADAPTIVE_GRID_SCORE_W_BALANCE,
    _ADAPTIVE_GRID_SCORE_W_CLEARANCE,
    _ADAPTIVE_GRID_SCORE_W_EDGE,
    _ADAPTIVE_GRID_SCORE_W_GRADIENT,
    _ADAPTIVE_GRID_STATIONARITY_STEP,
    _ADAPTIVE_GRID_SUPPORT_DELTA,
    _ADAPTIVE_GRID_WORK_BUDGET,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _VECTOR_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ._parallel import DEFAULT_N_JOBS, parallel_map
from .geometry import (
    framework_radii_from_symbols,
    tangent_basis_from_normal,
)
from .site_coords import (
    _cart_to_frac,
    _deduplicate_points,
    _reciprocal_plane_spacings,
    _wrap_cartesian,
    clearance_monotonic_mask,
    median_nn_or_fallback,
    periodic_accessibility_tree,
    project_anchor_to_support_plane,
)
from .site_wall_near_common import (
    AdaptiveGridResult,
    AdaptiveGridSpacing,
    CandidateSite,
    SidePolicy,
    _best_per_support_key,
    _merge_by_radius,
    _nms_rank_order,
    _normals_oppose,
    _require_side_policy,
    _side_policy_mask,
    _support_key,
    candidates_to_arrays,
    empty_adaptive_grid_result,
    shell_target_clearance,
    should_keep_opposing_normals,
    wall_near_clearance_window,
)

__all__ = [
    "AdaptiveGridResult",
    "AdaptiveGridSpacing",
    "CandidateSite",
    "SidePolicy",
    "adaptive_grid_spacing",
    "generate_adaptive_grid_sites",
]

_SOURCE_HINT = "adaptive_grid"


def _framework_median_nn(
    positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray
) -> float:
    """MIC median nearest-neighbour spacing of framework atoms."""
    pts = np.asarray(positions, dtype=float)
    periodic = bool(np.any(pbc) and cell_has_volume(cell))
    if len(pts) == 0 or (len(pts) < 2 and not periodic):
        return 0.0
    return float(
        median_nn_or_fallback(
            np.empty(0, dtype=float),
            reference_positions=pts,
            cell=cell,
            pbc=pbc,
        )
    )


@dataclass(frozen=True)
class _WallNearSetup:
    """Shared radii / clearance / spacing / accessibility tree for wall-near plugins."""

    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    side_policy: SidePolicy
    n_atoms: int
    framework_radii: np.ndarray
    min_clearance: float
    max_clearance: float
    median_nn: float
    spacing: AdaptiveGridSpacing
    tree: KDTree
    empty: AdaptiveGridResult


def _wall_near_framework_setup(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    probe_radius: float,
    max_site_distance: float,
    framework_radii: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    side_policy: SidePolicy = "positive",
    initial_spacing: float | None = None,
    max_levels: int | None = None,
    nms_framework_scale: float | None = None,
) -> _WallNearSetup:
    positions = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    pbc = np.asarray(pbc, dtype=bool)
    _require_side_policy(side_policy)
    n_atoms = len(positions)
    if n_atoms > 0 and np.any(pbc) and cell_has_volume(cell):
        positions = _wrap_cartesian(positions, cell, pbc)
    if framework_radii is None:
        if symbols is not None and len(symbols) == n_atoms:
            framework_radii = framework_radii_from_symbols(symbols)
        else:
            framework_radii = np.full(
                n_atoms, float(_SURFACE_COVALENT_RADIUS_FALLBACK), dtype=float
            )
    else:
        framework_radii = np.asarray(framework_radii, dtype=float)
        if len(framework_radii) != n_atoms:
            raise ValueError(
                f"framework_radii length {len(framework_radii)} != n_atoms {n_atoms}"
            )
    min_clearance, max_clearance = wall_near_clearance_window(
        framework_radii, float(probe_radius), float(max_site_distance)
    )
    median_nn = _framework_median_nn(positions, cell, pbc)
    spacing = adaptive_grid_spacing(
        initial_spacing=initial_spacing,
        max_levels=max_levels,
        framework_median_nn=median_nn,
        nms_framework_scale=nms_framework_scale,
    )
    tree = periodic_accessibility_tree(
        positions,
        cell,
        pbc,
        float(max_site_distance) + (float(np.max(framework_radii)) if n_atoms else 0.0),
    )
    return _WallNearSetup(
        positions=positions,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        n_atoms=n_atoms,
        framework_radii=framework_radii,
        min_clearance=float(min_clearance),
        max_clearance=float(max_clearance),
        median_nn=float(median_nn),
        spacing=spacing,
        tree=tree,
        empty=empty_adaptive_grid_result(spacing=spacing, accessibility_tree=tree),
    )


def _fine_target_spacing(
    characteristic_length: float,
    max_levels: int | None = None,
) -> float:
    """Finest shell spacing targeted by adaptive-grid refinement."""
    if max_levels is not None and int(max_levels) > 2:
        scale = float(0.5 ** int(max_levels))
        floor = 0.02
    else:
        scale = float(_ADAPTIVE_GRID_FINE_SCALE)
        floor = float(_ADAPTIVE_GRID_H_MIN) * 0.5
    return max(scale * float(characteristic_length), floor)


def adaptive_grid_spacing(
    *,
    initial_spacing: float | None = None,
    max_levels: int | None = None,
    framework_median_nn: float | None = None,
    nms_framework_scale: float | None = None,
) -> AdaptiveGridSpacing:
    """Return coarse/fine spacing and refine depth for the adaptive grid.

    *initial_spacing* is the absolute shell increment in Å
    (``AdsorptionConfig.adaptive_grid_spacing``). When omitted, the module
    default is used.
    """
    nn = float(framework_median_nn) if framework_median_nn is not None else 0.0
    levels = (
        max(0, int(max_levels))
        if max_levels is not None
        else int(_ADAPTIVE_GRID_DEFAULT_REFINE_LEVELS)
    )
    nms_scale = (
        float(nms_framework_scale)
        if nms_framework_scale is not None
        else float(_ADAPTIVE_GRID_NMS_FRAMEWORK_SCALE)
    )
    if not np.isfinite(nms_scale) or nms_scale <= 0.0:
        raise ValueError(
            f"nms_framework_scale must be finite and > 0, got {nms_scale!r}"
        )

    h0 = (
        float(initial_spacing)
        if initial_spacing is not None
        else float(_ADAPTIVE_GRID_DEFAULT_SPACING)
    )
    if not np.isfinite(h0) or h0 <= 0.0:
        raise ValueError(
            f"adaptive_grid initial_spacing must be finite and > 0, got {h0!r}"
        )
    L = h0

    h_target = _fine_target_spacing(L, levels)
    h_fine = h0
    for _ in range(levels):
        if h_fine <= h_target + 1e-12:
            break
        h_fine *= 0.5
    merge = max(
        _ADAPTIVE_GRID_NMS_SCALE * h_fine,
        _ADAPTIVE_GRID_NMS_LENGTH_SCALE * L,
        _VORONOI_DEDUP_TOLERANCE,
    )
    if np.isfinite(nn) and nn > 0.0:
        merge = max(merge, nms_scale * nn)
    return AdaptiveGridSpacing(
        characteristic_length=float(L),
        initial_spacing=float(h0),
        fine_spacing=float(h_fine),
        max_levels=levels,
        merge_radius=float(merge),
    )


def _fractional_bin_keys(
    frac: np.ndarray,
    dfrac: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray:
    """Equal-width fractional bin keys (periodic axes wrap with ``n_bins``)."""
    keys = np.empty_like(frac, dtype=np.int64)
    pbc_arr = np.asarray(pbc, dtype=bool)
    for dim in range(3):
        f = frac[:, dim]
        if bool(pbc_arr[dim]):
            f = np.mod(f, 1.0)
            n_bins = max(1, int(np.ceil(1.0 / dfrac[dim])))
            keys[:, dim] = np.floor(f * n_bins).astype(np.int64) % n_bins
        else:
            keys[:, dim] = np.floor(f / dfrac[dim]).astype(np.int64)
    return keys


def _wrap_dedup_mask(
    points: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    inv_cell: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return points, np.ones(0, dtype=bool)
    inv = inv_cell
    if inv is None and np.any(pbc):
        inv = np.linalg.inv(cell)
    wrapped = _wrap_cartesian(points, cell, pbc, inv_cell=inv)
    keep = _deduplicate_points(wrapped, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc)
    return wrapped, keep


def _wrap_dedup(
    points: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    inv_cell: np.ndarray | None = None,
) -> np.ndarray:
    wrapped, keep = _wrap_dedup_mask(points, cell, pbc, inv_cell)
    return wrapped[keep]


def _exact_pbc_union(
    a: np.ndarray,
    b: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    inv_cell: np.ndarray | None = None,
) -> np.ndarray:
    """Union of two point sets with numerical PBC deduplication."""
    if len(a) == 0:
        return _wrap_dedup(b, cell, pbc, inv_cell) if len(b) else a
    if len(b) == 0:
        return _wrap_dedup(a, cell, pbc, inv_cell)
    return _wrap_dedup(np.vstack([a, b]), cell, pbc, inv_cell)


def _shell_offsets(radius: float, spacing: float, *, r_min: float = 0.0) -> np.ndarray:
    """Lab-frame Cartesian shell offsets; skip the inaccessible inner ball."""
    raw_h = float(spacing)
    if (
        not np.isfinite(raw_h)
        or not np.isfinite(radius)
        or raw_h <= 0.0
        or radius <= 0.0
    ):
        return np.empty((0, 3), dtype=float)
    h = max(raw_h, 0.05)
    max_half_steps = 62  # (2 * 62 + 1)^3 < 2M grid points
    if float(radius) / h > max_half_steps:
        h = float(radius) / float(max_half_steps)
    n = int(np.ceil(float(radius) / h))
    coords = np.arange(-n, n + 1, dtype=float) * h
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    local = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    r = np.linalg.norm(local, axis=1)
    keep = (r > max(float(r_min), 1e-12)) & (r <= float(radius) + 1e-9)
    return local[keep]


def _clearance_query(
    vertices: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Atom-aware clearance ``c = min(||x-R_i|| - r_i)`` and nearest image xyz."""
    pts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        empty = np.empty((0, 3), dtype=float)
        return empty, np.empty(0, dtype=float), empty
    data = np.asarray(tree.data, dtype=float)
    radii_arr = np.asarray(framework_radii, dtype=float)
    if len(radii_arr) <= 1 or float(np.ptp(radii_arr)) <= 1e-12:
        r0 = float(radii_arr[0]) if len(radii_arr) else 0.0
        dists_1, idxs_1 = tree.query(pts, k=1)
        d1 = np.asarray(dists_1, dtype=float).ravel()
        i1 = np.asarray(idxs_1, dtype=int).ravel()
        return vertices, d1 - r0, data[i1]
    k = min(max(1, _ADAPTIVE_GRID_MAX_SUPPORT), len(data))
    dists_raw, idxs_raw = tree.query(pts, k=k)
    dists = np.asarray(dists_raw, dtype=float).reshape(len(pts), -1)
    idxs = np.asarray(idxs_raw, dtype=int).reshape(len(pts), -1)
    atom_idx = idxs % n_atoms
    effective = dists - radii_arr[atom_idx]
    clearance = np.min(effective, axis=1)
    nearest_col = np.argmin(effective, axis=1)
    nearest_img = idxs[np.arange(len(pts)), nearest_col]
    return vertices, clearance, data[nearest_img]


def _filter_accessible_clearance(
    vertices: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    min_clearance: float,
    max_clearance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep points in the clearance window; return verts, clearance, nearest xyz."""
    verts, clearance, nearest = _clearance_query(
        vertices, tree, framework_radii, n_atoms
    )
    if len(verts) == 0:
        return verts, clearance, nearest
    keep = (clearance >= float(min_clearance)) & (clearance <= float(max_clearance))
    return verts[keep], clearance[keep], nearest[keep]


def _image_shift_for_index(
    image_index: int,
    n_atoms: int,
    positions: np.ndarray,
    tree_data: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cell_inv: np.ndarray | None = None,
) -> tuple[int, tuple[int, int, int]]:
    """Map a KDTree image index to (base_atom, lattice shift)."""
    base = int(image_index) % n_atoms
    if not np.any(pbc) or not cell_has_volume(cell):
        return base, (0, 0, 0)
    img_pos = np.asarray(tree_data[int(image_index)], dtype=float)
    primary = np.asarray(positions[base], dtype=float)
    delta = img_pos - primary
    inv = cell_inv if cell_inv is not None else np.linalg.inv(cell)
    frac = delta @ inv
    shift = (
        int(np.rint(frac[0])) if bool(pbc[0]) else 0,
        int(np.rint(frac[1])) if bool(pbc[1]) else 0,
        int(np.rint(frac[2])) if bool(pbc[2]) else 0,
    )
    return base, shift


def _support_environment(
    vertices: np.ndarray,
    positions: np.ndarray,
    framework_radii: np.ndarray,
    tree: KDTree,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    support_delta: float = _ADAPTIVE_GRID_SUPPORT_DELTA,
    max_support: int = _ADAPTIVE_GRID_MAX_SUPPORT,
) -> tuple[
    list[tuple[int, ...]],
    list[tuple[tuple[int, int, int], ...]],
    list[np.ndarray],
    np.ndarray,
]:
    """Adaptive support sets with periodic image shifts retained."""
    n_atoms = len(positions)
    if len(vertices) == 0 or n_atoms == 0:
        return [], [], [], np.empty(0, dtype=float)
    k = min(max_support, len(np.asarray(tree.data)))
    dists_raw, imgs_raw = tree.query(
        np.asarray(vertices, dtype=np.float64).reshape(-1, 3), k=k
    )
    dists = np.asarray(dists_raw, dtype=float).reshape(len(vertices), -1)
    image_indices = np.asarray(imgs_raw, dtype=int).reshape(len(vertices), -1)
    atom_indices = image_indices % n_atoms
    effective = dists - framework_radii[atom_indices]
    effective_min = np.min(effective, axis=1)
    tree_data = np.asarray(tree.data, dtype=float)
    cell_inv = (
        np.linalg.inv(np.asarray(cell, dtype=float))
        if np.any(pbc) and cell_has_volume(cell)
        else None
    )

    support_sets: list[tuple[int, ...]] = []
    support_shifts: list[tuple[tuple[int, int, int], ...]] = []
    support_dists: list[np.ndarray] = []

    for row in range(len(vertices)):
        mask = effective[row] <= effective_min[row] + float(support_delta)
        ids = atom_indices[row, mask]
        imgs = image_indices[row, mask]
        ds = effective[row, mask]
        order = np.lexsort((ids, ds))
        ids = ids[order]
        imgs = imgs[order]
        ds = ds[order]

        seen: dict[tuple[int, tuple[int, int, int]], float] = {}
        for _atom_i, img_i, d_i in zip(ids, imgs, ds, strict=True):
            base, shift = _image_shift_for_index(
                int(img_i),
                n_atoms,
                positions,
                tree_data,
                cell,
                pbc,
                cell_inv=cell_inv,
            )
            key = (base, shift)
            if key not in seen or d_i < seen[key]:
                seen[key] = float(d_i)
        items = sorted(seen.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
        items = items[:max_support]
        support_sets.append(tuple(int(k[0]) for k, _ in items))
        support_shifts.append(tuple(k[1] for k, _ in items))
        support_dists.append(np.asarray([v for _, v in items], dtype=float))

    return support_sets, support_shifts, support_dists, effective_min


def _local_surface_normal(
    vertex: np.ndarray,
    support_positions: np.ndarray,
    support_distances: np.ndarray,
) -> np.ndarray:
    """Weighted PCA normal from support atoms; radial fallback for one atom."""
    if len(support_positions) == 0:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    if len(support_positions) == 1:
        vector = np.asarray(vertex, dtype=float) - support_positions[0]
        norm = float(np.linalg.norm(vector))
        if norm < _VECTOR_NORM_EPS:
            return np.array([0.0, 0.0, 1.0], dtype=float)
        return vector / norm

    weights = 1.0 / np.maximum(np.asarray(support_distances, dtype=float), 1e-6) ** 2
    weights = weights / weights.sum()
    centroid = np.sum(weights[:, None] * support_positions, axis=0)
    centered = support_positions - centroid
    covariance = (centered * weights[:, None]).T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    outward = np.asarray(vertex, dtype=float) - centroid
    if len(support_positions) == 2 or float(eigenvalues[1]) <= max(
        1e-10, 1e-6 * float(eigenvalues[2])
    ):
        bond_axis = eigenvectors[:, 2]
        normal = outward - float(np.dot(outward, bond_axis)) * bond_axis
        nrm = float(np.linalg.norm(normal))
        if nrm >= _VECTOR_NORM_EPS:
            return normal / nrm
        out_nrm = float(np.linalg.norm(outward))
        if out_nrm >= _VECTOR_NORM_EPS:
            return outward / out_nrm
        perp = eigenvectors[:, 0]
        perp_nrm = float(np.linalg.norm(perp))
        if perp_nrm >= _VECTOR_NORM_EPS:
            return perp / perp_nrm
        return np.array([0.0, 0.0, 1.0], dtype=float)
    normal = eigenvectors[:, 0]
    if float(np.dot(normal, outward)) < 0.0:
        normal = -normal
    nrm = float(np.linalg.norm(normal))
    if nrm < _VECTOR_NORM_EPS:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return normal / nrm


def _support_positions_for_candidate(
    support_indices: tuple[int, ...],
    support_shifts: tuple[tuple[int, int, int], ...],
    positions: np.ndarray,
    cell: np.ndarray,
) -> np.ndarray:
    if not support_indices:
        return np.empty((0, 3), dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    out = []
    for idx, shift in zip(support_indices, support_shifts, strict=True):
        offset = (
            float(shift[0]) * cell_arr[0]
            + float(shift[1]) * cell_arr[1]
            + float(shift[2]) * cell_arr[2]
        )
        out.append(positions[int(idx)] + offset)
    return np.asarray(out, dtype=float)


def _batch_clearances(
    points: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """Atom-aware clearances for a batch of points (shape ``(N,)``)."""
    if len(points) == 0:
        return np.empty(0, dtype=float)
    _, clearances, _ = _clearance_query(points, tree, framework_radii, n_atoms)
    return clearances


def _batch_tangential_stationarity(
    vertices: np.ndarray,
    normals: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    step: float = _ADAPTIVE_GRID_STATIONARITY_STEP,
) -> np.ndarray:
    """Batched finite-difference ||grad_parallel clearance|| for each vertex."""
    n = len(vertices)
    if n == 0:
        return np.empty(0, dtype=float)
    # Two tangent directions × ±step → 4 sample points per vertex.
    samples = np.empty((n, 4, 3), dtype=float)
    for i in range(n):
        basis = tangent_basis_from_normal(normals[i])
        samples[i, 0] = vertices[i] + float(step) * basis[0]
        samples[i, 1] = vertices[i] - float(step) * basis[0]
        samples[i, 2] = vertices[i] + float(step) * basis[1]
        samples[i, 3] = vertices[i] - float(step) * basis[1]
    clear = _batch_clearances(
        samples.reshape(-1, 3), tree, framework_radii, n_atoms
    ).reshape(n, 4)
    inv_2h = 1.0 / (2.0 * float(step))
    g0 = (clear[:, 0] - clear[:, 1]) * inv_2h
    g1 = (clear[:, 2] - clear[:, 3]) * inv_2h
    return np.sqrt(g0 * g0 + g1 * g1)


def _support_balance(support_distances: np.ndarray) -> float:
    """Higher when support effective distances are balanced (bridge/hollow)."""
    if len(support_distances) <= 1:
        return 0.0
    ds = np.asarray(support_distances, dtype=float)
    spread = float(np.std(ds))
    return float(1.0 / (1.0 + spread))


def _pairwise_edge_lengths(points: np.ndarray) -> np.ndarray:
    """All unique pairwise distances among *points* (shape ``(n, 3)``)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    if n < 2:
        return np.empty(0, dtype=float)
    i, j = np.triu_indices(n, k=1)
    return np.linalg.norm(pts[j] - pts[i], axis=1)


def _support_edge_balance(support_positions: np.ndarray) -> float:
    """Higher when lateral support edges have similar lengths (equilateral pocket)."""
    edges = _pairwise_edge_lengths(support_positions)
    if len(edges) == 0:
        return 0.0
    mean = float(np.mean(edges))
    if mean < _VECTOR_NORM_EPS:
        return 0.0
    cv = float(np.std(edges) / mean)
    return float(1.0 / (1.0 + cv))


def _triangle_circumcenter(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray | None:
    """Circumcenter of triangle *a*/*b*/*c*, or ``None`` if nearly collinear."""
    ab = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    ac = np.asarray(c, dtype=float) - np.asarray(a, dtype=float)
    cross = np.cross(ab, ac)
    cross2 = float(np.dot(cross, cross))
    if cross2 < _VECTOR_NORM_EPS**2:
        return None
    ab2 = float(np.dot(ab, ab))
    ac2 = float(np.dot(ac, ac))
    return np.asarray(a, dtype=float) + (
        ab2 * np.cross(ac, cross) - ac2 * np.cross(ab, cross)
    ) / (2.0 * cross2)


def _support_lateral_anchor(
    support_positions: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray:
    """Lateral pocket anchor before clearance lift along *normal*.

    Atop → atom; bridge → midpoint; hollow triangle → circumcenter when it
    stays near the pocket (else centroid); larger supports → centroid. No
    lattice or element assumptions. The result is projected into the plane
    through the support centroid with *normal* so lift stays orthogonal.
    """
    supp = np.asarray(support_positions, dtype=float).reshape(-1, 3)
    n = len(supp)
    if n == 0:
        return np.zeros(3, dtype=float)
    if n == 1:
        return supp[0].copy()
    if n == 2:
        anchor = 0.5 * (supp[0] + supp[1])
    else:
        centroid = np.mean(supp, axis=0)
        anchor = centroid
        if n == 3:
            cc = _triangle_circumcenter(supp[0], supp[1], supp[2])
            if cc is not None:
                edges = _pairwise_edge_lengths(supp)
                mean_edge = float(np.mean(edges)) if len(edges) else 0.0
                max_off = float(_ADAPTIVE_GRID_CIRCUMCENTER_MAX_CENTROID_SCALE) * max(
                    mean_edge, _VECTOR_NORM_EPS
                )
                if float(np.linalg.norm(cc - centroid)) <= max_off:
                    anchor = np.asarray(cc, dtype=float)
    n_hat = np.asarray(normal, dtype=float)
    nrm = float(np.linalg.norm(n_hat))
    if n >= 2 and nrm >= _VECTOR_NORM_EPS:
        n_hat = n_hat / nrm
        plane_origin = np.mean(supp, axis=0)
        anchor = anchor - float(np.dot(anchor - plane_origin, n_hat)) * n_hat
    return np.asarray(anchor, dtype=float)


def _candidate_geometry_score(
    *,
    clearance: float,
    target_clearance: float,
    gradient: float,
    support_distances: np.ndarray | Sequence[float],
    support_positions: np.ndarray,
) -> float:
    """Stationarity + radial/lateral balance score for a support pocket."""
    w_c = float(_ADAPTIVE_GRID_SCORE_W_CLEARANCE)
    w_g = float(_ADAPTIVE_GRID_SCORE_W_GRADIENT)
    w_b = float(_ADAPTIVE_GRID_SCORE_W_BALANCE)
    w_e = float(_ADAPTIVE_GRID_SCORE_W_EDGE)
    n_supp = len(np.asarray(support_positions).reshape(-1, 3))
    edge_scale = 0.0 if n_supp < 2 else (0.5 if n_supp == 2 else 1.0)
    return (
        -w_c * abs(float(clearance) - float(target_clearance))
        - w_g * float(gradient)
        + w_b * _support_balance(np.asarray(support_distances, dtype=float))
        + w_e * edge_scale * _support_edge_balance(support_positions)
    )


def _ray_exposure_mask(
    vertices: np.ndarray,
    normals: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    *,
    step: float = _ADAPTIVE_GRID_EXPOSURE_STEP,
    n_steps: int = _ADAPTIVE_GRID_EXPOSURE_N_STEPS,
    tolerance: float = 1e-8,
) -> np.ndarray:
    """Vectorized ray exposure: clearance non-decreasing along each local normal.

    Clearance comes from the image-expanded KDTree; the exposure policy itself
    is the shared :func:`~metalsurfer.placement.site_coords.clearance_monotonic_mask`.
    """
    n = len(vertices)
    if n == 0:
        return np.ones(0, dtype=bool)
    n_steps_i = int(n_steps)
    steps = np.arange(0, n_steps_i + 1, dtype=float)
    # (n, n_steps+1, 3): vertex + k * step * normal
    pts = (
        np.asarray(vertices, dtype=float)[:, None, :]
        + steps[None, :, None]
        * float(step)
        * np.asarray(normals, dtype=float)[:, None, :]
    )
    clear = _batch_clearances(
        pts.reshape(-1, 3), tree, framework_radii, n_atoms
    ).reshape(n, n_steps_i + 1)
    return clearance_monotonic_mask(clear, tolerance=tolerance)


def _exposure_mask(
    vertices: np.ndarray,
    normals: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy = "positive",
    positions: np.ndarray | None = None,
    n_steps: int = _ADAPTIVE_GRID_EXPOSURE_N_STEPS,
    apply_side_policy: bool = True,
) -> np.ndarray:
    """Ray exposure along local normals plus side-policy half-space filter.

    Pass ``apply_side_policy=False`` when the caller applies a stricter side
    filter afterwards (rolling-probe slab face mask).
    """
    n = len(vertices)
    if n == 0:
        return np.ones(0, dtype=bool)
    keep = _ray_exposure_mask(
        vertices,
        normals,
        tree,
        framework_radii,
        n_atoms,
        n_steps=int(n_steps),
    )
    if apply_side_policy:
        keep &= _side_policy_mask(
            normals,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
            vertices=vertices,
            positions=positions,
        )
    return keep


def _bin_prethin(
    vertices: np.ndarray,
    scores: np.ndarray,
    *,
    bin_size: float,
    cell: np.ndarray,
    pbc: np.ndarray,
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """O(N) spatial hash: keep the best-scoring point per equal-width bin."""
    if len(vertices) == 0:
        return vertices, (scores if values is None else values)
    h = max(float(bin_size), 1e-6)
    sc = np.asarray(scores, dtype=float)
    if np.any(pbc) and cell_has_volume(cell):
        frac = _cart_to_frac(vertices, cell)
        spacings = _reciprocal_plane_spacings(cell)
        dfrac = np.maximum(h / np.maximum(spacings, 1e-12), 1e-9)
        keys = _fractional_bin_keys(frac, dfrac, pbc)
    else:
        keys = np.floor(vertices / h).astype(np.int64)
    order = _nms_rank_order(vertices, sc, cell, pbc)
    keys_sorted = keys[order]
    _, first = np.unique(keys_sorted, axis=0, return_index=True)
    keep = order[first]
    keep.sort()
    kept_vals = sc[keep] if values is None else np.asarray(values)[keep]
    return vertices[keep], kept_vals


def _height_for_target_clearance(
    support_positions: np.ndarray,
    support_radii: np.ndarray,
    normal: np.ndarray,
    target_clearance: float,
    *,
    anchor: np.ndarray | None = None,
) -> float:
    """Height along *normal* so atom-aware clearance ≈ *target_clearance*."""
    supp = np.asarray(support_positions, dtype=float)
    if len(supp) == 0:
        return float(target_clearance)
    n_hat = np.asarray(normal, dtype=float)
    nrm = float(np.linalg.norm(n_hat))
    if nrm < _VECTOR_NORM_EPS:
        return float(target_clearance)
    n_hat = n_hat / nrm
    origin = (
        np.asarray(anchor, dtype=float) if anchor is not None else np.mean(supp, axis=0)
    )
    radii = np.asarray(support_radii, dtype=float)
    if len(radii) != len(supp):
        r_default = float(np.mean(radii)) if len(radii) else 0.0
        radii = np.full(len(supp), r_default, dtype=float)
    best_h: float | None = None
    max_need = float(target_clearance)
    for p, r_atom in zip(supp, radii, strict=True):
        d = p - origin
        along = float(np.dot(d, n_hat))
        d_perp = d - along * n_hat
        lat2 = float(np.dot(d_perp, d_perp))
        need = float(target_clearance) + float(r_atom)
        max_need = max(max_need, need)
        need2 = need * need
        if need2 > lat2:
            h_atom = along + float(np.sqrt(need2 - lat2))
            best_h = h_atom if best_h is None else max(best_h, h_atom)
    if best_h is not None:
        return max(best_h, _VECTOR_NORM_EPS)
    return max(max_need, float(target_clearance), _VECTOR_NORM_EPS)


def _lateral_snap_candidates(
    candidates: list[CandidateSite],
    *,
    positions: np.ndarray,
    framework_radii: np.ndarray,
    tree: KDTree,
    cell: np.ndarray,
    pbc: np.ndarray,
    target_clearance: float,
    min_clearance: float = 0.0,
    max_clearance: float | None = None,
    side_policy: SidePolicy | None = None,
) -> list[CandidateSite]:
    """Snap each candidate to its support lateral anchor at *target_clearance*."""
    if not candidates:
        return []
    n_atoms = len(positions)
    periodic = bool(np.any(pbc) and cell_has_volume(cell))
    pending: list[
        tuple[CandidateSite, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for c in candidates:
        supp = _support_positions_for_candidate(
            c.support_indices, c.support_image_shifts, positions, cell
        )
        if len(supp) == 0:
            continue
        normal = np.asarray(c.normal, dtype=float)
        nrm = float(np.linalg.norm(normal))
        if nrm < _VECTOR_NORM_EPS:
            continue
        n_hat = normal / nrm
        idxs = list(c.support_indices)
        radii = np.asarray(framework_radii[idxs], dtype=float)
        anchor = project_anchor_to_support_plane(
            _support_lateral_anchor(supp, n_hat), n_hat, supp
        )
        height = _height_for_target_clearance(
            supp,
            radii,
            n_hat,
            float(target_clearance),
            anchor=anchor,
        )
        snapped = anchor + height * n_hat
        if periodic:
            snapped = _wrap_cartesian(snapped.reshape(1, 3), cell, pbc)[0]
        anchor_out = np.asarray(anchor, dtype=float).copy()
        if periodic:
            anchor_out = _wrap_cartesian(anchor_out.reshape(1, 3), cell, pbc)[0]
        pending.append((c, supp, n_hat, anchor_out, snapped))
    if not pending:
        return []

    probe_arr = np.asarray([item[4] for item in pending], dtype=float)
    normal_arr = np.asarray([item[2] for item in pending], dtype=float)
    _, clearances, _ = _clearance_query(probe_arr, tree, framework_radii, n_atoms)
    keep = clearances >= float(min_clearance) - 1e-6
    if max_clearance is not None:
        keep &= clearances <= float(max_clearance) + 1e-6
    if side_policy is not None and np.any(keep):
        keep &= _exposure_mask(
            probe_arr,
            normal_arr,
            tree,
            framework_radii,
            n_atoms,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
            positions=positions,
        )

    out: list[CandidateSite] = []
    for idx in np.flatnonzero(keep):
        c, supp, n_hat, anchor_out, snapped = pending[int(idx)]
        c_val = float(clearances[int(idx)])
        score = _candidate_geometry_score(
            clearance=c_val,
            target_clearance=float(target_clearance),
            gradient=0.0,
            support_distances=c.support_distances,
            support_positions=supp,
        )
        out.append(
            replace(
                c,
                position=anchor_out,
                clearance=c_val,
                normal=n_hat.copy(),
                score=float(score),
                probe_position=snapped.copy(),
            )
        )
    return out


def _finalize_candidates(
    candidates: list[CandidateSite],
    *,
    positions: np.ndarray,
    framework_radii: np.ndarray,
    tree: KDTree,
    cell: np.ndarray,
    pbc: np.ndarray,
    merge_radius: float,
    target_clearance: float,
    min_clearance: float = 0.0,
    max_clearance: float | None = None,
    side_policy: SidePolicy = "positive",
) -> list[CandidateSite]:
    """One site per support key, snap to target clearance, then merge_radius NMS."""
    unique = _best_per_support_key(
        candidates,
        keep_opposing_normals=should_keep_opposing_normals(pbc, side_policy),
    )
    snapped = _lateral_snap_candidates(
        unique,
        positions=positions,
        framework_radii=framework_radii,
        tree=tree,
        cell=cell,
        pbc=pbc,
        target_clearance=target_clearance,
        min_clearance=min_clearance,
        max_clearance=max_clearance,
        side_policy=side_policy,
    )
    return _merge_by_radius(snapped, cell=cell, pbc=pbc, merge_radius=merge_radius)


def _work_chunk_bounds(n_seeds: int, n_offsets: int) -> list[tuple[int, int]]:
    """Split seeds so each chunk's cartesian product stays under the work budget."""
    if n_seeds <= 0:
        return []
    max_seeds = max(1, _ADAPTIVE_GRID_WORK_BUDGET // max(1, int(n_offsets)))
    return [
        (start, min(start + max_seeds, n_seeds))
        for start in range(0, n_seeds, max_seeds)
    ]


def _annotate_candidates(
    vertices: np.ndarray,
    clearances: np.ndarray,
    *,
    positions: np.ndarray,
    framework_radii: np.ndarray,
    tree: KDTree,
    cell: np.ndarray,
    pbc: np.ndarray,
    target_clearance: float,
) -> list[CandidateSite]:
    """Attach support / normal / score metadata to each vertex."""
    n_atoms = len(positions)
    if len(vertices) == 0:
        return []
    supports, shifts, dists, _ = _support_environment(
        vertices, positions, framework_radii, tree, cell, pbc
    )
    normals = np.empty((len(vertices), 3), dtype=float)
    support_positions: list[np.ndarray] = []
    for i, vert in enumerate(vertices):
        supp_pos = _support_positions_for_candidate(
            supports[i], shifts[i], positions, cell
        )
        support_positions.append(supp_pos)
        normals[i] = _local_surface_normal(vert, supp_pos, dists[i])
    grads = _batch_tangential_stationarity(
        vertices, normals, tree, framework_radii, n_atoms
    )
    out: list[CandidateSite] = []
    for i, vert in enumerate(vertices):
        score = _candidate_geometry_score(
            clearance=float(clearances[i]),
            target_clearance=float(target_clearance),
            gradient=float(grads[i]),
            support_distances=dists[i],
            support_positions=support_positions[i],
        )
        out.append(
            CandidateSite(
                position=np.asarray(vert, dtype=float).copy(),
                clearance=float(clearances[i]),
                support_indices=supports[i],
                support_image_shifts=shifts[i],
                support_distances=tuple(float(d) for d in dists[i]),
                normal=normals[i].copy(),
                score=float(score),
            )
        )
    return out


def _seed_chunk_candidates(
    seeds: np.ndarray,
    offsets: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    min_clearance: float,
    max_clearance: float,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
    positions: np.ndarray,
    target_clearance: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(seeds) == 0 or len(offsets) == 0:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)
    pts = (seeds[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    verts, clearance, nearest = _filter_accessible_clearance(
        pts, tree, framework_radii, n_atoms, min_clearance, max_clearance
    )
    if len(verts) == 0:
        return verts, clearance
    # Provisional normals from nearest atom for exposure gating.
    delta = verts - nearest
    norms = np.linalg.norm(delta, axis=1)
    normals = np.zeros_like(delta)
    ok = norms > _VECTOR_NORM_EPS
    normals[ok] = delta[ok] / norms[ok, None]
    normals[~ok, 2] = 1.0
    keep = _exposure_mask(
        verts,
        normals,
        tree,
        framework_radii,
        n_atoms,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        positions=positions,
    )
    kept_verts = verts[keep]
    kept_clear = clearance[keep]
    if len(kept_verts) > _ADAPTIVE_GRID_BIN_PRETHIN:
        tc = (
            float(target_clearance)
            if target_clearance is not None
            else 0.5 * (float(min_clearance) + float(max_clearance))
        )
        kept_verts, kept_clear = _bin_prethin(
            kept_verts,
            -np.abs(kept_clear - tc),
            bin_size=float(_ADAPTIVE_GRID_PRETHIN_BIN),
            cell=cell,
            pbc=pbc,
            values=kept_clear,
        )
    return kept_verts, kept_clear


def _parallel_shell_filter(
    centres: np.ndarray,
    offsets: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    min_clearance: float,
    max_clearance: float,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
    positions: np.ndarray,
    n_jobs: int,
    target_clearance: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build centre+offset candidates and filter; chunk by work budget."""
    n = len(centres)
    if n == 0 or len(offsets) == 0:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)
    bounds = _work_chunk_bounds(n, len(offsets))
    if not bounds:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)

    def _one(bound: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = bound
        return _seed_chunk_candidates(
            centres[lo:hi],
            offsets,
            tree,
            framework_radii,
            n_atoms,
            min_clearance,
            max_clearance,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
            positions=positions,
            target_clearance=target_clearance,
        )

    parts = parallel_map(_one, bounds, n_jobs=n_jobs)
    verts = [p[0] for p in parts if len(p[0])]
    dists = [p[1] for p in parts if len(p[1])]
    if not verts:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)
    return np.vstack(verts), np.concatenate(dists)


def _group_best_by_support(
    candidates: list[CandidateSite],
    *,
    keep_opposing: bool,
) -> dict[frozenset[tuple[int, tuple[int, int, int]]], list[CandidateSite]]:
    out: dict[frozenset[tuple[int, tuple[int, int, int]]], list[CandidateSite]] = {}
    for c in _best_per_support_key(candidates, keep_opposing_normals=keep_opposing):
        key = _support_key(c.support_indices, c.support_image_shifts)
        out.setdefault(key, []).append(c)
    return out


def _basin_converged(
    old: CandidateSite | None,
    new: CandidateSite,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> bool:
    if old is None:
        return False
    if old.support_indices != new.support_indices:
        return False
    if old.support_image_shifts != new.support_image_shifts:
        return False
    if abs(old.score - new.score) >= _ADAPTIVE_GRID_REFINE_SCORE_TOL:
        return False
    return (
        mic_point_distance(old.position, new.position, cell, pbc)
        < _ADAPTIVE_GRID_REFINE_POS_TOL
    )


def generate_adaptive_grid_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    probe_radius: float,
    max_site_distance: float,
    initial_spacing: float | None = None,
    max_levels: int | None = None,
    n_jobs: int = DEFAULT_N_JOBS,
    framework_radii: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    side_policy: SidePolicy = "positive",
    nms_framework_scale: float | None = None,
) -> AdaptiveGridResult:
    """Enumerate adaptive-grid candidates with support / clearance metadata.

    *probe_radius* / *max_site_distance* map onto the clearance window
    (element-dependent surface). *initial_spacing* is the absolute shell
    increment in Å. Face / exposure policy uses *pbc* geometry, not material
    labels.
    """
    setup = _wall_near_framework_setup(
        positions,
        cell,
        pbc,
        probe_radius=float(probe_radius),
        max_site_distance=float(max_site_distance),
        framework_radii=framework_radii,
        symbols=symbols,
        side_policy=side_policy,
        initial_spacing=initial_spacing,
        max_levels=max_levels,
        nms_framework_scale=nms_framework_scale,
    )
    positions = setup.positions
    cell = setup.cell
    pbc = setup.pbc
    side_policy = setup.side_policy
    n_atoms = setup.n_atoms
    framework_radii = setup.framework_radii
    min_clearance = setup.min_clearance
    max_clearance = setup.max_clearance
    median_nn = setup.median_nn
    spacing = setup.spacing
    tree = setup.tree
    empty = setup.empty
    if n_atoms == 0:
        return empty
    inv_cell = np.linalg.inv(cell) if np.any(pbc) else None

    shell_outer = float(max_clearance) + float(np.max(framework_radii))
    shell_inner = max(0.0, float(min_clearance) + float(np.min(framework_radii)))
    offsets = _shell_offsets(shell_outer, spacing.initial_spacing, r_min=shell_inner)
    if len(offsets) == 0:
        return empty

    target_c = shell_target_clearance(min_clearance, max_clearance, median_nn)
    raw_verts, shell_clearances = _parallel_shell_filter(
        positions,
        offsets,
        tree,
        framework_radii,
        n_atoms,
        min_clearance,
        max_clearance,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        positions=positions,
        n_jobs=n_jobs,
        target_clearance=target_c,
    )
    if len(raw_verts) == 0:
        return empty
    raw_clear = np.asarray(shell_clearances, dtype=float)
    if len(raw_verts) > _ADAPTIVE_GRID_BIN_PRETHIN:
        raw_verts, raw_clear = _bin_prethin(
            raw_verts,
            -np.abs(raw_clear - target_c),
            bin_size=float(_ADAPTIVE_GRID_PRETHIN_BIN),
            cell=cell,
            pbc=pbc,
            values=raw_clear,
        )
    # Keep shell clearances aligned through wrap/dedup (no second KDTree pass).
    wrapped, keep = _wrap_dedup_mask(raw_verts, cell, pbc, inv_cell)
    vertices = wrapped[keep]
    clearances = raw_clear[keep]
    if len(vertices) == 0:
        return empty

    if len(vertices) > _ADAPTIVE_GRID_BIN_PRETHIN:
        vertices, clearances = _bin_prethin(
            vertices,
            -np.abs(clearances - target_c),
            bin_size=float(_ADAPTIVE_GRID_PRETHIN_BIN),
            cell=cell,
            pbc=pbc,
            values=clearances,
        )

    candidates = _annotate_candidates(
        vertices,
        clearances,
        positions=positions,
        framework_radii=framework_radii,
        tree=tree,
        cell=cell,
        pbc=pbc,
        target_clearance=target_c,
    )
    if not candidates:
        return empty
    arrays = candidates_to_arrays(candidates, compute_nn=False)
    assert arrays is not None
    verts, _nn, _clears, _, normals = arrays
    keep = _exposure_mask(
        verts,
        normals,
        tree,
        framework_radii,
        n_atoms,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        positions=positions,
    )
    candidates = [c for c, k in zip(candidates, keep, strict=True) if k]
    if not candidates:
        return empty

    h = spacing.initial_spacing
    h_target = _fine_target_spacing(spacing.characteristic_length, spacing.max_levels)
    keep_opposing = should_keep_opposing_normals(pbc, side_policy)
    all_candidates = list(candidates)
    frontier = list(candidates)
    prev_by_support = _group_best_by_support(frontier, keep_opposing=keep_opposing)

    for _ in range(spacing.max_levels):
        if not frontier or h <= h_target + 1e-12:
            break
        frontier_reps = _merge_by_radius(
            frontier,
            cell=cell,
            pbc=pbc,
            merge_radius=spacing.merge_radius,
        )
        f_verts = np.asarray([c.position for c in frontier_reps], dtype=float)
        f_scores = np.asarray([c.score for c in frontier_reps], dtype=float)
        if len(f_verts) > _ADAPTIVE_GRID_BIN_PRETHIN:
            f_verts, f_scores = _bin_prethin(
                f_verts,
                f_scores,
                bin_size=float(_ADAPTIVE_GRID_PRETHIN_BIN),
                cell=cell,
                pbc=pbc,
            )
        if len(f_verts) == 0:
            break

        h2 = 0.5 * h
        stencil = np.array(
            [
                [dx, dy, dz]
                for dx in (-h2, 0.0, h2)
                for dy in (-h2, 0.0, h2)
                for dz in (-h2, 0.0, h2)
            ],
            dtype=float,
        )
        raw_verts, raw_child_clear = _parallel_shell_filter(
            f_verts,
            stencil,
            tree,
            framework_radii,
            n_atoms,
            min_clearance,
            max_clearance,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
            positions=positions,
            n_jobs=n_jobs,
            target_clearance=target_c,
        )
        if len(raw_verts) > _ADAPTIVE_GRID_BIN_PRETHIN:
            raw_verts, raw_child_clear = _bin_prethin(
                raw_verts,
                -np.abs(raw_child_clear - target_c),
                bin_size=float(_ADAPTIVE_GRID_PRETHIN_BIN),
                cell=cell,
                pbc=pbc,
                values=raw_child_clear,
            )
        wrapped_child, keep_child = _wrap_dedup_mask(raw_verts, cell, pbc, inv_cell)
        child_verts = wrapped_child[keep_child]
        child_clear = np.asarray(raw_child_clear, dtype=float)[keep_child]
        if len(child_verts) == 0:
            break
        child_cands = _annotate_candidates(
            child_verts,
            child_clear,
            positions=positions,
            framework_radii=framework_radii,
            tree=tree,
            cell=cell,
            pbc=pbc,
            target_clearance=target_c,
        )
        if not child_cands:
            break
        child_arrays = candidates_to_arrays(child_cands, compute_nn=False)
        assert child_arrays is not None
        cv, _, _, _, cn = child_arrays
        keep_c = _exposure_mask(
            cv,
            cn,
            tree,
            framework_radii,
            n_atoms,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
            positions=positions,
        )
        child_cands = [c for c, k in zip(child_cands, keep_c, strict=True) if k]

        union_verts = _exact_pbc_union(
            np.asarray([c.position for c in all_candidates], dtype=float),
            np.asarray([c.position for c in child_cands], dtype=float)
            if child_cands
            else np.empty((0, 3), dtype=float),
            cell,
            pbc,
            inv_cell,
        )
        union_verts, union_clear, _ = _filter_accessible_clearance(
            union_verts,
            tree,
            framework_radii,
            n_atoms,
            min_clearance,
            max_clearance,
        )
        all_candidates = _annotate_candidates(
            union_verts,
            union_clear,
            positions=positions,
            framework_radii=framework_radii,
            tree=tree,
            cell=cell,
            pbc=pbc,
            target_clearance=target_c,
        )
        if all_candidates:
            u_arrays = candidates_to_arrays(all_candidates, compute_nn=False)
            assert u_arrays is not None
            uv, _, _, _, un = u_arrays
            keep_u = _exposure_mask(
                uv,
                un,
                tree,
                framework_radii,
                n_atoms,
                cell=cell,
                pbc=pbc,
                side_policy=side_policy,
                positions=positions,
            )
            all_candidates = [
                c for c, k in zip(all_candidates, keep_u, strict=True) if k
            ]
        all_candidates = _merge_by_radius(
            all_candidates,
            cell=cell,
            pbc=pbc,
            merge_radius=spacing.merge_radius,
        )

        best_children = _best_per_support_key(
            child_cands, keep_opposing_normals=keep_opposing
        )
        new_frontier: list[CandidateSite] = []
        for c in best_children:
            key = _support_key(c.support_indices, c.support_image_shifts)
            prev_group = prev_by_support.get(key, ())
            old = next(
                (p for p in prev_group if not _normals_oppose(p.normal, c.normal)),
                None,
            )
            if not _basin_converged(old, c, cell=cell, pbc=pbc):
                new_frontier.append(c)
        prev_by_support = _group_best_by_support(
            all_candidates, keep_opposing=keep_opposing
        )
        frontier = new_frontier
        h = h2

    if not all_candidates:
        return empty

    clustered = _finalize_candidates(
        all_candidates,
        positions=positions,
        framework_radii=framework_radii,
        tree=tree,
        cell=cell,
        pbc=pbc,
        merge_radius=spacing.merge_radius,
        target_clearance=target_c,
        min_clearance=min_clearance,
        max_clearance=max_clearance,
        side_policy=side_policy,
    )
    if not clustered:
        return empty
    arrays = candidates_to_arrays(clustered, tree=tree)
    assert arrays is not None
    verts, nn_dists, clears, atoms, normals = arrays
    return AdaptiveGridResult(
        vertices=verts,
        nn_dists=nn_dists,
        clearances=clears,
        atom_indices=atoms,
        normals=normals,
        spacing=spacing,
        accessibility_tree=tree,
    )
