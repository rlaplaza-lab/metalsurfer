"""Shared wall-near site types, side policy, and NMS for adaptive grid / rolling probe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

from .._geom_pbc import slab_outward_normal
from .._utils import cell_has_volume
from ._constants import (
    _ATOP_INJECTION_HEIGHT_FACTOR,
    _DISTANCE_ZERO_EPS,
    _VECTOR_NORM_EPS,
    _XYZ_HASH_DECIMALS,
)
from .site_coords import (
    _cart_to_frac,
    _pbc_pair_min_distances,
    _periodic_axis_count,
    _periodic_image_offsets,
    _wrap_fractional,
)

SidePolicy = Literal["all", "positive", "negative", "external"]


def _require_side_policy(side_policy: str) -> None:
    """Raise unless *side_policy* is a known slab / wall-near value."""
    if side_policy not in ("all", "positive", "negative", "external"):
        raise ValueError(f"Unknown side_policy {side_policy!r}")


def should_keep_opposing_normals(pbc: np.ndarray, side_policy: SidePolicy) -> bool:
    """Keep opposing normals on 3D porous frameworks or two-sided 2D slabs."""
    n_periodic = _periodic_axis_count(pbc)
    return n_periodic == 3 or (n_periodic == 2 and side_policy in ("all", "external"))


@dataclass(frozen=True)
class CandidateSite:
    """Internal wall-near candidate before shared Site construction."""

    position: np.ndarray
    clearance: float
    support_indices: tuple[int, ...]
    support_image_shifts: tuple[tuple[int, int, int], ...]
    support_distances: tuple[float, ...]
    normal: np.ndarray
    score: float
    probe_position: np.ndarray | None = None


@dataclass(frozen=True)
class AdaptiveGridSpacing:
    """Absolute shell spacing and derived refine / merge radii."""

    characteristic_length: float
    initial_spacing: float
    fine_spacing: float
    max_levels: int
    merge_radius: float


@dataclass(frozen=True)
class AdaptiveGridResult:
    """Vertices plus per-candidate metadata for the enumerator/plugin."""

    vertices: np.ndarray
    nn_dists: np.ndarray
    clearances: np.ndarray
    atom_indices: list[tuple[int, ...]]
    normals: np.ndarray
    spacing: AdaptiveGridSpacing
    accessibility_tree: KDTree


def _side_policy_mask(
    normals: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
    vertices: np.ndarray | None = None,
    positions: np.ndarray | None = None,
    dot_min: float = 0.0,
) -> np.ndarray:
    """Apply face / exposure policy from the validated atoms PBC mask.

    - Two periodic axes (slab): ``positive`` / ``negative`` / ``all`` along the
      vacuum-oriented open axis (*positions* required). *dot_min* is the
      minimum unit-normal alignment with the selected face(s) — ``0.0`` keeps
      the sign test, a positive value requires that much alignment for
      ``positive`` / ``negative`` and ``|dot| >= dot_min`` for ``all``.
    - Zero periodic axes (nanoparticle): keep COM-outward sites; ``side_policy``
      is ignored.
    - Three periodic axes (porous): no face filter; ``side_policy`` is ignored.
    """
    _require_side_policy(side_policy)
    n = len(normals)
    if n == 0:
        return np.ones(0, dtype=bool)
    normal_arr = np.asarray(normals, dtype=float).reshape(n, 3)
    norms = np.linalg.norm(normal_arr, axis=1)
    valid_normals = norms > _VECTOR_NORM_EPS
    unit_normals = np.zeros_like(normal_arr)
    unit_normals[valid_normals] = normal_arr[valid_normals] / norms[valid_normals, None]
    keep = valid_normals.copy()
    n_periodic = _periodic_axis_count(pbc)

    if n_periodic == 2 and cell_has_volume(cell):
        if positions is None:
            raise ValueError("slab side_policy requires framework positions")
        if side_policy == "external":
            return keep
        n_hat = slab_outward_normal(positions, cell)
        dots = np.zeros(n, dtype=float)
        dots[valid_normals] = np.einsum("ij,j->i", unit_normals[valid_normals], n_hat)
        tol = float(dot_min) - _VECTOR_NORM_EPS
        if side_policy == "positive":
            keep &= dots >= tol
        elif side_policy == "negative":
            keep &= dots <= -tol
        elif side_policy == "all" and dot_min > 0.0:
            keep &= np.abs(dots) >= tol
    elif n_periodic == 0 and vertices is not None and positions is not None:
        com = np.mean(np.asarray(positions, dtype=float), axis=0)
        outward = np.asarray(vertices, dtype=float) - com
        out_norms = np.linalg.norm(outward, axis=1)
        valid = out_norms > _VECTOR_NORM_EPS
        uhat = np.zeros_like(outward)
        uhat[valid] = outward[valid] / out_norms[valid, None]
        keep &= np.einsum("ij,ij->i", unit_normals, uhat) >= -_VECTOR_NORM_EPS
    return keep


def _nms_rank_order(
    vertices: np.ndarray,
    scores: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray:
    """Deterministic lex order: higher score, then wrapped fractional xyz."""
    n = len(vertices)
    if n == 0:
        return np.empty(0, dtype=int)
    if cell_has_volume(cell):
        frac = _wrap_fractional(_cart_to_frac(vertices, cell), pbc)
    else:
        frac = np.asarray(vertices, dtype=float)
    return np.lexsort(
        (
            frac[:, 2],
            frac[:, 1],
            frac[:, 0],
            -np.asarray(scores, dtype=float),
        )
    )


def _image_offsets_for_radius(
    cell: np.ndarray, pbc: np.ndarray, radius: float
) -> list[np.ndarray] | None:
    if not np.any(pbc) or not cell_has_volume(cell):
        return None
    return _periodic_image_offsets(
        np.asarray(cell, dtype=float), np.asarray(pbc, dtype=bool), float(radius)
    )


def _normals_oppose(n_a: np.ndarray, n_b: np.ndarray) -> bool:
    a = np.asarray(n_a, dtype=float).reshape(3)
    b = np.asarray(n_b, dtype=float).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= _VECTOR_NORM_EPS or nb <= _VECTOR_NORM_EPS:
        return False
    return float(np.dot(a / na, b / nb)) < 0.0


def _nms(
    vertices: np.ndarray,
    nn: np.ndarray,
    scores: np.ndarray,
    merge_r: float,
    cell: np.ndarray,
    pbc: np.ndarray,
    radii: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy NMS; returns ``(kept_vertices, kept_nn, kept_indices)``.

    Non-PBC builds a neighbor graph via ``query_pairs``. Periodic cells use
    image-expanded ball queries. Opposing normals are not suppressed.
    """
    if len(vertices) == 0:
        return vertices, nn, np.empty(0, dtype=int)
    if radii is None:
        radii = np.full(len(vertices), float(merge_r), dtype=float)
    max_r = float(max(float(merge_r), float(np.max(radii))))
    offsets = _image_offsets_for_radius(cell, pbc, max_r)
    suppressed = np.zeros(len(vertices), dtype=bool)
    accepted: list[int] = []
    normals_arr = (
        None if normals is None else np.asarray(normals, dtype=float).reshape(-1, 3)
    )

    def _may_suppress(i: int, j: int) -> bool:
        return normals_arr is None or not _normals_oppose(
            normals_arr[i], normals_arr[j]
        )

    neighbors: list[list[int]] = [[] for _ in range(len(vertices))]
    pair_dists = _pbc_pair_min_distances(
        vertices,
        max_r + _DISTANCE_ZERO_EPS,
        image_offsets=offsets,
    )
    for (ii, jj), dist in pair_dists.items():
        r_ij = float(min(float(radii[ii]), float(radii[jj])))
        if dist <= r_ij + _DISTANCE_ZERO_EPS:
            neighbors[ii].append(jj)
            neighbors[jj].append(ii)
    for i in _nms_rank_order(vertices, scores, cell, pbc):
        ii = int(i)
        if suppressed[ii]:
            continue
        accepted.append(ii)
        for j in neighbors[ii]:
            if _may_suppress(ii, j):
                suppressed[j] = True

    idx = np.asarray(accepted, dtype=int)
    return vertices[idx], nn[idx], idx


def _support_key(
    indices: tuple[int, ...],
    shifts: tuple[tuple[int, int, int], ...],
) -> frozenset[tuple[int, tuple[int, int, int]]]:
    return frozenset(zip(indices, shifts, strict=True))


def _merge_by_radius(
    candidates: list[CandidateSite],
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    merge_radius: float,
) -> list[CandidateSite]:
    """Isotropic NMS at *merge_radius*, returned in score order."""
    if not candidates:
        return []
    if len(candidates) == 1:
        return [candidates[0]]

    verts = np.asarray([c.position for c in candidates], dtype=float)
    scores = np.asarray([c.score for c in candidates], dtype=float)
    normals = np.asarray([c.normal for c in candidates], dtype=float)
    _, _, kept_idx = _nms(
        verts,
        np.zeros(len(verts), dtype=float),
        scores,
        merge_r=float(merge_radius),
        cell=cell,
        pbc=pbc,
        normals=normals,
    )
    return [candidates[int(i)] for i in kept_idx]


def _candidate_rank_key(
    c: CandidateSite,
) -> tuple[float, float, float, float, float, float, float]:
    pos = np.asarray(c.position, dtype=float).reshape(3)
    nrm = np.asarray(c.normal, dtype=float).reshape(3)
    return (
        -float(c.score),
        round(float(pos[0]), _XYZ_HASH_DECIMALS),
        round(float(pos[1]), _XYZ_HASH_DECIMALS),
        round(float(pos[2]), _XYZ_HASH_DECIMALS),
        -round(float(nrm[2]), _XYZ_HASH_DECIMALS),
        -round(float(nrm[1]), _XYZ_HASH_DECIMALS),
        -round(float(nrm[0]), _XYZ_HASH_DECIMALS),
    )


def _best_per_support_key(
    candidates: list[CandidateSite],
    *,
    keep_opposing_normals: bool = False,
) -> list[CandidateSite]:
    """Keep the highest-score candidate per support; optionally both faces."""
    groups: dict[frozenset[tuple[int, tuple[int, int, int]]], list[CandidateSite]] = {}
    for c in candidates:
        key = _support_key(c.support_indices, c.support_image_shifts)
        groups.setdefault(key, []).append(c)
    out: list[CandidateSite] = []
    for group in groups.values():
        group_sorted = sorted(group, key=_candidate_rank_key)
        best = group_sorted[0]
        out.append(best)
        if not keep_opposing_normals:
            continue
        for other in group_sorted[1:]:
            if _normals_oppose(best.normal, other.normal):
                out.append(other)
                break
    return out


def wall_near_clearance_window(
    framework_radii: np.ndarray,
    probe_radius: float,
    max_site_distance: float,
) -> tuple[float, float]:
    """Map probe / max-site distances onto the element-aware clearance window."""
    n_atoms = len(framework_radii)
    mean_r = float(np.mean(framework_radii)) if n_atoms else 0.0
    min_clearance = max(0.0, float(probe_radius) - mean_r)
    max_clearance = max(min_clearance, float(max_site_distance) - mean_r)
    return float(min_clearance), float(max_clearance)


def shell_target_clearance(
    min_clearance: float,
    max_clearance: float,
    median_nn: float,
) -> float:
    """Target clearance inside the accessibility window."""
    if median_nn > 0.0:
        target = 0.5 * float(median_nn) * _ATOP_INJECTION_HEIGHT_FACTOR
    else:
        target = 0.5 * (float(min_clearance) + float(max_clearance))
    return float(np.clip(target, min_clearance, max_clearance))


def candidates_to_arrays(
    candidates: list[CandidateSite],
    *,
    tree: KDTree | None = None,
    compute_nn: bool = True,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[int, ...]],
        np.ndarray,
    ]
    | None
):
    """Return verts, centre-to-centre nn, clearances, atoms, normals.

    Returns ``None`` when *candidates* is empty. *tree* is required only when
    *compute_nn* is true.
    """
    if not candidates:
        return None
    verts = np.asarray([c.position for c in candidates], dtype=float)
    clear = np.asarray([c.clearance for c in candidates], dtype=float)
    atoms = [c.support_indices for c in candidates]
    normals = np.asarray([c.normal for c in candidates], dtype=float)
    if compute_nn:
        if tree is None:
            raise ValueError("tree is required when compute_nn=True")
        probe_pts = np.asarray(
            [
                c.probe_position if c.probe_position is not None else c.position
                for c in candidates
            ],
            dtype=np.float64,
        ).reshape(-1, 3)
        nn = np.asarray(tree.query(probe_pts, k=1)[0], dtype=float).ravel()
    else:
        nn = np.empty(0, dtype=float)
    return verts, nn, clear, atoms, normals


def empty_adaptive_grid_result(
    *,
    spacing: AdaptiveGridSpacing,
    accessibility_tree: KDTree,
) -> AdaptiveGridResult:
    """Empty catalog with the caller's spacing / accessibility tree."""
    return AdaptiveGridResult(
        vertices=np.empty((0, 3), dtype=float),
        nn_dists=np.empty(0, dtype=float),
        clearances=np.empty(0, dtype=float),
        atom_indices=[],
        normals=np.empty((0, 3), dtype=float),
        spacing=spacing,
        accessibility_tree=accessibility_tree,
    )
