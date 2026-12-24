"""Rotation, inertia, and distance helpers for adsorbate placement."""

import functools
import logging
import types
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ase import Atoms

from .._geom_pbc import minimum_image_cartesian_delta
from .._utils import cell_has_volume
from ._cache_key import BoundedFifoCache
from ._constants import (
    _BINDER_VECTOR_MIN_NORM,
    _CONTACT_ATOM_VARIANCE_MAX,
    _CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM,
    _CONTACT_QUALITY_COVALENT_SUM_SCALE,
    _DISTANCE_ZERO_EPS,
    _FLAT_PLANARITY_MAX_EXCESS,
    _FLAT_SHAPE_I1_I3_MAX,
    _FLAT_SHAPE_I2_I3_MIN,
    _FRAME_PROJECTION_TIE_EPS,
    _FRAME_REF_ALIGNMENT_DOT_THRESHOLD,
    _INERTIA_EPS,
    _LINEAR_SHAPE_RATIO_MAX,
    _MIC_NN_DIRECT_MAX_POINTS,
    _MIN_CONTACT_RATIO_DEFAULT,
    _MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
    _OCCUPANCY_NEIGHBOR_GRAPH_DISTANCE,
    _PRINCIPAL_AXIS_ROTATION_STEP_DEG,
    _PRINCIPAL_AXIS_ROTATION_STEPS,
    _PRINCIPAL_AXIS_SCORE_TIE_TOL,
    _QUATERNION_NORM_EPS,
    _ROTATION_ALIGN_AXIS_SWITCH_DOT,
    _ROTATION_ALIGN_DOT_ANTIPARALLEL,
    _ROTATION_ALIGN_DOT_PARALLEL,
    _SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
    _SITE_NEIGHBOR_REL_TOL,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _VECTOR_NORM_EPS,
)
from ._material import material_aware_pbc
from .cutoffs import (
    pair_thresholds,
    radii_or_cached,
    radius_for_symbol,
    substrate_floor_thresholds,
    tabulated_radii,
    within_cutoff,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SlabDistanceScratch:
    """Invariant slab-side slice reused across candidate validations.

    Holds the pre-sliced slab positions, symbols, cell, and PBC so that
    repeated distance checks during height/XY recovery do not re-slice the ASE
    ``Atoms`` object or recompute the slab-side MIC geometry. *pre_ads_pos* is
    the slab slice *excluded* from the mol↔slab contact check (used by the
    adsorbate–adsorbate disconnect gate under coverage).
    """

    slab_pos: np.ndarray
    cell: np.ndarray
    pbc: list[bool]
    slab_syms: list[str]
    slab_cov_r: np.ndarray | None = None
    slab_vdw_r: np.ndarray | None = None
    pre_ads_pos: np.ndarray | None = None
    pre_ads_syms: list[str] | None = None
    pre_ads_cov_r: np.ndarray | None = None


def normalize_quaternion(quat: np.ndarray) -> np.ndarray:
    """Return normalized quaternion [w, x, y, z] with canonical sign.

    Antipodal quaternions ``q`` and ``-q`` represent the same rotation. After
    unit-norm, the sign is chosen so ``w > 0``, or when ``w == 0`` so the first
    non-zero of ``(x, y, z)`` is positive (lexicographic). Signed zeros are
    collapsed so the canonical form is hash-stable.

    Parameters
    ----------
    quat
        Input quaternion array (4-element).
    """
    q: np.ndarray = np.asarray(quat, dtype=float).reshape(4)
    if not np.all(np.isfinite(q)):
        raise ValueError("quaternion components must be finite")
    nrm = float(np.linalg.norm(q))
    if nrm < _QUATERNION_NORM_EPS:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    else:
        q = np.asarray(q / nrm, dtype=float)
    if q[0] < 0.0 or (q[0] == 0.0 and (q[1], q[2], q[3]) < (0.0, 0.0, 0.0)):
        q = -q
    return np.where(q == 0.0, 0.0, q)


def normalize_quaternions(quats: np.ndarray) -> np.ndarray:
    """Normalize a batch of quaternions to unit length with canonical sign.

    Parameters
    ----------
    quats
        Array of shape ``(n, 4)`` with rows ``[w, x, y, z]``.
    """
    arr = np.asarray(quats, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"quats must have shape (n, 4), got {arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("quaternion components must be finite")
    norms = np.linalg.norm(arr, axis=1)
    out = np.empty_like(arr)
    small = norms < _QUATERNION_NORM_EPS
    out[small] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if np.any(~small):
        out[~small] = arr[~small] / norms[~small, None]
    w_neg = out[:, 0] < 0.0
    w_zero = out[:, 0] == 0.0
    lex_neg = w_zero & (
        (out[:, 1] < 0.0)
        | ((out[:, 1] == 0.0) & (out[:, 2] < 0.0))
        | ((out[:, 1] == 0.0) & (out[:, 2] == 0.0) & (out[:, 3] < 0.0))
    )
    flip = w_neg | lex_neg
    out[flip] = -out[flip]
    return np.where(out == 0.0, 0.0, out)


def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to a 3x3 rotation matrix.

    Parameters
    ----------
    quat
        Input quaternion array (4-element).
    """
    w, x, y, z = normalize_quaternion(quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion [w, x, y, z].

    Parameters
    ----------
    R
        3×3 rotation matrix.
    """
    r = np.asarray(R, dtype=float)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = 0.5 / np.sqrt(max(trace + 1.0, _QUATERNION_NORM_EPS))
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2]))
        if s <= _QUATERNION_NORM_EPS:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2]))
        if s <= _QUATERNION_NORM_EPS:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1]))
        if s <= _QUATERNION_NORM_EPS:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return normalize_quaternion(np.array([w, x, y, z], dtype=float))


def compute_canonical_molecular_frame(
    ads_pos: np.ndarray, symbols: list[str] | None = None
) -> np.ndarray:
    """Return centred positions in a deterministic principal-axis frame.

    Parameters
    ----------
    ads_pos
        Adsorbate positions (n, 3).
    symbols
        Optional chemical symbols for tie-breaking.
    """
    pos = np.asarray(ads_pos, dtype=float).copy()
    if len(pos) == 0:
        return pos
    pos -= np.mean(pos, axis=0)
    _, eigenvecs = _compute_inertia_tensor(pos)
    frame = eigenvecs.copy()
    if np.linalg.det(frame) < 0:
        frame[:, 2] *= -1.0

    syms = (
        [str(s) for s in symbols]
        if symbols is not None and len(symbols) == len(pos)
        else [""] * len(pos)
    )
    for axis in range(3):
        projections = pos @ frame[:, axis]
        abs_proj = np.abs(projections)
        max_abs = float(np.max(abs_proj))
        if max_abs <= 1e-9:
            continue
        tied = np.flatnonzero(abs_proj >= max_abs - _FRAME_PROJECTION_TIE_EPS)
        chosen = int(min(tied, key=lambda i: (syms[int(i)], int(i))))
        if projections[chosen] < 0.0:
            frame[:, axis] *= -1.0
    if np.linalg.det(frame) < 0:
        frame[:, 2] *= -1.0
    return (frame.T @ pos.T).T


def unit_normal(
    v: np.ndarray,
    *,
    fallback: Sequence[float] | np.ndarray | None = (0.0, 0.0, 1.0),
    eps: float = _VECTOR_NORM_EPS,
) -> np.ndarray:
    """Return unit vector for *v*, or *fallback* (zeros when ``None``) if near-zero."""
    vec = np.asarray(v, dtype=float).reshape(3)
    nrm = float(np.linalg.norm(vec))
    if nrm > float(eps):
        return np.asarray(vec / nrm, dtype=float)
    if fallback is None:
        return np.zeros(3, dtype=float)
    return np.asarray(fallback, dtype=float).reshape(3).copy()


def _normalize_rows(
    vecs: np.ndarray,
    *,
    eps: float = _VECTOR_NORM_EPS,
    fallback: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Row-wise unit vectors; near-zero rows become *fallback* (zeros when ``None``)."""
    arr = np.asarray(vecs, dtype=float)
    if arr.size == 0:
        return arr.reshape(-1, 3).copy()
    out = arr.reshape(-1, 3).copy()
    norms = np.linalg.norm(out, axis=1)
    ok = norms > float(eps)
    out[ok] /= norms[ok, None]
    if fallback is None:
        out[~ok] = 0.0
    else:
        out[~ok] = np.asarray(fallback, dtype=float).reshape(3)
    return out


def compute_surface_site_frame(
    normal: np.ndarray,
    *,
    tangent_basis: np.ndarray | None = None,
) -> np.ndarray:
    """Return deterministic orthonormal frame whose z-axis is surface normal.

    Parameters
    ----------
    normal
        Surface normal vector (3-element).
    tangent_basis
        Optional ``(2, 3)`` orthonormal tangent vectors ``(t1, t2)``. When
        provided, ``t1`` defines the site-frame x-axis (azimuth zero).
    """
    z_axis = unit_normal(normal)
    x_axis = np.zeros(3, dtype=float)
    if tangent_basis is not None:
        tb = np.asarray(tangent_basis, dtype=float).reshape(2, 3)
        x_axis = unit_normal(
            tb[0] - float(np.dot(tb[0], z_axis)) * z_axis, fallback=None
        )
        if float(np.linalg.norm(x_axis)) <= _VECTOR_NORM_EPS:
            x_axis = unit_normal(
                tb[1] - float(np.dot(tb[1], z_axis)) * z_axis, fallback=None
            )
    if float(np.linalg.norm(x_axis)) <= _VECTOR_NORM_EPS:
        ref = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(np.dot(ref, z_axis))) > _FRAME_REF_ALIGNMENT_DOT_THRESHOLD:
            ref = np.array([0.0, 1.0, 0.0], dtype=float)
        x_axis = unit_normal(ref - float(np.dot(ref, z_axis)) * z_axis, fallback=None)
    y_axis = unit_normal(np.cross(z_axis, x_axis), fallback=None)
    return np.column_stack((x_axis, y_axis, z_axis))


def tangent_basis_from_normal(normal: np.ndarray) -> np.ndarray:
    """Return ``(2, 3)`` orthonormal tangent vectors for *normal*."""
    return compute_surface_site_frame(normal)[:, :2].T


@functools.cache
def _get_covalent_radius(symbol: str) -> float | None:
    """Covalent radius (Å), or ``None`` when *symbol* has no atomic number."""
    try:
        return float(radius_for_symbol(symbol, "covalent"))
    except ValueError:
        return None


def framework_radii_from_symbols(symbols: Sequence[str]) -> np.ndarray:
    """Per-atom covalent radii with the shared surface fallback for missing tables."""
    radii = []
    for sym in symbols:
        r = _get_covalent_radius(str(sym))
        radii.append(
            float(r)
            if r is not None and r > 0.0
            else float(_SURFACE_COVALENT_RADIUS_FALLBACK)
        )
    return np.asarray(radii, dtype=float)


def min_pair_clearance_angstrom(
    mol_symbol: str,
    slab_symbol: str | None,
    *,
    min_distance: float,
    min_contact_ratio: float,
    reject_vdw_overlaps: bool = False,
    vdw_overlap_scale: float = 1.0,
) -> float:
    """Minimum allowed mol–slab separation (Å). Equality is still too close."""
    if not slab_symbol:
        raise ValueError("min_pair_clearance_angstrom requires a slab symbol")
    cov = tabulated_radii((mol_symbol, slab_symbol), kind="covalent")
    gate = float(
        substrate_floor_thresholds(
            cov[:1],
            cov[1:],
            scale=min_contact_ratio,
            absolute_floor=min_distance,
        )[0, 0]
    )
    if reject_vdw_overlaps:
        vdw = tabulated_radii((mol_symbol, slab_symbol), kind="vdw")
        gate = max(
            gate,
            float(pair_thresholds(vdw[:1], vdw[1:], vdw_overlap_scale)[0, 0]),
        )
    return gate


def _shell_tolerance(distance: float) -> float:
    """Absolute window around one same-type neighbour shell."""
    return max(
        float(_SITE_NEIGHBOR_ABS_TOL_ANGSTROM),
        float(_SITE_NEIGHBOR_REL_TOL) * float(distance),
    )


def _shell_tolerances(distances: np.ndarray) -> np.ndarray:
    """Vectorized :func:`_shell_tolerance`."""
    return np.maximum(
        float(_SITE_NEIGHBOR_ABS_TOL_ANGSTROM),
        float(_SITE_NEIGHBOR_REL_TOL) * np.asarray(distances, dtype=float),
    )


def _pbc_pair_dists_for_points(
    coords: np.ndarray,
    max_r: float,
    cell_arr: np.ndarray,
    pbc_list: Sequence[bool],
) -> dict[tuple[int, int], float]:
    """Undirected periodic minimum-image pair distances within *max_r*."""
    from .site_coords import (
        _pbc_pair_min_distances,
        _periodic_image_offsets,
        _wrap_cartesian,
    )

    pbc_arr = np.asarray(pbc_list, dtype=bool)
    has_pbc = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
    work = _wrap_cartesian(coords, cell_arr, pbc_arr) if has_pbc else coords
    offsets = _periodic_image_offsets(cell_arr, pbc_arr, max_r) if has_pbc else None
    return _pbc_pair_min_distances(
        work, max_r + _DISTANCE_ZERO_EPS, image_offsets=offsets
    )


def _type_groups(
    ids: Sequence[int],
    site_types: Mapping[int, str] | None,
) -> dict[str, list[int]]:
    """Group catalog ids by site type. Missing types share one graph."""
    groups: dict[str, list[int]] = {}
    for sid in ids:
        key = "" if site_types is None else str(site_types.get(int(sid), "none"))
        groups.setdefault(key, []).append(int(sid))
    return groups


_SHELL_GRAPH_CACHE_MAX_ENTRIES = 16
_SHELL_GRAPH_CACHE: BoundedFifoCache[
    tuple[Mapping[int, frozenset[int]], Mapping[int, float]]
] = BoundedFifoCache(_SHELL_GRAPH_CACHE_MAX_ENTRIES)


def _nearest_shell_graph(
    positions: Mapping[int, np.ndarray],
    cell: np.ndarray,
    pbc: Sequence[bool],
    site_types: Mapping[int, str] | None = None,
) -> tuple[Mapping[int, frozenset[int]], Mapping[int, float]]:
    """Undirected same-type neighbour graph, and each id's shell length.

    Bridges are not edges of the hollow graph, so two steps is the next
    hollow, atop, or bridge lattice shell rather than the next mesh point.
    """
    ids = [int(sid) for sid in positions]
    cell_arr = np.ascontiguousarray(np.asarray(cell, dtype=float) + 0.0, dtype="<f8")
    pbc_list = [bool(flag) for flag in pbc]
    coords_all = (
        np.ascontiguousarray(
            np.asarray([positions[sid] for sid in ids], dtype=float).reshape(
                len(ids), 3
            )
            + 0.0,
            dtype="<f8",
        )
        if ids
        else np.empty((0, 3), dtype="<f8")
    )
    types_key = (
        None
        if site_types is None
        else tuple(str(site_types.get(sid, "none")) for sid in ids)
    )
    cache_key = (
        tuple(ids),
        coords_all.tobytes(),
        cell_arr.tobytes(),
        tuple(pbc_list),
        types_key,
    )
    cached = _SHELL_GRAPH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    adjacent: dict[int, set[int]] = {sid: set() for sid in ids}
    spacing: dict[int, float] = {}
    for group in _type_groups(ids, site_types).values():
        m = len(group)
        if m < 2:
            continue
        coords = np.asarray([positions[sid] for sid in group], dtype=float).reshape(
            m, 3
        )
        edges: list[tuple[int, int]] = []
        if m > _MIC_NN_DIRECT_MAX_POINTS:
            from .site_coords import mic_nn_distances

            pbc_arr = np.asarray(pbc_list, dtype=bool)
            has_pbc = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
            nearest = mic_nn_distances(
                coords, cell_arr if has_pbc else None, pbc_arr if has_pbc else None
            )
            windows = _shell_tolerances(nearest)
            upper = (nearest + windows)[np.isfinite(nearest)]
            if upper.size > 0:
                for (r, c), dist in _pbc_pair_dists_for_points(
                    coords, float(np.max(upper)), cell_arr, pbc_list
                ).items():
                    if abs(dist - float(nearest[r])) <= float(windows[r]) or abs(
                        dist - float(nearest[c])
                    ) <= float(windows[c]):
                        edges.append((r, c))
        else:
            dmat = _mol_slab_pairwise_distances(coords, coords, cell_arr, pbc_list)
            np.fill_diagonal(dmat, np.inf)
            nearest = np.min(dmat, axis=1)
            windows = _shell_tolerances(nearest)
            rows, cols = np.nonzero(np.abs(dmat - nearest[:, None]) <= windows[:, None])
            edges = [(int(r), int(c)) for r, c in zip(rows, cols, strict=False)]
        for idx_i, sid in enumerate(group):
            d_min = float(nearest[idx_i])
            if np.isfinite(d_min):
                spacing[sid] = d_min
        for r, c in edges:
            a, b = group[r], group[c]
            adjacent[a].add(b)
            adjacent[b].add(a)
    return _SHELL_GRAPH_CACHE.store(
        cache_key,
        (
            types.MappingProxyType(
                {sid: frozenset(neigh) for sid, neigh in adjacent.items()}
            ),
            types.MappingProxyType(spacing),
        ),
    )


_EMPTY_NEIGHBOR_IDS: frozenset[int] = frozenset()


class SiteNeighborTable:
    """Precomputed same-type (<=max_distance hops) and cross-type neighbors."""

    __slots__ = ("same_type", "cross_type")

    def __init__(
        self,
        same_type: dict[int, frozenset[int]],
        cross_type: dict[int, frozenset[int]],
    ) -> None:
        """Store precomputed same-type and cross-type neighbor adjacency sets."""
        self.same_type = same_type
        self.cross_type = cross_type

    def count(self, site: int, occupied: Collection[int]) -> int:
        """Return occupied neighbor count for *site* (at least 1 on cross-type hit)."""
        occ_set = occupied if isinstance(occupied, set | frozenset) else set(occupied)
        c = len(self.same_type.get(site, _EMPTY_NEIGHBOR_IDS) & occ_set)
        if (
            c == 0
            and site not in occ_set
            and (self.cross_type.get(site, _EMPTY_NEIGHBOR_IDS) & occ_set)
        ):
            return 1
        return c


def build_site_neighbor_table(
    positions: Mapping[int, np.ndarray],
    cell: np.ndarray,
    pbc: Sequence[bool],
    site_types: Mapping[int, str] | None = None,
    *,
    max_distance: int = _OCCUPANCY_NEIGHBOR_GRAPH_DISTANCE,
) -> SiteNeighborTable:
    """Precompute catalog neighbor adjacency once for repeated occupancy lookups.

    Includes singleton site types via the median non-pore spacing fallback so
    cross-type neighbor lookup matches :func:`occupied_neighbor_counts`.
    """
    adjacent, spacing = _nearest_shell_graph(positions, cell, pbc, site_types)
    limit = max(int(max_distance), 0)
    same_type: dict[int, frozenset[int]] = {}
    for origin in adjacent:
        seen = {origin}
        frontier = list(adjacent[origin])
        for _ in range(limit):
            if not frontier:
                break
            fresh = [node for node in frontier if node not in seen]
            seen.update(fresh)
            frontier = [o for node in fresh for o in adjacent[node] if o not in seen]
        seen.discard(origin)
        same_type[origin] = frozenset(seen)

    cross_type: dict[int, frozenset[int]] = {}
    if limit > 0 and site_types is not None and spacing:
        non_pore_spacings = [
            val
            for sid, val in spacing.items()
            if str(site_types.get(sid, "none")) != "pore"
        ]
        fallback_spacing = (
            float(np.median(non_pore_spacings))
            if non_pore_spacings
            else float(np.median(list(spacing.values())))
        )
        all_ids = sorted(adjacent)
        all_xyz = np.asarray([positions[a] for a in all_ids], dtype=float).reshape(
            len(all_ids), 3
        )
        a_types = [str(site_types.get(a, "none")) for a in all_ids]
        windows = np.array(
            [
                (
                    float(s_val := spacing.get(o, fallback_spacing))
                    + _shell_tolerance(s_val)
                )
                for o in all_ids
            ],
            dtype=float,
        )
        cell_arr = np.asarray(cell, dtype=float)
        pbc_list = [bool(f) for f in pbc]
        if len(all_ids) > _MIC_NN_DIRECT_MAX_POINTS:
            cross_adj: dict[int, set[int]] = {}
            for (i, j), dist in _pbc_pair_dists_for_points(
                all_xyz, float(np.max(windows)), cell_arr, pbc_list
            ).items():
                if a_types[i] == a_types[j]:
                    continue
                if dist <= float(windows[i]):
                    cross_adj.setdefault(all_ids[i], set()).add(all_ids[j])
                if dist <= float(windows[j]):
                    cross_adj.setdefault(all_ids[j], set()).add(all_ids[i])
            cross_type = {sid: frozenset(nbrs) for sid, nbrs in cross_adj.items()}
        else:
            dists = _mol_slab_pairwise_distances(all_xyz, all_xyz, cell_arr, pbc_list)
            a_types_arr = np.array(a_types)
            hits = (a_types_arr[:, None] != a_types_arr[None, :]) & (
                dists <= windows[:, None]
            )
            for i, origin in enumerate(all_ids):
                cols = np.nonzero(hits[i])[0]
                if cols.size:
                    cross_type[origin] = frozenset(all_ids[int(c)] for c in cols)
    return SiteNeighborTable(same_type=same_type, cross_type=cross_type)


def occupied_neighbor_counts(
    positions: Mapping[int, np.ndarray],
    occupied: Collection[int],
    cell: np.ndarray,
    pbc: Sequence[bool],
    *,
    max_distance: int = _OCCUPANCY_NEIGHBOR_GRAPH_DISTANCE,
    site_types: Mapping[int, str] | None = None,
) -> dict[int, int]:
    """Count occupied ids at same-type graph distance 1 through *max_distance*.

    The graph links each catalog id to other ids of the same ``site_type`` at
    its minimum MIC distance (ties inside the shell window included). An id is
    not counted as its own neighbor. A site that is not itself occupied still
    counts as an edge (at least 1) when an occupied site of another type lies
    inside one same-type lattice spacing. Those cross-type neighbours raise
    the floor; they are not added into the count.
    """
    pos_keys = {int(site) for site in positions}
    occupied_ids = {int(site) for site in occupied if int(site) in pos_keys}
    if not occupied_ids or max(int(max_distance), 0) == 0:
        return dict.fromkeys(pos_keys, 0)
    table = build_site_neighbor_table(
        positions, cell, pbc, site_types, max_distance=max_distance
    )
    return {sid: table.count(sid, occupied_ids) for sid in table.same_type}


def _mol_slab_pairwise_mic_vectors(
    mol_pos: np.ndarray,
    slab_pos: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool],
) -> np.ndarray:
    """Minimum-image displacement vectors ``mol - slab``, shape ``(n_m, n_s, 3)``."""
    m, s = len(mol_pos), len(slab_pos)
    if m == 0 or s == 0:
        return np.zeros((m, s, 3), dtype=float)
    diffs = (
        np.asarray(mol_pos, dtype=float)[:, None, :]
        - np.asarray(slab_pos, dtype=float)[None, :, :]
    )
    if cell_has_volume(cell) and np.any(pbc):
        return minimum_image_cartesian_delta(diffs, cell, np.asarray(pbc, dtype=bool))
    return diffs


def _mol_slab_pairwise_mic(
    mol_pos: np.ndarray,
    slab_pos: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool],
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-image vectors and distances between mol and slab atoms.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(mic_vecs, mic_dists)`` with shapes ``(n_m, n_s, 3)`` and
        ``(n_m, n_s)``. Empty inputs yield zero-sized arrays of those ranks.
    """
    m, s = len(mol_pos), len(slab_pos)
    if m == 0 or s == 0:
        return np.zeros((m, s, 3), dtype=float), np.zeros((m, s), dtype=float)
    mic_vecs = _mol_slab_pairwise_mic_vectors(mol_pos, slab_pos, cell, pbc)
    return mic_vecs, np.linalg.norm(mic_vecs, axis=2)


def _mol_slab_pairwise_distances(
    mol_pos: np.ndarray,
    slab_pos: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool],
) -> np.ndarray:
    """Minimum-image distances between each mol atom and each slab atom, shape (n_m, n_s)."""
    _, dists = _mol_slab_pairwise_mic(mol_pos, slab_pos, cell, pbc)
    return dists


def _rodrigues(axis: np.ndarray, c: float, s: float) -> np.ndarray:
    """Rodrigues rotation: I + s·K + (1-c)·K² for a unit *axis*."""
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=float,
    )
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _rotation_around_axis(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotation matrix for rotation by angle_deg around axis (unit vector)."""
    u = unit_normal(axis, fallback=None)
    if float(np.linalg.norm(u)) <= _VECTOR_NORM_EPS:
        return np.eye(3)
    a = np.radians(angle_deg)
    return _rodrigues(u, float(np.cos(a)), float(np.sin(a)))


def _rotation_to_align_vector_to_target(
    vec: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Rotation matrix that aligns vec (unit) to target (unit)."""
    u = unit_normal(vec, fallback=None)
    v = unit_normal(target, fallback=None)
    if (
        float(np.linalg.norm(u)) <= _VECTOR_NORM_EPS
        or float(np.linalg.norm(v)) <= _VECTOR_NORM_EPS
    ):
        return np.eye(3)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > _ROTATION_ALIGN_DOT_PARALLEL:
        return np.eye(3)
    if dot < _ROTATION_ALIGN_DOT_ANTIPARALLEL:
        # Anti-parallel: 180° rotation around any perpendicular axis.
        ref = (
            np.array([1.0, 0.0, 0.0])
            if abs(u[0]) < _ROTATION_ALIGN_AXIS_SWITCH_DOT
            else np.array([0.0, 1.0, 0.0])
        )
        axis = np.cross(u, ref)
        axis /= float(np.linalg.norm(axis))
        return _rodrigues(axis, -1.0, 0.0)
    axis = np.cross(u, v)
    sin_theta = float(np.linalg.norm(axis))
    if sin_theta <= _VECTOR_NORM_EPS:
        return np.eye(3)
    axis /= sin_theta
    return _rodrigues(axis, dot, sin_theta)


def _binding_atom_candidates(
    symbols: list[str],
    marked_indices: Sequence[int] = (),
    *,
    exclusive: bool = False,
) -> list[int]:
    """Return indices of atoms likely to bind.

    *marked_indices* are conformer indices of formally charged or
    ``[atom:map]``-tagged atoms from the heavy-atom SMILES graph
    (``Chem.AddHs`` appends Hs, so heavy-atom indices address the conformer
    atom list directly). Out-of-range entries are dropped.

    When *exclusive* is True, only *marked_indices* are returned (used when
    the SMILES carries ``:1`` / ``:2`` / … tags so EN-down sampling focuses
    on those experimentally designated contact atoms). Otherwise the result
    is the union of electronegative elements (O, N, P, S, halogens) and
    *marked_indices*, in ascending index order.
    """
    n = len(symbols)
    extra = {int(i) for i in marked_indices if 0 <= int(i) < n}
    if exclusive:
        return sorted(extra)
    binders = {"O", "N", "P", "S", "F", "Cl", "Br", "I"}
    return sorted({i for i, s in enumerate(symbols) if s in binders} | extra)


def _compute_inertia_tensor(
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute inertia tensor and return (eigenvalues, eigenvectors).

    I_ij = sum_k m_k * (|r_k|^2 δ_ij - r_{k,i} r_{k,j}) with COM at origin.
    Eigenvalues are ordered I1 <= I2 <= I3. Eigenvectors are columns of the
    returned matrix, ordered by increasing eigenvalue.

    For flat (planar) molecules: I3 = I1 + I2 (perpendicular axis theorem), so
    eigenvecs[:, 2] is the plane normal.
    """
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    if n == 0:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)
    r = pos - np.mean(pos, axis=0)
    inertia = float(np.sum(r * r)) * np.eye(3) - (r.T @ r)
    eigenvals, eigenvecs = np.linalg.eigh(inertia)
    order = np.argsort(eigenvals)
    return eigenvals[order], eigenvecs[:, order]


def _classify_molecule_shape(
    positions: np.ndarray,
) -> tuple[Literal["atomic", "linear", "flat", "round"], np.ndarray, np.ndarray]:
    """Classify molecular shape from inertia tensor eigenvalues.

    Returns (shape, eigenvals, eigenvecs) where eigenvals are I1 <= I2 <= I3
    and eigenvecs columns are the corresponding principal axes. Single-atom
    adsorbates return ``"atomic"`` so orientation grids collapse to one pose.
    """
    pos = np.asarray(positions, dtype=float)
    eigenvals, eigenvecs = _compute_inertia_tensor(pos)
    if len(pos) <= 1:
        return "atomic", eigenvals, eigenvecs
    I1, I2, I3 = eigenvals[0], eigenvals[1], eigenvals[2]
    eps = _INERTIA_EPS
    I3_safe = max(I3, eps)
    I2_safe = max(I2, eps)

    if I1 / I3_safe < _LINEAR_SHAPE_RATIO_MAX:
        return "linear", eigenvals, eigenvecs
    # Flat (oblate): I1 + I2 ≈ I3 (perpendicular axis theorem) with I1 ≈ I2 << I3.
    planarity_excess = (I1 + I2 - I3) / I3_safe
    if (
        planarity_excess <= _FLAT_PLANARITY_MAX_EXCESS
        and I1 / I3_safe < _FLAT_SHAPE_I1_I3_MAX
        and I2_safe / I3_safe > _FLAT_SHAPE_I2_I3_MIN
    ):
        return "flat", eigenvals, eigenvecs
    return "round", eigenvals, eigenvecs


def _is_asymmetric_linear(
    positions: np.ndarray,
    symbols: Sequence[str],
    *,
    tol: float = 0.05,
) -> bool:
    """Return True for non-centrosymmetric linear molecules (CO, NO, HCN, HCl).

    Centrosymmetric linear molecules (H2, N2, O2, CO2, C2H2) map each atom at
    coordinate ``+t`` along the molecular axis onto an identical element at
    ``-t``; asymmetric ones need both ``face_flip=False`` and ``face_flip=True``
    so both molecular poles (e.g. C-down and O-down for CO) are sampled.
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(pos) < 2 or len(symbols) != len(pos):
        return False
    centered = pos - np.mean(pos, axis=0)
    _, eigenvecs = _compute_inertia_tensor(centered)
    axis = eigenvecs[:, 0]
    coords = centered @ axis
    # Shift origin to midpoint of extreme atoms so inversion tests geometric symmetry.
    mid = 0.5 * (float(np.min(coords)) + float(np.max(coords)))
    rel = coords - mid
    for ci, si in zip(rel, symbols, strict=True):
        matched = any(
            str(symbols[j]) == str(si) and abs(float(rel[j]) + float(ci)) <= tol
            for j in range(len(pos))
        )
        if not matched:
            return True
    return False


def _orient_axis_with_normal(
    axis: np.ndarray,
    normal: np.ndarray,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """Orient *axis* along *normal*, with deterministic tie-breaking near zero dot."""
    vec = np.asarray(axis, dtype=float).copy()
    dot = float(np.dot(vec, normal))
    if dot < -tol:
        return -vec
    if abs(dot) <= tol:
        for comp in vec:
            if abs(float(comp)) > tol:
                return -vec if comp < 0.0 else vec
    return vec


def _flat_orientation_from_principal_axis(
    ads_pos: np.ndarray,
    normal: np.ndarray,
    azimuth_in_plane_deg: float = 0.0,
    face_flip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate adsorbate so its molecular plane is parallel to the surface.

    Aligns the plane normal (axis of largest inertia for flat molecules;
    perpendicular axis theorem: I3 = I1 + I2 for planar bodies) with the
    surface normal. Returns ``(centred_positions, R)`` where *R* maps the
    centred input onto *centred_positions* (used to compose a full rotation
    instead of fitting it with Kabsch).

    When face_flip is True, flips the plane normal so the other face of
    the molecule faces the surface.
    """
    pos = np.asarray(ads_pos, dtype=float).copy()
    com = np.mean(pos, axis=0)
    pos -= com
    normal = unit_normal(normal)

    _, eigenvecs = _compute_inertia_tensor(pos)
    plane_normal = _orient_axis_with_normal(eigenvecs[:, 2], normal)
    if face_flip:
        plane_normal = -plane_normal

    R_align = _rotation_to_align_vector_to_target(plane_normal, normal)
    pos = (R_align @ pos.T).T

    R_az = _rotation_around_axis(normal, azimuth_in_plane_deg)
    pos = (R_az @ pos.T).T
    R_total = R_az @ R_align
    return pos, R_total


def _surface_aligned_rotation(
    ads_pos: np.ndarray,
    normal: np.ndarray,
    symbols: list[str] | None = None,
    en_binder_index: int | None = None,
    marked_indices: Sequence[int] = (),
    *,
    exclusive_marked: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate adsorbate so a binding vector points toward surface. Returns ``(centred_positions, R)``.

    When *en_binder_index* is provided and valid, use that index into the filtered
    binder list from :func:`_binding_atom_candidates`, not a raw atom index.
    Otherwise select the binder with highest dot product toward the surface
    normal. *exclusive_marked* forwards to :func:`_binding_atom_candidates`
    (tagged-only EN-down when the SMILES carries ``[atom:map]`` tags).

    *R* maps the centred input onto *centred_positions*.
    """
    binder_idx = en_binder_index
    pos = np.asarray(ads_pos, dtype=float).copy()
    com = np.mean(pos, axis=0)
    pos -= com
    normal = unit_normal(normal)

    R_total = np.eye(3)
    binders = (
        _binding_atom_candidates(symbols, marked_indices, exclusive=exclusive_marked)
        if symbols
        else []
    )
    if binders:
        if binder_idx is not None and binder_idx in range(len(binders)):
            i = binders[binder_idx]
        else:
            best_dot = -float("inf")
            i = binders[0]
            for idx in binders:
                # pos is already centered above; avoid subtracting COM again.
                v = pos[idx]
                nv = np.linalg.norm(v)
                if nv > _BINDER_VECTOR_MIN_NORM:
                    dot = np.dot(v / nv, normal)
                    if dot > best_dot:
                        best_dot = dot
                        i = idx
        v = pos[i]
        nv = np.linalg.norm(v)
        if nv > _BINDER_VECTOR_MIN_NORM:
            R = _rotation_to_align_vector_to_target(-(v / nv), normal)
            pos = (R @ pos.T).T
            R_total = R
        else:
            rotated, _, best_R = _principal_axis_rotation(pos, normal)
            pos = rotated
            R_total = best_R
    else:
        rotated, _, best_R = _principal_axis_rotation(pos, normal)
        pos = rotated
        R_total = best_R
    return pos, R_total


def _rotation_with_tilt(
    pos: np.ndarray,
    normal: np.ndarray,
    tilt_deg: float,
    azimuth_deg: float,
    *,
    tangent_basis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply tilt and azimuth to positions (centred at origin). Returns ``(rotated_positions, R)``.

    *R* is the full rotation matrix ``frame @ R_az @ R_tilt @ frame.T`` mapping
    the centred input onto *rotated_positions*.
    """
    frame = compute_surface_site_frame(normal, tangent_basis=tangent_basis)
    pos_local = (frame.T @ np.asarray(pos, dtype=float).T).T
    R_tilt = _rotation_around_axis(np.array([1.0, 0.0, 0.0]), tilt_deg)
    R_az = _rotation_around_axis(np.array([0.0, 0.0, 1.0]), azimuth_deg)
    pos_local = (R_az @ R_tilt @ pos_local.T).T
    rotated = (frame @ pos_local.T).T
    R_total = frame @ R_az @ R_tilt @ frame.T
    return rotated, R_total


def _vertical_orientation_from_principal_axis(
    ads_pos: np.ndarray,
    normal: np.ndarray,
    symbols: list[str] | None = None,
    en_binder_index: int | None = None,
    marked_indices: Sequence[int] = (),
    *,
    exclusive_marked: bool = False,
    face_flip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate adsorbate so its longest principal axis stands along *normal*.

    Delegates to :func:`_surface_aligned_rotation` when a resolved binder has
    non-trivial offset from the centre of mass (orienting that binder toward
    the surface). Otherwise aligns the smallest-inertia principal axis
    (longest spatial extent) with *normal*.
    """
    pos = np.asarray(ads_pos, dtype=float).copy()
    pos -= np.mean(pos, axis=0)
    normal_unit = unit_normal(normal)
    binders = (
        _binding_atom_candidates(symbols, marked_indices, exclusive=exclusive_marked)
        if symbols
        else []
    )
    selected_binder = (
        binders[en_binder_index]
        if binders
        and en_binder_index is not None
        and 0 <= en_binder_index < len(binders)
        else (binders[0] if binders else None)
    )
    if (
        selected_binder is not None
        and float(np.linalg.norm(pos[selected_binder])) > _BINDER_VECTOR_MIN_NORM
    ):
        pos_aligned, R_aligned = _surface_aligned_rotation(
            pos,
            normal_unit,
            symbols=symbols,
            en_binder_index=en_binder_index,
            marked_indices=marked_indices,
            exclusive_marked=exclusive_marked,
        )
        if face_flip:
            t_axis = tangent_basis_from_normal(normal_unit)[0]
            R_flip = _rotation_around_axis(t_axis, 180.0)
            pos_aligned = (R_flip @ pos_aligned.T).T
            R_aligned = R_flip @ R_aligned
        return pos_aligned, R_aligned
    _, eigenvecs = _compute_inertia_tensor(pos)
    long_axis = _orient_axis_with_normal(eigenvecs[:, 0], normal_unit)
    if face_flip:
        long_axis = -long_axis
    R_align = _rotation_to_align_vector_to_target(long_axis, normal_unit)
    pos = (R_align @ pos.T).T
    return pos, R_align


def _principal_axis_rotation(
    adsorbate_positions: np.ndarray,
    normal_vector: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Rotate the adsorbate around its principal axes to maximise clearance.

    First aligns the shortest spatial extent (largest moment of inertia $I_3$)
    with *normal_vector* via the minimal geodesic rotation so flat/linear
    molecules lie cleanly parallel to arbitrary (or slightly perturbed) surface
    normals without twisting in-plane. Then sweeps the two tangent principal
    axes (orthogonal to *normal_vector*) to maximise ``min(x · normal)`` for
    non-planar 3D shapes. Sweeping only axes orthogonal to *normal_vector*
    prevents sub-microradian normal tilts from triggering spurious azimuthal
    spins (azimuth is controlled by ``spec.azimuth_deg``).

    Returns centred-at-origin positions (no surface_z offset), the best
    min-z score, and *best_R*, the rotation matrix mapping the centred input
    onto the returned positions (used to compose a full rotation).
    """
    pos = np.asarray(adsorbate_positions, dtype=float).copy()
    com = np.mean(pos, axis=0)
    normal = unit_normal(normal_vector)

    _, eigenvecs = _compute_inertia_tensor(pos)
    shortest_axis = _orient_axis_with_normal(eigenvecs[:, -1], normal)
    R_total = _rotation_to_align_vector_to_target(shortest_axis, normal)
    centered = (R_total @ (pos - com).T).T
    principal_axes = R_total @ eigenvecs

    # 1D harmonic sweep along *normal* around the two tangent principal axes
    # (principal_axes[:, 0] and [:, 1], both orthogonal to *normal*):
    # (R(u, θ) x_j) · n = (u·n)(u·x_j) + cosθ [x_j·n - (u·n)(u·x_j)] + sinθ [(n×u)·x_j].
    n_steps = int(_PRINCIPAL_AXIS_ROTATION_STEPS)
    angles_deg = np.arange(n_steps) * float(_PRINCIPAL_AXIS_ROTATION_STEP_DEG)
    theta = np.radians(angles_deg)
    c, s = np.cos(theta), np.sin(theta)

    rot_axes = np.empty((2, 3), dtype=float)
    for ax_idx in range(2):
        rot_axes[ax_idx] = _orient_axis_with_normal(principal_axes[:, ax_idx], normal)

    u_dot_n = rot_axes @ normal
    x_dot_n = centered @ normal
    u_dot_x = rot_axes @ centered.T
    const_term = u_dot_n[:, None] * u_dot_x
    cos_coeff = x_dot_n[None, :] - const_term
    sin_coeff = np.cross(normal, rot_axes) @ centered.T
    proj = (
        const_term[:, None, :]
        + c[None, :, None] * cos_coeff[:, None, :]
        + s[None, :, None] * sin_coeff[:, None, :]
    )
    scores = (proj.min(axis=2) + float(np.dot(com, normal))).ravel()
    best_val = float(np.max(scores))
    # Break ties within floating-point tolerance by smallest rotation angle
    # (preferring identity angle=0 when no rotation genuinely improves clearance).
    tied = np.flatnonzero(scores >= best_val - _PRINCIPAL_AXIS_SCORE_TIE_TOL)
    best_k = int(
        min(
            tied,
            key=lambda k: (
                min(int(k) % n_steps, n_steps - (int(k) % n_steps)),
                int(k) % n_steps,
                int(k) // n_steps,
            ),
        )
    )
    best_ax, best_step = divmod(best_k, n_steps)
    R_win = _rotation_around_axis(rot_axes[best_ax], float(angles_deg[best_step]))
    best_positions = (R_win @ centered.T).T
    best_score = float(((best_positions + com) @ normal).min())
    best_R = R_win @ R_total
    best_positions = best_positions - np.mean(best_positions, axis=0)

    return best_positions, best_score, best_R


def _mol_slab_contact_arrays(
    molecule_atoms: Atoms,
    slab: Atoms,
    *,
    material_type: str,
    exclude_slab_atoms: int | None = None,
    pairwise_distances: np.ndarray | None = None,
    slab_scratch: _SlabDistanceScratch | None = None,
) -> tuple[
    np.ndarray, np.ndarray, list[str], list[str], np.ndarray, list[bool], np.ndarray
]:
    """Slice mol/slab positions and symbols; return MIC pairwise distances.

    When *slab_scratch* is provided, the slab side (positions, symbols, cell,
    pbc) is reused from the scratch instead of re-slicing the ASE ``Atoms``
    object.  This keeps the invariant slab slice fixed across distance-recovery
    candidate validations.
    """
    if exclude_slab_atoms is not None and int(exclude_slab_atoms) < 0:
        raise ValueError(
            "exclude_slab_atoms must be a non-negative substrate prefix length, "
            f"got {exclude_slab_atoms}"
        )
    mol_syms = list(molecule_atoms.get_chemical_symbols())
    mol_pos = molecule_atoms.get_positions()
    if slab_scratch is not None:
        slab_pos = slab_scratch.slab_pos
        slab_syms = slab_scratch.slab_syms
        cell = slab_scratch.cell
        pbc = slab_scratch.pbc
    else:
        slab_syms = list(slab.get_chemical_symbols())
        if exclude_slab_atoms is not None:
            n_keep = int(exclude_slab_atoms)
            slab_pos = slab.get_positions()[:n_keep]
            slab_syms = slab_syms[:n_keep]
        else:
            slab_pos = slab.get_positions()
        cell = np.asarray(slab.get_cell(), dtype=float)
        pbc = material_aware_pbc(material_type)
    dists = (
        pairwise_distances
        if pairwise_distances is not None
        else _mol_slab_pairwise_distances(mol_pos, slab_pos, cell, pbc)
    )
    return mol_pos, slab_pos, mol_syms, slab_syms, cell, pbc, dists


def _vdw_thresholds(
    mol_syms: Sequence[str],
    slab_syms: Sequence[str],
    slab_scratch: _SlabDistanceScratch | None,
    vdw_scale: float,
) -> np.ndarray:
    """Pairwise VdW overlap thresholds reusing cached slab radii when present."""
    mol_vdw = tabulated_radii(mol_syms, kind="vdw")
    slab_vdw = radii_or_cached(
        slab_syms,
        None if slab_scratch is None else slab_scratch.slab_vdw_r,
        kind="vdw",
    )
    return pair_thresholds(mol_vdw, slab_vdw, float(vdw_scale))


def detect_vdw_overlaps(
    molecule_atoms: Atoms,
    slab: Atoms,
    *,
    material_type: str,
    vdw_scale: float = 1.0,
    exclude_slab_atoms: int | None = None,
    pairwise_distances: np.ndarray | None = None,
    slab_scratch: _SlabDistanceScratch | None = None,
) -> tuple[list[tuple[int, int, float, float]], float]:
    """Detect VDW overlaps between molecule and slab atoms.

    Returns (overlaps, min_distance) where overlaps entries are
    (mol_idx, slab_idx, distance, overlap_amount).

    When *pairwise_distances* is provided (shape ``(n_mol, n_slab)``), skip
    recomputing MIC distances via :func:`_mol_slab_pairwise_distances`. When
    *slab_scratch* is provided, the slab slice and its precomputed VdW radii
    are reused instead of re-deriving them from the ASE ``Atoms``.

    Parameters
    ----------
    molecule_atoms
        Adsorbate :class:`~ase.Atoms` object.
    slab
        Substrate :class:`~ase.Atoms` object.
    material_type
        Material type for PBC flags.
    vdw_scale
        Scale factor for VDW radii.
    exclude_slab_atoms
        Non-negative substrate prefix length ``slab[:exclude_slab_atoms]`` kept
        for substrate checks (excluding trailing pre-adsorbed atoms).
    pairwise_distances
        Optional precomputed pairwise distance matrix.
    slab_scratch
        Optional invariant slab-side scratch (see :class:`_SlabDistanceScratch`).
    """
    _mol_pos, _slab_pos, mol_syms, slab_syms, _cell, _pbc, dists = (
        _mol_slab_contact_arrays(
            molecule_atoms,
            slab,
            material_type=material_type,
            exclude_slab_atoms=exclude_slab_atoms,
            pairwise_distances=pairwise_distances,
            slab_scratch=slab_scratch,
        )
    )
    if dists.size == 0:
        return [], float("inf")

    min_distance = float(np.min(dists))
    vdw_sum = _vdw_thresholds(mol_syms, slab_syms, slab_scratch, vdw_scale)
    overlap_amount = vdw_sum - dists
    mask = within_cutoff(dists, vdw_sum)
    rows, cols = np.nonzero(mask)
    overlaps: list[tuple[int, int, float, float]] = [
        (int(i), int(j), float(dists[i, j]), float(overlap_amount[i, j]))
        for i, j in zip(rows, cols, strict=False)
    ]
    return overlaps, min_distance


def calculate_contact_quality(
    molecule_atoms: Atoms,
    slab: Atoms,
    contact_covalent_scale: float = _CONTACT_QUALITY_COVALENT_SUM_SCALE,
    exclude_slab_atoms: int | None = None,
    *,
    material_type: str,
    pairwise_distances: np.ndarray | None = None,
    slab_scratch: _SlabDistanceScratch | None = None,
    mol_cov_r: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Contact metrics: min distance, covalent ratio at closest pair, and pair counts.

    An adsorbate atom is in contact when some slab pair has
    ``d <= contact_covalent_scale * (r_i + r_j)``.

    Parameters
    ----------
    molecule_atoms
        Adsorbate :class:`~ase.Atoms` object.
    slab
        Substrate :class:`~ase.Atoms` object.
    contact_covalent_scale
        Scale on the covalent radius sum for contact counting.
    exclude_slab_atoms
        Non-negative substrate prefix length ``slab[:exclude_slab_atoms]`` kept
        for substrate checks (excluding trailing pre-adsorbed atoms).
    material_type
        Material type for PBC flags.
    pairwise_distances
        Optional precomputed pairwise distance matrix.
    slab_scratch
        Optional invariant slab-side scratch (see :class:`_SlabDistanceScratch`).
    """
    _mol_pos, _slab_pos, mol_syms, slab_syms, _cell, _pbc, dists = (
        _mol_slab_contact_arrays(
            molecule_atoms,
            slab,
            material_type=material_type,
            exclude_slab_atoms=exclude_slab_atoms,
            pairwise_distances=pairwise_distances,
            slab_scratch=slab_scratch,
        )
    )
    mol_size, slab_size = dists.shape
    if mol_size == 0 or slab_size == 0:
        return {
            "contact_distance": float("inf"),
            "contact_ratio": 1.0,
            "num_contacting_atoms": 0,
            "num_contact_pairs": 0,
            "contact_atom_variance": 0.0,
        }

    flat_idx = int(np.argmin(dists.ravel()))
    i_closest, j_closest = divmod(flat_idx, slab_size)
    contact_distance = float(dists[i_closest, j_closest])
    mol_r = radii_or_cached(mol_syms, mol_cov_r, kind="covalent")
    slab_r = radii_or_cached(
        slab_syms,
        None if slab_scratch is None else slab_scratch.slab_cov_r,
        kind="covalent",
    )
    r1 = float(mol_r[i_closest])
    r2 = float(slab_r[j_closest])
    contact_ratio = contact_distance / (r1 + r2)

    mask = within_cutoff(dists, pair_thresholds(mol_r, slab_r, contact_covalent_scale))
    contact_pairs = int(np.count_nonzero(mask))
    num_contacting_atoms = int(np.count_nonzero(np.any(mask, axis=1)))
    contact_atom_variance = float(np.var(dists[mask])) if contact_pairs else 0.0

    return {
        "contact_distance": contact_distance,
        "contact_ratio": contact_ratio,
        "num_contacting_atoms": num_contacting_atoms,
        "num_contact_pairs": contact_pairs,
        "contact_atom_variance": contact_atom_variance,
    }


def calculate_min_distance(
    positions1: np.ndarray,
    positions2: np.ndarray,
    cell: np.ndarray | None = None,
    use_pbc: bool = True,
    pbc: list[bool] | None = None,
) -> float:
    """Minimum interatomic distance between two position arrays.

    Uses :func:`~metalsurfer._geom_pbc.minimum_image_cartesian_delta` for
    minimum-image distances with non-orthogonal cells via
    :func:`_mol_slab_pairwise_distances`.

    When *cell* is periodic (``abs(det) > 0``), *pbc* must be provided explicitly so
    slab ([True, True, False]), nanoparticle ([False, False, False]), and
    porous ([True, True, True]) calculations cannot accidentally fall back to
    incorrect full-3D periodicity.

    Parameters
    ----------
    positions1
        First set of positions (n, 3).
    positions2
        Second set of positions (m, 3).
    cell
        Optional unit cell matrix.
    use_pbc
        Whether to use periodic boundary conditions.
    pbc
        Optional periodic boundary condition flags [x, y, z].
    """
    p1 = np.asarray(positions1)
    p2 = np.asarray(positions2)
    if use_pbc and cell is not None and cell_has_volume(cell):
        if pbc is None:
            raise ValueError(
                "pbc must be provided when cell is periodic; "
                "pass slab/cluster/porous flags explicitly"
            )
        cell_arr = np.asarray(cell, dtype=float)
        pbc_list = list(pbc)
    else:
        cell_arr = np.eye(3)
        pbc_list = [False, False, False]
    dists = _mol_slab_pairwise_distances(p1, p2, cell_arr, pbc_list)
    if dists.size == 0:
        return float("inf")
    return float(np.min(dists))


def covalent_floor_contact_metrics(
    dists: np.ndarray,
    mol_pos: np.ndarray,
    slab_pos: np.ndarray,
    mol_radii: np.ndarray,
    slab_radii: np.ndarray,
    *,
    min_distance: float,
    min_contact_ratio: float,
    on_floor_pad: float = 0.0,
    normal: np.ndarray | None = None,
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | np.ndarray | None = None,
) -> tuple[bool, float, float, float]:
    """Score covalent-floor contact from a precomputed mol–slab distance matrix.

    Returns ``(clears_floor, actual_min, max_pen, signed_n_dot)``.

    ``clears_floor`` is false when any pair sits at or inside
    ``max(min_distance, covalent_sum * min_contact_ratio)``.
    ``max_pen`` is the largest ``allowed - d`` shortfall (with optional
    *on_floor_pad* for exact-floor contacts). ``signed_n_dot`` is
    ``n·unit(slab - mol)`` for the worst penetrating pair (or nearest pair when
    ``max_pen == 0``), or ``-1.0`` when *normal* is omitted or degenerate.
    """
    if dists.size == 0 or dists.shape[0] == 0 or dists.shape[1] == 0:
        return False, float("inf"), 0.0, -1.0
    actual_min = float(np.min(dists))
    allowed = substrate_floor_thresholds(
        mol_radii,
        slab_radii,
        scale=float(min_contact_ratio),
        absolute_floor=float(min_distance),
    )
    clears = not bool(np.any(within_cutoff(dists, allowed)))
    short = allowed - dists
    if on_floor_pad > 0.0:
        on_floor = within_cutoff(dists, allowed) & (short <= _DISTANCE_ZERO_EPS)
        short = np.where(on_floor, float(on_floor_pad), short)
    penetration = np.maximum(0.0, short)
    max_pen = float(np.max(penetration))
    if normal is None:
        return clears, actual_min, max_pen, -1.0
    if max_pen > _DISTANCE_ZERO_EPS:
        pair_idx = int(np.argmax(penetration))
    elif not clears:
        pair_idx = int(np.argmax(short))
    else:
        pair_idx = int(np.argmin(dists))
    mi, si = np.unravel_index(pair_idx, dists.shape)
    pair_vec = np.asarray(slab_pos[si], dtype=float) - np.asarray(
        mol_pos[mi], dtype=float
    )
    if cell is not None and pbc is not None:
        pair_vec = minimum_image_cartesian_delta(pair_vec, cell, pbc)
    pair_hat = unit_normal(pair_vec, fallback=None)
    n_hat = unit_normal(normal, fallback=None)
    if (
        float(np.linalg.norm(pair_hat)) <= _VECTOR_NORM_EPS
        or float(np.linalg.norm(n_hat)) <= _VECTOR_NORM_EPS
    ):
        return clears, actual_min, max_pen, -1.0
    return clears, actual_min, max_pen, float(np.dot(pair_hat, n_hat))


def check_initial_placement_distance(
    molecule_atoms: Atoms,
    slab: Atoms,
    min_distance: float = _MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
    min_contact_ratio: float = _MIN_CONTACT_RATIO_DEFAULT,
    max_initial_distance: float | None = None,
    reject_vdw_overlaps: bool = False,
    vdw_overlap_scale: float = 1.0,
    exclude_slab_atoms: int | None = None,
    *,
    material_type: str,
    pairwise_distances: np.ndarray | None = None,
    slab_scratch: _SlabDistanceScratch | None = None,
    mol_cov_r: np.ndarray | None = None,
) -> tuple[bool, float, str | None]:
    r"""Check if the initial placement satisfies distance constraints.

    Lower bound uses ``max(min_distance, covalent_sum * min_contact_ratio)``.
    A pair is too close when ``d <=`` that floor.
    Optional upper bound and vdw-overlap checks when configured.
    ``exclude_slab_atoms`` limits the slab side (saturation with pre-adsorbed atoms).
    PBC comes from *material_type* via :func:`material_aware_pbc`.

    Returns ``(ok, actual_min_distance, reason)`` with ``reason`` one of
    ``None``, ``\"too_close\"``, ``\"too_far\"``, ``\"vdw_overlap\"``,
    ``\"empty_geometry\"``.

    Parameters
    ----------
    molecule_atoms
        Adsorbate :class:`~ase.Atoms` object.
    slab
        Substrate :class:`~ase.Atoms` object.
    min_distance
        Minimum allowed distance (Å).
    min_contact_ratio
        Minimum contact ratio relative to covalent radii.
    max_initial_distance
        Optional maximum allowed distance (Å).
    reject_vdw_overlaps
        Whether to reject VDW overlaps.
    vdw_overlap_scale
        Scale factor for VDW overlap detection.
    exclude_slab_atoms
        Non-negative substrate prefix length ``slab[:exclude_slab_atoms]`` kept
        for substrate checks (excluding trailing pre-adsorbed atoms).
    material_type
        Material type for PBC flags.
    """
    _mol_pos, _slab_pos, mol_syms, slab_syms, _cell, _pbc, dists = (
        _mol_slab_contact_arrays(
            molecule_atoms,
            slab,
            material_type=material_type,
            exclude_slab_atoms=exclude_slab_atoms,
            pairwise_distances=pairwise_distances,
            slab_scratch=slab_scratch,
        )
    )
    if dists.size == 0 or dists.shape[0] == 0 or dists.shape[1] == 0:
        return False, float("inf"), "empty_geometry"

    mol_r = radii_or_cached(mol_syms, mol_cov_r, kind="covalent")
    slab_r = radii_or_cached(
        slab_syms,
        None if slab_scratch is None else slab_scratch.slab_cov_r,
        kind="covalent",
    )
    allowed = substrate_floor_thresholds(
        mol_r,
        slab_r,
        scale=float(min_contact_ratio),
        absolute_floor=float(min_distance),
    )
    actual_min = float(np.min(dists))
    if bool(np.any(within_cutoff(dists, allowed))):
        return False, actual_min, "too_close"
    if max_initial_distance is not None and actual_min > max_initial_distance:
        return False, actual_min, "too_far"

    if reject_vdw_overlaps:
        vdw_thresh = _vdw_thresholds(
            mol_syms, slab_syms, slab_scratch, vdw_overlap_scale
        )
        if bool(np.any(within_cutoff(dists, vdw_thresh))):
            return False, actual_min, "vdw_overlap"

    return True, actual_min, None


def check_initial_contact_quality(
    molecule_atoms: Atoms,
    slab: Atoms,
    *,
    strict_initial_placement: bool = False,
    require_multiple_contact: bool = False,
    max_closest_approach: float = _CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM,
    min_contact_atoms: int = 1,
    contact_covalent_scale: float = _CONTACT_QUALITY_COVALENT_SUM_SCALE,
    exclude_slab_atoms: int | None = None,
    material_type: str,
    pairwise_distances: np.ndarray | None = None,
    slab_scratch: _SlabDistanceScratch | None = None,
    mol_cov_r: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Return contact-quality gate result as ``(ok, reason_token)``.

    Off unless ``strict_initial_placement`` or ``require_multiple_contact`` is
    set. Either flag runs the same first two checks; only the multi-contact
    flag adds the third:

    1. Closest adsorbate–surface pair no farther than ``max_closest_approach``
       (``contact_distance_too_large``).
    2. At least ``min_contact_atoms`` molecule atoms within
       ``contact_covalent_scale * (r_i + r_j)`` of a slab atom
       (``insufficient_contact_atoms``).
       ``require_multiple_contact`` raises that count to at least 2.
    3. When ``require_multiple_contact`` and more than one atom counts, those
       contact distances must not spread by more than
       ``_CONTACT_ATOM_VARIANCE_MAX`` (``contact_distance_variance_too_high``).

    This gate does not apply ``min_initial_distance`` or ``min_contact_ratio``.
    Those already ran in :func:`check_initial_placement_distance`.
    """
    if not strict_initial_placement and not require_multiple_contact:
        return True, "strict_placement_checks_disabled"

    if len(molecule_atoms) < 1:
        return False, "empty_adsorbate"

    metrics = calculate_contact_quality(
        molecule_atoms,
        slab,
        contact_covalent_scale=contact_covalent_scale,
        exclude_slab_atoms=exclude_slab_atoms,
        material_type=material_type,
        pairwise_distances=pairwise_distances,
        slab_scratch=slab_scratch,
        mol_cov_r=mol_cov_r,
    )

    contact_dist = float(metrics["contact_distance"])
    num_contacting = int(metrics["num_contacting_atoms"])

    # 1. Nearest pair must actually reach the surface.
    if contact_dist > max_closest_approach:
        return False, "contact_distance_too_large"

    # 2. Enough molecule atoms inside the counting cutoff.
    required_contacts = int(min_contact_atoms)
    if require_multiple_contact:
        required_contacts = max(2, required_contacts)
    if num_contacting < required_contacts:
        return False, "insufficient_contact_atoms"

    # 3. Multi-contact only: those touches should be a similar distance apart.
    if require_multiple_contact and num_contacting > 1:
        contact_atom_var = float(metrics["contact_atom_variance"])
        if contact_atom_var > _CONTACT_ATOM_VARIANCE_MAX:
            return False, "contact_distance_variance_too_high"

    return True, "placement_geometry_valid"
