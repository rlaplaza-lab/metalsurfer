"""Shared candidate-pipeline helpers used by site generator plugins."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, KDTree

from ..._numeric_defaults import CONTACT_COVALENT_SCALE_DEFAULT
from ..._utils import cell_has_volume
from .._constants import (
    _ATOP_INJECTION_HEIGHT_FACTOR,
    _BOUNDING_BOX_CELL_PAD_ANGSTROM,
    _DEFAULT_PLANAR_Z_VARIANCE_THRESHOLD,
    _PLANAR_TOP_LAYER_TOLERANCE_ANGSTROM,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ..site_coords import (
    _deduplicate_points,
    _height_along_slab_normal,
    _minimum_image_cartesian_delta,
    _pbc_merge_pair_set,
    _periodic_image_offsets,
    _project_to_slab_plane,
    _slab_outward_normal,
    _slab_vacuum_face_sign,
    _union_find_cluster,
    _wrap_cartesian,
    framework_radii_from_symbols,
    median_nn_or_fallback,
    mic_support_positions,
    top_layer_mask_by_normal,
)
from ..site_np import (
    _convex_hull_surface_mask,
    _fallback_cluster_normals,
    _surface_atom_normals,
    _try_convex_hull,
)
from .base import slice_candidate_arrays

_EMPTY_ATOM_INDICES: tuple[int, ...] = ()

logger = logging.getLogger(__name__)


@dataclass
class PlanarWidenScratch:
    """Topology Qhull objects and derived window retained for auto-widen reuse."""

    planar_skip_voronoi: bool = False
    primary_delaunay: Delaunay | None = None
    exp_xy: np.ndarray | None = None
    exp_origin: list[int] | None = None
    exp_tri: Delaunay | None = None
    resolved_probe_radius: float | None = None
    resolved_max_distance: float | None = None
    np_hull: ConvexHull | None = None


def _slice_optional_enrichment(
    arr: np.ndarray | None,
    mask_or_idx: np.ndarray | slice,
    *,
    n_expected: int,
) -> np.ndarray | None:
    """Slice an optional enrichment array by a boolean mask, index list, or slice."""
    if arr is None:
        return None
    values = np.asarray(arr)
    if len(values) != n_expected:
        raise ValueError(f"enrichment length {len(values)} != expected {n_expected}")
    return values[mask_or_idx]


def merge_dedup_site_arrays(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    source_hints: list[str],
    new_vertices: np.ndarray,
    new_dists: np.ndarray,
    new_sources: list[str],
    *,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    atom_indices: Sequence[tuple[int, ...]] | None = None,
    new_atom_indices: Sequence[tuple[int, ...]] | None = None,
    normals: np.ndarray | None = None,
    clearances: np.ndarray | None = None,
    new_normals: np.ndarray | None = None,
    new_clearances: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[tuple[int, ...]],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Append *new_* sites without collapsing already-unique existing sites.

    The existing unique set is frozen: new points are first deduplicated among
    themselves, then dropped when within ``_VORONOI_DEDUP_TOLERANCE`` of any
    existing point (PBC-aware). A new midpoint near two old sites therefore
    cannot merge those old representatives into one.

    Optional *normals* / *clearances* (and matching ``new_*`` arrays) are
    preserved for kept sites. A channel that is missing or length-mismatched
    on either side is dropped (returned as ``None``).
    """
    n_old = len(vertices)
    n_new = len(new_vertices)
    old_atoms = (
        list(atom_indices)
        if atom_indices is not None
        else [_EMPTY_ATOM_INDICES for _ in range(n_old)]
    )
    new_atoms = (
        list(new_atom_indices)
        if new_atom_indices is not None
        else [_EMPTY_ATOM_INDICES for _ in range(n_new)]
    )

    def _combine_channel(
        old: np.ndarray | None,
        new: np.ndarray | None,
        *,
        n_old_expected: int,
        n_new_expected: int,
        new_mask: np.ndarray | None,
        stack: bool,
    ) -> np.ndarray | None:
        """Preserve enrichment when channels align; drop on length/presence mismatch."""
        if old is None and new is None:
            return None
        if n_old_expected == 0:
            if new is None or len(np.asarray(new)) != n_new_expected:
                return None
            return _slice_optional_enrichment(
                new,
                new_mask if new_mask is not None else slice(None),
                n_expected=n_new_expected,
            )
        if n_new_expected == 0 or new_mask is None or not np.any(new_mask):
            if old is None or len(np.asarray(old)) != n_old_expected:
                return None
            return np.asarray(old)
        if old is None or new is None:
            return None
        if (
            len(np.asarray(old)) != n_old_expected
            or len(np.asarray(new)) != n_new_expected
        ):
            return None
        new_kept = np.asarray(new)[new_mask]
        if stack:
            return np.vstack([np.asarray(old), new_kept])
        return np.concatenate([np.asarray(old), new_kept])

    def _old_enrichment() -> tuple[np.ndarray | None, np.ndarray | None]:
        return (
            _combine_channel(
                normals,
                None,
                n_old_expected=n_old,
                n_new_expected=0,
                new_mask=None,
                stack=True,
            ),
            _combine_channel(
                clearances,
                None,
                n_old_expected=n_old,
                n_new_expected=0,
                new_mask=None,
                stack=False,
            ),
        )

    if n_new == 0:
        out_n, out_c = _old_enrichment()
        return vertices, nn_dists, source_hints, old_atoms, out_n, out_c

    pbc_arr = np.asarray(pbc, dtype=bool)
    if n_old == 0:
        keep_new = _deduplicate_points(
            new_vertices, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc_arr
        )
        kept = np.nonzero(keep_new)[0]
        out_n = _combine_channel(
            None,
            new_normals,
            n_old_expected=0,
            n_new_expected=n_new,
            new_mask=keep_new,
            stack=True,
        )
        out_c = _combine_channel(
            None,
            new_clearances,
            n_old_expected=0,
            n_new_expected=n_new,
            new_mask=keep_new,
            stack=False,
        )
        return (
            new_vertices[keep_new],
            new_dists[keep_new],
            [new_sources[i] for i in kept],
            [new_atoms[i] for i in kept],
            out_n,
            out_c,
        )

    keep_new = _deduplicate_points(
        new_vertices, _VORONOI_DEDUP_TOLERANCE, cell=cell, pbc=pbc_arr
    )
    cand_verts = new_vertices[keep_new]
    cand_dists = new_dists[keep_new]
    kept_new_idx = np.nonzero(keep_new)[0]
    cand_sources = [new_sources[i] for i in kept_new_idx]
    cand_atoms = [new_atoms[i] for i in kept_new_idx]
    if len(cand_verts) == 0:
        out_n, out_c = _old_enrichment()
        return vertices, nn_dists, source_hints, old_atoms, out_n, out_c

    cell_arr = np.asarray(cell, dtype=float)
    image_offsets = None
    if np.any(pbc_arr):
        image_offsets = _periodic_image_offsets(
            cell_arr, pbc_arr, _VORONOI_DEDUP_TOLERANCE
        )
    # Pair set across old+new; drop a candidate if it merges with any old site.
    combined = np.vstack([vertices, cand_verts])
    merge_set = _pbc_merge_pair_set(
        combined, _VORONOI_DEDUP_TOLERANCE, image_offsets=image_offsets
    )
    collide = np.zeros(len(cand_verts), dtype=bool)
    for a, b in merge_set:
        if a < n_old <= b:
            collide[b - n_old] = True
        elif b < n_old <= a:
            collide[a - n_old] = True
    accept = ~collide
    if not np.any(accept):
        out_n, out_c = _old_enrichment()
        return vertices, nn_dists, source_hints, old_atoms, out_n, out_c

    accepted_idx = np.nonzero(accept)[0]
    keep_and_accept = np.zeros(n_new, dtype=bool)
    keep_and_accept[kept_new_idx[accept]] = True
    out_n = _combine_channel(
        normals,
        new_normals,
        n_old_expected=n_old,
        n_new_expected=n_new,
        new_mask=keep_and_accept,
        stack=True,
    )
    out_c = _combine_channel(
        clearances,
        new_clearances,
        n_old_expected=n_old,
        n_new_expected=n_new,
        new_mask=keep_and_accept,
        stack=False,
    )
    return (
        np.vstack([vertices, cand_verts[accept]]),
        np.concatenate([nn_dists, cand_dists[accept]]),
        source_hints + [cand_sources[i] for i in accepted_idx],
        old_atoms + [cand_atoms[i] for i in accepted_idx],
        out_n,
        out_c,
    )


def remap_voronoi_atom_indices(
    local_atoms: list[tuple[int, ...]],
    *,
    voronoi_n: int,
    full_n: int,
    slab_top_atom_indices: np.ndarray | None,
) -> list[tuple[int, ...]]:
    """Map sliced Voronoi support indices onto the full structure."""
    if voronoi_n == full_n:
        return list(local_atoms)
    if slab_top_atom_indices is None:
        raise ValueError(
            "slab_top_atom_indices is required when Voronoi points "
            "are a subset of the structure"
        )
    remap = np.asarray(slab_top_atom_indices, dtype=int)
    return [tuple(int(remap[j]) for j in atoms) for atoms in local_atoms]


def unit_lift_from_centroid(
    anchor: np.ndarray,
    mic_points: np.ndarray,
) -> np.ndarray | None:
    """Return the unit lift from the support centroid, or ``None`` if degenerate."""
    if len(mic_points) == 0:
        return None
    lift = np.asarray(anchor, dtype=float) - np.mean(
        np.asarray(mic_points, dtype=float), axis=0
    )
    nrm = float(np.linalg.norm(lift))
    if nrm < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return None
    return lift / nrm


def candidate_enrichment_frames(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    atom_indices: list[tuple[int, ...]],
    *,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    material_type: str,
    accessibility_tree: KDTree | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(normals, clearances)`` aligned with *vertices*.

    Clearances copy accessibility-gated centre-to-centre ``nn_dists``. Normals
    prefer support-centroid lift when ``atom_indices`` are nonempty; otherwise
    slabs use the cell slab normal and other materials use the direction from
    the nearest framework atom.
    """
    verts = np.asarray(vertices, dtype=float).reshape(-1, 3)
    dists = np.asarray(nn_dists, dtype=float).reshape(-1)
    n = len(verts)
    clearances = dists.copy()
    if n == 0:
        return np.empty((0, 3), dtype=float), clearances

    cell_arr = np.asarray(cell, dtype=float)
    if material_type == "slab":
        slab_n = _slab_outward_normal(np.asarray(positions, dtype=float), cell_arr)
        return np.tile(slab_n.reshape(1, 3), (n, 1)), clearances

    pbc_arr = np.asarray(pbc, dtype=bool)
    pos = np.asarray(positions, dtype=float)
    use_mic = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
    com = np.mean(pos, axis=0)
    gate = accessibility_tree if accessibility_tree is not None else KDTree(pos)

    normals = np.zeros((n, 3), dtype=float)
    fallback_idx: list[int] = []
    for i, vert in enumerate(verts):
        support = (
            tuple(int(j) for j in atom_indices[i]) if i < len(atom_indices) else ()
        )
        if support:
            pts = mic_support_positions(vert, pos, support, cell=cell_arr, pbc=pbc_arr)
            if len(pts) == 0:
                fallback_idx.append(i)
                continue
            lift_hat = unit_lift_from_centroid(vert, pts)
            if lift_hat is not None:
                normals[i] = lift_hat
                continue
            # Anchor already lies on the support plane (no probe lift).
            centroid = np.mean(pts, axis=0)
            outward = centroid - com
            on = float(np.linalg.norm(outward))
            if on >= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                normals[i] = outward / on
                continue
        fallback_idx.append(i)

    if fallback_idx:
        fb_verts = np.asarray(
            verts[np.asarray(fallback_idx, dtype=int)], dtype=np.float64
        ).reshape(-1, 3)
        _, nn_idx = gate.query(fb_verts, k=1)
        nn_idx_arr = np.asarray(nn_idx, dtype=int).ravel()
        for local, i in enumerate(fallback_idx):
            nearest = pos[int(nn_idx_arr[local]) % len(pos)]
            delta = verts[i] - nearest
            if use_mic:
                delta = _minimum_image_cartesian_delta(delta, cell_arr, pbc_arr)
            nrm = float(np.linalg.norm(delta))
            if nrm >= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                normals[i] = delta / nrm
            else:
                normals[i] = np.array([0.0, 0.0, 1.0], dtype=float)
    return normals, clearances


def top_layer_is_planar_from_arrays(
    positions: np.ndarray,
    cell: np.ndarray,
    top_layer_tolerance: float = _PLANAR_TOP_LAYER_TOLERANCE_ANGSTROM,
    z_variance_threshold: float = _DEFAULT_PLANAR_Z_VARIANCE_THRESHOLD,
    *,
    top_mask: np.ndarray | None = None,
) -> bool:
    """Check whether the topmost atomic layer of *positions* is approximately flat.

    The fit is done in an orientation-aware slab coordinate system rather than
    assuming the slab normal is Cartesian z. *top_mask* (from
    :func:`top_layer_mask_by_normal`) may be supplied when the caller already
    computed it, avoiding a redundant height scan.
    """
    positions = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    if top_mask is None:
        top_mask = top_layer_mask_by_normal(positions, cell, float(top_layer_tolerance))
    top_indices = np.nonzero(top_mask)[0]
    if len(top_indices) == 0:
        return False
    top_pos = positions[top_indices]
    h = _height_along_slab_normal(top_pos, cell)
    if len(top_indices) < 3:
        return float(np.var(h)) < z_variance_threshold
    xy = _project_to_slab_plane(top_pos, cell)
    A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    coeffs, _residuals, rank, _ = np.linalg.lstsq(A, h, rcond=None)
    if rank < 3:
        return float(np.var(h)) < z_variance_threshold
    h_pred = A @ coeffs
    return float(np.var(h - h_pred)) < z_variance_threshold


def bounding_box_cell(
    positions: np.ndarray,
    pad: float = _BOUNDING_BOX_CELL_PAD_ANGSTROM,
) -> np.ndarray:
    """Orthorhombic cell spanning atomic positions plus padding."""
    lo = positions.min(axis=0)
    hi = positions.max(axis=0)
    span = np.maximum(hi - lo + pad, pad)
    return np.diag(span)


def deduplicate_projected_candidates(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    source_hints: list[str],
    atom_indices: list[tuple[int, ...]],
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    normals: np.ndarray | None = None,
    clearances: np.ndarray | None = None,
    tolerance: float = _VORONOI_DEDUP_TOLERANCE,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[tuple[int, ...]],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Wrap periodic projected anchors and deduplicate coincident same-hemisphere rows."""
    verts = np.asarray(vertices, dtype=float)
    n = len(verts)
    if n == 0:
        return verts, nn_dists, source_hints, atom_indices, normals, clearances
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    periodic = bool(np.any(pbc_arr) and cell_has_volume(cell_arr))
    if periodic:
        verts = _wrap_cartesian(verts, cell_arr, pbc_arr)
    if n == 1:
        return verts, nn_dists, source_hints, atom_indices, normals, clearances
    offsets = (
        _periodic_image_offsets(cell_arr, pbc_arr, float(tolerance))
        if periodic
        else None
    )
    raw_pairs = _pbc_merge_pair_set(verts, float(tolerance), image_offsets=offsets)
    normals_arr = (
        None if normals is None else np.asarray(normals, dtype=float).reshape(n, 3)
    )
    merge_pairs: list[tuple[int, int]] = []
    for a, b in raw_pairs:
        if bool(atom_indices[a]) != bool(atom_indices[b]):
            continue
        if (
            normals_arr is not None
            and float(np.dot(normals_arr[a], normals_arr[b])) < 0.0
        ):
            continue
        merge_pairs.append((a, b))
    if not merge_pairs:
        return verts, nn_dists, source_hints, atom_indices, normals, clearances
    components = _union_find_cluster(n, merge_pairs)
    keep = np.zeros(n, dtype=bool)
    for comp in components:
        keep[min(comp)] = True
    return slice_candidate_arrays(
        verts,
        nn_dists,
        source_hints,
        atom_indices,
        keep,
        normals=normals,
        clearances=clearances,
    )


def apply_slab_height_mask(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    source_hints: list[str],
    atom_indices: list[tuple[int, ...]],
    *,
    positions: np.ndarray,
    cell: np.ndarray,
    top_layer_tolerance: float,
    normals: np.ndarray | None = None,
    clearances: np.ndarray | None = None,
    exposed_atom_indices: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[tuple[int, ...]],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Drop candidates inward of the vacuum-richer face height band."""
    if len(vertices) == 0:
        return vertices, nn_dists, source_hints, atom_indices, normals, clearances
    face_sign = _slab_vacuum_face_sign(positions, cell)
    hout = _height_along_slab_normal(positions, cell) * face_sign
    h_surface = float(np.max(hout))
    nn_margin = (
        float(np.median(nn_dists)) if len(nn_dists) > 0 else float(top_layer_tolerance)
    )
    h_floor = h_surface - max(float(top_layer_tolerance), nn_margin)
    if exposed_atom_indices is not None and len(exposed_atom_indices) > 0:
        h_floor = min(
            h_floor,
            float(np.min(hout[np.asarray(exposed_atom_indices, dtype=int)])) - 1e-6,
        )
    keep_mask = _height_along_slab_normal(vertices, cell) * face_sign >= h_floor
    return slice_candidate_arrays(
        vertices,
        nn_dists,
        source_hints,
        atom_indices,
        keep_mask,
        normals=normals,
        clearances=clearances,
    )


def inject_atop_sites(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    source_hints: list[str],
    *,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    material_type: str,
    has_topology_atop: bool,
    probe_radius: float,
    max_site_distance: float,
    local_tree: KDTree | None = None,
    accessibility_tree: KDTree | None = None,
    median_nn: float | None = None,
    slab_top_atom_indices: np.ndarray | None = None,
    atom_indices: list[tuple[int, ...]] | None = None,
    normals: np.ndarray | None = None,
    clearances: np.ndarray | None = None,
    hull: ConvexHull | None = None,
    symbols: Sequence[str] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[tuple[int, ...]],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Inject atop when topology did not already produce any.

    Uses the same height as the topology generator when *median_nn* is supplied.
    Prefer *accessibility_tree* for distance gating; fall back to *local_tree*
    or a fresh ``KDTree(positions)``. When *normals* / *clearances* are
    supplied, frames for injected atops are appended so enrichment stays
    aligned with the merged catalog.
    """
    atoms = (
        list(atom_indices)
        if atom_indices is not None
        else [_EMPTY_ATOM_INDICES for _ in range(len(vertices))]
    )
    if material_type in ("slab", "nanoparticle") and has_topology_atop:
        return vertices, nn_dists, source_hints, atoms, normals, clearances
    if material_type not in ("slab", "nanoparticle", "porous"):
        return vertices, nn_dists, source_hints, atoms, normals, clearances

    if median_nn is None:
        ref = (
            positions[slab_top_atom_indices]
            if material_type == "slab" and slab_top_atom_indices is not None
            else positions
        )
        median_nn = median_nn_or_fallback(
            nn_dists if material_type == "slab" else np.empty(0, dtype=float),
            reference_positions=ref,
            cell=cell,
            pbc=pbc,
        )
    atop_height = _ATOP_INJECTION_HEIGHT_FACTOR * median_nn

    if material_type == "slab":
        if slab_top_atom_indices is None:
            return vertices, nn_dists, source_hints, atoms, normals, clearances
        top_atom_indices = np.asarray(slab_top_atom_indices, dtype=int)
        atom_normals = None
    elif material_type == "nanoparticle":
        if hull is None:
            hull = _try_convex_hull(positions)
        if hull is None:
            top_atom_indices = np.arange(len(positions), dtype=int)
            atom_normals = _fallback_cluster_normals(positions)
        else:
            top_atom_indices = np.nonzero(
                _convex_hull_surface_mask(positions, hull=hull)
            )[0].astype(int)
            if len(top_atom_indices) == 0:
                return vertices, nn_dists, source_hints, atoms, normals, clearances
            atom_normals = _surface_atom_normals(positions, top_atom_indices, hull)
    else:
        # Porous: inject for atoms with no wall site within ~1 bond.
        atom_normals = None
        atop_covered = {int(s[0]) for s in atoms if len(s) == 1}
        wall_arr: np.ndarray = np.asarray(
            [vertices[i] for i, support in enumerate(atoms) if support],
            dtype=float,
        ).reshape(-1, 3)
        min_cov_r = float(_SURFACE_COVALENT_RADIUS_FALLBACK)
        if (
            symbols is not None
            and len(symbols) == len(positions)
            and len(positions) > 0
        ):
            min_cov_r = float(np.min(framework_radii_from_symbols(list(symbols))))
        cover_radius = max(
            CONTACT_COVALENT_SCALE_DEFAULT * min_cov_r,
            0.55 * float(median_nn),
        )
        candidate_ids = np.asarray(
            [ai for ai in range(len(positions)) if ai not in atop_covered],
            dtype=int,
        )
        if len(wall_arr) == 0 or len(candidate_ids) == 0:
            uncovered = [int(ai) for ai in candidate_ids]
        else:
            if bool(np.any(pbc) and cell_has_volume(cell)):
                # Periodic images stand in for the per-pair minimum-image delta.
                wall_arr = np.vstack(
                    [
                        wall_arr + off
                        for off in _periodic_image_offsets(cell, pbc, cover_radius)
                    ]
                )
            near_dist, _ = KDTree(wall_arr).query(
                np.asarray(positions, dtype=np.float64)[candidate_ids], k=1
            )
            uncovered = [
                int(ai)
                for ai, d in zip(candidate_ids, near_dist, strict=True)
                if float(d) > cover_radius
            ]
        top_atom_indices = np.asarray(uncovered, dtype=int)
        if len(top_atom_indices) == 0:
            return vertices, nn_dists, source_hints, atoms, normals, clearances

    candidate_verts: list[np.ndarray] = []
    candidate_probes: list[np.ndarray] = []
    candidate_atom_ids: list[int] = []
    candidate_normal_list: list[np.ndarray] = []
    gate_tree = accessibility_tree if accessibility_tree is not None else local_tree
    if gate_tree is None:
        gate_tree = KDTree(positions)
    slab_n_hat = (
        _slab_outward_normal(positions, cell) if material_type == "slab" else None
    )
    for li, ai in enumerate(top_atom_indices):
        atom_pos = positions[int(ai)]
        if material_type == "slab":
            assert slab_n_hat is not None
            n_hat = slab_n_hat
            probe = atom_pos + float(atop_height) * n_hat
            if np.any(pbc):
                probe = _wrap_cartesian(probe.reshape(1, 3), cell, pbc)[0]
            anchor = atom_pos
            if np.any(pbc):
                anchor = _wrap_cartesian(atom_pos.reshape(1, 3), cell, pbc)[0]
        elif material_type == "nanoparticle":
            assert atom_normals is not None
            n_hat = atom_normals[li]
            if float(np.linalg.norm(n_hat)) < _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                continue
            probe = atom_pos + atop_height * n_hat
            anchor = atom_pos
        else:
            k_nn = min(5, len(np.asarray(gate_tree.data)))
            _, nbr_idx = gate_tree.query(
                np.asarray(atom_pos, dtype=np.float64).reshape(1, 3), k=k_nn
            )
            nbrs = np.unique(np.asarray(nbr_idx, dtype=int).ravel() % len(positions))
            nbrs = nbrs[nbrs != int(ai)]
            if len(nbrs) == 0:
                continue
            nbr_pos = mic_support_positions(
                atom_pos, positions, nbrs, cell=cell, pbc=pbc
            )
            lift = unit_lift_from_centroid(atom_pos, nbr_pos)
            if lift is None and len(nbr_pos) >= 2:
                rel = nbr_pos - atom_pos
                _, eigvecs = np.linalg.eigh(rel.T @ rel)
                axis = np.asarray(eigvecs[:, 0], dtype=float)
                step_pts = np.asarray(
                    [atom_pos + 0.25 * axis, atom_pos - 0.25 * axis],
                    dtype=np.float64,
                ).reshape(2, 3)
                step_d, _ = gate_tree.query(step_pts, k=1)
                d_arr = np.asarray(step_d, dtype=float).ravel()
                lift = axis if d_arr[0] >= d_arr[1] else -axis
            if lift is None:
                continue
            n_hat = lift
            probe = atom_pos + atop_height * n_hat
            anchor = atom_pos
            if np.any(pbc):
                probe = _wrap_cartesian(probe.reshape(1, 3), cell, pbc)[0]
                anchor = _wrap_cartesian(anchor.reshape(1, 3), cell, pbc)[0]
        candidate_verts.append(anchor)
        candidate_probes.append(probe)
        candidate_atom_ids.append(int(ai))
        candidate_normal_list.append(np.asarray(n_hat, dtype=float))

    if not candidate_verts:
        return vertices, nn_dists, source_hints, atoms, normals, clearances

    candidate_arr = np.asarray(candidate_verts, dtype=float)
    probe_arr = np.asarray(candidate_probes, dtype=np.float64).reshape(-1, 3)
    d_nn_all = np.asarray(gate_tree.query(probe_arr, k=1)[0], dtype=float).ravel()
    keep_acc = (d_nn_all >= float(probe_radius)) & (
        d_nn_all <= float(max_site_distance)
    )
    if not np.any(keep_acc):
        return vertices, nn_dists, source_hints, atoms, normals, clearances

    candidate_arr = candidate_arr[keep_acc]
    candidate_dist_arr = d_nn_all[keep_acc]
    kept_atom_ids = [candidate_atom_ids[i] for i in np.nonzero(keep_acc)[0]]
    candidate_sources = ["atop_injected"] * len(candidate_arr)
    candidate_atoms = [(ai,) for ai in kept_atom_ids]
    candidate_normals = np.asarray(
        [candidate_normal_list[i] for i in np.nonzero(keep_acc)[0]], dtype=float
    )
    candidate_clearances = candidate_dist_arr.copy()

    if normals is None or clearances is None or len(normals) != len(vertices):
        normals, clearances = candidate_enrichment_frames(
            vertices,
            nn_dists,
            atoms,
            positions=positions,
            cell=cell,
            pbc=pbc,
            material_type=material_type,
            accessibility_tree=accessibility_tree,
        )

    n_existing = len(vertices)
    vertices, nn_dists, source_hints, atoms, normals, clearances = (
        merge_dedup_site_arrays(
            vertices,
            nn_dists,
            source_hints,
            candidate_arr,
            candidate_dist_arr,
            candidate_sources,
            cell=cell,
            pbc=pbc,
            atom_indices=atoms,
            new_atom_indices=candidate_atoms,
            normals=normals,
            clearances=clearances,
            new_normals=candidate_normals,
            new_clearances=candidate_clearances,
        )
    )
    n_injected = len(vertices) - n_existing
    logger.debug(
        "Injected %d atop candidate sites (%d total sites)",
        max(n_injected, 0),
        len(vertices),
    )

    return vertices, nn_dists, source_hints, atoms, normals, clearances


def slab_candidate_postprocess(
    vertices: np.ndarray,
    nn_dists: np.ndarray,
    source_hints: list[str],
    atom_indices: list[tuple[int, ...]],
    *,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    top_layer_tolerance: float,
    accessibility_tree: KDTree,
    probe_radius: float,
    max_site_distance: float,
    slab_top_atom_indices: np.ndarray | None,
    has_topology_atop: bool,
    median_nn: float | None = None,
    normals: np.ndarray | None = None,
    clearances: np.ndarray | None = None,
    exposed_atom_indices: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[tuple[int, ...]],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Shared slab height mask + atop injection used by topology and Voronoi."""
    (
        vertices,
        nn_dists,
        source_hints,
        atom_indices,
        normals,
        clearances,
    ) = apply_slab_height_mask(
        vertices,
        nn_dists,
        source_hints,
        atom_indices,
        positions=positions,
        cell=cell,
        top_layer_tolerance=float(top_layer_tolerance),
        normals=normals,
        clearances=clearances,
        exposed_atom_indices=exposed_atom_indices,
    )
    return inject_atop_sites(
        vertices,
        nn_dists,
        source_hints,
        positions=positions,
        cell=cell,
        pbc=pbc,
        material_type="slab",
        accessibility_tree=accessibility_tree,
        median_nn=median_nn,
        slab_top_atom_indices=slab_top_atom_indices,
        has_topology_atop=has_topology_atop,
        probe_radius=float(probe_radius),
        max_site_distance=float(max_site_distance),
        atom_indices=atom_indices,
        normals=normals,
        clearances=clearances,
    )


def slab_top_voronoi_inputs(
    positions: np.ndarray,
    cell: np.ndarray,
    top_layer_tolerance: float,
    *,
    pbc: np.ndarray | Sequence[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(top_mask, top_atom_indices, voronoi_positions)`` for a slab.

    Periodic slabs expand in-plane images before 3D Voronoi, so a non-empty top
    layer suffices; non-periodic fallbacks require at least four points.
    """
    top_mask = top_layer_mask_by_normal(positions, cell, float(top_layer_tolerance))
    top_atom_indices = np.nonzero(top_mask)[0]
    top_only = positions[top_mask]
    has_inplane_pbc = (
        pbc is not None and (bool(pbc[0]) or bool(pbc[1])) and cell_has_volume(cell)
    )
    min_top = 1 if has_inplane_pbc else 4
    voronoi_positions = top_only if len(top_only) >= min_top else positions
    return top_mask, top_atom_indices, voronoi_positions
