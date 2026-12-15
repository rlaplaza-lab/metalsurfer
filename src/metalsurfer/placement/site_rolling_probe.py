"""Rolling-probe (Connolly / SAS) wall-near adsorption-site candidates.

A probe sphere of soft radius equal to the accessibility target clearance sits
tangent to one, two, or three framework spheres. Those contacts are exactly
atop / bridge / hollow sites — the same geometry topology approximates on a
planar top layer, but without a lattice or Cartesian shell spray.

Geometric supports from the contact order are retained (not re-expanded), so
bridge / hollow typing and catalog density stay comparable to
``adaptive_grid``. This is wall-near sampling on every accessible face —
external surfaces, nanoparticle facets, and internal pore walls — not
free-volume / pore-centre enumeration (Voronoi).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

from .._utils import cell_has_volume
from ._constants import (
    _ADAPTIVE_GRID_DEFAULT_SPACING,
    _ADAPTIVE_GRID_EXPOSURE_N_STEPS,
    _ROLLING_PROBE_ATOP_SAMPLES,
    _ROLLING_PROBE_BRIDGE_SAMPLES,
    _ROLLING_PROBE_BURY_CN,
    _ROLLING_PROBE_CLASH_TOL,
    _ROLLING_PROBE_MIN_CLEARANCE_FLOOR_ANG,
    _ROLLING_PROBE_NEIGHBOR_K,
    _ROLLING_PROBE_POROUS_EXPOSURE_N_STEPS,
    _ROLLING_SLAB_NORMAL_DOT_MIN,
    _ROTATION_ALIGN_AXIS_SWITCH_DOT,
    _VECTOR_NORM_EPS,
)
from ._parallel import DEFAULT_N_JOBS, parallel_map
from .site_adaptive_grid import (
    _batch_clearances,
    _candidate_geometry_score,
    _exposure_mask,
    _image_shift_for_index,
    _local_surface_normal,
    _support_positions_for_candidate,
    _wall_near_framework_setup,
)
from .site_coords import (
    _is_3d_pbc,
    _periodic_axis_count,
    _wrap_cartesian,
    project_anchor_to_support_plane,
)
from .site_wall_near_common import (
    AdaptiveGridResult,
    AdaptiveGridSpacing,
    CandidateSite,
    SidePolicy,
    _best_per_support_key,
    _merge_by_radius,
    _side_policy_mask,
    candidates_to_arrays,
    shell_target_clearance,
    should_keep_opposing_normals,
)

_SOURCE_HINT = "rolling_probe"


@dataclass(frozen=True)
class _Contact:
    """Clash-free rolling-probe contact with geometric support images."""

    position: np.ndarray
    support_images: tuple[int, ...]


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Return unit vectors approximately uniform on the sphere (Fibonacci lattice)."""
    n = max(1, int(n))
    if n == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=float)
    i = np.arange(n, dtype=float)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * i
    return np.column_stack([r * np.cos(theta), y, r * np.sin(theta)])


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors spanning the plane perpendicular to *axis*."""
    a = np.asarray(axis, dtype=float)
    nrm = float(np.linalg.norm(a))
    if nrm < _VECTOR_NORM_EPS:
        return (
            np.array([1.0, 0.0, 0.0], dtype=float),
            np.array([0.0, 1.0, 0.0], dtype=float),
        )
    a = a / nrm
    ref = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(a, ref))) > _ROTATION_ALIGN_AXIS_SWITCH_DOT:
        ref = np.array([1.0, 0.0, 0.0], dtype=float)
    u = np.cross(a, ref)
    u /= float(np.linalg.norm(u))
    v = np.cross(a, u)
    return u, v


def _three_sphere_intersections(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
    c3: np.ndarray,
    r3: float,
) -> list[np.ndarray]:
    """Return 0–2 points at distance *ri* from centre *ci* (Apollonius)."""
    p1 = np.asarray(c1, dtype=float)
    p2 = np.asarray(c2, dtype=float)
    p3 = np.asarray(c3, dtype=float)
    d12 = p2 - p1
    d = float(np.linalg.norm(d12))
    if d < _VECTOR_NORM_EPS:
        return []
    if d > r1 + r2 + 1e-9 or d < abs(r1 - r2) - 1e-9:
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = r1 * r1 - a * a
    if h2 < -1e-10:
        return []
    h = float(np.sqrt(max(0.0, h2)))
    ex = d12 / d
    mid = p1 + a * ex
    d13 = p3 - p1
    ey_raw = d13 - float(np.dot(d13, ex)) * ex
    ey_nrm = float(np.linalg.norm(ey_raw))
    if ey_nrm < _VECTOR_NORM_EPS:
        dist3 = float(np.linalg.norm(mid - p3))
        if abs(dist3 - r3) <= 1e-6 and h <= 1e-8:
            return [mid.copy()]
        return []
    ey = ey_raw / ey_nrm
    ez = np.cross(ex, ey)
    x3 = float(np.dot(d13, ex))
    y3 = float(np.dot(d13, ey))
    denom = 2.0 * h * y3 if abs(y3) > _VECTOR_NORM_EPS or h > _VECTOR_NORM_EPS else 0.0
    if abs(denom) < _VECTOR_NORM_EPS:
        lhs = (a - x3) ** 2 + h * h
        if abs(lhs - r3 * r3) > 1e-6:
            return []
        if h < _VECTOR_NORM_EPS:
            return [mid.copy()]
        return [mid + h * ez, mid - h * ez]
    cos_t = ((a - x3) ** 2 + h * h + y3 * y3 - r3 * r3) / denom
    if abs(cos_t) > 1.0 + 1e-8:
        return []
    cos_t = float(np.clip(cos_t, -1.0, 1.0))
    sin_t = float(np.sqrt(max(0.0, 1.0 - cos_t * cos_t)))
    y = h * cos_t
    out = [mid + y * ey + (h * sin_t) * ez]
    if sin_t > 1e-8:
        out.append(mid + y * ey - (h * sin_t) * ez)
    return out


def _two_sphere_circle_samples(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
    n_samples: int,
) -> np.ndarray:
    """Sample the circle of centres tangent to two expanded spheres."""
    p1 = np.asarray(c1, dtype=float)
    p2 = np.asarray(c2, dtype=float)
    d12 = p2 - p1
    d = float(np.linalg.norm(d12))
    if d < _VECTOR_NORM_EPS:
        return np.empty((0, 3), dtype=float)
    if d > r1 + r2 + 1e-9 or d < abs(r1 - r2) - 1e-9:
        return np.empty((0, 3), dtype=float)
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = r1 * r1 - a * a
    if h2 < -1e-10:
        return np.empty((0, 3), dtype=float)
    h = float(np.sqrt(max(0.0, h2)))
    mid = p1 + a * (d12 / d)
    if h < _VECTOR_NORM_EPS:
        return mid.reshape(1, 3)
    u, v = _orthonormal_basis(d12)
    n = max(1, int(n_samples))
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return mid + h * (
        np.cos(angles)[:, None] * u[None, :] + np.sin(angles)[:, None] * v[None, :]
    )


def _fibonacci_covering_chord_scale(dirs: np.ndarray) -> float:
    """Conservative upper bound on unit-sphere chord distance to nearest *dirs* ray."""
    if len(dirs) <= 1:
        return 2.0
    dots = dirs @ dirs.T
    np.fill_diagonal(dots, -2.0)
    min_nn_cos = float(np.min(np.max(dots, axis=1)))
    # Any point on S^2 lies within the nearest-neighbour spacing of a quasi-uniform
    # Fibonacci lattice; use full NN chord (not half-chord) as a safe bound.
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - min_nn_cos))))


def _clash_free(
    points: np.ndarray,
    tree: KDTree,
    framework_radii: np.ndarray,
    n_atoms: int,
    skin: float,
    *,
    ignore_image_indices: Sequence[int] | None = None,
    per_point_ignore: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Return True where no non-support atom is closer than ``R_k + skin``."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.ones(0, dtype=bool)
    k = min(max(4, _ROLLING_PROBE_NEIGHBOR_K), len(np.asarray(tree.data)))
    dists_raw, idxs_raw = tree.query(pts, k=k)
    dists = np.asarray(dists_raw, dtype=float).reshape(len(pts), -1)
    idxs = np.asarray(idxs_raw, dtype=int).reshape(len(pts), -1)
    atom_idx = idxs % n_atoms
    thresholds = (
        framework_radii[atom_idx] + float(skin) - float(_ROLLING_PROBE_CLASH_TOL)
    )
    clashing = dists < thresholds
    if ignore_image_indices:
        ignore = np.asarray(list(ignore_image_indices), dtype=int)
        clashing = clashing & ~np.isin(idxs, ignore)
    if per_point_ignore is not None:
        max_ign = max((len(ig) for ig in per_point_ignore), default=0)
        if max_ign > 0:
            ign_mat = np.full((len(pts), max_ign), -1, dtype=int)
            for row_i, row_ig in enumerate(per_point_ignore):
                for col_j, val in enumerate(row_ig):
                    ign_mat[row_i, col_j] = int(val)
            clashing &= ~np.any(idxs[:, :, None] == ign_mat[:, None, :], axis=2)
    return ~np.any(clashing, axis=1)


def _atom_contacts(
    atom_i: int,
    *,
    positions: np.ndarray,
    framework_radii: np.ndarray,
    tree: KDTree,
    skin: float,
    atop_dirs: np.ndarray,
    covering_chord_scale: float = 2.0,
) -> list[_Contact]:
    """Collect clash-free contacts seeded from framework atom *atom_i*."""
    n_atoms = len(positions)
    tree_data = np.asarray(tree.data, dtype=float)
    pos_i = np.asarray(positions[atom_i], dtype=float)
    r_i = float(framework_radii[atom_i]) + float(skin)
    max_r = float(np.max(framework_radii)) if len(framework_radii) else 0.0
    ball_radius = float(framework_radii[atom_i]) + max_r + 2.0 * float(skin) + 1e-6
    ball_hits = tree.query_ball_point(pos_i, r=ball_radius)

    self_imgs: set[int] = set()
    nbrs_raw: list[tuple[float, int, int, np.ndarray]] = []
    for img in ball_hits:
        img_n = int(img)
        base = img_n % n_atoms
        img_pos = np.asarray(tree_data[img_n], dtype=float)
        d = float(np.linalg.norm(img_pos - pos_i))
        if base == atom_i and d < 1e-6:
            self_imgs.add(img_n)
            continue
        cutoff = float(framework_radii[atom_i] + framework_radii[base] + 2.0 * skin)
        if d <= cutoff + 1e-6:
            nbrs_raw.append((d, img_n, base, img_pos.copy()))
    nbrs_raw.sort(key=lambda item: (item[0], item[2], item[1]))
    self_img = min(self_imgs) if self_imgs else atom_i
    self_ignore = tuple(sorted(self_imgs)) if self_imgs else (self_img,)
    nbrs = [(img_n, base_n, img_pos) for _d, img_n, base_n, img_pos in nbrs_raw]

    cand_chunks: list[np.ndarray] = []
    cand_supports: list[tuple[int, ...]] = []
    cand_ignores: list[tuple[int, ...]] = []

    atop_pts = pos_i + r_i * atop_dirs
    if len(atop_pts) > 0:
        if len(nbrs) >= _ROLLING_PROBE_BURY_CN:
            nbr_pos_arr = np.asarray([p for _, _, p in nbrs], dtype=float)
            nbr_r_arr = np.asarray(
                [float(framework_radii[b]) + float(skin) for _, b, _ in nbrs],
                dtype=float,
            )
            d_atop_nbr = np.linalg.norm(
                atop_pts[:, None, :] - nbr_pos_arr[None, :, :], axis=2
            )
            max_pen_per_sample = np.max(
                nbr_r_arr[None, :] - float(_ROLLING_PROBE_CLASH_TOL) - d_atop_nbr,
                axis=1,
            )
            # Exact spherical-cap bound: every point on sphere(pos_i, r_i) lies
            # within r_i * covering_chord_scale of an atop sample, so if every
            # atop sample is buried deeper than that chord, no tangent contact
            # on sphere(pos_i, r_i) can be clash-free.
            if float(np.min(max_pen_per_sample)) > r_i * float(covering_chord_scale):
                return []
        cand_chunks.append(atop_pts)
        cand_supports.extend([(self_img,)] * len(atop_pts))
        cand_ignores.extend([self_ignore] * len(atop_pts))

    for img_j, base_j, pos_j in nbrs:
        if base_j < atom_i:
            continue
        r_j = float(framework_radii[base_j]) + float(skin)
        samples = _two_sphere_circle_samples(
            pos_i, r_i, pos_j, r_j, _ROLLING_PROBE_BRIDGE_SAMPLES
        )
        if len(samples) == 0:
            continue
        pair_ignore = self_ignore + (img_j,)
        cand_chunks.append(samples)
        cand_supports.extend([(self_img, img_j)] * len(samples))
        cand_ignores.extend([pair_ignore] * len(samples))

    for a in range(len(nbrs)):
        img_j, base_j, pos_j = nbrs[a]
        if base_j < atom_i:
            continue
        r_j = float(framework_radii[base_j]) + float(skin)
        for b in range(a + 1, len(nbrs)):
            img_k, base_k, pos_k = nbrs[b]
            if base_k < atom_i:
                continue
            d_jk = float(np.linalg.norm(pos_j - pos_k))
            cutoff_jk = float(
                framework_radii[base_j] + framework_radii[base_k] + 2.0 * skin
            )
            if d_jk > cutoff_jk + 1e-6:
                continue
            r_k = float(framework_radii[base_k]) + float(skin)
            sols = _three_sphere_intersections(pos_i, r_i, pos_j, r_j, pos_k, r_k)
            if not sols:
                continue
            pts = np.asarray(sols, dtype=float)
            trip_ignore = self_ignore + (img_j, img_k)
            cand_chunks.append(pts)
            cand_supports.extend([(self_img, img_j, img_k)] * len(pts))
            cand_ignores.extend([trip_ignore] * len(pts))

    if not cand_chunks:
        return []
    all_pts = np.vstack(cand_chunks)
    ok = _clash_free(
        all_pts,
        tree,
        framework_radii,
        n_atoms,
        skin,
        per_point_ignore=cand_ignores,
    )
    return [
        _Contact(position=all_pts[idx].copy(), support_images=cand_supports[idx])
        for idx in np.flatnonzero(ok)
    ]


def _contacts_to_candidates(
    contacts: list[_Contact],
    *,
    positions: np.ndarray,
    framework_radii: np.ndarray,
    tree: KDTree,
    cell: np.ndarray,
    pbc: np.ndarray,
    min_clearance: float,
    max_clearance: float,
    target_clearance: float,
) -> list[CandidateSite]:
    """Build CandidateSites with geometric supports (not re-expanded)."""
    if not contacts:
        return []
    n_atoms = len(positions)
    tree_data = np.asarray(tree.data, dtype=float)
    periodic = bool(np.any(pbc) and cell_has_volume(cell))
    cell_inv = np.linalg.inv(np.asarray(cell, dtype=float)) if periodic else None
    raw_verts = np.asarray([c.position for c in contacts], dtype=float).reshape(-1, 3)
    wrapped_verts = (
        _wrap_cartesian(raw_verts, cell, pbc, inv_cell=cell_inv)
        if periodic
        else raw_verts.copy()
    )
    out: list[CandidateSite] = []
    seen: set[
        tuple[tuple[int, ...], tuple[tuple[int, int, int], ...], tuple[float, ...]]
    ] = set()
    for c_idx, contact in enumerate(contacts):
        raw_vert = raw_verts[c_idx]
        vert = wrapped_verts[c_idx]
        if periodic and cell_inv is not None:
            wrap_frac = (raw_vert - vert) @ cell_inv
            wrap_shift = (
                int(np.rint(wrap_frac[0])) if bool(pbc[0]) else 0,
                int(np.rint(wrap_frac[1])) if bool(pbc[1]) else 0,
                int(np.rint(wrap_frac[2])) if bool(pbc[2]) else 0,
            )
        else:
            wrap_shift = (0, 0, 0)
        bases: list[int] = []
        shifts: list[tuple[int, int, int]] = []
        supp_dists: list[float] = []
        for img in contact.support_images:
            base, raw_shift = _image_shift_for_index(
                img,
                n_atoms,
                positions,
                tree_data,
                cell,
                pbc,
                cell_inv=cell_inv,
            )
            shift = (
                raw_shift[0] - wrap_shift[0],
                raw_shift[1] - wrap_shift[1],
                raw_shift[2] - wrap_shift[2],
            )
            bases.append(base)
            shifts.append(shift)
            img_pos = tree_data[int(img)]
            supp_dists.append(
                float(np.linalg.norm(raw_vert - img_pos)) - float(framework_radii[base])
            )
        clearance = float(min(supp_dists)) if supp_dists else 0.0
        if (
            clearance < float(min_clearance) - 1e-9
            or clearance > float(max_clearance) + 1e-9
        ):
            continue
        order = sorted(range(len(bases)), key=lambda i: (supp_dists[i], bases[i]))
        bases_t = tuple(bases[i] for i in order)
        shifts_t = tuple(shifts[i] for i in order)
        dists_t = tuple(float(supp_dists[i]) for i in order)
        key = (bases_t, shifts_t, tuple(np.round(vert, 3)))
        if key in seen:
            continue
        seen.add(key)
        supp_pos = _support_positions_for_candidate(bases_t, shifts_t, positions, cell)
        normal = _local_surface_normal(vert, supp_pos, np.asarray(dists_t, dtype=float))
        score = _candidate_geometry_score(
            clearance=clearance,
            target_clearance=float(target_clearance),
            gradient=0.0,
            support_distances=dists_t,
            support_positions=supp_pos,
        )
        out.append(
            CandidateSite(
                position=np.asarray(vert, dtype=float).copy(),
                clearance=clearance,
                support_indices=bases_t,
                support_image_shifts=shifts_t,
                support_distances=dists_t,
                normal=normal.copy(),
                score=float(score),
            )
        )
    return out


def _slab_face_contact_mask(
    candidates: list[CandidateSite],
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    side_policy: SidePolicy,
    positions: np.ndarray,
) -> list[CandidateSite]:
    """On 2D PBC, keep contacts whose normals align with the selected face(s).

    Non-slab PBC masks are unchanged. ``positive`` uses the vacuum-richer face.
    The alignment test itself is the shared
    :func:`~metalsurfer.placement.site_wall_near_common._side_policy_mask` with
    the rolling-probe ``dot_min`` — rolling-probe contact normals may be noisy,
    so a loose sign test is not enough here.
    """
    if not candidates or _periodic_axis_count(pbc) != 2:
        return candidates
    if not cell_has_volume(cell):
        return candidates
    normals = np.stack([np.asarray(c.normal, dtype=float) for c in candidates])
    keep = _side_policy_mask(
        normals,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        positions=positions,
        dot_min=_ROLLING_SLAB_NORMAL_DOT_MIN,
    )
    return [c for c, k in zip(candidates, keep, strict=True) if k]


def generate_rolling_probe_sites(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    probe_radius: float,
    max_site_distance: float,
    n_jobs: int = DEFAULT_N_JOBS,
    framework_radii: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    side_policy: SidePolicy | Literal["all", "positive", "negative", "external"] = (
        "positive"
    ),
) -> AdaptiveGridResult:
    """Enumerate rolling-probe wall-near candidates with support metadata.

    *probe_radius* / *max_site_distance* map onto the clearance window
    (element-dependent surface), matching every other site plugin. Catalog
    density uses the same NMS floor as default ``adaptive_grid`` (spacing
    ``0.70`` Å). Face filtering follows the validated PBC mask: 2D keeps one
    face via *side_policy*; 3D keeps the whole surface / all walls.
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
        initial_spacing=float(_ADAPTIVE_GRID_DEFAULT_SPACING),
        max_levels=0,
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
    merge_r = float(spacing.merge_radius)
    tree = setup.tree
    empty = setup.empty
    if n_atoms == 0:
        return empty

    skin = shell_target_clearance(min_clearance, max_clearance, median_nn)
    skin = max(
        float(skin),
        max(float(min_clearance), _ROLLING_PROBE_MIN_CLEARANCE_FLOOR_ANG),
    )
    atop_dirs = _fibonacci_sphere(_ROLLING_PROBE_ATOP_SAMPLES)
    chord_scale = _fibonacci_covering_chord_scale(atop_dirs)

    def _one(atom_index: int):
        return _atom_contacts(
            atom_index,
            positions=positions,
            framework_radii=framework_radii,
            tree=tree,
            skin=skin,
            atop_dirs=atop_dirs,
            covering_chord_scale=chord_scale,
        )

    chunks = parallel_map(_one, range(n_atoms), n_jobs=n_jobs, min_tasks=4)

    contacts = [c for chunk in chunks for c in chunk]
    if not contacts:
        return empty

    candidates = _contacts_to_candidates(
        contacts,
        positions=positions,
        framework_radii=framework_radii,
        tree=tree,
        cell=cell,
        pbc=pbc,
        min_clearance=min_clearance,
        max_clearance=max_clearance,
        target_clearance=skin,
    )
    if not candidates:
        return empty

    arrays = candidates_to_arrays(candidates, compute_nn=False)
    assert arrays is not None
    verts, _nn, _clears, _, normals = arrays
    n_steps = (
        int(_ROLLING_PROBE_POROUS_EXPOSURE_N_STEPS)
        if _is_3d_pbc(pbc)
        else int(_ADAPTIVE_GRID_EXPOSURE_N_STEPS)
    )
    # Slab faces are filtered once below with the stricter rolling-probe dot_min.
    slab_face_mask = _periodic_axis_count(pbc) == 2 and cell_has_volume(cell)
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
        n_steps=n_steps,
        apply_side_policy=not slab_face_mask,
    )
    candidates = [c for c, k in zip(candidates, keep, strict=True) if k]
    if not candidates:
        return empty
    candidates = _slab_face_contact_mask(
        candidates,
        cell=cell,
        pbc=pbc,
        side_policy=side_policy,
        positions=positions,
    )
    if not candidates:
        return empty

    # Exposure and face filtering ran on probe contact centres above. Break
    # equal-skin score ties by outward void openness along each candidate normal
    # (coordinate-frame invariant), pick the best contact per support key,
    # project anchors onto the support plane, then run merge_radius NMS.
    periodic = bool(np.any(pbc) and cell_has_volume(cell))
    probe_pos = np.asarray([c.position for c in candidates], dtype=float).reshape(-1, 3)
    cand_normals = np.asarray([c.normal for c in candidates], dtype=float).reshape(
        -1, 3
    )
    open_step = max(0.75 * float(skin), 0.55)
    ray_pts = (
        probe_pos[:, None, :]
        + np.array([1.0, 2.0, 3.0], dtype=float)[None, :, None]
        * open_step
        * cand_normals[:, None, :]
    ).reshape(-1, 3)
    if periodic:
        ray_pts = _wrap_cartesian(ray_pts, cell, pbc)
    fwd_clear = _batch_clearances(ray_pts, tree, framework_radii, n_atoms).reshape(
        len(candidates), 3
    )
    openness = np.mean(fwd_clear, axis=1)
    candidates = [
        replace(c, score=float(c.score) + 1e-2 * float(openness[idx]))
        for idx, c in enumerate(candidates)
    ]
    unique_contacts = _best_per_support_key(
        candidates,
        keep_opposing_normals=should_keep_opposing_normals(pbc, side_policy),
    )
    projected_candidates: list[CandidateSite] = []
    for c in unique_contacts:
        supp_pos = _support_positions_for_candidate(
            c.support_indices, c.support_image_shifts, positions, cell
        )
        if len(supp_pos) == 1:
            anchor = supp_pos[0].copy()
        elif len(supp_pos) == 2:
            anchor = 0.5 * (supp_pos[0] + supp_pos[1])
        else:
            anchor = project_anchor_to_support_plane(c.position, c.normal, supp_pos)
        if periodic and len(supp_pos) > 0:
            anchor = _wrap_cartesian(anchor.reshape(1, 3), cell, pbc)[0]
        projected_candidates.append(
            replace(
                c,
                position=np.asarray(anchor, dtype=float).copy(),
                probe_position=np.asarray(c.position, dtype=float).copy(),
            )
        )
    clustered = _merge_by_radius(
        projected_candidates,
        cell=cell,
        pbc=pbc,
        merge_radius=merge_r,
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
        spacing=AdaptiveGridSpacing(
            characteristic_length=spacing.characteristic_length,
            initial_spacing=spacing.initial_spacing,
            fine_spacing=spacing.fine_spacing,
            max_levels=0,
            merge_radius=merge_r,
        ),
        accessibility_tree=tree,
    )
