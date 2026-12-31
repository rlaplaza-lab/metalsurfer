"""Single-path exact site record construction from plugin candidates.

Every registered plugin emits pre-anchored wall candidates (with exact
geometric ``atom_indices`` and validated outward ``normals``) or free-volume
void candidates (empty ``atom_indices``). Classification is therefore exact:

- 0 supports → ``pore`` (``kind = "void"``)
- 1 support  → ``atop`` (``kind = "wall"``)
- 2 supports → ``bridge`` (``kind = "wall"``)
- ≥3 supports → ``hollow`` (``kind = "wall"``, ``hollow_order = len(support)``)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from scipy.spatial import KDTree

from .._geom_pbc import slab_normal
from .._numeric_defaults import SURFACE_NORMAL_FALLBACK_NORM_EPS
from .._utils import cell_has_volume
from ._cache_key import _pack_f64_bytes
from ._constants import _SITE_ENV_FP_DIST_BIN
from .geometry import tangent_basis_from_normal, unit_normal
from .site_coords import (
    _as_pts64,
    anchor_wall_vertex,
    mic_support_positions,
    wrap_if_periodic,
)
from .site_types import Site, site_kind_from_type_and_supports

logger = logging.getLogger(__name__)


def site_env_fingerprint(
    support_indices: Sequence[int],
    symbols: Sequence[str],
    support_distances: Sequence[float] | None = None,
    *,
    side_label: int = 0,
) -> tuple[tuple[str, ...], tuple[int, ...], int]:
    """Shared environment fingerprint: support chemistry, distance bins, side."""
    numbers = tuple(
        sorted(
            str(symbols[int(i)]) for i in support_indices if 0 <= int(i) < len(symbols)
        )
    )
    dist_bins: tuple[int, ...] = (
        ()
        if support_distances is None
        else tuple(
            round(float(d) / _SITE_ENV_FP_DIST_BIN)
            for d in sorted(float(x) for x in support_distances)
        )
    )
    return (numbers, dist_bins, int(side_label))


def _side_label_from_normal(
    normal: np.ndarray,
    *,
    material_type: str,
    cell: np.ndarray,
    slab_n: np.ndarray | None = None,
) -> int:
    if material_type == "slab" and (slab_n is not None or cell_has_volume(cell)):
        n_ref = slab_normal(cell) if slab_n is None else slab_n
        dot = float(np.dot(normal, n_ref))
        if abs(dot) <= SURFACE_NORMAL_FALLBACK_NORM_EPS:
            return 0
        return 1 if dot > 0.0 else -1
    return 0


def cached_tangent_basis(
    normal: np.ndarray,
    cache: dict[bytes, np.ndarray] | None = None,
) -> np.ndarray:
    """Return a read-only ``(2, 3)`` tangent basis for *normal*, caching when given."""
    n_key: bytes | None = None
    if cache is not None:
        n_key = _pack_f64_bytes(normal)
        cached = cache.get(n_key)
        if cached is not None:
            return cached
    tb = np.asarray(tangent_basis_from_normal(normal), dtype=float).reshape(2, 3)
    tb.flags.writeable = False
    if cache is not None and n_key is not None:
        cache[n_key] = tb
    return tb


def _site_type_from_support_count(n_support: int) -> str:
    if n_support <= 0:
        return "pore"
    if n_support == 1:
        return "atop"
    if n_support == 2:
        return "bridge"
    return "hollow"


def build_site_records(
    vertices: np.ndarray,
    positions: np.ndarray,
    symbols: list[str],
    accessibility_tree: KDTree | None,
    material_type: str,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    source_hints: Sequence[str],
    atom_indices: Sequence[tuple[int, ...]],
    normals: np.ndarray,
    clearances: np.ndarray | None = None,
    support_positions: Sequence[np.ndarray] | None = None,
    nn_distances: np.ndarray | None = None,
) -> list[Site]:
    """Build immutable :class:`Site` records from plugin candidate arrays.

    Every candidate's ``site_type`` is determined strictly by the number of
    coordinating framework atoms in ``atom_indices`` (0 → ``pore``,
    1 → ``atop``, 2 → ``bridge``, ≥3 → ``hollow``). Wall candidates supply
    pre-anchored *support_positions* in the anchor frame; standalone callers
    without *support_positions* anchor via MIC support positions directly.
    Precomputed finite *nn_distances* skip redundant KDTree queries.
    """
    verts = np.asarray(vertices, dtype=float).reshape(-1, 3)
    n = len(verts)
    if n == 0:
        return []

    pos = np.asarray(positions, dtype=float)
    n_pos = len(pos)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    norms = np.asarray(normals, dtype=float).reshape(n, 3)
    periodic = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
    inv_cell = np.linalg.inv(cell_arr) if (periodic and bool(np.all(pbc_arr))) else None

    rows: list[
        tuple[int, np.ndarray, np.ndarray, str, tuple[int, ...], tuple[float, ...]]
    ] = []
    dropped_degenerate = 0
    for i in range(n):
        raw_supp = tuple(int(j) for j in atom_indices[i] if 0 <= int(j) < n_pos)
        site_type = _site_type_from_support_count(len(raw_supp))
        if site_type == "pore":
            normal = unit_normal(
                norms[i],
                fallback=np.array([0.0, 0.0, 1.0], dtype=float),
                eps=SURFACE_NORMAL_FALLBACK_NORM_EPS,
            )
            xyz = verts[i]
            dists: tuple[float, ...] = ()
        else:
            normal = unit_normal(
                norms[i], fallback=None, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS
            )
            if float(np.linalg.norm(normal)) <= SURFACE_NORMAL_FALLBACK_NORM_EPS:
                dropped_degenerate += 1
                continue
            if (
                support_positions is not None
                and len(support_positions[i]) == len(raw_supp)
                and len(raw_supp) > 0
            ):
                xyz = verts[i]
                supp_arr_pos = np.asarray(support_positions[i], dtype=float)
            else:
                supp_arr_pos = mic_support_positions(
                    verts[i], pos, raw_supp, cell=cell_arr, pbc=pbc_arr
                )
                xyz = (
                    anchor_wall_vertex(verts[i], normal, supp_arr_pos)
                    if len(supp_arr_pos) > 0
                    else verts[i]
                )
            if site_type == "atop" and len(supp_arr_pos) == 1:
                dists = (0.0,)
            elif len(supp_arr_pos) > 0:
                diff = supp_arr_pos - xyz
                dists = tuple(
                    float(d)
                    for d in np.sqrt(
                        diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
                    )
                )
            else:
                dists = ()
        rows.append((i, xyz, normal, site_type, raw_supp, dists))

    if dropped_degenerate > 0:
        logger.warning(
            "build_site_records dropped %d wall candidate(s) with degenerate normals",
            dropped_degenerate,
        )

    if not rows:
        return []

    raw_final_xyz = _as_pts64([item[1] for item in rows])
    final_xyz = (
        wrap_if_periodic(raw_final_xyz, cell_arr, pbc_arr, inv_cell=inv_cell)
        if periodic
        else raw_final_xyz
    )
    if nn_distances is not None:
        nn_all = np.asarray(
            [float(nn_distances[item[0]]) for item in rows], dtype=float
        )
        need_query = ~np.isfinite(nn_all)
        if np.any(need_query):
            if accessibility_tree is None:
                raise ValueError(
                    "accessibility_tree is required when nn_distances has non-finite entries"
                )
            nn_all[need_query] = np.asarray(
                accessibility_tree.query(final_xyz[need_query], k=1)[0], dtype=float
            ).ravel()
    else:
        if accessibility_tree is None:
            raise ValueError("accessibility_tree is required when nn_distances is None")
        nn_all = np.asarray(
            accessibility_tree.query(final_xyz, k=1)[0], dtype=float
        ).ravel()

    slab_n = (
        slab_normal(cell_arr)
        if material_type == "slab" and cell_has_volume(cell_arr)
        else None
    )
    tangent_cache: dict[bytes, np.ndarray] = {}
    sites: list[Site] = []
    for row_idx, ((i, _xyz, normal, site_type, support, dists), nn_val) in enumerate(
        zip(rows, nn_all, strict=True)
    ):
        nn_distance = float(nn_val)
        side = _side_label_from_normal(
            normal, material_type=material_type, cell=cell_arr, slab_n=slab_n
        )
        env_fp = site_env_fingerprint(support, symbols, dists, side_label=side)
        clearance = None if clearances is None else float(clearances[i])
        tb = cached_tangent_basis(normal, tangent_cache)
        sites.append(
            Site(
                xyz=final_xyz[row_idx],
                normal=normal,
                site_type=site_type,
                slab_indices=support,
                material_type=material_type,
                site_source=str(source_hints[i]),
                env_fingerprint=env_fp,
                nn_distance=nn_distance,
                hollow_order=(len(support) if site_type == "hollow" else None),
                clearance=clearance,
                tangent_basis=tb,
                kind=site_kind_from_type_and_supports(site_type, support),
            )
        )
    return sites
