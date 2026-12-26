"""Sparse sites on and beside a previously adsorbed ligand.

Ligand atoms are not fed into the slab top-layer mask (they would hide the
metal). Exposed ligand atoms get one atop site, and a bridge to each substrate
atom inside the neighbour window.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from ase import Atoms
from scipy.spatial import KDTree

from .._numeric_defaults import CONTACT_COVALENT_SCALE_DEFAULT
from .._utils import cell_has_volume
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _MIC_NN_DIRECT_MAX_POINTS,
    _NP_NN_BOND_MAX_SCALE,
    _NP_NN_BOND_MIN_SCALE,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VECTOR_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ._material import material_aware_pbc
from .geometry import (
    framework_radii_from_symbols,
    tangent_basis_from_normal,
    unit_normal,
)
from .site_classify import _side_label_from_normal, site_env_fingerprint
from .site_coords import (
    _RAY_EXPOSURE_MARGIN_MIN_ANG,
    SidePolicy,
    _normals_distinct,
    _periodic_delta,
    _require_side_policy,
    _slab_outward_normal,
    _slab_side_policy_mask,
    deduplicate_points_hemisphere_aware,
    framework_median_nn,
    periodic_accessibility_tree,
    ray_exposure_mask,
    wrap_if_periodic,
)
from .site_types import Site

_LIGAND_ATOP_SOURCE = "ligand_atop"
_LIGAND_BRIDGE_SOURCE = "ligand_bridge"
_VERTICAL_BOND_DOT_MAX = 0.98


def ligand_local_sites(
    substrate: Atoms,
    full_slab: Atoms,
    *,
    material_type: str,
    side_policy: SidePolicy = "all",
) -> list[Site]:
    """Atop sites on exposed ligand atoms and bridges to nearby substrate atoms."""
    _require_side_policy(side_policy)
    n_sub = len(substrate)
    if len(full_slab) <= n_sub or n_sub == 0:
        return []
    positions = np.asarray(full_slab.get_positions(), dtype=float)
    symbols = list(full_slab.get_chemical_symbols())
    cell = np.asarray(full_slab.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(material_type), dtype=bool)
    positions = wrap_if_periodic(positions, cell, pbc)
    lig_idx = np.arange(n_sub, len(full_slab), dtype=int)
    sub_pos = positions[:n_sub]
    median_nn = framework_median_nn(sub_pos, cell, pbc)
    radii = framework_radii_from_symbols(symbols)
    min_metal_bond = _NP_NN_BOND_MIN_SCALE * float(median_nn)
    max_bond = max(
        _NP_NN_BOND_MAX_SCALE * float(median_nn),
        CONTACT_COVALENT_SCALE_DEFAULT
        * float(np.max(radii[:n_sub]) + np.max(radii[n_sub:])),
    )
    sub_tree = periodic_accessibility_tree(sub_pos, cell, pbc, float(max_bond))
    nearest_d, nearest_hits = sub_tree.query(
        np.asarray(positions[lig_idx], dtype=np.float64).reshape(-1, 3), k=1
    )
    nearest_d_arr = np.asarray(nearest_d, dtype=float).ravel()
    nearest_j = np.asarray(nearest_hits, dtype=int).ravel() % n_sub
    for local_i, ai in enumerate(lig_idx):
        if nearest_d_arr[local_i] > max_bond:
            deltas = _periodic_delta(positions[int(ai)][None, :] - sub_pos, cell, pbc)
            nearest_j[local_i] = int(np.argmin(np.einsum("ij,ij->i", deltas, deltas)))

    fallback = unit_normal(
        _slab_outward_normal(sub_pos, cell)
        if material_type == "slab"
        else np.array([0.0, 0.0, 1.0]),
        eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS,
    )
    sub_com = np.mean(sub_pos, axis=0)
    normals = np.vstack(
        [
            unit_normal(
                _periodic_delta(positions[int(ai)] - sub_pos[int(j)], cell, pbc),
                fallback=fallback,
                eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS,
            )
            for ai, j in zip(lig_idx, nearest_j, strict=True)
        ]
    )
    full_tree: KDTree | None = None
    full_tree_margin: float | None = None
    if len(positions) > _MIC_NN_DIRECT_MAX_POINTS:
        full_tree_margin = max(
            2.0 * float(np.max(radii)) + 3.0, _RAY_EXPOSURE_MARGIN_MIN_ANG
        )
        full_tree = periodic_accessibility_tree(positions, cell, pbc, full_tree_margin)
    exposed = ray_exposure_mask(
        positions[lig_idx],
        normals,
        positions,
        radii,
        exclude_indices=lig_idx,
        cell=cell,
        pbc=pbc,
        tree=full_tree,
        tree_margin=full_tree_margin,
    )
    if not np.any(exposed):
        return []
    sites: list[Site] = []
    bridge_mids: list[np.ndarray] = []
    bridge_candidates: list[list[np.ndarray]] = []
    bridge_meta: list[tuple[int, int, float]] = []

    sub_tree_data = np.asarray(sub_tree.data, dtype=float)
    for local_i, ai in enumerate(lig_idx):
        if not bool(exposed[local_i]):
            continue
        ai_i = int(ai)
        atom_pos = positions[ai_i]
        normal = normals[local_i]
        sites.append(
            _make_ligand_site(
                atom_pos,
                normal,
                (ai_i,),
                (0.0,),
                symbols,
                material_type,
                _LIGAND_ATOP_SOURCE,
                "atop",
                cell=cell,
                nn_distance=0.0,
                clearance=None,
            )
        )
        neighbor_hits = sub_tree.query_ball_point(atom_pos, r=max_bond)
        for hit_idx in sorted({int(hit) for hit in neighbor_hits}):
            j = hit_idx % n_sub
            delta = atom_pos - sub_tree_data[hit_idx]
            dist = float(np.linalg.norm(delta))
            cov_sum = float(radii[ai_i] + radii[j])
            min_pair_bond = min(min_metal_bond, _NP_NN_BOND_MIN_SCALE * cov_sum)
            max_pair_bond = max(
                _NP_NN_BOND_MAX_SCALE * float(median_nn),
                CONTACT_COVALENT_SCALE_DEFAULT * cov_sum,
            )
            if (
                dist <= _DISTANCE_ZERO_EPS
                or dist < min_pair_bond
                or dist > max_pair_bond
            ):
                continue
            bond_hat = delta / dist
            if material_type == "slab":
                ref_n = -fallback if float(np.dot(normal, fallback)) < 0.0 else fallback
            elif material_type == "nanoparticle":
                ref_n = unit_normal(
                    sub_pos[j] - sub_com,
                    fallback=normal,
                    eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS,
                )
            else:
                ref_n = normal
            cand_norms: list[np.ndarray]
            if abs(float(np.dot(bond_hat, ref_n))) > _VERTICAL_BOND_DOT_MAX:
                if material_type != "porous":
                    continue
                # On porous frameworks, primary M-L bonds have bond_hat == normal.
                # Sum actual KDTree image vectors so small-cell periodic images
                # preserve symmetry, then try canonical tangent directions.
                sub_hits = sub_tree.query_ball_point(sub_pos[j], r=max_bond)
                away = np.zeros(3, dtype=float)
                for sh in sub_hits:
                    vec = sub_tree_data[int(sh)] - sub_pos[j]
                    if float(np.linalg.norm(vec)) <= _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                        continue
                    away -= vec
                perp_away = away - float(np.dot(away, bond_hat)) * bond_hat
                t1, t2 = tangent_basis_from_normal(bond_hat)
                cand_norms = []
                if float(np.linalg.norm(perp_away)) > _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                    cand_norms.append(
                        unit_normal(perp_away, eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS)
                    )
                cand_norms.extend([t1, -t1, t2, -t2])
            else:
                perp = ref_n - float(np.dot(ref_n, bond_hat)) * bond_hat
                b_norm = unit_normal(
                    perp,
                    fallback=ref_n,
                    eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS,
                )
                cand_norms = [b_norm, ref_n]
            mid = wrap_if_periodic((atom_pos - 0.5 * delta).reshape(1, 3), cell, pbc)[0]
            bridge_mids.append(mid)
            bridge_candidates.append(cand_norms)
            bridge_meta.append((ai_i, j, 0.5 * dist))

    if bridge_mids:
        mids_arr = np.asarray(bridge_mids, dtype=float)
        excl = np.asarray([(ai_i, j) for ai_i, j, _ in bridge_meta], dtype=int)
        chosen_norms: list[np.ndarray | None] = [None] * len(mids_arr)
        max_rounds = max(len(cands) for cands in bridge_candidates)
        for r_idx in range(max_rounds):
            pending = [
                idx
                for idx, cands in enumerate(bridge_candidates)
                if chosen_norms[idx] is None and r_idx < len(cands)
            ]
            if not pending:
                break
            p_arr = np.asarray(pending, dtype=int)
            ray_norms = np.asarray(
                [bridge_candidates[idx][r_idx] for idx in pending], dtype=float
            )
            exp_round = ray_exposure_mask(
                mids_arr[p_arr],
                ray_norms,
                positions,
                radii,
                exclude_indices=excl[p_arr],
                cell=cell,
                pbc=pbc,
                tree=full_tree,
                tree_margin=full_tree_margin,
            )
            for local_pos, ok in enumerate(exp_round):
                if bool(ok):
                    chosen_norms[pending[local_pos]] = ray_norms[local_pos]
        for idx, chosen_n in enumerate(chosen_norms):
            if chosen_n is None:
                continue
            ai_i, j, half_dist = bridge_meta[idx]
            sites.append(
                _make_ligand_site(
                    mids_arr[idx],
                    chosen_n,
                    (ai_i, j),
                    (half_dist, half_dist),
                    symbols,
                    material_type,
                    _LIGAND_BRIDGE_SOURCE,
                    "bridge",
                    cell=cell,
                    nn_distance=half_dist,
                    clearance=None,
                )
            )
    if (
        sites
        and material_type == "slab"
        and side_policy not in ("all", "external")
        and cell_has_volume(cell)
    ):
        site_norms = np.asarray([s.normal for s in sites], dtype=float).reshape(-1, 3)
        keep_side = _slab_side_policy_mask(
            site_norms,
            np.linalg.norm(site_norms, axis=1) > _VECTOR_NORM_EPS,
            positions=sub_pos,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
        )
        sites = [s for s, ok in zip(sites, keep_side, strict=True) if bool(ok)]
    return sites


def _make_ligand_site(
    xyz: np.ndarray,
    normal: np.ndarray,
    support: tuple[int, ...],
    distances: tuple[float, ...],
    symbols: list[str],
    material_type: str,
    source: str,
    site_type: str,
    *,
    cell: np.ndarray,
    nn_distance: float | None = None,
    clearance: float | None = None,
) -> Site:
    n_hat = unit_normal(normal, eps=_SURFACE_NORMAL_FALLBACK_NORM_EPS)
    side = _side_label_from_normal(n_hat, material_type=material_type, cell=cell)
    return Site(
        xyz=np.asarray(xyz, dtype=float),
        normal=n_hat,
        site_type=site_type,
        slab_indices=support,
        material_type=material_type,
        site_source=source,
        env_fingerprint=site_env_fingerprint(
            support, symbols, distances, side_label=side
        ),
        nn_distance=nn_distance,
        clearance=clearance,
        tangent_basis=tangent_basis_from_normal(n_hat),
    )


def drop_sites_near_catalog(
    extra: list[Site],
    existing: list[Site],
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
    tolerance: float = _VORONOI_DEDUP_TOLERANCE,
) -> list[Site]:
    """Drop *extra* sites within *tolerance* of an existing catalog anchor (normal-aware)."""
    if not extra:
        return []
    tol = float(tolerance)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    extra_xyz = wrap_if_periodic(
        np.asarray([site.xyz for site in extra], dtype=float).reshape(-1, 3),
        cell_arr,
        pbc_arr,
    )
    extra_norms = np.asarray([site.normal for site in extra], dtype=float).reshape(
        -1, 3
    )
    if existing:
        exist_xyz = wrap_if_periodic(
            np.asarray([site.xyz for site in existing], dtype=float).reshape(-1, 3),
            cell_arr,
            pbc_arr,
        )
        exist_norms = np.asarray(
            [
                np.zeros(3, dtype=float)
                if site.kind == "void"
                else np.asarray(site.normal, dtype=float).reshape(3)
                for site in existing
            ],
            dtype=float,
        ).reshape(-1, 3)
        exist_kinds = [site.kind for site in existing]
        exist_tree = periodic_accessibility_tree(exist_xyz, cell_arr, pbc_arr, tol)
        n_exist = len(exist_xyz)
        hits = cast(
            Sequence[Sequence[int]],
            exist_tree.query_ball_point(np.asarray(extra_xyz, dtype=np.float64), r=tol),
        )
        survive_idx: list[int] = []
        for idx, nbrs in enumerate(hits):
            e_nrm = extra_norms[idx]
            e_kind = extra[idx].kind
            blocked = any(
                exist_kinds[int(h) % n_exist] == e_kind
                and not _normals_distinct(e_nrm, exist_norms[int(h) % n_exist])
                for h in nbrs
            )
            if not blocked:
                survive_idx.append(idx)
        if not survive_idx:
            return []
        survive = np.asarray(survive_idx, dtype=int)
        extra = [extra[int(i)] for i in survive]
        extra_xyz = extra_xyz[survive]
        extra_norms = extra_norms[survive]

    if len(extra) <= 1:
        return list(extra)
    keep = deduplicate_points_hemisphere_aware(
        extra_xyz,
        tol,
        cell=cell_arr,
        pbc=pbc_arr,
        normals=extra_norms,
    )
    return [extra[int(i)] for i in np.flatnonzero(keep)]
