"""Sparse sites on and beside a previously adsorbed ligand.

Ligand atoms are not fed into the slab top-layer mask (they would hide the
metal). Exposed ligand atoms get one atop site, and a bridge to each substrate
atom inside the neighbour window.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import compress
from typing import cast

import numpy as np
from ase import Atoms
from scipy.spatial import KDTree

from .._geom_pbc import project_out_normal, slab_normal, slab_outward_normal
from .._numeric_defaults import (
    CONTACT_COVALENT_SCALE_DEFAULT,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
)
from .._utils import cell_has_volume
from ._cache_key import _pack_f64_bytes
from ._constants import (
    _DISTANCE_ZERO_EPS,
    _MIC_NN_DIRECT_MAX_POINTS,
    _NP_BOND_MIN_COVALENT_SCALE,
    _SITE_DEDUP_TOLERANCE_ANG,
    _SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
)
from ._material import material_aware_pbc
from .cutoffs import tabulated_radii
from .geometry import (
    _mol_slab_pairwise_distances,
    _normalize_rows,
    tangent_basis_from_normal,
    unit_normal,
)
from .site_classify import _side_label_from_normal, site_env_fingerprint
from .site_coords import (
    SidePolicy,
    _as_pts64,
    _first_shell_outward_deltas,
    _normals_distinct,
    _ray_exposure_tree_margin,
    _require_side_policy,
    _slab_side_policy_mask,
    dedup_normals_for_sites,
    deduplicate_points_hemisphere_aware,
    periodic_accessibility_tree,
    ray_exposure_mask,
    wrap_if_periodic,
)
from .site_types import Site

_LIGAND_ATOP_SOURCE = "ligand_atop"
_LIGAND_BRIDGE_SOURCE = "ligand_bridge"
_VERTICAL_BOND_DOT_MAX = 0.98


def _bridge_candidate_normals(
    bond_hat: np.ndarray,
    normal: np.ndarray,
    fallback: np.ndarray,
    sub_pos_j: np.ndarray,
    sub_com: np.ndarray,
    material_type: str,
    sub_tree: KDTree,
    sub_tree_data: np.ndarray,
    max_bond: float,
) -> list[np.ndarray]:
    """Candidate outward normals for one ligand-substrate bridge."""
    if material_type == "slab":
        ref_n = -fallback if float(np.dot(normal, fallback)) < 0.0 else fallback
    elif material_type == "nanoparticle":
        ref_n = unit_normal(
            sub_pos_j - sub_com,
            fallback=normal,
            eps=SURFACE_NORMAL_FALLBACK_NORM_EPS,
        )
    else:
        ref_n = normal
    if abs(float(np.dot(bond_hat, ref_n))) <= _VERTICAL_BOND_DOT_MAX:
        perp = project_out_normal(ref_n, bond_hat)
        return [
            unit_normal(perp, fallback=ref_n, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS),
            ref_n,
        ]
    if material_type != "porous":
        return []
    # On porous frameworks, primary M-L bonds have bond_hat == normal.
    # Sum actual KDTree image vectors so small-cell periodic images
    # preserve symmetry, then try canonical tangent directions.
    vecs = sub_tree_data[sub_tree.query_ball_point(sub_pos_j, r=max_bond)] - sub_pos_j
    away = -np.sum(
        vecs[np.linalg.norm(vecs, axis=1) > SURFACE_NORMAL_FALLBACK_NORM_EPS], axis=0
    )
    perp_away = project_out_normal(away, bond_hat)
    t1, t2 = tangent_basis_from_normal(bond_hat)
    cand_norms = [t1, -t1, t2, -t2]
    if float(np.linalg.norm(perp_away)) > SURFACE_NORMAL_FALLBACK_NORM_EPS:
        cand_norms.insert(
            0, unit_normal(perp_away, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS)
        )
    return cand_norms


def _resolve_exposed_ligand_bridges(
    bridge_mids: list[np.ndarray],
    bridge_candidates: list[list[np.ndarray]],
    bridge_meta: list[tuple[int, int, float]],
    *,
    positions: np.ndarray,
    radii: np.ndarray,
    symbols: list[str],
    material_type: str,
    cell: np.ndarray,
    pbc: np.ndarray,
    full_tree: KDTree | None,
    full_tree_margin: float | None,
    slab_n: np.ndarray | None,
    tangent_cache: dict[bytes, np.ndarray],
) -> list[Site]:
    """Filter candidate bridges by ray exposure and build exposed bridge :class:`Site`s."""
    mids_arr = np.asarray(bridge_mids, dtype=float)
    excl = np.asarray([(ai_i, j) for ai_i, j, _ in bridge_meta], dtype=int)
    chosen_norms: list[np.ndarray | None] = [None] * len(mids_arr)
    for r_idx in range(max(len(cands) for cands in bridge_candidates)):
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
        for local_pos in np.flatnonzero(exp_round):
            chosen_norms[pending[int(local_pos)]] = ray_norms[int(local_pos)]
    accepted_idx = [
        idx for idx, chosen_n in enumerate(chosen_norms) if chosen_n is not None
    ]
    if not accepted_idx:
        return []
    acc_mids = mids_arr[accepted_idx]
    max_half = max(bridge_meta[idx][2] for idx in accepted_idx)
    if (
        full_tree is not None
        and full_tree_margin is not None
        and max_half <= full_tree_margin
    ):
        acc_nn = np.asarray(
            full_tree.query(_as_pts64(acc_mids), k=1)[0], dtype=float
        ).ravel()
    elif full_tree is None:
        acc_nn = np.min(
            _mol_slab_pairwise_distances(acc_mids, positions, cell, list(pbc)),
            axis=1,
        )
    else:
        nn_tree = periodic_accessibility_tree(positions, cell, pbc, float(max_half))
        acc_nn = np.asarray(
            nn_tree.query(_as_pts64(acc_mids), k=1)[0], dtype=float
        ).ravel()
    bridge_sites: list[Site] = []
    for pos_k, idx in enumerate(accepted_idx):
        chosen_n = chosen_norms[idx]
        assert chosen_n is not None
        ai_i, j, half_dist = bridge_meta[idx]
        bridge_sites.append(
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
                nn_distance=min(float(acc_nn[pos_k]), half_dist),
                slab_n=slab_n,
                tangent_cache=tangent_cache,
            )
        )
    return bridge_sites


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
    radii = tabulated_radii(symbols, kind="covalent")
    max_bond = CONTACT_COVALENT_SCALE_DEFAULT * float(
        np.max(radii[:n_sub]) + np.max(radii[n_sub:])
    )
    sub_tree = periodic_accessibility_tree(sub_pos, cell, pbc, float(max_bond))
    sub_tree_data = np.asarray(sub_tree.data, dtype=float)
    raw_deltas = _first_shell_outward_deltas(
        positions[lig_idx],
        sub_tree,
        shell_tol=_SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
        max_tree_radius=float(max_bond),
        fallback_positions=sub_pos,
        cell=cell,
        pbc=pbc,
    )

    fallback = unit_normal(
        slab_outward_normal(sub_pos, cell)
        if material_type == "slab" and cell_has_volume(cell)
        else np.array([0.0, 0.0, 1.0]),
        eps=SURFACE_NORMAL_FALLBACK_NORM_EPS,
    )
    sub_com = np.mean(sub_pos, axis=0)
    normals = _normalize_rows(raw_deltas, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS)
    normals[np.linalg.norm(normals, axis=1) == 0.0] = fallback

    full_tree: KDTree | None = None
    full_tree_margin: float | None = None
    if len(positions) > _MIC_NN_DIRECT_MAX_POINTS:
        full_tree_margin = _ray_exposure_tree_margin(radii)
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
    slab_n = (
        slab_normal(cell) if material_type == "slab" and cell_has_volume(cell) else None
    )
    tangent_cache: dict[bytes, np.ndarray] = {}

    for exp_i in np.flatnonzero(exposed).tolist():
        ai_i = int(lig_idx[exp_i])
        atom_pos, normal = positions[ai_i], normals[exp_i]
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
                slab_n=slab_n,
                tangent_cache=tangent_cache,
            )
        )
        for hit_idx in sorted(sub_tree.query_ball_point(atom_pos, r=max_bond)):
            j = hit_idx % n_sub
            delta = atom_pos - sub_tree_data[hit_idx]
            dist = float(np.linalg.norm(delta))
            cov_sum = float(radii[ai_i] + radii[j])
            if dist <= _DISTANCE_ZERO_EPS or not (
                _NP_BOND_MIN_COVALENT_SCALE * cov_sum
                <= dist
                <= CONTACT_COVALENT_SCALE_DEFAULT * cov_sum
            ):
                continue
            cand_norms = _bridge_candidate_normals(
                delta / dist,
                normal,
                fallback,
                sub_pos[j],
                sub_com,
                material_type,
                sub_tree,
                sub_tree_data,
                max_bond,
            )
            if cand_norms:
                bridge_mids.append(
                    wrap_if_periodic((atom_pos - 0.5 * delta).reshape(1, 3), cell, pbc)[
                        0
                    ]
                )
                bridge_candidates.append(cand_norms)
                bridge_meta.append((ai_i, j, 0.5 * dist))

    if bridge_mids:
        sites.extend(
            _resolve_exposed_ligand_bridges(
                bridge_mids,
                bridge_candidates,
                bridge_meta,
                positions=positions,
                radii=radii,
                symbols=symbols,
                material_type=material_type,
                cell=cell,
                pbc=pbc,
                full_tree=full_tree,
                full_tree_margin=full_tree_margin,
                slab_n=slab_n,
                tangent_cache=tangent_cache,
            )
        )
    if (
        sites
        and material_type == "slab"
        and side_policy != "all"
        and cell_has_volume(cell)
    ):
        site_norms = np.asarray([s.normal for s in sites], dtype=float).reshape(-1, 3)
        keep_side = _slab_side_policy_mask(
            site_norms,
            np.ones(len(sites), dtype=bool),
            positions=sub_pos,
            cell=cell,
            pbc=pbc,
            side_policy=side_policy,
        )
        sites = list(compress(sites, keep_side))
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
    slab_n: np.ndarray | None = None,
    tangent_cache: dict[bytes, np.ndarray] | None = None,
) -> Site:
    n_hat = unit_normal(normal, eps=SURFACE_NORMAL_FALLBACK_NORM_EPS)
    side = _side_label_from_normal(
        n_hat, material_type=material_type, cell=cell, slab_n=slab_n
    )
    if tangent_cache is not None:
        n_key = _pack_f64_bytes(n_hat)
        tb = tangent_cache.get(n_key)
        if tb is None:
            tb = np.asarray(tangent_basis_from_normal(n_hat), dtype=float).reshape(2, 3)
            tb.flags.writeable = False
            tangent_cache[n_key] = tb
    else:
        tb = tangent_basis_from_normal(n_hat)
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
        clearance=None,
        tangent_basis=tb,
    )


def drop_sites_near_catalog(
    extra: list[Site],
    existing: list[Site],
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> list[Site]:
    """Drop *extra* sites within ``_SITE_DEDUP_TOLERANCE_ANG`` of an existing anchor."""
    if not extra:
        return []
    tol = float(_SITE_DEDUP_TOLERANCE_ANG)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    extra_xyz = wrap_if_periodic(
        np.asarray([site.xyz for site in extra], dtype=float).reshape(-1, 3),
        cell_arr,
        pbc_arr,
    )
    extra_norms = dedup_normals_for_sites(extra)
    if existing:
        exist_xyz = wrap_if_periodic(
            np.asarray([site.xyz for site in existing], dtype=float).reshape(-1, 3),
            cell_arr,
            pbc_arr,
        )
        exist_norms = dedup_normals_for_sites(existing)
        exist_kinds = [site.kind for site in existing]
        exist_tree = periodic_accessibility_tree(exist_xyz, cell_arr, pbc_arr, tol)
        n_exist = len(exist_xyz)
        hits = cast(
            Sequence[Sequence[int]],
            exist_tree.query_ball_point(_as_pts64(extra_xyz), r=tol),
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
