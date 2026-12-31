"""Pose validation and slab distance scratch helpers."""

import dataclasses

import numpy as np
from ase import Atoms

from ...config import AdsorptionConfig
from .. import geometry as geom
from .._material import material_aware_pbc
from ..cutoffs import (
    mixed_covalent_vdw_thresholds,
    pair_thresholds,
    radii_or_cached,
    substrate_floor_thresholds,
    tabulated_radii,
    within_cutoff,
)
from ..geometry import _slab_scratch_matches
from .context import _PoseBatchCache, pose_cache_matches_slab


def _config_mixed_thresholds(
    moving_cov_radii: np.ndarray,
    fixed_cov_radii: np.ndarray,
    *,
    n_substrate: int,
    config: AdsorptionConfig,
    enforce_vdw: bool,
    moving_vdw_radii: np.ndarray | None = None,
    fixed_vdw_radii: np.ndarray | None = None,
) -> np.ndarray:
    """Config-parameterized mixed covalent/vdW clearance thresholds."""
    return mixed_covalent_vdw_thresholds(
        moving_cov_radii,
        fixed_cov_radii,
        n_substrate=int(n_substrate),
        substrate_scale=float(config.min_contact_ratio),
        adsorbate_scale=float(config.connectivity_multiplier),
        absolute_floor=float(config.min_initial_distance),
        enforce_vdw=enforce_vdw,
        moving_vdw_radii=moving_vdw_radii,
        fixed_vdw_radii=fixed_vdw_radii,
        vdw_scale=float(config.vdw_overlap_scale),
    )


def _scratch_all_fixed_arrays(
    slab_scratch: geom._SlabDistanceScratch,
    *,
    include_vdw: bool = False,
) -> tuple[np.ndarray, list[str], np.ndarray | None, np.ndarray | None]:
    """Return ``(pos, syms, cov_r, vdw_r)`` across substrate and pre-adsorbates."""
    has_pre = (
        slab_scratch.pre_ads_pos is not None
        and slab_scratch.pre_ads_pos.size > 0
        and slab_scratch.pre_ads_syms is not None
    )
    pos = (
        np.vstack([slab_scratch.slab_pos, slab_scratch.pre_ads_pos])
        if has_pre and slab_scratch.pre_ads_pos is not None
        else slab_scratch.slab_pos
    )
    syms = list(slab_scratch.slab_syms)
    cov_r: np.ndarray | None = slab_scratch.slab_cov_r
    vdw_r: np.ndarray | None = slab_scratch.slab_vdw_r if include_vdw else None
    if has_pre and slab_scratch.pre_ads_syms is not None:
        syms.extend(slab_scratch.pre_ads_syms)
        cov_r = (
            np.concatenate([slab_scratch.slab_cov_r, slab_scratch.pre_ads_cov_r])
            if slab_scratch.slab_cov_r is not None
            and slab_scratch.pre_ads_cov_r is not None
            else None
        )
        if include_vdw:
            vdw_r = (
                np.concatenate([slab_scratch.slab_vdw_r, slab_scratch.pre_ads_vdw_r])
                if slab_scratch.slab_vdw_r is not None
                and slab_scratch.pre_ads_vdw_r is not None
                else None
            )
    return pos, syms, cov_r, vdw_r


def _saturation_exclude_count(
    slab: Atoms,
    slab_for_sites: Atoms | None,
) -> int | None:
    """Prefix length of substrate atoms when *slab* has pre-adsorbed suffix."""
    if slab_for_sites is None:
        return None
    n = len(slab_for_sites)
    if n >= len(slab):
        return None
    return n


def _build_slab_distance_scratch(
    slab: Atoms,
    exclude_n: int | None,
    mat_type: str,
    *,
    include_vdw: bool = False,
    pose_cache: _PoseBatchCache | None = None,
) -> geom._SlabDistanceScratch:
    """Build the invariant slab-side slice used across candidate validations."""
    is_full = exclude_n is not None
    cached_ok = pose_cache is not None and pose_cache_matches_slab(
        pose_cache, slab, full=is_full
    )
    all_pos = (
        (pose_cache.full_positions if is_full else pose_cache.positions)
        if cached_ok and pose_cache is not None
        else None
    )
    all_syms = (
        (pose_cache.full_symbols if is_full else pose_cache.symbols)
        if cached_ok and pose_cache is not None
        else None
    )
    all_cov = (
        (pose_cache.full_cov_r if is_full else pose_cache.slab_cov_r)
        if cached_ok and pose_cache is not None
        else None
    )
    if all_pos is None or all_syms is None or all_cov is None:
        all_pos = np.asarray(slab.get_positions(), dtype=float)
        all_syms = list(slab.get_chemical_symbols())
        all_cov = tabulated_radii(all_syms, kind="covalent")
    all_vdw: np.ndarray | None = None
    if include_vdw:
        cached_vdw = (
            (pose_cache.full_vdw_r if is_full else pose_cache.slab_vdw_r)
            if cached_ok and pose_cache is not None
            else None
        )
        all_vdw = (
            cached_vdw
            if cached_vdw is not None
            else tabulated_radii(all_syms, kind="vdw")
        )
    cell = (
        pose_cache.cell
        if cached_ok and pose_cache is not None and pose_cache.cell is not None
        else np.asarray(slab.get_cell(), dtype=float)
    )
    cached_nums = (
        (pose_cache.full_numbers if is_full else pose_cache.slab_numbers)
        if cached_ok and pose_cache is not None
        else None
    )
    slab_numbers = (
        cached_nums.copy()
        if cached_nums is not None
        else np.asarray(slab.numbers, dtype=int).copy()
    )
    pre_ads_pos: np.ndarray | None = None
    pre_ads_syms: list[str] | None = None
    pre_ads_cov_r: np.ndarray | None = None
    pre_ads_vdw_r: np.ndarray | None = None
    if exclude_n is not None:
        slab_pos, pre_ads_pos = all_pos[:exclude_n], all_pos[exclude_n:]
        slab_syms, pre_ads_syms = all_syms[:exclude_n], all_syms[exclude_n:]
        slab_cov_r, pre_ads_cov_r = all_cov[:exclude_n], all_cov[exclude_n:]
        slab_vdw_r = all_vdw[:exclude_n] if all_vdw is not None else None
        pre_ads_vdw_r = all_vdw[exclude_n:] if all_vdw is not None else None
    else:
        slab_pos, slab_syms, slab_cov_r, slab_vdw_r = (
            all_pos,
            all_syms,
            all_cov,
            all_vdw,
        )
    return geom._SlabDistanceScratch(
        slab_pos=slab_pos,
        cell=cell,
        pbc=material_aware_pbc(mat_type),
        slab_syms=slab_syms,
        slab_cov_r=slab_cov_r,
        slab_vdw_r=slab_vdw_r,
        pre_ads_pos=pre_ads_pos,
        pre_ads_syms=pre_ads_syms,
        pre_ads_cov_r=pre_ads_cov_r,
        pre_ads_vdw_r=pre_ads_vdw_r,
        slab_numbers=slab_numbers,
    )


def _ensure_slab_distance_scratch(
    slab: Atoms,
    slab_for_sites: Atoms | None,
    mat_type: str,
    slab_scratch: geom._SlabDistanceScratch | None,
    *,
    include_vdw: bool = False,
) -> tuple[int | None, geom._SlabDistanceScratch]:
    """Return ``(exclude_n, slab_scratch)``, rebuilding when missing or stale."""
    exclude_n = _saturation_exclude_count(slab, slab_for_sites)
    if slab_scratch is None or not _slab_scratch_matches(
        slab, exclude_n, mat_type, slab_scratch
    ):
        slab_scratch = _build_slab_distance_scratch(
            slab, exclude_n, mat_type, include_vdw=include_vdw
        )
    elif include_vdw:
        need_sub_vdw = slab_scratch.slab_vdw_r is None
        has_pre = (
            slab_scratch.pre_ads_pos is not None and slab_scratch.pre_ads_pos.size > 0
        )
        need_pre_vdw = has_pre and slab_scratch.pre_ads_vdw_r is None
        if need_sub_vdw or need_pre_vdw:
            slab_scratch = dataclasses.replace(
                slab_scratch,
                slab_vdw_r=(
                    tabulated_radii(slab_scratch.slab_syms, kind="vdw")
                    if need_sub_vdw
                    else slab_scratch.slab_vdw_r
                ),
                pre_ads_vdw_r=(
                    tabulated_radii(
                        slab_scratch.pre_ads_syms
                        if slab_scratch.pre_ads_syms is not None
                        else list(slab.get_chemical_symbols()[exclude_n:]),
                        kind="vdw",
                    )
                    if need_pre_vdw
                    else slab_scratch.pre_ads_vdw_r
                ),
            )
    return exclude_n, slab_scratch


def _validate_posed_adsorbate(
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    slab_for_sites: Atoms | None = None,
    material_type: str,
    slab_scratch: geom._SlabDistanceScratch | None = None,
    mol_cov_r: np.ndarray | None = None,
    mol_vdw_r: np.ndarray | None = None,
    dists_out: list[np.ndarray] | None = None,
    _scratch_verified: bool = False,
) -> str | None:
    """Run distance, adsorbate–adsorbate disconnect, and optional contact-quality checks."""
    if _scratch_verified and slab_scratch is not None:
        exclude_n = _saturation_exclude_count(slab, slab_for_sites)
    else:
        exclude_n, slab_scratch = _ensure_slab_distance_scratch(
            slab,
            slab_for_sites,
            material_type,
            slab_scratch,
            include_vdw=bool(config.reject_vdw_overlaps),
        )

    _mol_pos, _slab_pos, _mol_syms, _slab_syms, _cell, _pbc, dists = (
        geom._mol_slab_contact_arrays(
            adsorbate,
            slab,
            material_type=material_type,
            exclude_slab_atoms=exclude_n,
            slab_scratch=slab_scratch,
            _scratch_verified=True,
        )
    )
    if dists_out is not None:
        dists_out.append(dists)
    resolved_mol_cov_r = (
        radii_or_cached(_mol_syms, mol_cov_r, kind="covalent") if _mol_syms else None
    )
    resolved_mol_vdw_r = (
        radii_or_cached(_mol_syms, mol_vdw_r, kind="vdw")
        if config.reject_vdw_overlaps and _mol_syms
        else mol_vdw_r
    )
    ok, _, dist_reason = geom.check_initial_placement_distance(
        adsorbate,
        slab,
        min_distance=config.min_initial_distance,
        min_contact_ratio=config.min_contact_ratio,
        max_initial_distance=config.max_initial_distance,
        reject_vdw_overlaps=config.reject_vdw_overlaps,
        vdw_overlap_scale=config.vdw_overlap_scale,
        exclude_slab_atoms=exclude_n,
        material_type=material_type,
        pairwise_distances=dists,
        slab_scratch=slab_scratch,
        mol_cov_r=resolved_mol_cov_r,
        mol_vdw_r=resolved_mol_vdw_r,
        _scratch_verified=True,
    )
    if not ok:
        return dist_reason

    if (
        exclude_n is not None
        and slab_scratch.pre_ads_pos is not None
        and len(slab_scratch.pre_ads_pos) > 0
        and len(_mol_pos) > 0
        and resolved_mol_cov_r is not None
    ):
        pre_syms = (
            slab_scratch.pre_ads_syms
            if slab_scratch.pre_ads_syms is not None
            else list(slab.get_chemical_symbols()[exclude_n:])
        )
        pre_cov_r = radii_or_cached(
            pre_syms,
            slab_scratch.pre_ads_cov_r,
            kind="covalent",
        )
        pre_dists = geom._mol_slab_pairwise_distances(
            _mol_pos,
            slab_scratch.pre_ads_pos,
            slab_scratch.cell,
            slab_scratch.pbc,
        )
        if bool(
            np.any(
                within_cutoff(
                    pre_dists,
                    substrate_floor_thresholds(
                        resolved_mol_cov_r,
                        pre_cov_r,
                        scale=float(config.connectivity_multiplier),
                        absolute_floor=float(config.min_initial_distance),
                    ),
                )
            )
        ):
            return "adsorbate_overlap"
        if config.reject_vdw_overlaps and resolved_mol_vdw_r is not None:
            pre_vdw_r = radii_or_cached(
                pre_syms,
                slab_scratch.pre_ads_vdw_r,
                kind="vdw",
            )
            if bool(
                np.any(
                    within_cutoff(
                        pre_dists,
                        pair_thresholds(
                            resolved_mol_vdw_r,
                            pre_vdw_r,
                            float(config.vdw_overlap_scale),
                        ),
                    )
                )
            ):
                return "vdw_overlap"

    if config.strict_initial_placement or config.require_multiple_contact:
        contact_ok, contact_reason = geom.check_initial_contact_quality(
            adsorbate,
            slab,
            strict_initial_placement=config.strict_initial_placement,
            require_multiple_contact=config.require_multiple_contact,
            max_closest_approach=float(config.max_closest_approach),
            min_contact_atoms=int(config.min_contact_atoms),
            contact_covalent_scale=float(config.contact_covalent_scale),
            exclude_slab_atoms=exclude_n,
            material_type=material_type,
            pairwise_distances=dists,
            slab_scratch=slab_scratch,
            mol_cov_r=resolved_mol_cov_r,
            _scratch_verified=True,
        )
        if not contact_ok:
            return contact_reason

    return None
