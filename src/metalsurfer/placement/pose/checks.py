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


def _scratch_pre_ads_syms(
    slab_scratch: geom._SlabDistanceScratch,
    slab: Atoms,
    exclude_n: int | None = None,
) -> list[str]:
    """Return cached pre-adsorbate symbols or slice them from *slab*."""
    if slab_scratch.pre_ads_syms is not None:
        return slab_scratch.pre_ads_syms
    start = len(slab_scratch.slab_pos) if exclude_n is None else exclude_n
    return list(slab.get_chemical_symbols()[start:])


def _scratch_all_fixed_syms_and_cov(
    slab_scratch: geom._SlabDistanceScratch,
    slab: Atoms,
) -> tuple[list[str], np.ndarray | None]:
    """Return combined ``(fixed_syms, fixed_cov_r_or_none)`` across substrate and pre-adsorbates."""
    all_syms = list(slab_scratch.slab_syms)
    all_cov_r: np.ndarray | None = slab_scratch.slab_cov_r
    if slab_scratch.pre_ads_pos is not None and slab_scratch.pre_ads_pos.size > 0:
        all_syms.extend(_scratch_pre_ads_syms(slab_scratch, slab))
        if (
            slab_scratch.slab_cov_r is not None
            and slab_scratch.pre_ads_cov_r is not None
        ):
            all_cov_r = np.concatenate(
                [slab_scratch.slab_cov_r, slab_scratch.pre_ads_cov_r]
            )
        else:
            all_cov_r = None
    return all_syms, all_cov_r


def _scratch_all_fixed_vdw(
    slab_scratch: geom._SlabDistanceScratch,
) -> np.ndarray | None:
    """Return concatenated fixed-atom vdW radii across substrate and pre-adsorbates, or ``None``."""
    if slab_scratch.slab_vdw_r is None:
        return None
    if slab_scratch.pre_ads_pos is not None and slab_scratch.pre_ads_pos.size > 0:
        if slab_scratch.pre_ads_vdw_r is None:
            return None
        return np.concatenate([slab_scratch.slab_vdw_r, slab_scratch.pre_ads_vdw_r])
    return slab_scratch.slab_vdw_r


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
) -> geom._SlabDistanceScratch:
    """Build the invariant slab-side slice used across candidate validations."""
    all_syms = list(slab.get_chemical_symbols())
    all_pos = np.asarray(slab.get_positions(), dtype=float)
    if exclude_n is not None:
        slab_pos = all_pos[:exclude_n]
        slab_syms = all_syms[:exclude_n]
        pre_ads_pos = all_pos[exclude_n:]
        pre_syms_list = all_syms[exclude_n:]
        pre_ads_syms: list[str] | None = pre_syms_list
        pre_ads_cov_r = tabulated_radii(pre_syms_list, kind="covalent")
        pre_ads_vdw_r = (
            tabulated_radii(pre_syms_list, kind="vdw") if include_vdw else None
        )
    else:
        slab_pos = all_pos
        slab_syms = all_syms
        pre_ads_pos = None
        pre_ads_syms = None
        pre_ads_cov_r = None
        pre_ads_vdw_r = None
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc(mat_type)
    slab_cov_r = tabulated_radii(slab_syms, kind="covalent")
    slab_vdw_r = tabulated_radii(slab_syms, kind="vdw") if include_vdw else None
    return geom._SlabDistanceScratch(
        slab_pos=slab_pos,
        cell=cell,
        pbc=pbc,
        slab_syms=slab_syms,
        slab_cov_r=slab_cov_r,
        slab_vdw_r=slab_vdw_r,
        pre_ads_pos=pre_ads_pos,
        pre_ads_syms=pre_ads_syms,
        pre_ads_cov_r=pre_ads_cov_r,
        pre_ads_vdw_r=pre_ads_vdw_r,
        slab_numbers=np.asarray(slab.numbers, dtype=int).copy(),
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
                        _scratch_pre_ads_syms(slab_scratch, slab, exclude_n),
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
    mat_type = material_type
    if _scratch_verified and slab_scratch is not None:
        exclude_n = _saturation_exclude_count(slab, slab_for_sites)
    else:
        exclude_n, slab_scratch = _ensure_slab_distance_scratch(
            slab,
            slab_for_sites,
            mat_type,
            slab_scratch,
            include_vdw=bool(config.reject_vdw_overlaps),
        )

    _mol_pos, _slab_pos, _mol_syms, _slab_syms, _cell, _pbc, dists = (
        geom._mol_slab_contact_arrays(
            adsorbate,
            slab,
            material_type=mat_type,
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
    ok, _, dist_reason = geom.check_initial_placement_distance(
        adsorbate,
        slab,
        min_distance=config.min_initial_distance,
        min_contact_ratio=config.min_contact_ratio,
        max_initial_distance=config.max_initial_distance,
        reject_vdw_overlaps=config.reject_vdw_overlaps,
        vdw_overlap_scale=config.vdw_overlap_scale,
        exclude_slab_atoms=exclude_n,
        material_type=mat_type,
        pairwise_distances=dists,
        slab_scratch=slab_scratch,
        mol_cov_r=resolved_mol_cov_r,
        mol_vdw_r=mol_vdw_r,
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
        pre_syms = _scratch_pre_ads_syms(slab_scratch, slab, exclude_n)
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
        if config.reject_vdw_overlaps:
            resolved_mol_vdw_r = radii_or_cached(_mol_syms, mol_vdw_r, kind="vdw")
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
            material_type=mat_type,
            pairwise_distances=dists,
            slab_scratch=slab_scratch,
            mol_cov_r=resolved_mol_cov_r,
            _scratch_verified=True,
        )
        if not contact_ok:
            return contact_reason

    return None
