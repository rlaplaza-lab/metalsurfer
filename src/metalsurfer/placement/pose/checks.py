"""Pose validation and slab distance scratch helpers."""

import dataclasses

import numpy as np
from ase import Atoms

from ...config import AdsorptionConfig
from .. import geometry as geom
from .._material import material_aware_pbc
from ..cutoffs import pair_thresholds, radii_or_cached, tabulated_radii, within_cutoff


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
    else:
        slab_pos = all_pos
        slab_syms = all_syms
        pre_ads_pos = None
        pre_ads_syms = None
        pre_ads_cov_r = None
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
    )


def _ensure_slab_distance_scratch(
    slab: Atoms,
    slab_for_sites: Atoms | None,
    mat_type: str,
    slab_scratch: geom._SlabDistanceScratch | None,
    *,
    include_vdw: bool = False,
) -> tuple[int | None, geom._SlabDistanceScratch]:
    """Return ``(exclude_n, slab_scratch)``, rebuilding when missing or PBC differs."""
    exclude_n = _saturation_exclude_count(slab, slab_for_sites)
    if slab_scratch is None or slab_scratch.pbc != material_aware_pbc(mat_type):
        slab_scratch = _build_slab_distance_scratch(
            slab, exclude_n, mat_type, include_vdw=include_vdw
        )
    elif include_vdw and slab_scratch.slab_vdw_r is None:
        slab_scratch = dataclasses.replace(
            slab_scratch,
            slab_vdw_r=tabulated_radii(slab_scratch.slab_syms, kind="vdw"),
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
) -> str | None:
    """Run distance, adsorbate–adsorbate disconnect, and optional contact-quality checks.

    Order:

    1. Always: covalent floor ``max(min_initial_distance, covalent_sum *
       min_contact_ratio)``, optional ``max_initial_distance``, then optional
       van der Waals overlap when ``reject_vdw_overlaps`` is set.
    2. Under coverage: adsorbate–adsorbate disconnection via the shared
       connectivity rule (``connectivity_multiplier``).
    3. Only when ``strict_initial_placement`` or ``require_multiple_contact``:
       contact quality (closest approach, contact count, then variance).

    Returns a failure reason token, or ``None`` when the placement is accepted.
    Callers with a resolved placement context should pass ``ctx.mat_type``.

    The mol↔slab MIC distance matrix is computed **once** and reused for the
    distance gate and the contact-quality gate.  When *slab_scratch* is provided,
    the slab side is reused from it instead of re-slicing the ASE ``Atoms``.
    """
    mat_type = material_type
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
        )
    )
    mol_cov_r = tabulated_radii(_mol_syms, kind="covalent") if _mol_syms else None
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
        mol_cov_r=mol_cov_r,
    )
    if not ok:
        return dist_reason

    if (
        exclude_n is not None
        and slab_scratch.pre_ads_pos is not None
        and len(slab_scratch.pre_ads_pos) > 0
        and len(_mol_pos) > 0
        and mol_cov_r is not None
    ):
        pre_cov_r = radii_or_cached(
            _scratch_pre_ads_syms(slab_scratch, slab, exclude_n),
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
                    pair_thresholds(
                        mol_cov_r, pre_cov_r, float(config.connectivity_multiplier)
                    ),
                )
            )
        ):
            return "adsorbate_overlap"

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
            mol_cov_r=mol_cov_r,
        )
        if not contact_ok:
            return contact_reason

    return None
