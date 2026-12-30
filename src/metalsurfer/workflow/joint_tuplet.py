"""Joint n-adsorbate screening for n-tuplet saturation steps.

Each trial is an exact-*n* clash-free config: CPU placement builds packs,
TorchSim relaxes all *n* adsorbates together, and the step commits the best
binding pack (no single-adsorbate screen / single-winner fallback). Stored
``energy_adsorption`` is per molecule (``E_ads_total / n``); ranking uses
``Ω_tuplet``. BO (homogeneous path) proposes joint configs from the
single-site surrogate and records shared ``Ω/n`` labels.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from ase import Atoms

from .._geom_pbc import minimum_image_cartesian_delta
from .._logging import log_context
from .._utils import cell_has_volume
from ..config import AdsorptionConfig
from ..filters import (
    _ReferenceFingerprint,
    check_decomposition,
    compile_reference_fingerprint,
)
from ..ml.features import extract_descriptor_features
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    PlacementDescriptor,
    ReferenceEnergies,
    ScreeningResult,
    saturation_molecule_label,
)
from ..placement._constants import _MERGED_SITE_DIST_TOL_ANG
from ..placement._material import material_aware_pbc
from ..placement.generators import log_site_sample
from ..placement.geometry import SiteNeighborTable
from ..placement.site_context import SiteContext, site_context_for_sampling
from ..placement.site_coords import _normals_distinct
from ..placement.site_types import Site
from ..reporting import (
    FailureSummary,
    PlacementFailure,
)
from ..surface_prep import Substrate
from .bayesian import (
    _bo_failure_penalty,
    _BOAcquisitionState,
    _pack_bo_outputs,
    _prepare_bo_screening_context,
    _resolve_bo_empty_failure,
    _TransferRoundState,
    run_bo_acquisition_loop,
)
from .composite import (
    _build_neighbor_table_from_fragments,
    _catalog_site_geometry,
    _ContactMotif,
    _FragCache,
    _fragment_of,
    _FrameCache,
    _grow_packed_group,
    _make_packing_context,
    _maybe_slab_rescue_cloud,
    _MotifHistory,
    _neighbor_table_for_poses,
    _record_motifs,
    _resolve_catalog_neighbor_table,
    _SlabRescueCloud,
    _SpeciesPairKey,
    assemble_joint_config_groups,
    assemble_quota_joint_configs,
    evaluate_composite_batch,
)
from .placement_fill import fill_materialized_placements
from .shared import (
    PlacementFailureEvent,
    ScreeningPrepareRequest,
    _adsorbate_unit_count_ok,
    _build_surface_reference_slab,
    _classify_relaxation_failure,
    _combine_slab_adsorbate,
    _failure_reason_counts,
    _missing_molecule_reference,
    _summarize_failure_events,
    adsorption_ranking_energy,
    joint_config_ranking_energy,
    omega_sort_key,
    require_num_placements,
    require_saturation_activity,
    require_saturation_omega_shift,
    resolve_saturation_activities,
    resolve_saturation_omega_shifts,
)

logger = logging.getLogger(__name__)

__all__ = [
    "JointTupletScreenOutcome",
    "commit_best_joint_config",
    "enumerate_tuplet_compositions",
    "joint_config_ranking_energy",
    "joint_winning_molecule_label",
    "process_joint_tuplet_bayesian",
    "screen_joint_tuplet_homogeneous",
    "screen_joint_tuplet_multi",
]

TopologyCheck = Callable[[Atoms, list[str], list[tuple[int, int]]], tuple[bool, str]]


@dataclass
class JointTupletScreenOutcome:
    """Return value for joint n-adsorbate saturation screening."""

    valid_configs: list[list[ScreeningResult]]
    flat_results: list[ScreeningResult]
    failure_summary: FailureSummary | None = None
    bo_memory: BOStepMemory | None = None
    transfer_info: BOTransferInfo | None = None
    slots_by_molecule: dict[str, int] | None = None
    per_molecule_failures: dict[str, FailureSummary] = field(default_factory=dict)


@dataclass
class _JointBOPackingState:
    """Mutable cross-batch packing state for joint BO anchor expansion."""

    count_phase: int = 0
    seen_motifs: _MotifHistory = field(default_factory=dict)
    frag_cache: _FragCache = field(default_factory=dict)
    frame_cache: _FrameCache = field(default_factory=dict)
    fallback_resolved: bool = False
    fallback_table: SiteNeighborTable | None = None
    slab_cloud_resolved: bool = False
    slab_cloud: _SlabRescueCloud | None = None


def _slots_by_molecule(
    compositions: Sequence[Mapping[str, int]],
    budgets: Sequence[int],
    active_molecules: Sequence[str],
) -> dict[str, int]:
    """Total pose slots allocated per species across funded compositions."""
    slots: dict[str, int] = dict.fromkeys(active_molecules, 0)
    for quotas, n_share in zip(compositions, budgets, strict=True):
        if n_share <= 0:
            continue
        for mol, count in quotas.items():
            slots[mol] += int(count) * int(n_share)
    return slots


def joint_winning_molecule_label(group: Sequence[ScreeningResult]) -> str:
    """Species label for a committed joint pack.

    Returns ``"+"``-joined species names in pack order, preserving duplicates
    (e.g. ``"A"``, ``"A+A"``, ``"A+A+B"``).
    """
    if not group:
        raise ValueError("joint winning label requires a non-empty group")
    return "+".join(row.molecule for row in group)


def enumerate_tuplet_compositions(
    molecules: Sequence[str],
    n: int,
) -> list[dict[str, int]]:
    """All non-negative integer count maps with ``sum(counts) == n``.

    Molecule order is preserved from *molecules*. Empty *molecules* yields
    ``[{}]`` only when *n* is 0.
    """
    names = list(molecules)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if not names:
        return [{}] if n == 0 else []
    if len(names) == 1:
        return [{names[0]: int(n)}]

    compositions: list[dict[str, int]] = []

    def _recurse(remaining: int, index: int, current: dict[str, int]) -> None:
        if index == len(names) - 1:
            current[names[index]] = remaining
            compositions.append(dict(current))
            return
        for count in range(remaining + 1):
            current[names[index]] = count
            _recurse(remaining - count, index + 1, current)

    _recurse(int(n), 0, {})
    return compositions


def _composition_funding_order(
    compositions: Sequence[Mapping[str, int]],
    molecules: Sequence[str],
) -> list[int]:
    """Return indices with each species' pure pack first, then mixed packs."""
    names = list(molecules)
    pure_indices: list[int] = []
    for mol in names:
        for i, counts in enumerate(compositions):
            if int(counts.get(mol, 0)) > 0 and all(
                int(counts.get(other, 0)) == 0 for other in names if other != mol
            ):
                pure_indices.append(i)
                break
    pure_set = set(pure_indices)
    mixed_indices = [i for i in range(len(compositions)) if i not in pure_set]
    return pure_indices + mixed_indices


def _equal_split_budget(total: int, n_parts: int) -> list[int]:
    """Largest-remainder equal split; zero shares allowed when ``total < n_parts``."""
    if n_parts <= 0:
        raise ValueError(f"n_parts must be positive, got {n_parts}")
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    base, rem = divmod(total, n_parts)
    return [base + (1 if i < rem else 0) for i in range(n_parts)]


def _composition_budgets(
    compositions: Sequence[Mapping[str, int]],
    molecules: Sequence[str],
    n_configs: int,
) -> list[int]:
    """Per-composition joint-config shares; pures funded before mixtures."""
    order = _composition_funding_order(compositions, molecules)
    shares_in_order = _equal_split_budget(int(n_configs), len(compositions))
    budgets = [0] * len(compositions)
    for share_i, comp_i in enumerate(order):
        budgets[comp_i] = shares_in_order[share_i]
    return budgets


def commit_best_joint_config(
    valid_configs: Sequence[Sequence[ScreeningResult]],
    *,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    omega_shift_by_molecule: Mapping[str, float] | None = None,
) -> tuple[ScreeningResult | None, list[ScreeningResult], list[ScreeningResult]]:
    """Return ``(pool_best, committed, ranked_group)`` for the best joint config.

    ``committed`` is empty when no config binds (Ω ≥ 0). ``ranked_group`` is
    always the Ω-best pack (for logging unbound steps). ``pool_best`` is the
    best-ranked unit in that pack (for step bookkeeping).
    """
    if not valid_configs:
        return None, [], []

    def _group_key(
        group: Sequence[ScreeningResult],
    ) -> tuple[float, int, tuple[str, ...]]:
        return (
            joint_config_ranking_energy(
                group,
                activity_by_molecule=activity_by_molecule,
                temperature=temperature,
                pressure=pressure,
                omega_shift_by_molecule=omega_shift_by_molecule,
            ),
            min((r.placement_id for r in group), default=0),
            tuple(r.molecule for r in group),
        )

    best_key, raw_best = min(
        ((_group_key(g), g) for g in valid_configs),
        key=lambda item: item[0],
    )
    best_group = list(raw_best)
    pool_best = min(
        best_group,
        key=omega_sort_key(
            activity_by_molecule,
            temperature,
            pressure,
            omega_shift_by_molecule=omega_shift_by_molecule,
        ),
    )
    return pool_best, ([] if best_key[0] >= 0 else best_group), best_group


def _unrelaxed_pose_stub(
    *,
    combined: Atoms,
    placement_id: int,
    descriptor: PlacementDescriptor,
    molecule_name: str,
    E_slab: float,
    E_mol: float,
    slab_size: int,
) -> ScreeningResult:
    """Placement-only row before joint TorchSim relaxation."""
    return ScreeningResult(
        molecule=molecule_name,
        placement_id=placement_id,
        energy_adslab=E_slab + E_mol,
        energy_slab=E_slab,
        energy_adsorbate=E_mol,
        energy_adsorption=0.0,
        atoms=combined,
        slab_size=slab_size,
        distance=0.0,
        placement_descriptor=descriptor,
    )


def _materialize_pose_pool(
    *,
    smiles: str,
    molecule_name: str,
    slab: Substrate,
    base_slab: Atoms,
    conformers: list[Atoms],
    conformer_energies: list[float] | None,
    config: AdsorptionConfig,
    site_context: SiteContext,
    E_slab: float,
    E_mol: float,
    pool_size: int,
    site_base: Atoms | None = None,
    slab_for_sites: Atoms | None = None,
    resolved_site_context_out: list[SiteContext] | None = None,
    generation_failure_out: list[tuple[int, dict[str, int]]] | None = None,
) -> list[ScreeningResult]:
    site_ref = site_base if site_base is not None else base_slab
    ref_slab = (
        slab_for_sites
        if slab_for_sites is not None
        else _build_surface_reference_slab(
            slab.atoms, site_ref, material_type=slab.material_type
        )
    )
    fill = fill_materialized_placements(
        conformers=conformers,
        slab_for_sites=ref_slab,
        config=replace(config, num_placements=pool_size),
        smiles=smiles,
        site_context=site_context,
        slab_atoms=slab.atoms,
        calculator=None,
        material_type=slab.material_type,
        conformer_energies=conformer_energies,
    )
    _summarize_failure_events(
        fill.failures,
        label=f"{molecule_name} joint placement generation",
    )
    if resolved_site_context_out is not None and fill.site_context is not None:
        resolved_site_context_out.append(fill.site_context)
    if generation_failure_out is not None:
        generation_failure_out.append(
            (
                fill.n_specs_attempted,
                _failure_reason_counts(fill.failures, stage="generation"),
            )
        )
    slab_size = len(slab.atoms)
    return [
        _unrelaxed_pose_stub(
            combined=combined,
            placement_id=pid,
            descriptor=desc,
            molecule_name=molecule_name,
            E_slab=E_slab,
            E_mol=E_mol,
            slab_size=slab_size,
        )
        for combined, pid, desc in zip(
            fill.combined, fill.placement_ids, fill.descriptors, strict=True
        )
    ]


def _composite_failure_stage(reason: str) -> str:
    """Map a stage-prefixed composite failure string to a BO penalty stage."""
    if reason == "optimizer_returned_none":
        return "optimization"
    if reason.startswith("energy_cap:"):
        return "energy_cap"
    if reason.startswith("topology:"):
        return "filter"
    return "validation"


def _composite_failure_stats(failures: Sequence[str]) -> tuple[int, int]:
    """Return ``(n_optimizer_failed, n_topology_failures)`` for *failures*."""
    n_opt_failed = sum(1 for f in failures if f == "optimizer_returned_none")
    n_topology = sum(1 for f in failures if f.startswith("topology:"))
    return n_opt_failed, n_topology


def _classify_composite_failure(
    failures: Sequence[str],
    *,
    n_configs: int,
    n_attempted: int | None = None,
) -> FailureSummary:
    n_opt_failed, n_topology = _composite_failure_stats(failures)
    n_non_opt = max(len(failures), n_configs) - n_opt_failed
    return _classify_relaxation_failure(
        n_attempted=n_configs if n_attempted is None else int(n_attempted),
        n_initial=n_configs,
        n_opt_failed=n_opt_failed,
        validation_failures=dict(Counter(failures)),
        all_topology=(n_topology > 0 and n_topology == n_non_opt),
        n_topology_failures=n_topology,
    )


def _summarize_composite_failures(failures: Sequence[str], *, label: str) -> None:
    _summarize_failure_events(
        [PlacementFailureEvent(0, _composite_failure_stage(f), f) for f in failures],
        label=label,
    )


def _relax_groups(
    groups: Sequence[Sequence[ScreeningResult]],
    *,
    slab_atoms: Atoms,
    base_slab: Atoms,
    ts_model: object,
    config: AdsorptionConfig,
    material_type: str,
    E_slab: float,
    topology_check: TopologyCheck | None,
    log_prefix: str,
    slots_by_molecule: dict[str, int] | None = None,
    site_base: Atoms | None = None,
    surface_type: str = "manual",
    molecule_name: str | None = None,
    per_molecule_failures: Mapping[str, FailureSummary] | None = None,
    debug_sites_step: int | None = None,
) -> JointTupletScreenOutcome:
    mol_failures = dict(per_molecule_failures) if per_molecule_failures else {}

    def _fill_unpacked_slot_failures(excluded: set[str]) -> None:
        if slots_by_molecule is None:
            return
        for mol, slots in slots_by_molecule.items():
            if slots > 0 and mol not in excluded and mol not in mol_failures:
                mol_failures[mol] = PlacementFailure(
                    n_placements_attempted=slots,
                    n_initial_placements=0,
                )

    if not groups:
        _fill_unpacked_slot_failures(set())
        return JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=PlacementFailure(
                n_placements_attempted=require_num_placements(config),
                n_initial_placements=0,
            ),
            slots_by_molecule=slots_by_molecule,
            per_molecule_failures=mol_failures,
        )
    batch = evaluate_composite_batch(
        groups,
        slab_atoms=slab_atoms,
        base_slab=base_slab,
        ts_model=ts_model,
        config=config,
        material_type=material_type,
        E_slab=E_slab,
        topology_check=topology_check,
        log_prefix=log_prefix,
        site_base=site_base,
        surface_type=surface_type,
        molecule_name=molecule_name,
        debug_sites_step=debug_sites_step,
    )
    _summarize_composite_failures(
        batch.failures, label=f"{molecule_name or 'joint'} composite relaxation"
    )
    succeeded_mols = {row.molecule for group in batch.valid for row in group}
    failed_reasons_by_mol: dict[str, list[str]] = defaultdict(list)
    for failed_group, reason in batch.failed_groups:
        for mol in {row.molecule for row in failed_group}:
            failed_reasons_by_mol[mol].append(reason)
    for mol, mol_reasons in failed_reasons_by_mol.items():
        if mol in succeeded_mols or mol in mol_failures:
            continue
        if slots_by_molecule is not None and slots_by_molecule.get(mol, 0) <= 0:
            continue
        mol_failures[mol] = _classify_composite_failure(
            mol_reasons,
            n_configs=len(mol_reasons),
            n_attempted=(
                max(len(mol_reasons), int(slots_by_molecule.get(mol, 0)))
                if slots_by_molecule is not None
                else len(mol_reasons)
            ),
        )
    packed_mols = {row.molecule for group in groups for row in group}
    _fill_unpacked_slot_failures(
        packed_mols | succeeded_mols | set(failed_reasons_by_mol)
    )
    requested_total = (
        config.num_placements if config.num_placements is not None else len(groups)
    )
    failure_summary = (
        None
        if batch.valid
        else _classify_composite_failure(
            batch.failures,
            n_configs=len(groups),
            n_attempted=max(len(groups), int(requested_total)),
        )
    )
    return JointTupletScreenOutcome(
        valid_configs=batch.valid,
        flat_results=[row for group in batch.valid for row in group],
        failure_summary=failure_summary,
        slots_by_molecule=slots_by_molecule,
        per_molecule_failures=mol_failures,
    )


def screen_joint_tuplet_homogeneous(
    *,
    smiles: str,
    molecule_name: str,
    current_slab: Substrate,
    ref_step: ReferenceEnergies,
    ts_model: object,
    config: AdsorptionConfig,
    base_slab: Atoms,
    E_slab: float,
    symmetry_broken: bool,
    conformers: list[Atoms],
    conformer_energies: list[float] | None,
    site_context: SiteContext | None,
    topology_check: TopologyCheck | None = None,
    log_prefix: str = "",
    site_base: Atoms | None = None,
    surface_type: str = "manual",
    debug_sites_step: int | None = None,
) -> JointTupletScreenOutcome:
    """CPU placement + batched joint relaxation for one adsorbate species.

    Post-relaxation decomposition and adsorbate unit-count checks are supplied
    by the caller via *topology_check* (for example, saturation builds one via
    ``_joint_topology_check``). When *topology_check* is ``None``, no topology
    or rearrangement filter is applied.
    """
    if ref_step.get_molecule_energy(molecule_name) is None:
        return JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=_missing_molecule_reference(molecule_name, config),
        )

    return screen_joint_tuplet_multi(
        active_molecules=[molecule_name],
        active_smiles={molecule_name: smiles},
        conformer_cache={molecule_name: (conformers, conformer_energies)},
        current_slab=current_slab,
        ref_step=ref_step,
        ts_model=ts_model,
        config=config,
        base_slab=base_slab,
        E_slab=E_slab,
        site_context=site_context,
        symmetry_broken=symmetry_broken,
        topology_check=topology_check,
        log_prefix=log_prefix,
        assemble="exact",
        site_base=site_base,
        surface_type=surface_type,
        debug_sites_step=debug_sites_step,
    )


def _merge_species_site_contexts(
    pools: dict[str, list[ScreeningResult]],
    ctx_by_mol: Mapping[str, SiteContext],
    *,
    base_ctx: SiteContext,
    active_molecules: Sequence[str],
    slab_atoms: Atoms,
    material_type: str,
) -> tuple[SiteContext, dict[str, list[ScreeningResult]]]:
    """Unify per-species site catalogs and remap pose ``site_index`` when they diverge."""
    active_ctxs = [
        ctx_by_mol[mol]
        for mol in active_molecules
        if pools.get(mol) and mol in ctx_by_mol
    ]
    if not active_ctxs:
        return base_ctx, pools
    if len({id(ctx) for ctx in active_ctxs}) == 1:
        return active_ctxs[0], pools
    if all(not ctx.sites for ctx in active_ctxs):
        return base_ctx, pools

    cell = np.asarray(slab_atoms.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(material_type), dtype=bool)
    use_mic = bool(np.any(pbc)) and cell_has_volume(cell)

    merged_sites: list[Site] = []
    index_map: dict[tuple[int, int], int] = {}
    seen_ctx_ids: set[int] = set()
    for ctx in active_ctxs:
        ctx_id = id(ctx)
        if ctx_id in seen_ctx_ids:
            continue
        seen_ctx_ids.add(ctx_id)
        for old_idx, site in enumerate(ctx.sites):
            matched_idx: int | None = None
            for merged_idx, existing in enumerate(merged_sites):
                if existing.site_type != site.site_type or existing.kind != site.kind:
                    continue
                if site.kind != "void" and _normals_distinct(
                    existing.normal, site.normal
                ):
                    continue
                delta = site.xyz - existing.xyz
                if use_mic:
                    delta = minimum_image_cartesian_delta(
                        delta.reshape(1, 3), cell, pbc
                    )[0]
                if float(np.linalg.norm(delta)) <= _MERGED_SITE_DIST_TOL_ANG:
                    matched_idx = merged_idx
                    break
            if matched_idx is None:
                matched_idx = len(merged_sites)
                merged_sites.append(site)
            index_map[(ctx_id, old_idx)] = matched_idx

    merged_ctx = replace(
        base_ctx,
        sites=merged_sites,
        use_sites=bool(merged_sites),
        clustered_sites=None,
    )
    remapped_pools: dict[str, list[ScreeningResult]] = {}
    for mol, pool in pools.items():
        mol_ctx_id = id(ctx_by_mol.get(mol, base_ctx))
        new_pool: list[ScreeningResult] = []
        for pose in pool:
            old_sid = int(pose.placement_descriptor.site_index)
            new_sid = index_map.get((mol_ctx_id, old_sid), old_sid)
            mapped_pose = (
                replace(
                    pose,
                    placement_descriptor=replace(
                        pose.placement_descriptor, site_index=new_sid
                    ),
                )
                if new_sid != old_sid
                else pose
            )
            new_pool.append(mapped_pose)
        remapped_pools[mol] = new_pool
    return merged_ctx, remapped_pools


def _aggregate_empty_pool_failure(
    missing_ref_failure: FailureSummary | None,
    pool_gen_failures: Mapping[str, tuple[int, dict[str, int]]],
    n_configs: int,
) -> FailureSummary:
    """Summarize why every species pose pool is empty."""
    if missing_ref_failure is not None:
        return missing_ref_failure
    if not pool_gen_failures:
        return PlacementFailure(
            n_placements_attempted=n_configs,
            n_initial_placements=0,
        )
    merged_gen: Counter[str] = Counter()
    total_attempted = 0
    for n_att, counts in pool_gen_failures.values():
        total_attempted += n_att
        merged_gen.update(counts)
    return PlacementFailure(
        n_placements_attempted=total_attempted,
        n_initial_placements=0,
        generation_failures=dict(merged_gen),
    )


def screen_joint_tuplet_multi(
    *,
    active_molecules: Sequence[str],
    active_smiles: Mapping[str, str],
    conformer_cache: Mapping[str, tuple[list[Atoms], list[float] | None]],
    current_slab: Substrate,
    ref_step: ReferenceEnergies,
    ts_model: object,
    config: AdsorptionConfig,
    base_slab: Atoms,
    E_slab: float,
    site_context: SiteContext | None,
    symmetry_broken: bool = False,
    topology_check: TopologyCheck | None = None,
    log_prefix: str = "",
    assemble: Literal["quota", "exact"] = "quota",
    site_base: Atoms | None = None,
    surface_type: str = "manual",
    debug_sites_step: int | None = None,
) -> JointTupletScreenOutcome:
    """Joint screening over every species composition of size *n*.

    Each exact-*n* count map across *active_molecules* receives a share of
    ``num_placements``: pure packs are funded first, then mixed packs
    (largest-remainder; a short budget can leave mixtures unfunded). Pose
    pools are sized from the slots each species fills across those shares
    (homogeneous oversample). Valid packs from every composition are ranked
    together by ``Ω_tuplet``.

    ``assemble="exact"`` uses :func:`assemble_joint_config_groups` (homogeneous
    path). Mixed campaigns keep the default ``"quota"`` assembler.

    *base_slab* is the freeze / permanent-substrate reference. Optional
    *site_base* sets the site/occupancy prefix; defaults to *base_slab*.
    Post-relaxation decomposition and adsorbate unit-count checks are supplied
    by the caller via *topology_check* (omitting it skips topology filtering).
    """
    site_ref = site_base if site_base is not None else base_slab
    slab_for_sites = _build_surface_reference_slab(
        current_slab.atoms, site_ref, material_type=current_slab.material_type
    )
    base_ctx: SiteContext = site_context_for_sampling(
        slab_for_sites,
        config,
        site_context,
        material_type=current_slab.material_type,
        symmetry_broken=symmetry_broken,
        full_slab=current_slab.atoms,
    )
    n = config.saturation_molecules_per_step
    n_configs = require_num_placements(config)

    compositions = enumerate_tuplet_compositions(active_molecules, n)
    if not compositions:
        return JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=PlacementFailure(
                n_placements_attempted=0,
                n_initial_placements=0,
            ),
            slots_by_molecule={},
        )

    funding_order = _composition_funding_order(compositions, active_molecules)
    per_comp_budgets = _composition_budgets(
        compositions, active_molecules, int(n_configs)
    )
    oversample = float(config.placement_retry_oversample_max)
    slots_by_mol = _slots_by_molecule(compositions, per_comp_budgets, active_molecules)

    pools: dict[str, list[ScreeningResult]] = {}
    ctx_by_mol: dict[str, SiteContext] = {}
    built_pool_sizes: dict[str, int] = {}
    pool_gen_failures: dict[str, tuple[int, dict[str, int]]] = {}
    mol_energies: dict[str, float] = {}
    missing_ref_failure: FailureSummary | None = None
    per_molecule_failures: dict[str, FailureSummary] = {}
    untried_mols: list[str] = []

    def _build_pool(
        mol: str, pool_size: int, e_mol: float
    ) -> tuple[list[ScreeningResult], SiteContext, tuple[int, dict[str, int]] | None]:
        built_pool_sizes[mol] = max(built_pool_sizes.get(mol, 0), int(pool_size))
        confs, conf_energies = conformer_cache[mol]
        resolved_ctx_out: list[SiteContext] = []
        gen_failure_out: list[tuple[int, dict[str, int]]] = []
        built = _materialize_pose_pool(
            smiles=active_smiles[mol],
            molecule_name=mol,
            slab=current_slab,
            base_slab=base_slab,
            conformers=confs,
            conformer_energies=conf_energies,
            config=config,
            site_context=base_ctx,
            E_slab=E_slab,
            E_mol=e_mol,
            pool_size=pool_size,
            site_base=site_ref,
            slab_for_sites=slab_for_sites,
            resolved_site_context_out=resolved_ctx_out,
            generation_failure_out=gen_failure_out,
        )
        return (
            built,
            resolved_ctx_out[-1] if resolved_ctx_out else base_ctx,
            gen_failure_out[-1] if gen_failure_out else None,
        )

    def _commit_pool(
        mol: str,
        built: list[ScreeningResult],
        resolved_ctx: SiteContext,
        gen_failure: tuple[int, dict[str, int]] | None,
    ) -> None:
        pools[mol] = built
        ctx_by_mol[mol] = resolved_ctx
        if gen_failure is not None:
            pool_gen_failures[mol] = gen_failure

    def _materialize_species(mol: str, slots: int) -> None:
        nonlocal missing_ref_failure
        e_mol = ref_step.get_molecule_energy(mol)
        if e_mol is None:
            ref_fail = _missing_molecule_reference(mol, config)
            missing_ref_failure = ref_fail
            per_molecule_failures[mol] = ref_fail
            pools[mol] = []
            return
        mol_energies[mol] = e_mol
        pool_size = max(1, int(math.ceil(slots * oversample)))
        _commit_pool(mol, *_build_pool(mol, pool_size, e_mol))
        if not pools[mol]:
            n_attempted, gen_failures = pool_gen_failures.get(mol, (pool_size, {}))
            per_molecule_failures[mol] = PlacementFailure(
                n_placements_attempted=n_attempted,
                n_initial_placements=0,
                generation_failures=gen_failures,
            )

    for mol in active_molecules:
        slots = slots_by_mol[mol]
        if slots <= 0:
            pools[mol] = []
            untried_mols.append(mol)
        else:
            _materialize_species(mol, slots)

    def _is_viable(quotas: Mapping[str, int]) -> bool:
        return all(
            len(pools.get(mol, ())) >= int(count)
            for mol, count in quotas.items()
            if int(count) > 0
        )

    # When n_configs < len(active_molecules), unfunded species stayed untried.
    # If funded budgets went unspent, try untried species before giving up.
    if untried_mols and any(
        per_comp_budgets[i] > 0 and not _is_viable(compositions[i])
        for i in range(len(compositions))
    ):
        fallback_slots = max(1, int(n))
        for mol in untried_mols:
            slots_by_mol[mol] = fallback_slots
            _materialize_species(mol, fallback_slots)

    if all(not pools.get(mol) for mol in active_molecules):
        return JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=_aggregate_empty_pool_failure(
                missing_ref_failure, pool_gen_failures, n_configs
            ),
            slots_by_molecule=dict(slots_by_mol),
            per_molecule_failures=per_molecule_failures,
        )

    unspent = sum(
        per_comp_budgets[i]
        for i in range(len(compositions))
        if not _is_viable(compositions[i])
    )
    if unspent > 0:
        old_slots = dict(slots_by_mol)
        viable_order = [i for i in funding_order if _is_viable(compositions[i])]
        if not viable_order:
            merged_gen: Counter[str] = Counter()
            for _n_att, counts in pool_gen_failures.values():
                merged_gen.update(counts)
            for mol, slots in old_slots.items():
                if slots > 0 and mol not in per_molecule_failures:
                    n_att, gen_counts = pool_gen_failures.get(mol, (slots, {}))
                    per_molecule_failures[mol] = PlacementFailure(
                        n_placements_attempted=max(n_att, slots),
                        n_initial_placements=len(pools.get(mol, ())),
                        generation_failures=gen_counts,
                    )
            return JointTupletScreenOutcome(
                valid_configs=[],
                flat_results=[],
                failure_summary=PlacementFailure(
                    n_placements_attempted=n_configs,
                    n_initial_placements=0,
                    generation_failures=dict(merged_gen),
                ),
                slots_by_molecule=old_slots,
                per_molecule_failures=per_molecule_failures,
            )
        per_comp_budgets = [0] * len(compositions)
        for comp_i, share in zip(
            viable_order,
            _equal_split_budget(int(n_configs), len(viable_order)),
            strict=True,
        ):
            per_comp_budgets[comp_i] = share
        slots_by_mol = _slots_by_molecule(
            compositions, per_comp_budgets, active_molecules
        )
        for mol in active_molecules:
            new_slots = slots_by_mol[mol]
            if new_slots <= old_slots.get(mol, 0) or not pools.get(mol):
                continue
            target_pool_size = max(1, int(math.ceil(new_slots * oversample)))
            if len(
                pools[mol]
            ) >= target_pool_size or target_pool_size <= built_pool_sizes.get(mol, 0):
                continue
            topped, topped_ctx, topped_fail = _build_pool(
                mol, target_pool_size, mol_energies[mol]
            )
            if len(topped) > len(pools[mol]):
                _commit_pool(mol, topped, topped_ctx, topped_fail)

    resolved_ctx, pools = _merge_species_site_contexts(
        pools,
        ctx_by_mol,
        base_ctx=base_ctx,
        active_molecules=active_molecules,
        slab_atoms=current_slab.atoms,
        material_type=current_slab.material_type,
    )
    all_pooled = [pose for pool in pools.values() for pose in pool]
    site_ids = [int(pose.placement_descriptor.site_index) for pose in all_pooled]
    positions, types = _catalog_site_geometry(resolved_ctx, site_ids)
    neighbor_table = (
        _neighbor_table_for_poses(
            all_pooled,
            current_slab.atoms,
            current_slab.material_type,
            positions,
            types,
        )
        if all_pooled
        else None
    )
    if assemble == "exact":
        if len(active_molecules) != 1:
            raise ValueError(
                'assemble="exact" requires exactly one active molecule, '
                f"got {list(active_molecules)!r}"
            )
        groups = assemble_joint_config_groups(
            pools[active_molecules[0]],
            n_per_config=n,
            n_configs=n_configs,
            slab_atoms=current_slab.atoms,
            config=config,
            material_type=current_slab.material_type,
            n_substrate=len(site_ref),
            site_positions=positions,
            site_types=types,
            neighbor_table=neighbor_table,
            site_context=resolved_ctx,
        )
    else:
        groups = []
        working_pools: dict[str, list[ScreeningResult]] = {
            mol: list(pool) for mol, pool in pools.items()
        }
        shared_frag_cache: _FragCache = {}
        shared_frame_cache: _FrameCache = {}
        shared_seen_motifs: _MotifHistory = {}
        shared_count_phase: list[int] = [0]
        for comp_i in funding_order:
            n_share = per_comp_budgets[comp_i]
            if n_share <= 0:
                continue
            active_quotas = {
                mol: int(c) for mol, c in compositions[comp_i].items() if int(c) > 0
            }
            comp_pools: dict[str, list[ScreeningResult]] = {}
            for mol, quota in active_quotas.items():
                unused = working_pools[mol]
                need = quota * n_share
                if len(unused) < need and len(pools[mol]) > len(unused):
                    unused_ids = {int(p.placement_id) for p in unused}
                    comp_pools[mol] = [
                        *unused,
                        *(
                            p
                            for p in pools[mol]
                            if int(p.placement_id) not in unused_ids
                        ),
                    ]
                else:
                    comp_pools[mol] = unused
            comp_groups = assemble_quota_joint_configs(
                comp_pools,
                quotas=active_quotas,
                n_configs=n_share,
                slab_atoms=current_slab.atoms,
                config=config,
                material_type=current_slab.material_type,
                n_substrate=len(site_ref),
                site_positions=positions,
                site_types=types,
                neighbor_table=neighbor_table,
                site_context=resolved_ctx,
                frag_cache=shared_frag_cache,
                frame_cache=shared_frame_cache,
                seen_motifs=shared_seen_motifs,
                count_phase_state=shared_count_phase,
            )
            if comp_groups:
                used_by_mol: dict[str, set[int]] = defaultdict(set)
                for group in comp_groups:
                    for row in group:
                        if row.molecule in active_quotas:
                            used_by_mol[row.molecule].add(int(row.placement_id))
                for mol, used_ids in used_by_mol.items():
                    working_pools[mol] = [
                        pose
                        for pose in working_pools[mol]
                        if int(pose.placement_id) not in used_ids
                    ]
            groups.extend(comp_groups)
    groups = _reassign_unique_group_placement_ids(groups)
    return _relax_groups(
        groups,
        slab_atoms=current_slab.atoms,
        base_slab=base_slab,
        ts_model=ts_model,
        config=config,
        material_type=current_slab.material_type,
        E_slab=E_slab,
        topology_check=topology_check,
        log_prefix=log_prefix,
        slots_by_molecule=dict(slots_by_mol),
        site_base=site_ref,
        surface_type=surface_type,
        molecule_name=saturation_molecule_label(active_molecules),
        per_molecule_failures=per_molecule_failures,
        debug_sites_step=debug_sites_step,
    )


def _reassign_unique_group_placement_ids(
    groups: Sequence[Sequence[ScreeningResult]],
) -> list[list[ScreeningResult]]:
    """Assign fresh monotonic per-species ``placement_id``s across *groups*.

    Cross-composition pose recycling can reuse the same base pose in multiple
    packs; re-indexing per species prevents downstream CSV/XYZ/POSCAR clashes.
    """
    next_id_by_mol: dict[str, int] = defaultdict(int)
    reassigned: list[list[ScreeningResult]] = []
    for group in groups:
        new_group: list[ScreeningResult] = []
        for row in group:
            new_id = next_id_by_mol[row.molecule]
            next_id_by_mol[row.molecule] = new_id + 1
            desc = (
                replace(row.placement_descriptor, placement_index=new_id)
                if row.placement_descriptor is not None
                else None
            )
            new_group.append(
                replace(row, placement_id=new_id, placement_descriptor=desc)
            )
        reassigned.append(new_group)
    return reassigned


def _assemble_bo_joint_groups_from_specs(
    anchor_indices: Sequence[int],
    *,
    all_specs,
    valid_spec_indices: Sequence[int],
    materialization_cache: dict,
    slab: Substrate,
    config: AdsorptionConfig,
    molecule_name: str,
    site_context: SiteContext | None,
    E_slab: float,
    E_mol: float,
    n_per_config: int,
    n_substrate: int,
    blocked: set[int] | None = None,
    catalog: dict[int, np.ndarray] | None = None,
    catalog_types: dict[int, str] | None = None,
    catalog_table: SiteNeighborTable | None = None,
    catalog_resolved: bool = False,
    stubs: dict[int, ScreeningResult | None] | None = None,
    packing_state: _JointBOPackingState | None = None,
) -> tuple[list[list[ScreeningResult]], list[set[int]]]:
    """Build one clash-free joint group per anchor, skipping *blocked* pool indices."""
    slab_size = len(slab.atoms)
    groups: list[list[ScreeningResult]] = []
    pool_index_sets: list[set[int]] = []
    committed: set[int] = set(blocked or ())
    p_state = packing_state if packing_state is not None else _JointBOPackingState()
    count_phase = int(p_state.count_phase)
    n_pool = len(valid_spec_indices)
    if (
        not catalog_resolved
        and catalog is None
        and catalog_table is None
        and site_context is not None
    ):
        catalog, catalog_types, catalog_table = _resolve_catalog_neighbor_table(
            site_context,
            [all_specs[valid_spec_indices[p]].site_index for p in range(n_pool)],
            slab.atoms,
            slab.material_type,
        )
    stub_cache: dict[int, ScreeningResult | None] = stubs if stubs is not None else {}
    frag_cache = p_state.frag_cache

    def _peek_ads(pos: int) -> tuple[Atoms, PlacementDescriptor] | None:
        spec = all_specs[valid_spec_indices[pos]]
        if (cached := materialization_cache.get(int(spec.placement_index))) is not None:
            return cached
        stub = stub_cache.get(pos)
        return (
            (_fragment_of(stub, frag_cache), stub.placement_descriptor)
            if stub is not None
            else None
        )

    def _site_at(pos: int) -> int | None:
        if catalog is not None:
            return all_specs[valid_spec_indices[pos]].site_index
        peeked = _peek_ads(pos)
        return int(peeked[1].site_index) if peeked is not None else None

    def _pose_at(pos: int) -> ScreeningResult | None:
        if pos not in stub_cache:
            spec = all_specs[valid_spec_indices[pos]]
            cached = materialization_cache.get(int(spec.placement_index))
            stub_cache[pos] = (
                None
                if cached is None
                else _unrelaxed_pose_stub(
                    combined=_combine_slab_adsorbate(slab.atoms, cached[0], None),
                    placement_id=cached[1].placement_index,
                    descriptor=cached[1],
                    molecule_name=molecule_name,
                    E_slab=E_slab,
                    E_mol=E_mol,
                    slab_size=slab_size,
                )
            )
        return stub_cache[pos]

    resolved_table = catalog_table
    if catalog is None:
        if not p_state.fallback_resolved:
            p_state.fallback_table = _build_neighbor_table_from_fragments(
                (
                    peeked
                    for pos in range(n_pool)
                    if (peeked := _peek_ads(pos)) is not None
                ),
                slab.atoms,
                slab.material_type,
                site_types=catalog_types,
            )
            p_state.fallback_resolved = True
        resolved_table = p_state.fallback_table
    if not p_state.slab_cloud_resolved:
        p_state.slab_cloud = _maybe_slab_rescue_cloud(slab.atoms, config)
        p_state.slab_cloud_resolved = True
    pack_ctx = _make_packing_context(
        slab.atoms,
        config,
        material_type=slab.material_type,
        n_substrate=n_substrate,
        site_context=site_context,
        neighbor_table=resolved_table,
        frag_cache=frag_cache,
        frame_cache=p_state.frame_cache,
        seen_motifs=p_state.seen_motifs,
        slab_cloud=p_state.slab_cloud,
        resolve_slab_cloud=False,
    )

    pending_anchors: set[int] = set(anchor_indices)
    for anchor_pos in anchor_indices:
        pending_anchors.discard(anchor_pos)
        if anchor_pos in committed:
            continue
        anchor = _pose_at(anchor_pos)
        if anchor is None:
            continue
        group: list[ScreeningResult] = [anchor]
        tentative: set[int] = {anchor_pos}
        non_anchor_cands: list[int] = []
        fallback_cands: list[int] = []
        for p in range(n_pool):
            if p not in committed and p not in tentative:
                (fallback_cands if p in pending_anchors else non_anchor_cands).append(p)
        next_phase = count_phase
        pending_motifs: list[tuple[_SpeciesPairKey, _ContactMotif]] = []
        for cand_slice in (non_anchor_cands, fallback_cands):
            if len(group) >= n_per_config or not cand_slice:
                continue
            group, chosen, next_phase = _grow_packed_group(
                group,
                cand_slice,
                pose_at=_pose_at,
                site_at=_site_at,
                pack_ctx=pack_ctx,
                count_phase=next_phase,
                n_target=n_per_config,
                peek_adsorbate=_peek_ads,
                mol_at=lambda _pos: molecule_name,
                out_motifs=pending_motifs,
            )
            tentative.update(chosen)
        if len(group) == n_per_config:
            _record_motifs(p_state.seen_motifs, pending_motifs)
            count_phase = next_phase
            groups.append(group)
            pool_index_sets.append(set(tentative))
            committed.update(tentative)
    p_state.count_phase = count_phase
    return groups, pool_index_sets


def _build_joint_topology_check(
    *,
    smiles_by_molecule: Mapping[str, str],
    config: AdsorptionConfig,
    material_type: str,
    base_slab: Atoms | None = None,
    reference_unit_smiles: Sequence[str] | None = None,
) -> TopologyCheck | None:
    """Return a per-unit decomposition + optional unit-count guard, or ``None``."""
    if config.skip_topology_check:
        return None
    check_rearrange = (
        base_slab is not None
        and reference_unit_smiles is not None
        and bool(config.saturation_discard_topology_rearrangements)
    )
    ref_fps: dict[str, _ReferenceFingerprint | None] = {
        name: compile_reference_fingerprint(smi)
        for name, smi in smiles_by_molecule.items()
    }

    def _check(
        opt_atoms: Atoms,
        pending_names: list[str],
        unit_ranges: list[tuple[int, int]],
    ) -> tuple[bool, str]:
        for k, (name, (start, end)) in enumerate(
            zip(pending_names, unit_ranges, strict=True)
        ):
            ok, reason = check_decomposition(
                opt_atoms[start:end],
                reference_smiles=smiles_by_molecule.get(name),
                surface_symbols=None,
                connectivity_multiplier=float(config.connectivity_multiplier),
                adsorbate_prefix_atoms=0,
                material_type=material_type,
                reference_fingerprint=ref_fps.get(name),
            )
            if not ok:
                return False, f"unit {k} ({name}): {reason}"
        if check_rearrange:
            assert base_slab is not None and reference_unit_smiles is not None
            return _adsorbate_unit_count_ok(
                opt_atoms,
                base_slab_len=len(base_slab),
                expected_units=len(reference_unit_smiles) + len(pending_names),
                config=config,
                material_type=material_type,
            )
        return True, "ok"

    return _check


def process_joint_tuplet_bayesian(
    smiles: str,
    molecule_name: str,
    slab: Substrate,
    calculator,
    reference_energies: ReferenceEnergies,
    ts_model=None,
    *,
    config: AdsorptionConfig,
    surface_type: str = "manual",
    reference_smiles: str | None = None,
    base_slab_for_frozen: Atoms | None = None,
    base_slab_for_sites: Atoms | None = None,
    slab_energy_override: float | None = None,
    symmetry_broken: bool = False,
    bo_step_memory_in: BOStepMemory | None = None,
    conformers: list[Atoms] | None = None,
    conformer_energies: list[float] | None = None,
    skip_workload_autotune: bool = False,
    site_context: SiteContext | None = None,
    debug_sites_step: int | None = None,
    topology_check: TopologyCheck | None = None,
    activity_by_molecule: Mapping[str, float] | None = None,
    omega_shift_by_molecule: Mapping[str, float] | None = None,
) -> JointTupletScreenOutcome:
    """BO-guided joint n-adsorbate screening (single adsorbate species).

    Decomposition and cross-adsorbate unit-count checks are supplied via
    *topology_check* (as saturation does). When *topology_check* is ``None``,
    ``config.skip_topology_check`` is ``False``, and *reference_smiles* is
    explicitly provided, a default per-unit :func:`check_decomposition` guard
    is synthesized automatically.
    """
    with log_context(
        molecule=molecule_name,
        surface_type=surface_type,
        seed=config.seed,
    ):
        if activity_by_molecule is None:
            activity_by_molecule = resolve_saturation_activities(
                [molecule_name], config.saturation_activities
            )
        if (
            omega_shift_by_molecule is None
            and config.saturation_omega_shift is not None
        ):
            omega_shift_by_molecule = resolve_saturation_omega_shifts(
                [molecule_name], config.saturation_omega_shift
            )

        n = config.saturation_molecules_per_step
        temperature = config.saturation_temperature
        pressure = config.saturation_pressure

        ctx, stage, _, early_failure = _prepare_bo_screening_context(
            ScreeningPrepareRequest(
                smiles=smiles,
                molecule_name=molecule_name,
                slab=slab,
                calculator=calculator,
                reference_energies=reference_energies,
                ts_model=ts_model,
                config=config,
                base_slab_for_frozen=base_slab_for_frozen,
                base_slab_for_sites=base_slab_for_sites,
                slab_energy_override=slab_energy_override,
                symmetry_broken=symmetry_broken,
                bo_enabled=True,
                conformers=conformers,
                conformer_energies=conformer_energies,
                skip_workload_autotune=skip_workload_autotune,
                site_context=site_context,
                surface_type=surface_type,
                debug_sites_step=debug_sites_step,
                reference_smiles=reference_smiles,
            ),
            bo_context_label="joint BO",
            poses_per_eval=n,
        )
        if ctx is None or stage is None or stage.pool is None:
            assert early_failure is not None
            return JointTupletScreenOutcome(
                [],
                [],
                failure_summary=early_failure,
                transfer_info=BOTransferInfo(),
            )

        pool = stage.pool
        config = ctx.config
        slab = ctx.slab
        effective_topology_check = topology_check
        if effective_topology_check is None and reference_smiles is not None:
            effective_topology_check = _build_joint_topology_check(
                smiles_by_molecule={molecule_name: reference_smiles},
                config=config,
                material_type=slab.material_type,
            )
        logger.info(
            "Joint BO: %d/%d candidate specs",
            len(pool.all_specs),
            stage.max_enumerated_specs,
        )
        if stage.grid_info is not None:
            log_site_sample(stage.grid_info, len(pool.all_specs), specs=pool.all_specs)

        valid_configs: list[list[ScreeningResult]] = []
        all_batch_failures: list[str] = []
        transfer_state = _TransferRoundState()
        acq_state = _BOAcquisitionState()
        freeze_ref = ctx.freeze_ref
        site_ref = ctx.slab_for_sites
        activity = require_saturation_activity(molecule_name, activity_by_molecule)
        omega_shift = require_saturation_omega_shift(
            molecule_name, omega_shift_by_molecule
        )

        # Hoist catalog neighbor table and materialized stubs across BO batches.
        catalog, catalog_types, catalog_table = _resolve_catalog_neighbor_table(
            ctx.site_context,
            [
                pool.all_specs[pool.valid_spec_indices[pos]].site_index
                for pos in range(len(pool.valid_spec_indices))
            ],
            slab.atoms,
            slab.material_type,
        )
        stubs_cache: dict[int, ScreeningResult | None] = {}
        packing_state = _JointBOPackingState()
        eval_batch_idx = 0

        def _eval_anchor_batch(anchor_positions: list[int]) -> None:
            nonlocal eval_batch_idx
            fresh = [p for p in anchor_positions if p not in acq_state.evaluated]
            if not fresh:
                return
            groups, pool_sets = _assemble_bo_joint_groups_from_specs(
                fresh,
                all_specs=pool.all_specs,
                valid_spec_indices=pool.valid_spec_indices,
                materialization_cache=pool.materialization_cache,
                slab=slab,
                config=config,
                molecule_name=molecule_name,
                site_context=ctx.site_context,
                E_slab=ctx.E_slab,
                E_mol=ctx.E_mol,
                n_per_config=n,
                n_substrate=len(site_ref),
                blocked=acq_state.evaluated,
                catalog=catalog,
                catalog_types=catalog_types,
                catalog_table=catalog_table,
                catalog_resolved=True,
                stubs=stubs_cache,
                packing_state=packing_state,
            )
            acq_state.evaluated.update(fresh, *pool_sets)
            acq_state.total_evaluated += len(groups)
            if not groups:
                return
            batch_idx = eval_batch_idx
            eval_batch_idx += 1
            batch = evaluate_composite_batch(
                groups,
                slab_atoms=slab.atoms,
                base_slab=freeze_ref,
                ts_model=ts_model,
                config=config,
                material_type=slab.material_type,
                E_slab=ctx.E_slab,
                topology_check=effective_topology_check,
                log_prefix="Joint BO | ",
                site_base=site_ref,
                surface_type=surface_type,
                molecule_name=molecule_name,
                debug_sites_step=debug_sites_step,
                debug_batch_index=batch_idx,
            )
            all_batch_failures.extend(batch.failures)
            for group in batch.valid:
                valid_configs.append(group)
                label = joint_config_ranking_energy(
                    group,
                    activity_by_molecule=activity_by_molecule,
                    temperature=temperature,
                    pressure=pressure,
                    omega_shift_by_molecule=omega_shift_by_molecule,
                ) / len(group)
                acq_state.record_trial(
                    [
                        extract_descriptor_features(row.placement_descriptor)
                        for row in group
                    ],
                    label,
                )
            if config.bo.include_failure_negatives:
                for failed_group, reason in batch.failed_groups:
                    raw_penalty = _bo_failure_penalty(
                        config, _composite_failure_stage(reason), reason
                    )
                    penalty = adsorption_ranking_energy(
                        raw_penalty,
                        activity,
                        temperature,
                        pressure,
                        omega_shift=omega_shift,
                    )
                    acq_state.record_trial(
                        [
                            extract_descriptor_features(row.placement_descriptor)
                            for row in failed_group
                        ],
                        penalty,
                        is_penalty=True,
                    )

        run_bo_acquisition_loop(
            config=config,
            candidate_features=pool.candidate_features,
            scaled_candidate_features=pool.scaled_candidate_features,
            n_pool=len(pool.valid_spec_indices),
            molecule_name=molecule_name,
            slab_atoms=slab.atoms,
            bo_step_memory_in=bo_step_memory_in,
            transfer_state=transfer_state,
            state=acq_state,
            evaluate_batch=_eval_anchor_batch,
            sigma_scale=pool.sigma_scale,
            expected_label_kind="omega_per_mol",
        )

        _summarize_composite_failures(
            all_batch_failures, label=f"{molecule_name} joint BO evaluation"
        )
        failure_summary: FailureSummary | None = None
        if not valid_configs:
            _, n_topo = _composite_failure_stats(all_batch_failures)
            failure_summary = _resolve_bo_empty_failure(
                n_candidate_specs=len(pool.all_specs),
                n_valid_pool=len(pool.valid_spec_indices),
                n_evaluated=acq_state.total_evaluated,
                n_topo_rejected=n_topo,
            )
        bo_memory, transfer_info = _pack_bo_outputs(
            acq_state,
            transfer_state,
            label_kind="omega_per_mol",
            molecule=molecule_name,
            smiles=smiles,
        )
        return JointTupletScreenOutcome(
            valid_configs=valid_configs,
            flat_results=[row for group in valid_configs for row in group],
            failure_summary=failure_summary,
            bo_memory=bo_memory,
            transfer_info=transfer_info,
        )
