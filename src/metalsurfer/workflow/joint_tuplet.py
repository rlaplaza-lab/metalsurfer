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
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from ase import Atoms

from .._logging import log_context
from ..config import AdsorptionConfig
from ..ml.features import extract_descriptor_features
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    PlacementDescriptor,
    ReferenceEnergies,
    ScreeningResult,
    saturation_molecule_label,
)
from ..placement._material import material_aware_pbc
from ..placement.generators import log_site_sample
from ..placement.geometry import SiteNeighborTable, build_site_neighbor_table
from ..placement.site_context import SiteContext, site_context_for_sampling
from ..reporting import (
    BOPlacementFailure,
    BOValidationFailure,
    FailureSummary,
    FilterFailure,
    OptimizationFailure,
    PlacementFailure,
    ValidationFailure,
)
from ..surface_prep import Substrate
from .bayesian import (
    _bo_failure_penalty,
    _BOAcquisitionState,
    _pack_bo_outputs,
    _prepare_bo_pool_stage,
    _prepare_bo_screening_context,
    _TransferRoundState,
    run_bo_acquisition_loop,
)
from .composite import (
    _ContactMotif,
    _FragCache,
    _fragment_of,
    _FrameCache,
    _grow_packed_group,
    _MotifHistory,
    _neighbor_table_for_poses,
    _pose_site,
    _site_positions,
    _SpeciesPairKey,
    assemble_joint_config_groups,
    assemble_quota_joint_configs,
    evaluate_composite_batch,
)
from .placement_fill import fill_materialized_placements, materialize_specs
from .shared import (
    PlacementFailureEvent,
    ScreeningPrepareRequest,
    _build_surface_reference_slab,
    _combine_slab_adsorbate,
    _missing_molecule_reference,
    _prepare_molecule_screening,
    _summarize_failure_events,
    adsorption_ranking_energy,
    joint_config_ranking_energy,
    require_num_placements,
    require_saturation_activity,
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


def _slots_by_molecule(
    compositions: Sequence[Mapping[str, int]],
    budgets: Sequence[int],
    active_molecules: Sequence[str],
) -> dict[str, int]:
    """Total pose slots allocated per species across funded compositions."""
    slots: dict[str, int] = {mol: 0 for mol in active_molecules}
    for quotas, n_share in zip(compositions, budgets, strict=True):
        if n_share <= 0:
            continue
        for mol, count in quotas.items():
            slots[mol] += int(count) * int(n_share)
    return slots


def joint_winning_molecule_label(group: Sequence[ScreeningResult]) -> str:
    """Species label for a committed joint pack (``A`` or ``A+B`` in pack order)."""
    if not group:
        raise ValueError("joint winning label requires a non-empty group")
    if len(group) == 1:
        return group[0].molecule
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
    if total < n_parts:
        return [1 if i < total else 0 for i in range(n_parts)]
    base = total // n_parts
    rem = total % n_parts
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
) -> tuple[ScreeningResult | None, list[ScreeningResult], list[ScreeningResult]]:
    """Return ``(pool_best, committed, ranked_group)`` for the best joint config.

    ``committed`` is empty when no config binds (Ω ≥ 0). ``ranked_group`` is
    always the Ω-best pack (for logging unbound steps). ``pool_best`` is the
    best-ranked unit in that pack (for step bookkeeping).
    """
    if not valid_configs:
        return None, [], []

    def _rank(group: Sequence[ScreeningResult]) -> float:
        return joint_config_ranking_energy(
            group,
            activity_by_molecule=activity_by_molecule,
            temperature=temperature,
            pressure=pressure,
        )

    def _group_key(
        group: Sequence[ScreeningResult],
    ) -> tuple[float, int, tuple[str, ...]]:
        return (
            _rank(group),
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
        key=lambda r: (
            adsorption_ranking_energy(
                r.energy_adsorption,
                require_saturation_activity(r.molecule, activity_by_molecule),
                temperature,
                pressure,
            ),
            r.placement_id,
            r.molecule,
        ),
    )
    if best_key[0] >= 0:
        return pool_best, [], best_group
    return pool_best, best_group, best_group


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
    calculator,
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
        calculator=calculator,
        material_type=slab.material_type,
        conformer_energies=conformer_energies,
    )
    if resolved_site_context_out is not None and fill.site_context is not None:
        resolved_site_context_out.append(fill.site_context)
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


def _flatten_configs(
    configs: Sequence[Sequence[ScreeningResult]],
) -> list[ScreeningResult]:
    return [row for group in configs for row in group]


def _composite_failure_stage(reason: str) -> str:
    """Map a stage-prefixed composite failure string to a BO penalty stage."""
    if reason == "optimizer_none":
        return "optimization"
    if reason.startswith("energy_cap:"):
        return "energy_cap"
    if reason.startswith("topology:"):
        return "filter"
    return "validation"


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
) -> JointTupletScreenOutcome:
    mol_failures = dict(per_molecule_failures) if per_molecule_failures else {}
    if not groups:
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
    )
    _summarize_composite_failures(
        batch.failures, label=f"{molecule_name or 'joint'} composite relaxation"
    )
    failure_summary: FailureSummary | None = None
    if not batch.valid:
        n_opt_failed = sum(1 for f in batch.failures if f == "optimizer_none")
        if n_opt_failed == len(groups):
            failure_summary = OptimizationFailure(
                n_placements_attempted=len(groups),
                n_initial_placements=len(groups),
                n_optimized=0,
                n_optimization_failed=n_opt_failed,
                validation_failures=dict(Counter(batch.failures)),
            )
        elif batch.failures and all(f.startswith("topology:") for f in batch.failures):
            failure_summary = FilterFailure(
                n_before_filter=len(batch.failures),
                n_after_filter=0,
            )
        else:
            failure_summary = ValidationFailure(
                n_initial_placements=len(groups),
                n_optimized=len(groups) - n_opt_failed,
                n_optimization_failed=n_opt_failed,
                validation_failures=dict(Counter(batch.failures)),
            )
    return JointTupletScreenOutcome(
        valid_configs=batch.valid,
        flat_results=_flatten_configs(batch.valid),
        failure_summary=failure_summary,
        slots_by_molecule=slots_by_molecule,
        per_molecule_failures=mol_failures,
    )


def screen_joint_tuplet_homogeneous(
    *,
    smiles: str,
    molecule_name: str,
    current_slab: Substrate,
    calculator,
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
) -> JointTupletScreenOutcome:
    """CPU placement + batched joint relaxation for one adsorbate species."""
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
        calculator=calculator,
        ref_step=ref_step,
        ts_model=ts_model,
        config=config,
        base_slab=base_slab,
        E_slab=E_slab,
        site_context=site_context,
        symmetry_broken=symmetry_broken,
        topology_check=topology_check,
        log_prefix=log_prefix,
        empty_pool_failure=True,
        assemble="exact",
        site_base=site_base,
        surface_type=surface_type,
    )


def screen_joint_tuplet_multi(
    *,
    active_molecules: Sequence[str],
    active_smiles: Mapping[str, str],
    conformer_cache: Mapping[str, tuple[list[Atoms], list[float] | None]],
    current_slab: Substrate,
    calculator,
    ref_step: ReferenceEnergies,
    ts_model: object,
    config: AdsorptionConfig,
    base_slab: Atoms,
    E_slab: float,
    site_context: SiteContext | None,
    symmetry_broken: bool = False,
    topology_check: TopologyCheck | None = None,
    log_prefix: str = "",
    empty_pool_failure: bool = True,
    assemble: Literal["quota", "exact"] = "quota",
    site_base: Atoms | None = None,
    surface_type: str = "manual",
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
    """
    site_ref = site_base if site_base is not None else base_slab
    slab_for_sites = _build_surface_reference_slab(
        current_slab.atoms, site_ref, material_type=current_slab.material_type
    )
    resolved_ctx: SiteContext = site_context_for_sampling(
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
        return JointTupletScreenOutcome(valid_configs=[], flat_results=[])

    funding_order = _composition_funding_order(compositions, active_molecules)
    per_comp_budgets = _composition_budgets(
        compositions, active_molecules, int(n_configs)
    )
    oversample = float(config.placement_retry_oversample_max)
    slots_by_mol = _slots_by_molecule(compositions, per_comp_budgets, active_molecules)

    pools: dict[str, list[ScreeningResult]] = {}
    missing_ref_failure: FailureSummary | None = None
    per_molecule_failures: dict[str, FailureSummary] = {}
    untried_mols: list[str] = []

    def _build_pool(mol: str, pool_size: int, e_mol: float) -> list[ScreeningResult]:
        nonlocal resolved_ctx
        confs, conf_energies = conformer_cache[mol]
        resolved_ctx_out: list[SiteContext] = []
        built = _materialize_pose_pool(
            smiles=active_smiles[mol],
            molecule_name=mol,
            slab=current_slab,
            base_slab=base_slab,
            calculator=calculator,
            conformers=confs,
            conformer_energies=conf_energies,
            config=config,
            site_context=resolved_ctx,
            E_slab=E_slab,
            E_mol=e_mol,
            pool_size=pool_size,
            site_base=site_ref,
            slab_for_sites=slab_for_sites,
            resolved_site_context_out=resolved_ctx_out,
        )
        if resolved_ctx_out and len(resolved_ctx_out[-1].sites) > len(
            resolved_ctx.sites
        ):
            resolved_ctx = resolved_ctx_out[-1]
        return built

    def _materialize_species(mol: str, slots: int) -> None:
        nonlocal missing_ref_failure
        e_mol = ref_step.get_molecule_energy(mol)
        if e_mol is None:
            ref_fail = _missing_molecule_reference(mol, config)
            missing_ref_failure = ref_fail
            per_molecule_failures[mol] = ref_fail
            pools[mol] = []
            return
        pool_size = max(1, int(math.ceil(slots * oversample)))
        pools[mol] = _build_pool(mol, pool_size, e_mol)
        if not pools[mol]:
            per_molecule_failures[mol] = PlacementFailure(
                n_placements_attempted=pool_size,
                n_initial_placements=0,
            )

    for mol in active_molecules:
        slots = slots_by_mol[mol]
        if slots <= 0:
            pools[mol] = []
            untried_mols.append(mol)
            continue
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
            _materialize_species(mol, fallback_slots)

    if empty_pool_failure and all(not pools.get(mol) for mol in active_molecules):
        return JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=(
                missing_ref_failure
                if missing_ref_failure is not None
                else PlacementFailure(
                    n_placements_attempted=n_configs,
                    n_initial_placements=0,
                )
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
        for i in range(len(compositions)):
            if not _is_viable(compositions[i]):
                per_comp_budgets[i] = 0
        if viable_order:
            for comp_i, add in zip(
                viable_order,
                _equal_split_budget(unspent, len(viable_order)),
                strict=True,
            ):
                per_comp_budgets[comp_i] += add
        slots_by_mol = _slots_by_molecule(
            compositions, per_comp_budgets, active_molecules
        )
        for mol in active_molecules:
            new_slots = slots_by_mol[mol]
            if new_slots <= old_slots.get(mol, 0) or not pools.get(mol):
                continue
            target_pool_size = max(1, int(math.ceil(new_slots * oversample)))
            if len(pools[mol]) >= target_pool_size:
                continue
            e_mol = ref_step.get_molecule_energy(mol)
            if e_mol is None:
                continue
            topped = _build_pool(mol, target_pool_size, e_mol)
            if len(topped) > len(pools[mol]):
                pools[mol] = topped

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
        for comp_i in funding_order:
            quotas = compositions[comp_i]
            n_share = per_comp_budgets[comp_i]
            if n_share <= 0:
                continue
            active_quotas = {mol: int(c) for mol, c in quotas.items() if int(c) > 0}
            comp_groups = assemble_quota_joint_configs(
                working_pools,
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
            )
            if comp_groups:
                used_by_mol: dict[str, set[int]] = {mol: set() for mol in active_quotas}
                for group in comp_groups:
                    for row in group:
                        if row.molecule in used_by_mol:
                            used_by_mol[row.molecule].add(int(row.placement_id))
                for mol, used_ids in used_by_mol.items():
                    if used_ids:
                        working_pools[mol] = [
                            pose
                            for pose in working_pools[mol]
                            if int(pose.placement_id) not in used_ids
                        ]
            groups.extend(comp_groups)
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
    )


def _catalog_site_geometry(
    site_context: SiteContext | None,
    site_ids: Sequence[int | None],
) -> tuple[dict[int, np.ndarray] | None, dict[int, str] | None]:
    """Full catalog xyz and site types, or ``(None, None)`` when unavailable.

    Every catalog site is a neighbor-graph waypoint. *site_ids* must all
    resolve so a pose cannot point outside the lattice. Occupancy still
    counts only the sites already packed.
    """
    if site_context is None:
        return None, None
    sites = site_context.sites
    if not sites:
        return None, None
    for sid in site_ids:
        if sid is None or sid < 0 or sid >= len(sites):
            return None, None
    positions = {
        index: np.asarray(site.xyz, dtype=float) for index, site in enumerate(sites)
    }
    types = {index: str(site.site_type) for index, site in enumerate(sites)}
    return positions, types


def _resolve_catalog_neighbor_table(
    site_context: SiteContext | None,
    site_ids: Sequence[int | None],
    slab: Substrate,
) -> tuple[
    dict[int, np.ndarray] | None,
    dict[int, str] | None,
    SiteNeighborTable | None,
]:
    """Resolve full catalog geometry and precompute its neighbor table once."""
    catalog, catalog_types = _catalog_site_geometry(site_context, site_ids)
    catalog_table = (
        build_site_neighbor_table(
            catalog,
            np.asarray(slab.atoms.get_cell(), dtype=float),
            material_aware_pbc(slab.material_type),
            catalog_types,
        )
        if catalog is not None
        else None
    )
    return catalog, catalog_types, catalog_table


def _assemble_bo_joint_groups_from_specs(
    anchor_indices: Sequence[int],
    *,
    all_specs,
    valid_spec_indices: Sequence[int],
    materialization_cache: dict,
    conformers: list[Atoms],
    slab: Substrate,
    calculator,
    config: AdsorptionConfig,
    smiles: str,
    molecule_name: str,
    site_context: SiteContext | None,
    slab_for_sites: Atoms,
    E_slab: float,
    E_mol: float,
    n_per_config: int,
    n_substrate: int,
    blocked: set[int] | None = None,
    capacity: int | None = None,
    catalog: dict[int, np.ndarray] | None = None,
    catalog_types: dict[int, str] | None = None,
    catalog_table: SiteNeighborTable | None = None,
    stubs: dict[int, ScreeningResult | None] | None = None,
    packing_state: _JointBOPackingState | None = None,
) -> tuple[list[list[ScreeningResult]], list[set[int]]]:
    """Build one joint group per anchor.

    Partner choice matches :func:`assemble_joint_config_groups`. A hard clash
    is not a candidate. Incomplete packs release their companions, and pending
    anchors are preferred to keep their own slots rather than being stolen by
    earlier anchors. *blocked* pool indices are never chosen.
    """
    slab_size = len(slab.atoms)
    groups: list[list[ScreeningResult]] = []
    pool_index_sets: list[set[int]] = []
    committed: set[int] = set(blocked or ())
    p_state = packing_state if packing_state is not None else _JointBOPackingState()
    count_phase = int(p_state.count_phase)
    if catalog is None and catalog_table is None and site_context is not None:
        catalog, catalog_types, catalog_table = _resolve_catalog_neighbor_table(
            site_context,
            [
                all_specs[valid_spec_indices[p]].site_index
                for p in range(len(valid_spec_indices))
            ],
            slab,
        )
    stub_cache: dict[int, ScreeningResult | None] = stubs if stubs is not None else {}

    def _stub_from_pool(pool_pos: int) -> ScreeningResult | None:
        spec = all_specs[valid_spec_indices[pool_pos]]
        cached = materialization_cache.get(int(spec.placement_index))
        if cached is not None:
            adsorbate, descriptor = cached
            combined = _combine_slab_adsorbate(slab.atoms, adsorbate, calculator)
            pid = descriptor.placement_index
        else:
            fill = materialize_specs(
                specs=[spec],
                n_target=1,
                conformers=conformers,
                slab_atoms=slab.atoms,
                calculator=calculator,
                config=config,
                smiles=smiles,
                site_context=site_context,
                material_type=slab.material_type,
                slab_for_sites=slab_for_sites,
                materialization_cache=materialization_cache,
                capacity=capacity if capacity is not None else len(all_specs),
            )
            if not fill.combined:
                return None
            combined, pid, descriptor = (
                fill.combined[0],
                fill.placement_ids[0],
                fill.descriptors[0],
            )
        return _unrelaxed_pose_stub(
            combined=combined,
            placement_id=pid,
            descriptor=descriptor,
            molecule_name=molecule_name,
            E_slab=E_slab,
            E_mol=E_mol,
            slab_size=slab_size,
        )

    def _site_at(pos: int) -> int | None:
        if catalog is not None:
            return all_specs[valid_spec_indices[pos]].site_index
        stub = stub_cache.get(pos)
        if stub is None:
            return None
        return _pose_site(stub)

    def _pose_at(pos: int) -> ScreeningResult | None:
        if pos not in stub_cache:
            stub_cache[pos] = _stub_from_pool(pos)
        return stub_cache[pos]

    n_pool = len(valid_spec_indices)
    resolved_positions = catalog
    resolved_types = catalog_types
    resolved_table = catalog_table
    if resolved_positions is None:
        all_stubs: list[ScreeningResult] = []
        for pos in range(n_pool):
            if pos not in stub_cache:
                stub_cache[pos] = _stub_from_pool(pos)
            stub = stub_cache[pos]
            if stub is not None:
                all_stubs.append(stub)
        resolved_positions = _site_positions(
            all_stubs, material_type=slab.material_type
        )
        resolved_table = (
            _neighbor_table_for_poses(
                all_stubs,
                slab.atoms,
                slab.material_type,
                resolved_positions,
                resolved_types,
            )
            if resolved_positions
            else None
        )

    frag_cache = p_state.frag_cache
    frame_cache = p_state.frame_cache
    seen_motifs = p_state.seen_motifs

    def _peek_ads(pos: int) -> tuple[Atoms, PlacementDescriptor] | None:
        spec = all_specs[valid_spec_indices[pos]]
        cached = materialization_cache.get(int(spec.placement_index))
        if cached is not None:
            return cached
        stub = stub_cache.get(pos)
        if stub is not None:
            return _fragment_of(stub, frag_cache), stub.placement_descriptor
        return None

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
        non_anchor_cands = [
            p
            for p in range(n_pool)
            if p not in committed and p not in tentative and p not in pending_anchors
        ]
        fallback_cands = [
            p
            for p in range(n_pool)
            if p not in committed and p not in tentative and p in pending_anchors
        ]
        next_phase = count_phase
        pending_motifs: list[tuple[_SpeciesPairKey, _ContactMotif]] = []
        for cand_slice in (non_anchor_cands, fallback_cands):
            if len(group) >= n_per_config:
                break
            if not cand_slice:
                continue
            group, chosen, next_phase = _grow_packed_group(
                group,
                cand_slice,
                pose_at=_pose_at,
                site_at=_site_at,
                slab_atoms=slab.atoms,
                config=config,
                material_type=slab.material_type,
                n_substrate=n_substrate,
                count_phase=count_phase,
                n_target=n_per_config,
                positions=resolved_positions,
                site_types=catalog_types,
                neighbor_table=resolved_table,
                site_context=site_context,
                frag_cache=frag_cache,
                peek_adsorbate=_peek_ads,
                mol_at=lambda _pos: molecule_name,
                frame_cache=frame_cache,
                seen_motifs=seen_motifs,
                commit_motifs=False,
                out_motifs=pending_motifs,
            )
            tentative.update(chosen)
        if len(group) == n_per_config:
            for pair_key, motif in pending_motifs:
                seen_motifs.setdefault(pair_key, []).append(motif)
            count_phase = next_phase
            groups.append(group)
            pool_index_sets.append(set(tentative))
            committed.update(tentative)
    p_state.count_phase = count_phase
    return groups, pool_index_sets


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
) -> JointTupletScreenOutcome:
    """BO-guided joint n-adsorbate screening (single adsorbate species)."""
    with log_context(
        molecule=molecule_name,
        surface_type=surface_type,
        seed=config.seed,
    ):
        if activity_by_molecule is None:
            activity_by_molecule = {molecule_name: 1.0}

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
            ),
            bo_context_label="joint BO",
            prepare_fn=_prepare_molecule_screening,
            pool_stage_fn=_prepare_bo_pool_stage,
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
        freeze_ref = (
            ctx.effective_base_slab_for_frozen
            if ctx.effective_base_slab_for_frozen is not None
            else slab.atoms
        )
        site_ref = ctx.slab_for_sites
        activity = require_saturation_activity(molecule_name, activity_by_molecule)

        # Hoist catalog neighbor table and materialized stubs across BO batches.
        catalog, catalog_types, catalog_table = _resolve_catalog_neighbor_table(
            ctx.site_context,
            [
                pool.all_specs[pool.valid_spec_indices[pos]].site_index
                for pos in range(len(pool.valid_spec_indices))
            ],
            slab,
        )
        stubs_cache: dict[int, ScreeningResult | None] = {}
        packing_state = _JointBOPackingState()

        def _record_group(group: Sequence[ScreeningResult]) -> None:
            label = joint_config_ranking_energy(
                group,
                activity_by_molecule=activity_by_molecule,
                temperature=temperature,
                pressure=pressure,
            ) / len(group)
            for row in group:
                features = extract_descriptor_features(row.placement_descriptor)
                acq_state.observed_X_rows.append(features)
                acq_state.observed_y.append(label)
                acq_state.observed_is_penalty.append(False)
                if label < acq_state.best_energy:
                    acq_state.best_energy = label
                    acq_state.best_X_row = dict(features)
            acq_state.n_independent_trials += 1

        def _eval_anchor_batch(anchor_positions: list[int]) -> None:
            fresh = [p for p in anchor_positions if p not in acq_state.evaluated]
            if not fresh:
                return
            groups, pool_sets = _assemble_bo_joint_groups_from_specs(
                fresh,
                all_specs=pool.all_specs,
                valid_spec_indices=pool.valid_spec_indices,
                materialization_cache=pool.materialization_cache,
                conformers=ctx.conformers,
                slab=slab,
                calculator=calculator,
                config=config,
                smiles=smiles,
                molecule_name=molecule_name,
                site_context=ctx.site_context,
                slab_for_sites=ctx.slab_for_sites,
                E_slab=ctx.E_slab,
                E_mol=ctx.E_mol,
                n_per_config=n,
                n_substrate=len(site_ref),
                blocked=acq_state.evaluated,
                capacity=stage.max_enumerated_specs,
                catalog=catalog,
                catalog_types=catalog_types,
                catalog_table=catalog_table,
                stubs=stubs_cache,
                packing_state=packing_state,
            )
            acq_state.evaluated.update(fresh)
            for pool_set in pool_sets:
                acq_state.evaluated.update(pool_set)
            acq_state.total_evaluated += len(groups)
            if not groups:
                return
            batch = evaluate_composite_batch(
                groups,
                slab_atoms=slab.atoms,
                base_slab=freeze_ref,
                ts_model=ts_model,
                config=config,
                material_type=slab.material_type,
                E_slab=ctx.E_slab,
                topology_check=topology_check,
                log_prefix="Joint BO | ",
                site_base=site_ref,
                surface_type=surface_type,
                molecule_name=molecule_name,
            )
            all_batch_failures.extend(batch.failures)
            for group in batch.valid:
                valid_configs.append(group)
                _record_group(group)
            if config.bo.include_failure_negatives:
                for failed_group, reason in batch.failed_groups:
                    raw_penalty = _bo_failure_penalty(
                        config, _composite_failure_stage(reason), reason
                    )
                    penalty = adsorption_ranking_energy(
                        raw_penalty, activity, temperature, pressure
                    )
                    for row in failed_group:
                        acq_state.observed_X_rows.append(
                            extract_descriptor_features(row.placement_descriptor)
                        )
                        acq_state.observed_y.append(penalty)
                        acq_state.observed_is_penalty.append(True)
                    acq_state.n_independent_trials += 1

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
        )

        _summarize_composite_failures(
            all_batch_failures, label=f"{molecule_name} joint BO evaluation"
        )
        failure_summary: FailureSummary | None = None
        if not valid_configs:
            if acq_state.total_evaluated == 0:
                failure_summary = BOPlacementFailure(
                    n_candidate_specs=len(pool.all_specs),
                    n_valid_pool=len(pool.valid_spec_indices),
                )
            elif all_batch_failures and all(
                reason.startswith("topology:") for reason in all_batch_failures
            ):
                failure_summary = FilterFailure(
                    n_before_filter=len(all_batch_failures),
                    n_after_filter=0,
                )
            else:
                failure_summary = BOValidationFailure(
                    n_candidate_specs=len(pool.all_specs),
                    n_valid_pool=len(pool.valid_spec_indices),
                    n_evaluated=acq_state.total_evaluated,
                    n_valid_results=0,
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
            flat_results=_flatten_configs(valid_configs),
            failure_summary=failure_summary,
            bo_memory=bo_memory,
            transfer_info=transfer_info,
        )
