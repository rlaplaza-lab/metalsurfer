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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from ase import Atoms

from .._logging import log_context
from .._messages import missing_reference_energy
from ..config import AdsorptionConfig, require_resolved_bo_batch_fields
from ..ml.features import extract_descriptor_features
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    PlacementDescriptor,
    ReferenceEnergies,
    ScreeningResult,
)
from ..placement.generators import log_site_sample
from ..placement.site_context import SiteContext, site_context_for_sampling
from ..reporting import BOPlacementFailure, FailureSummary, PlacementFailure
from ..surface_prep import Substrate
from .bayesian import (
    _BOAcquisitionState,
    _pack_bo_outputs,
    _TransferRoundState,
    bo_exploration_rng,
    prepare_bo_pool,
    run_bo_acquisition_loop,
)
from .composite import (
    _grow_packed_group,
    _pose_site,
    _site_positions,
    assemble_joint_config_groups,
    assemble_quota_joint_configs,
    evaluate_composite_batch,
)
from .placement_fill import fill_materialized_placements, materialize_specs
from .shared import (
    ScreeningPrepareRequest,
    _build_surface_reference_slab,
    _prepare_bo_pool_stage,
    _prepare_molecule_screening,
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

TopologyCheck = Callable[[Atoms, list[str]], tuple[bool, str]]


@dataclass
class JointTupletScreenOutcome:
    """Return value for joint n-adsorbate saturation screening."""

    valid_configs: list[list[ScreeningResult]]
    flat_results: list[ScreeningResult]
    failure_summary: FailureSummary | None = None
    bo_memory: BOStepMemory | None = None
    transfer_info: BOTransferInfo | None = None
    slots_by_molecule: dict[str, int] | None = None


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

    best_group = list(sorted(valid_configs, key=_rank)[0])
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
    if _rank(best_group) >= 0:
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
) -> list[ScreeningResult]:
    site_ref = site_base if site_base is not None else base_slab
    fill = fill_materialized_placements(
        conformers=conformers,
        slab_for_sites=_build_surface_reference_slab(
            slab.atoms, site_ref, material_type=slab.material_type
        ),
        config=replace(config, num_placements=pool_size),
        smiles=smiles,
        site_context=site_context,
        slab_atoms=slab.atoms,
        calculator=calculator,
        material_type=slab.material_type,
        conformer_energies=conformer_energies,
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


def _flatten_configs(
    configs: Sequence[Sequence[ScreeningResult]],
) -> list[ScreeningResult]:
    return [row for group in configs for row in group]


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
) -> JointTupletScreenOutcome:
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
    )
    return JointTupletScreenOutcome(
        valid_configs=batch.valid,
        flat_results=_flatten_configs(batch.valid),
        slots_by_molecule=slots_by_molecule,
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
) -> JointTupletScreenOutcome:
    """CPU placement + batched joint relaxation for one adsorbate species."""
    if ref_step.get_molecule_energy(molecule_name) is None:
        raise ValueError(missing_reference_energy(molecule_name))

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
    site_context = site_context_for_sampling(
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

    per_comp_budgets = _composition_budgets(
        compositions, active_molecules, int(n_configs)
    )
    oversample = float(config.placement_retry_oversample_max)
    slots_by_mol: dict[str, int] = {mol: 0 for mol in active_molecules}
    for quotas, n_share in zip(compositions, per_comp_budgets, strict=True):
        if n_share <= 0:
            continue
        for mol, count in quotas.items():
            slots_by_mol[mol] += int(count) * int(n_share)

    pools: dict[str, list[ScreeningResult]] = {}
    for mol in active_molecules:
        slots = slots_by_mol[mol]
        if slots <= 0:
            pools[mol] = []
            continue
        E_mol = ref_step.get_molecule_energy(mol)
        if E_mol is None:
            pools[mol] = []
            continue
        confs, conf_energies = conformer_cache[mol]
        pool_size = max(1, int(math.ceil(slots * oversample)))
        pools[mol] = _materialize_pose_pool(
            smiles=active_smiles[mol],
            molecule_name=mol,
            slab=current_slab,
            base_slab=base_slab,
            calculator=calculator,
            conformers=confs,
            conformer_energies=conf_energies,
            config=config,
            site_context=site_context,
            E_slab=E_slab,
            E_mol=E_mol,
            pool_size=pool_size,
            site_base=site_ref,
        )

    if empty_pool_failure and all(not pools.get(mol) for mol in active_molecules):
        return JointTupletScreenOutcome(
            valid_configs=[],
            flat_results=[],
            failure_summary=PlacementFailure(
                n_placements_attempted=n_configs,
                n_initial_placements=0,
            ),
            slots_by_molecule=dict(slots_by_mol),
        )

    if assemble == "exact":
        if len(active_molecules) != 1:
            raise ValueError(
                'assemble="exact" requires exactly one active molecule, '
                f"got {list(active_molecules)!r}"
            )
        mol = active_molecules[0]
        site_ids = [int(pose.placement_descriptor.site_index) for pose in pools[mol]]
        positions, types = _catalog_site_geometry(site_context, site_ids)
        groups = assemble_joint_config_groups(
            pools[mol],
            n_per_config=n,
            n_configs=n_configs,
            slab_atoms=current_slab.atoms,
            config=config,
            material_type=current_slab.material_type,
            n_substrate=len(base_slab),
            site_positions=positions,
            site_types=types,
        )
    else:
        groups = []
        site_ids = [
            int(pose.placement_descriptor.site_index)
            for pool in pools.values()
            for pose in pool
        ]
        positions, types = _catalog_site_geometry(site_context, site_ids)
        working_pools: dict[str, list[ScreeningResult]] = {
            mol: list(pool) for mol, pool in pools.items()
        }
        for quotas, n_share in zip(compositions, per_comp_budgets, strict=True):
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
                n_substrate=len(base_slab),
                site_positions=positions,
                site_types=types,
            )
            if comp_groups:
                used_by_mol: dict[str, set[int]] = {mol: set() for mol in active_quotas}
                for group in comp_groups:
                    for row in group:
                        if row.molecule in used_by_mol:
                            used_by_mol[row.molecule].add(int(row.placement_id))
                for mol, used_ids in used_by_mol.items():
                    if used_ids and len(working_pools[mol]) > len(used_ids):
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
) -> tuple[list[list[ScreeningResult]], list[set[int]]]:
    """Build one joint group per anchor.

    Partner choice matches :func:`assemble_joint_config_groups`. A hard clash
    is not a candidate. Incomplete packs release their companions. *blocked*
    pool indices are never chosen.
    """
    slab_size = len(slab.atoms)
    groups: list[list[ScreeningResult]] = []
    pool_index_sets: list[set[int]] = []
    committed: set[int] = set(blocked or ())
    count_phase = 0
    catalog, catalog_types = _catalog_site_geometry(
        site_context,
        [
            all_specs[valid_spec_indices[pos]].site_index
            for pos in range(len(valid_spec_indices))
        ],
    )
    stubs: dict[int, ScreeningResult | None] = {}

    def _stub_from_pool(pool_pos: int) -> ScreeningResult | None:
        fill = materialize_specs(
            specs=[all_specs[valid_spec_indices[pool_pos]]],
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
            capacity=capacity,
        )
        if not fill.combined:
            return None
        return _unrelaxed_pose_stub(
            combined=fill.combined[0],
            placement_id=fill.placement_ids[0],
            descriptor=fill.descriptors[0],
            molecule_name=molecule_name,
            E_slab=E_slab,
            E_mol=E_mol,
            slab_size=slab_size,
        )

    def _site_at(pos: int) -> int | None:
        if catalog is not None:
            return all_specs[valid_spec_indices[pos]].site_index
        stub = stubs.get(pos)
        if stub is None:
            return None
        return _pose_site(stub)

    def _pose_at(pos: int) -> ScreeningResult | None:
        if pos not in stubs:
            stubs[pos] = _stub_from_pool(pos)
        return stubs[pos]

    n_pool = len(valid_spec_indices)
    if catalog is None:
        for pos in range(n_pool):
            stubs[pos] = _stub_from_pool(pos)

    for anchor_pos in anchor_indices:
        if anchor_pos in committed:
            continue
        if anchor_pos not in stubs:
            stubs[anchor_pos] = _stub_from_pool(anchor_pos)
        anchor = stubs[anchor_pos]
        if anchor is None:
            continue
        group: list[ScreeningResult] = [anchor]
        tentative: set[int] = {anchor_pos}
        candidates = [
            p for p in range(n_pool) if p not in committed and p not in tentative
        ]
        if catalog is None:
            positions = _site_positions(
                [
                    stub
                    for pos in (anchor_pos, *candidates)
                    if (stub := stubs[pos]) is not None
                ]
            )
        else:
            positions = catalog

        def _positions_at(
            _current: Sequence[ScreeningResult],
            _chosen: Sequence[int],
            sites: Mapping[int, np.ndarray] = positions,
        ) -> Mapping[int, np.ndarray]:
            return sites

        group, chosen, count_phase = _grow_packed_group(
            group,
            candidates,
            pose_at=_pose_at,
            site_at=_site_at,
            positions_at=_positions_at,
            slab_atoms=slab.atoms,
            config=config,
            material_type=slab.material_type,
            n_substrate=n_substrate,
            count_phase=count_phase,
            n_target=n_per_config,
            site_types=catalog_types,
        )
        tentative.update(chosen)
        if len(group) == n_per_config:
            groups.append(group)
            pool_index_sets.append(set(tentative))
            committed.update(tentative)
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

        ctx, early_failure, _ = _prepare_molecule_screening(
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
            )
        )
        if ctx is None:
            assert early_failure is not None
            return JointTupletScreenOutcome(
                [],
                [],
                failure_summary=early_failure,
                transfer_info=BOTransferInfo(),
            )

        slab = ctx.slab
        slab_for_sites = ctx.slab_for_sites
        effective_base_slab_for_frozen = ctx.effective_base_slab_for_frozen
        conformers = ctx.conformers
        conformer_energies = ctx.conformer_energies
        site_context = ctx.site_context
        config = ctx.config
        E_slab = ctx.E_slab
        E_mol = ctx.E_mol

        require_resolved_bo_batch_fields(config, context="joint BO")

        stage = _prepare_bo_pool_stage(
            conformers=conformers,
            slab=slab,
            slab_for_sites=slab_for_sites,
            config=config,
            smiles=smiles,
            site_context=site_context,
            conformer_energies=conformer_energies,
            pool_prep_fn=prepare_bo_pool,
        )
        if stage.pool is None:
            return JointTupletScreenOutcome(
                [],
                [],
                failure_summary=BOPlacementFailure(
                    n_candidate_specs=stage.n_candidate_specs,
                    n_valid_pool=0,
                ),
                transfer_info=BOTransferInfo(),
            )
        max_enumerated_specs = stage.max_enumerated_specs
        grid_info = stage.grid_info
        pool = stage.pool
        all_specs = pool.all_specs
        candidate_features = pool.candidate_features
        valid_spec_indices = pool.valid_spec_indices
        scaled_candidate_features = pool.scaled_candidate_features
        materialization_cache = pool.materialization_cache
        sigma_scale = pool.sigma_scale
        logger.info(
            "Joint BO: %d/%d candidate specs",
            len(all_specs),
            max_enumerated_specs,
        )
        if grid_info is not None:
            log_site_sample(grid_info, len(all_specs), specs=all_specs)

        valid_configs: list[list[ScreeningResult]] = []
        rng = bo_exploration_rng(config.seed, len(slab.atoms), molecule=molecule_name)
        transfer_state = _TransferRoundState()
        acq_state = _BOAcquisitionState()
        freeze_ref = (
            effective_base_slab_for_frozen
            if effective_base_slab_for_frozen is not None
            else slab.atoms
        )
        site_ref = (
            base_slab_for_sites if base_slab_for_sites is not None else freeze_ref
        )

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
                all_specs=all_specs,
                valid_spec_indices=valid_spec_indices,
                materialization_cache=materialization_cache,
                conformers=conformers,
                slab=slab,
                calculator=calculator,
                config=config,
                smiles=smiles,
                molecule_name=molecule_name,
                site_context=site_context,
                slab_for_sites=slab_for_sites,
                E_slab=E_slab,
                E_mol=E_mol,
                n_per_config=n,
                n_substrate=len(freeze_ref),
                blocked=acq_state.evaluated,
                capacity=max_enumerated_specs,
            )
            acq_state.evaluated.update(fresh)
            for pool_set in pool_sets:
                acq_state.evaluated.update(pool_set)
            acq_state.total_evaluated += len(fresh)
            if not groups:
                return
            for group in evaluate_composite_batch(
                groups,
                slab_atoms=slab.atoms,
                base_slab=freeze_ref,
                ts_model=ts_model,
                config=config,
                material_type=slab.material_type,
                E_slab=E_slab,
                topology_check=topology_check,
                log_prefix="Joint BO | ",
                site_base=site_ref,
            ).valid:
                valid_configs.append(group)
                _record_group(group)

        run_bo_acquisition_loop(
            config=config,
            candidate_features=candidate_features,
            scaled_candidate_features=scaled_candidate_features,
            n_pool=len(valid_spec_indices),
            molecule_name=molecule_name,
            slab_atoms=slab.atoms,
            bo_step_memory_in=bo_step_memory_in,
            transfer_state=transfer_state,
            state=acq_state,
            evaluate_batch=_eval_anchor_batch,
            sigma_scale=sigma_scale,
            rng=rng,
        )

        bo_memory, transfer_info = _pack_bo_outputs(acq_state, transfer_state)
        return JointTupletScreenOutcome(
            valid_configs=valid_configs,
            flat_results=_flatten_configs(valid_configs),
            bo_memory=bo_memory,
            transfer_info=transfer_info,
        )
