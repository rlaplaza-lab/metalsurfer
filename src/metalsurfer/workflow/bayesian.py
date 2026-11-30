"""Bayesian optimisation workflow orchestration."""

import logging
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from sklearn.preprocessing import StandardScaler

from .._logging import log_context
from ..config import (
    AdsorptionConfig,
    require_resolved_bo_batch_fields,
    require_transfer_capable_surrogate,
    resolved_bo_eval_budget,
)
from ..filters import interadsorbate_clearance
from ..ml.bayesian import (
    build_cumulative_refit_surrogate,
    build_spec_features_geometry_aware,
    build_transfer_surrogate,
    score_and_select,
    select_initial_bo_indices,
    splice_exploration_picks,
    train_surrogate,
)
from ..ml.features import extract_features
from ..ml.schema import PlacementRecord
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    PlacementDescriptor,
    PlacementSpec,
    ReferenceEnergies,
    ScreeningResult,
)
from ..placement.generators import (
    enumerate_placement_specs,
    log_site_sample,
)
from ..placement.site_context import SiteContext
from ..reporting import (
    BOPlacementFailure,
    BOValidationFailure,
    FailureSummary,
)
from ..surface_prep import Substrate
from .placement_fill import materialize_specs
from .shared import (
    MoleculeScreenOutcome,
    PlacementFailureEvent,
    ScreeningPrepareRequest,
    _finalize_screen_results,
    _optimize_and_evaluate_placements,
    _prepare_bo_pool_stage,
    _prepare_molecule_screening,
    _PreparedBOPool,
    _summarize_failure_events,
    _unique_relaxed_message,
    require_num_placements,
)

logger = logging.getLogger(__name__)


def _evaluate_placement_batch(
    specs: list,
    conformers: list[Atoms],
    slab: Substrate,
    calculator,
    ts_model,
    config: AdsorptionConfig,
    smiles: str,
    E_slab: float,
    E_mol: float,
    molecule_name: str,
    site_context: SiteContext | None = None,
    base_slab_for_frozen: Atoms | None = None,
    slab_for_sites: Atoms | None = None,
    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]] | None = None,
    saturation_reuse: bool = False,
    surface_prefix_atoms: int | None = None,
    capacity: int | None = None,
) -> tuple[list[ScreeningResult], list[PlacementFailureEvent]]:
    """Run placement wrap + optimization + validation for a batch of specs.

    BO callers pass a pre-validated pool; ``materialization_cache`` supplies
    geometry-valid adsorbates so generation is a cache hit (no backfill).

    Returns
    -------
    ``(results, failures)``
    """
    fill = materialize_specs(
        specs=specs,
        n_target=len(specs),
        conformers=conformers,
        slab_atoms=slab.atoms,
        calculator=calculator,
        config=config,
        smiles=smiles,
        site_context=site_context,
        material_type=slab.material_type,
        slab_for_sites=slab_for_sites,
        materialization_cache=materialization_cache,
        clamp_log_label=" (BO)",
        capacity=capacity,
    )
    all_combined = fill.combined
    placement_ids = fill.placement_ids
    placement_descriptors = fill.descriptors
    failures = list(fill.failures)

    if not all_combined:
        return [], failures

    results, validation_failure_events, _n_optimization_failed = (
        _optimize_and_evaluate_placements(
            all_combined,
            placement_ids,
            placement_descriptors,
            slab=slab.atoms,
            ts_model=ts_model,
            config=config,
            material_type=slab.material_type,
            energies=(E_slab, E_mol),
            molecule_name=molecule_name,
            base_slab_for_frozen=base_slab_for_frozen,
            saturation_reuse=saturation_reuse,
            log_prefix="BO batch ",
            surface_prefix_atoms=surface_prefix_atoms,
        )
    )
    failures.extend(validation_failure_events)
    return results, failures


def prepare_bo_pool(
    *,
    conformers: list[Atoms],
    slab: Substrate,
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    smiles: str,
    molecule_name: str,
    surface_type: str,
    pool_size: int,
    site_context: SiteContext | None,
    conformer_energies: list[float] | None,
    grid_info: Any | None,
) -> tuple[_PreparedBOPool | None, int]:
    """Enumerate specs, build geometry-aware features, scaler, and occupancy σ.

    Returns ``(pool, n_candidate_specs)``. *pool* is ``None`` when no usable
    feature rows exist; *n_candidate_specs* is the enumerated count (0 when
    enumeration itself was empty).
    """
    all_specs = enumerate_placement_specs(
        conformers,
        slab_for_sites,
        config,
        smiles,
        pool_size,
        filter_spec=config.placement_filter,
        site_context=site_context,
        seed=config.seed,
        full_slab=slab.atoms,
        conformer_energies=conformer_energies,
        grid_info=grid_info,
        material_type=slab.material_type,
    )
    n_specs = len(all_specs)
    if n_specs == 0:
        return None, 0

    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]] = {}
    candidate_features, valid_spec_indices = build_spec_features_geometry_aware(
        all_specs,
        conformers,
        slab.atoms,
        config,
        molecule=molecule_name,
        smiles=smiles,
        surface_id=surface_type,
        site_context=site_context,
        slab_for_sites=slab_for_sites,
        materialization_cache=materialization_cache,
        material_type=slab.material_type,
    )
    if candidate_features.empty:
        return None, n_specs

    scaled_candidate_features = StandardScaler().fit_transform(
        candidate_features.to_numpy(dtype=float)
    )
    pid_to_pool_position = {
        all_specs[valid_spec_indices[p]].placement_index: p
        for p in range(len(valid_spec_indices))
    }
    surface_prefix_atoms = len(slab_for_sites)
    occupied = (
        slab.atoms[surface_prefix_atoms:]
        if len(slab.atoms) > surface_prefix_atoms
        else Atoms()
    )
    sigma_scale = _occupancy_sigma_scales(
        candidate_features=candidate_features,
        valid_spec_indices=valid_spec_indices,
        all_specs=all_specs,
        materialization_cache=materialization_cache,
        occupied=occupied,
        material_type=slab.material_type,
        cell=np.asarray(slab.atoms.get_cell(), dtype=float),
        connectivity_multiplier=float(config.connectivity_multiplier),
    )
    return (
        _PreparedBOPool(
            all_specs=all_specs,
            candidate_features=candidate_features,
            valid_spec_indices=valid_spec_indices,
            scaled_candidate_features=scaled_candidate_features,
            materialization_cache=materialization_cache,
            pid_to_pool_position=pid_to_pool_position,
            sigma_scale=sigma_scale,
        ),
        n_specs,
    )


def _occupancy_sigma_scales(
    *,
    candidate_features: pd.DataFrame,
    valid_spec_indices: Sequence[int],
    all_specs: Sequence[PlacementSpec],
    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]],
    occupied: Atoms,
    material_type: str,
    cell: np.ndarray,
    connectivity_multiplier: float,
) -> np.ndarray:
    """Per-pool sigma inflation beside occupied adsorbates (shared BO / joint BO)."""
    sigma_scale = np.ones(len(candidate_features), dtype=float)
    if len(occupied) == 0:
        return sigma_scale
    for pool_i, spec_i in enumerate(valid_spec_indices):
        spec = all_specs[spec_i]
        placement_index = int(spec.placement_index)
        cached = materialization_cache.get(placement_index)
        if cached is None:
            raise ValueError(
                "occupancy sigma requires materialized geometry for "
                f"placement_index={placement_index} when the slab is occupied"
            )
        ads, _desc = cached
        _, _, scale = interadsorbate_clearance(
            ads,
            occupied,
            float(connectivity_multiplier),
            material_type=material_type,
            cell=cell,
        )
        sigma_scale[pool_i] = scale
    return sigma_scale


def _train_surrogate_for_bo(
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    *,
    config: AdsorptionConfig,
    sample_weight: np.ndarray | None = None,
):
    """Fit BO surrogate. Per-sample weights for transfer-capable surrogates."""
    return train_surrogate(
        X,
        y,
        surrogate=config.bo.surrogate,
        n_estimators=config.bo.n_estimators,
        random_state=config.seed,
        sample_weight=sample_weight,
        n_jobs=config.n_jobs,
    )


def bo_exploration_rng(
    config_seed: int,
    n_slab_atoms: int,
    *,
    molecule: str | None = None,
) -> np.random.RandomState:
    """Coverage- and molecule-decorrelated RNG stream for BO exploration.

    The slab atom count grows across saturation steps, so successive
    saturation molecules draw from decorrelated streams. In multi-molecule
    steps every adsorbate shares the *same* slab, so *molecule* is mixed into
    the seed too; without it, competing molecules would replay identical
    random/exploration draws against their respective pools.
    """
    mol_key = 0 if molecule is None else zlib.crc32(molecule.encode("utf-8"))
    combined = int(config_seed) + 1_000_003 * int(n_slab_atoms) + 7_385_609 * mol_key
    return np.random.RandomState(combined % (2**31))


@dataclass
class _TransferRoundState:
    """Mutable cross-step transfer bookkeeping for one BO screening call."""

    used_rounds: int = 0
    bad_rounds: int = 0
    disabled: bool = False
    disabled_reason: str | None = None
    last_mae_delta: float | None = None
    weight_share: float = 0.0


def _apply_transfer_result(state: _TransferRoundState, result) -> Any:
    """Copy transfer bookkeeping from a :class:`TransferSurrogateResult`."""
    state.weight_share = result.transfer_weight_share
    state.last_mae_delta = result.transfer_mae_delta
    state.bad_rounds = result.transfer_bad_rounds
    if result.transfer_used_this_round:
        state.used_rounds += 1
    if result.transfer_disabled:
        state.disabled = True
        state.disabled_reason = result.transfer_disabled_reason
    return result.surrogate


def _build_round_surrogate(
    *,
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    transfer_memory: BOStepMemory | None,
    state: _TransferRoundState,
    config: AdsorptionConfig,
) -> tuple[Any, bool]:
    """Fit one acquisition round's surrogate with optional cross-step transfer.

    Supports both transfer modes (``weighted`` incremental trust gating and
    ``cumulative_refit`` proximity-weighted refits with the same OOF MAE trust
    gate) and falls back to a plain current-observation fit whenever transfer
    is unavailable or disabled.

    Returns ``(surrogate, transfer_active)`` where *transfer_active* is true
    whenever transfer is eligible and not fully disabled. That flag drives
    random exploration within the batch even on rounds where the trust gate
    rejected the prior (domain-shift rounds still explore).
    """
    surrogate = None
    transfer = config.bo.transfer
    can_try_transfer = (
        transfer.enabled
        and transfer_memory is not None
        and len(transfer_memory.observed_X_rows) > 0
        and len(transfer_memory.observed_y) > 0
    )
    enough_current = len(X_current) >= transfer.min_step_observations
    can_try_weighted = (
        can_try_transfer
        and transfer.mode == "weighted"
        and not state.disabled
        and enough_current
    )
    can_try_refit = (
        can_try_transfer
        and transfer.mode == "cumulative_refit"
        and not state.disabled
        and enough_current
    )
    if can_try_refit and transfer_memory is not None:
        transfer_result = build_cumulative_refit_surrogate(
            X_current,
            y_current,
            transfer_memory.observed_X_rows,
            transfer_memory.observed_y,
            surrogate=require_transfer_capable_surrogate(config.bo.surrogate),
            n_estimators=config.bo.n_estimators,
            random_state=config.seed,
            n_jobs=config.n_jobs,
            weight_cap=transfer.weight_cap,
            proximity_lengthscale=transfer.proximity_lengthscale,
            proximity_floor=transfer.proximity_floor,
            mae_tolerance=transfer.mae_tolerance,
            transfer_bad_rounds=state.bad_rounds,
            trust_patience=transfer.trust_patience,
        )
        surrogate = _apply_transfer_result(state, transfer_result)
    elif can_try_weighted and transfer_memory is not None:
        transfer_result = build_transfer_surrogate(
            X_current,
            y_current,
            transfer_memory.observed_X_rows,
            transfer_memory.observed_y,
            surrogate=require_transfer_capable_surrogate(config.bo.surrogate),
            n_estimators=config.bo.n_estimators,
            random_state=config.seed,
            n_jobs=config.n_jobs,
            weight_cap=transfer.weight_cap,
            similarity_lengthscale=transfer.similarity_lengthscale,
            min_similarity=transfer.min_similarity,
            mae_tolerance=transfer.mae_tolerance,
            transfer_bad_rounds=state.bad_rounds,
            trust_patience=transfer.trust_patience,
            proximity_lengthscale=transfer.proximity_lengthscale,
            prior_step_ages=transfer_memory.step_ages,
            recency_lengthscale=transfer.recency_lengthscale,
        )
        surrogate = _apply_transfer_result(state, transfer_result)

    transfer_active = (can_try_refit or can_try_weighted) and not state.disabled
    if surrogate is None:
        surrogate = _train_surrogate_for_bo(
            X_current,
            y_current,
            config=config,
        )
    return surrogate, transfer_active


@dataclass
class _BOAcquisitionState:
    """Mutable observation bookkeeping for one BO acquisition loop.

    ``total_evaluated`` counts pool indices consumed by the evaluate callback,
    not rows in ``observed_y`` (joint packs write *n* labels per anchor;
    failure penalties add rows without consuming indices).

    ``n_independent_trials`` gates surrogate warmup: one per single-site
    observation row (including failure penalties) or one per joint pack.
    """

    observed_X_rows: list[dict[str, float]] = field(default_factory=list)
    observed_y: list[float] = field(default_factory=list)
    best_energy: float = float("inf")
    best_X_row: dict[str, float] | None = None
    evaluated: set[int] = field(default_factory=set)
    total_evaluated: int = 0
    n_independent_trials: int = 0


def _pack_bo_outputs(
    state: _BOAcquisitionState,
    transfer_state: _TransferRoundState,
) -> tuple[BOStepMemory, BOTransferInfo]:
    """Build step memory and transfer diagnostics from acquisition bookkeeping."""
    memory = BOStepMemory(
        observed_X_rows=[dict(r) for r in state.observed_X_rows],
        observed_y=[float(v) for v in state.observed_y],
        best_energy=(state.best_energy if np.isfinite(state.best_energy) else None),
        best_X_row=(dict(state.best_X_row) if state.best_X_row is not None else None),
    )
    info = BOTransferInfo(
        transfer_used=transfer_state.used_rounds > 0,
        transfer_disabled_reason=transfer_state.disabled_reason,
        transfer_bad_rounds=int(transfer_state.bad_rounds),
        transfer_last_mae_delta=transfer_state.last_mae_delta,
        transfer_weight_share=float(transfer_state.weight_share),
    )
    return memory, info


def run_bo_acquisition_loop(
    *,
    config: AdsorptionConfig,
    candidate_features: pd.DataFrame,
    scaled_candidate_features: np.ndarray,
    n_pool: int,
    molecule_name: str,
    slab_atoms: Atoms,
    bo_step_memory_in: BOStepMemory | None,
    transfer_state: _TransferRoundState,
    state: _BOAcquisitionState,
    evaluate_batch: Callable[[list[int]], None],
    sigma_scale: np.ndarray | None = None,
    log_acquisition_fallback: bool = False,
    log_empty_selection: bool = False,
    rng: np.random.RandomState | None = None,
) -> int:
    """Select pool indices; *evaluate_batch* owns labels and eval counts.

    Pass a shared *rng* when the callback also draws from the exploration
    stream (joint companion assembly). Pass a precomputed *sigma_scale* when
    occupancy inflation is fixed for the screening call.
    """
    initial_random, bo_batch_size = require_resolved_bo_batch_fields(
        config, context="acquisition"
    )
    bo_eval_budget = initial_random + config.bo.total_batches * bo_batch_size
    n_slab = len(slab_atoms)
    if rng is None:
        rng = bo_exploration_rng(config.seed, n_slab, molecule=molecule_name)
    # Separate stream from *rng* so initial sampling does not advance exploration.
    initial_seed = int(
        bo_exploration_rng(config.seed, n_slab, molecule=molecule_name).randint(
            0, 2**31 - 1
        )
    )
    n_initial = min(initial_random, n_pool)
    initial_positions = select_initial_bo_indices(
        candidate_features,
        n_initial,
        sampling=config.bo.initial_sampling,
        random_state=initial_seed,
        scaled_features=scaled_candidate_features,
    )
    evaluate_batch(initial_positions)

    batches_run = 0
    while (
        batches_run < config.bo.total_batches and state.total_evaluated < bo_eval_budget
    ):
        unevaluated = [p for p in range(n_pool) if p not in state.evaluated]
        if not unevaluated:
            break
        room = bo_eval_budget - state.total_evaluated
        if room <= 0:
            break
        if state.n_independent_trials < 3:
            n_extra = min(bo_batch_size, len(unevaluated), room)
            next_positions = rng.choice(
                unevaluated, size=n_extra, replace=False
            ).tolist()
        else:
            surrogate, transfer_active = _build_round_surrogate(
                X_current=pd.DataFrame(state.observed_X_rows),
                y_current=np.array(state.observed_y),
                transfer_memory=bo_step_memory_in,
                state=transfer_state,
                config=config,
            )
            batch_size = min(bo_batch_size, len(unevaluated), room)
            acquisition = config.bo.acquisition
            f_best = state.best_energy if np.isfinite(state.best_energy) else None
            if acquisition in ("ei", "pi") and f_best is None:
                if log_acquisition_fallback:
                    logger.info(
                        "BO: no valid E_ads yet; using LCB instead of %s for this batch",
                        acquisition,
                    )
                acquisition = "lcb"
            next_positions = score_and_select(
                surrogate,
                candidate_features,
                batch_size=batch_size,
                kappa=config.bo.ucb_kappa,
                evaluated_indices=state.evaluated,
                acquisition=acquisition,
                f_best=f_best,
                scaled_features=scaled_candidate_features,
                n_jobs=config.n_jobs,
                sigma_scale=sigma_scale,
            )
            if transfer_active:
                next_positions = splice_exploration_picks(
                    rng,
                    next_positions,
                    pool_size=n_pool,
                    evaluated_indices=state.evaluated,
                    exploration_fraction=config.bo.transfer.exploration_fraction,
                )
        if not next_positions:
            if log_empty_selection:
                logger.info("BO: no more candidates to evaluate")
            break
        evaluate_batch(next_positions)
        batches_run += 1
    return batches_run


def process_molecule_bayesian(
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
    slab_energy_override: float | None = None,
    symmetry_broken: bool = False,
    bo_step_memory_in: BOStepMemory | None = None,
    conformers: list[Atoms] | None = None,
    conformer_energies: list[float] | None = None,
    skip_workload_autotune: bool = False,
    saturation_reuse: bool = False,
    site_context: SiteContext | None = None,
    debug_sites_step: int | None = None,
) -> MoleculeScreenOutcome:
    """Bayesian-optimisation-guided placement screening for one molecule.

    Parameters
    ----------
    smiles
        SMILES string of the molecule.
    molecule_name
        Human-readable molecule identifier.
    slab
        Substrate container.
    calculator
        ASE calculator instance.
    reference_energies
        Reference energies for slab and molecules.
    ts_model
        Transition-state model (optional).
    config
        Adsorption configuration (required).
    surface_type
        Surface type label.
    reference_smiles
        SMILES used for reference energy lookup.
    base_slab_for_frozen
        Base slab for freeze constraints.
    slab_energy_override
        Override slab reference energy.
    symmetry_broken
        Whether symmetry is broken.
    bo_step_memory_in
        Prior BO step memory for transfer learning.
    conformers
        Pre-generated conformers (optional).
    conformer_energies
        Energies aligned with conformers (optional).
    skip_workload_autotune
        Whether to skip workload autotuning.
    saturation_reuse
        Reuse the slab+adsorbate autobatcher across acquisition batches
        (default False; saturation callers pass True).
    site_context
        Pre-resolved site catalog (optional).
    debug_sites_step
        Saturation step index for ``debug_write_sites`` filenames (optional).
    """
    with log_context(
        molecule=molecule_name,
        surface_type=surface_type,
        seed=config.seed,
    ):
        failure_summary: FailureSummary | None = None
        transfer_info = BOTransferInfo()
        bo_memory: BOStepMemory | None = None

        def _outcome(results: list[ScreeningResult]) -> MoleculeScreenOutcome:
            return MoleculeScreenOutcome(
                results=results,
                failure_summary=failure_summary,
                bo_memory=bo_memory,
                transfer_info=transfer_info,
            )

        def _bail_outcome(summary: FailureSummary) -> MoleculeScreenOutcome:
            nonlocal failure_summary
            failure_summary = summary
            return _outcome([])

        ctx, early_failure, reference_smiles = _prepare_molecule_screening(
            ScreeningPrepareRequest(
                smiles=smiles,
                molecule_name=molecule_name,
                slab=slab,
                calculator=calculator,
                reference_energies=reference_energies,
                ts_model=ts_model,
                config=config,
                base_slab_for_frozen=base_slab_for_frozen,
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
            )
        )
        if ctx is None:
            if early_failure is None:
                raise RuntimeError(
                    "BO screening returned no context and no early failure"
                )
            return _bail_outcome(early_failure)

        slab = ctx.slab
        slab_for_sites = ctx.slab_for_sites
        effective_base_slab_for_frozen = ctx.effective_base_slab_for_frozen
        conformers = ctx.conformers
        conformer_energies = ctx.conformer_energies
        site_context = ctx.site_context
        config = ctx.config
        E_slab = ctx.E_slab
        E_mol = ctx.E_mol

        require_resolved_bo_batch_fields(config, context="Bayesian screening")
        require_num_placements(config, "for Bayesian screening")
        bo_eval_budget = resolved_bo_eval_budget(config)

        stage = _prepare_bo_pool_stage(
            conformers=conformers,
            slab=slab,
            slab_for_sites=slab_for_sites,
            config=config,
            smiles=smiles,
            molecule_name=molecule_name,
            surface_type=surface_type,
            site_context=site_context,
            conformer_energies=conformer_energies,
            pool_prep_fn=prepare_bo_pool,
        )
        max_enumerated_specs = stage.max_enumerated_specs
        grid_info = stage.grid_info
        if stage.pool is None:
            if stage.capacity_exhausted or stage.n_candidate_specs == 0:
                if stage.capacity_exhausted:
                    logger.warning(
                        "No enumerated placement capacity for BO (max_enumerated_specs=%d)",
                        max_enumerated_specs,
                    )
                else:
                    logger.warning("No candidate specs generated for BO")
                return _bail_outcome(
                    BOPlacementFailure(n_candidate_specs=0, n_valid_pool=0)
                )
            logger.warning("BO: no specs produced valid placements; aborting")
            return _bail_outcome(
                BOPlacementFailure(
                    n_candidate_specs=stage.n_candidate_specs,
                    n_valid_pool=0,
                )
            )

        pool = stage.pool
        all_specs = pool.all_specs
        candidate_features = pool.candidate_features
        valid_spec_indices = pool.valid_spec_indices
        scaled_candidate_features = pool.scaled_candidate_features
        materialization_cache = pool.materialization_cache
        pid_to_pool_position = pool.pid_to_pool_position
        sigma_scale = pool.sigma_scale

        logger.info(
            "BO: %d/%d candidate specs, batches=%d (initial=%d, batch=%d, eval_budget=%d, kappa=%.2f)",
            len(all_specs),
            max_enumerated_specs,
            config.bo.total_batches,
            config.bo.initial_random,
            config.bo.batch_size,
            bo_eval_budget,
            config.bo.ucb_kappa,
        )
        if grid_info is not None:
            log_site_sample(grid_info, bo_eval_budget)

        surface_prefix_atoms = len(slab_for_sites)
        all_results: list[ScreeningResult] = []
        # Maps placement_id → index in observed_* for valid batch hits so a later
        # filter rejection can replace (not double-append) the y label.
        observed_result_index_by_pid: dict[int, int] = {}
        bo_failure_events: list[PlacementFailureEvent] = []
        transfer_state = _TransferRoundState()
        acq_state = _BOAcquisitionState()

        def _flush_bo_outputs() -> None:
            nonlocal bo_memory, transfer_info
            bo_memory, transfer_info = _pack_bo_outputs(acq_state, transfer_state)

        def _failure_penalty(stage: str, reason: str) -> float:
            overrides = config.bo.failure_penalty_overrides
            if reason in overrides:
                return float(overrides[reason])
            if stage in overrides:
                return float(overrides[stage])
            return float(config.bo.failure_penalty_default)

        def _recompute_best_from_observations() -> None:
            acq_state.best_energy = float("inf")
            acq_state.best_X_row = None
            for features, y in zip(
                acq_state.observed_X_rows, acq_state.observed_y, strict=True
            ):
                if y < acq_state.best_energy:
                    acq_state.best_energy = float(y)
                    acq_state.best_X_row = dict(features)

        def _append_penalty_observation(
            record,
            stage: str,
            reason: str,
            *,
            replace_pid: int | None = None,
        ) -> None:
            """Record a failure penalty; optionally replace a prior valid label.

            When *replace_pid* matches a previously appended valid observation,
            overwrite that row instead of appending a second contradictory y for
            the same features (post-filter rejects of otherwise-valid poses).
            """
            penalty = _failure_penalty(stage, reason)
            record.converged = False
            record.failure_stage = stage
            record.failure_reason = reason
            record.is_penalty_label = True
            record.label_source = "bo_failure_penalty"
            record.energy_adsorption = penalty
            features = extract_features(record)
            idx = (
                observed_result_index_by_pid.get(replace_pid)
                if replace_pid is not None
                else None
            )
            if idx is not None:
                acq_state.observed_X_rows[idx] = features
                acq_state.observed_y[idx] = penalty
                if replace_pid is not None:
                    observed_result_index_by_pid.pop(replace_pid, None)
                _recompute_best_from_observations()
            else:
                acq_state.observed_X_rows.append(features)
                acq_state.observed_y.append(penalty)
                acq_state.n_independent_trials += 1

        def _run_batch(pool_positions: list[int]) -> None:
            batch_specs = [all_specs[valid_spec_indices[p]] for p in pool_positions]

            batch_results, batch_failures = _evaluate_placement_batch(
                batch_specs,
                conformers,
                slab,
                calculator,
                ts_model,
                config,
                smiles,
                E_slab,
                E_mol,
                molecule_name,
                site_context=site_context,
                base_slab_for_frozen=effective_base_slab_for_frozen,
                slab_for_sites=slab_for_sites,
                materialization_cache=materialization_cache,
                saturation_reuse=saturation_reuse,
                surface_prefix_atoms=surface_prefix_atoms,
                capacity=max_enumerated_specs,
            )

            acq_state.evaluated.update(pool_positions)
            acq_state.total_evaluated += len(pool_positions)
            all_results.extend(batch_results)
            bo_failure_events.extend(batch_failures)

            for r in batch_results:
                pool_pos = pid_to_pool_position.get(r.placement_id)
                features: dict[str, float]
                if pool_pos is not None:
                    features = {
                        str(k): float(v)
                        for k, v in candidate_features.iloc[pool_pos].to_dict().items()
                    }
                else:
                    record = PlacementRecord.from_descriptor(
                        r.placement_descriptor,
                        molecule=molecule_name,
                        smiles=smiles,
                        surface_id=surface_type,
                        config=config,
                        material_type=slab.material_type,
                    )
                    features = extract_features(record)
                observed_result_index_by_pid[r.placement_id] = len(
                    acq_state.observed_X_rows
                )
                acq_state.observed_X_rows.append(features)
                acq_state.observed_y.append(r.energy_adsorption)
                acq_state.n_independent_trials += 1
                if r.energy_adsorption < acq_state.best_energy:
                    acq_state.best_energy = r.energy_adsorption
                    acq_state.best_X_row = dict(features)

            if config.bo.include_failure_negatives:
                for event in batch_failures:
                    pool_pos = pid_to_pool_position.get(event.placement_id)
                    if pool_pos is None:
                        continue
                    spec = all_specs[valid_spec_indices[pool_pos]]
                    record = (
                        PlacementRecord.from_descriptor(
                            event.descriptor,
                            molecule=molecule_name,
                            smiles=smiles,
                            surface_id=surface_type,
                            config=config,
                            material_type=slab.material_type,
                        )
                        if event.descriptor is not None
                        else PlacementRecord.from_spec(
                            spec,
                            molecule=molecule_name,
                            smiles=smiles,
                            surface_id=surface_type,
                            config=config,
                            material_type=slab.material_type,
                        )
                    )
                    _append_penalty_observation(record, event.stage, event.reason)

            if batch_results:
                batch_best = min(r.energy_adsorption for r in batch_results)
                logger.info(
                    "BO batch: %d evaluated, %d valid, %d failed, batch_best=%.4f, overall_best=%.4f",
                    len(pool_positions),
                    len(batch_results),
                    len(batch_failures),
                    batch_best,
                    acq_state.best_energy,
                )
            else:
                logger.info(
                    "BO batch: %d evaluated, 0 valid results, %d failed",
                    len(pool_positions),
                    len(batch_failures),
                )

        batches_run = run_bo_acquisition_loop(
            config=config,
            candidate_features=candidate_features,
            scaled_candidate_features=scaled_candidate_features,
            n_pool=len(valid_spec_indices),
            molecule_name=molecule_name,
            slab_atoms=slab.atoms,
            bo_step_memory_in=bo_step_memory_in,
            transfer_state=transfer_state,
            state=acq_state,
            evaluate_batch=_run_batch,
            sigma_scale=sigma_scale,
            log_acquisition_fallback=True,
            log_empty_selection=True,
        )

        logger.info(
            "BO complete: %d total evaluated (%d acquisition batches), %d valid results, best E_ads=%.4f eV",
            acq_state.total_evaluated,
            batches_run,
            len(all_results),
            acq_state.best_energy
            if np.isfinite(acq_state.best_energy)
            else float("nan"),
        )
        _summarize_failure_events(
            bo_failure_events, label=f"{molecule_name} BO evaluation"
        )

        if not all_results:
            _flush_bo_outputs()
            return _bail_outcome(
                BOValidationFailure(
                    n_candidate_specs=len(all_specs),
                    n_valid_pool=len(valid_spec_indices),
                    n_evaluated=acq_state.total_evaluated,
                    n_valid_results=0,
                )
            )

        # BO also builds failure-penalty negatives for rejected non-duplicates.
        filtered, _, filter_failure, bo_duplicate_results = _finalize_screen_results(
            all_results,
            slab_atoms=slab.atoms,
            reference_smiles=reference_smiles,
            config=config,
            material_type=slab.material_type,
            surface_prefix_atoms=surface_prefix_atoms,
        )
        duplicate_result_ids = {id(result) for result in bo_duplicate_results}
        kept_result_ids = {id(result) for result in filtered}
        rejected_after_filter = [r for r in all_results if id(r) not in kept_result_ids]
        rejected_non_duplicate = [
            r for r in rejected_after_filter if id(r) not in duplicate_result_ids
        ]
        if rejected_non_duplicate:
            filter_failures = [
                PlacementFailureEvent(
                    placement_id=r.placement_id,
                    stage="filter",
                    reason="filtered_out_postprocessing",
                    descriptor=r.placement_descriptor,
                )
                for r in rejected_non_duplicate
            ]
            _summarize_failure_events(
                filter_failures, label=f"{molecule_name} BO post-filter"
            )
            if config.bo.include_failure_negatives:
                for event in filter_failures:
                    if event.descriptor is None:
                        continue
                    record = PlacementRecord.from_descriptor(
                        event.descriptor,
                        molecule=molecule_name,
                        smiles=smiles,
                        surface_id=surface_type,
                        config=config,
                        material_type=slab.material_type,
                    )
                    _append_penalty_observation(
                        record,
                        event.stage,
                        event.reason,
                        replace_pid=event.placement_id,
                    )

        uniqueness = _unique_relaxed_message(
            n_unique=len(filtered),
            n_collapsed=len(bo_duplicate_results),
        )
        if not filtered:
            logger.warning("%s", uniqueness)
            _flush_bo_outputs()
            if filter_failure is None:
                raise RuntimeError(
                    "BO filtering emptied results without a FilterFailure summary"
                )
            return _bail_outcome(filter_failure)
        logger.info(
            "%s, E_ads range [%.4f, %.4f]",
            uniqueness,
            min(r.energy_adsorption for r in filtered),
            max(r.energy_adsorption for r in filtered),
        )
        _flush_bo_outputs()
        return _outcome(filtered)
