"""Bayesian optimisation workflow orchestration."""

import logging
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from .._logging import log_context
from .._numeric_defaults import (
    DEFAULT_BO_AUTO_POOL_CAP,
    DEFAULT_BO_POOL_EVAL_OVERSAMPLE,
    DEFAULT_BO_SURROGATE_WARMUP_TRIALS,
)
from ..config import (
    AdsorptionConfig,
    require_resolved_bo_batch_fields,
    require_transfer_capable_surrogate,
    resolved_bo_eval_budget,
)
from ..filters import (
    _fingerprint_from_mol,
    _min_covalent_ratio_from_arrays,
    _mol_from_smiles,
    _pbc_for_cell,
    _ReferenceFingerprint,
    check_decomposition,
    occupancy_sigma_scale,
    require_rdkit_chem,
)
from ..ml.bayesian import (
    build_cumulative_refit_surrogate,
    build_spec_features_geometry_aware,
    build_transfer_surrogate,
    score_and_select,
    select_initial_bo_indices,
    splice_exploration_picks,
    train_surrogate,
)
from ..ml.features import extract_descriptor_features
from ..ml.regression import _PoseMetricScaler
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    PlacementDescriptor,
    PlacementSpec,
    ReferenceEnergies,
    ScreeningResult,
)
from ..placement.cutoffs import tabulated_radii
from ..placement.generators import (
    enumerate_placement_specs,
    estimate_placement_spec_capacity,
    log_site_sample,
)
from ..placement.site_context import SiteContext
from ..reporting import (
    BOPlacementFailure,
    BOValidationFailure,
    FailureSummary,
    FilterFailure,
)
from ..surface_prep import Substrate
from .placement_fill import _resolve_spec_grid_and_capacity, materialize_specs
from .shared import (
    MoleculeScreeningContext,
    MoleculeScreenOutcome,
    PlacementFailureEvent,
    ScreeningPrepareRequest,
    _adsorbate_unit_count_ok,
    _finalize_screen_results,
    _maybe_write_initial_placements,
    _optimize_and_evaluate_placements,
    _prepare_molecule_screening,
    _summarize_failure_events,
    _unique_relaxed_message,
)

logger = logging.getLogger(__name__)

_BO_RNG_SLAB_SEED_MIXER = 1_000_003
_BO_RNG_MOL_SEED_MIXER = 7_385_609
_INT32_SEED_MODULUS = 2**31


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
    surface_prefix_atoms: int | None = None,
    capacity: int | None = None,
    surface_type: str = "manual",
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

    _maybe_write_initial_placements(
        all_combined,
        placement_ids,
        config=config,
        surface_type=surface_type,
        molecule_name=molecule_name,
    )

    results, validation_failure_events, _ = _optimize_and_evaluate_placements(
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
        log_prefix="BO batch ",
        surface_prefix_atoms=surface_prefix_atoms,
    )
    failures.extend(validation_failure_events)
    return results, failures


@dataclass(frozen=True)
class _PreparedBOPool:
    """Shared BO candidate pool after enumeration and geometry-aware features."""

    all_specs: list[PlacementSpec]
    candidate_features: pd.DataFrame
    valid_spec_indices: list[int]
    scaled_candidate_features: np.ndarray
    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]]
    pid_to_pool_position: dict[int, int]
    sigma_scale: np.ndarray


@dataclass(frozen=True)
class BOPoolStage:
    """Prepared BO candidate pool plus enumeration diagnostics."""

    pool: _PreparedBOPool | None
    max_enumerated_specs: int
    n_candidate_specs: int
    grid_info: Any | None
    failure: BOPlacementFailure | None = None
    site_context: SiteContext | None = None


def _prepare_bo_pool_stage(
    *,
    conformers: list[Atoms],
    slab: Substrate,
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    smiles: str,
    site_context: SiteContext | None,
    conformer_energies: list[float] | None,
) -> BOPoolStage:
    """Resolve BO grid, capacity, pool size, features, scaler, and occupancy σ."""
    grid_info, max_enumerated_specs, resolved_site_context = (
        _resolve_spec_grid_and_capacity(
            conformers=conformers,
            slab_for_sites=slab_for_sites,
            config=config,
            smiles=smiles,
            site_context=site_context,
            slab_atoms=slab.atoms,
            material_type=slab.material_type,
            capacity_fn=estimate_placement_spec_capacity,
        )
    )
    if config.bo.candidate_pool_size is not None:
        pool_size = config.bo.candidate_pool_size
    else:
        auto_cap = DEFAULT_BO_AUTO_POOL_CAP
        if config.bo.initial_random is not None and config.bo.batch_size is not None:
            auto_cap = max(
                auto_cap,
                DEFAULT_BO_POOL_EVAL_OVERSAMPLE * resolved_bo_eval_budget(config),
            )
        pool_size = min(max_enumerated_specs, auto_cap)

    def _empty_stage(n_specs: int) -> BOPoolStage:
        return BOPoolStage(
            pool=None,
            max_enumerated_specs=max_enumerated_specs,
            n_candidate_specs=n_specs,
            grid_info=grid_info,
            failure=BOPlacementFailure(n_candidate_specs=n_specs, n_valid_pool=0),
            site_context=resolved_site_context,
        )

    if pool_size <= 0:
        logger.warning(
            "No enumerated placement capacity for BO (max_enumerated_specs=%d)",
            max_enumerated_specs,
        )
        return _empty_stage(0)

    all_specs = enumerate_placement_specs(
        conformers,
        slab_for_sites,
        config,
        smiles,
        pool_size,
        filter_spec=config.placement_filter,
        site_context=resolved_site_context,
        seed=config.seed,
        full_slab=slab.atoms,
        conformer_energies=conformer_energies,
        grid_info=grid_info,
        material_type=slab.material_type,
    )
    n_specs = len(all_specs)
    if n_specs == 0:
        logger.warning("No candidate specs generated for BO")
        return _empty_stage(0)

    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]] = {}
    candidate_features, valid_spec_indices = build_spec_features_geometry_aware(
        all_specs,
        conformers,
        slab.atoms,
        config,
        smiles=smiles,
        site_context=resolved_site_context,
        slab_for_sites=slab_for_sites,
        materialization_cache=materialization_cache,
        material_type=slab.material_type,
    )
    if candidate_features.empty:
        logger.warning("BO: no specs produced valid placements; aborting")
        return _empty_stage(n_specs)

    surface_prefix_atoms = len(slab_for_sites)
    occupied = (
        slab.atoms[surface_prefix_atoms:]
        if len(slab.atoms) > surface_prefix_atoms
        else Atoms()
    )
    pool = _PreparedBOPool(
        all_specs=all_specs,
        candidate_features=candidate_features,
        valid_spec_indices=valid_spec_indices,
        scaled_candidate_features=_PoseMetricScaler().fit_transform(candidate_features),
        materialization_cache=materialization_cache,
        pid_to_pool_position={
            all_specs[valid_spec_indices[p]].placement_index: p
            for p in range(len(valid_spec_indices))
        },
        sigma_scale=_occupancy_sigma_scales(
            candidate_features=candidate_features,
            valid_spec_indices=valid_spec_indices,
            all_specs=all_specs,
            materialization_cache=materialization_cache,
            occupied=occupied,
            material_type=slab.material_type,
            cell=np.asarray(slab.atoms.get_cell(), dtype=float),
            connectivity_multiplier=float(config.connectivity_multiplier),
        ),
    )
    return BOPoolStage(
        pool=pool,
        max_enumerated_specs=max_enumerated_specs,
        n_candidate_specs=n_specs,
        grid_info=grid_info,
        site_context=resolved_site_context,
    )


def _prepare_bo_screening_context(
    request: ScreeningPrepareRequest,
    *,
    bo_context_label: str,
    prepare_fn: Callable[
        [ScreeningPrepareRequest],
        tuple[MoleculeScreeningContext | None, FailureSummary | None, str],
    ] = _prepare_molecule_screening,
    pool_stage_fn: Callable[..., BOPoolStage] = _prepare_bo_pool_stage,
) -> tuple[
    MoleculeScreeningContext | None,
    BOPoolStage | None,
    str,
    FailureSummary | None,
]:
    """Run screening preamble + BO pool preparation shared by single and joint BO."""
    ctx, early_failure, resolved_reference = prepare_fn(request)
    if ctx is None:
        return None, None, resolved_reference, early_failure
    require_resolved_bo_batch_fields(ctx.config, context=bo_context_label)
    stage = pool_stage_fn(
        conformers=ctx.conformers,
        slab=ctx.slab,
        slab_for_sites=ctx.slab_for_sites,
        config=ctx.config,
        smiles=request.smiles,
        site_context=ctx.site_context,
        conformer_energies=ctx.conformer_energies,
    )
    if stage.site_context is not None and stage.site_context is not ctx.site_context:
        ctx.site_context = stage.site_context
    if stage.pool is None:
        return ctx, stage, resolved_reference, stage.failure
    return ctx, stage, resolved_reference, None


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
    cell_arr = np.asarray(cell, dtype=float)
    pbc = _pbc_for_cell(material_type, cell_arr)
    occ_pos = np.asarray(occupied.get_positions(), dtype=float)
    occ_radii = tabulated_radii(list(occupied.get_chemical_symbols()), kind="covalent")
    cov_cache: dict[tuple[str, ...], np.ndarray] = {}
    mult = float(connectivity_multiplier)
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
        if len(ads) == 0:
            continue
        syms_key = tuple(ads.get_chemical_symbols())
        ads_radii = cov_cache.get(syms_key)
        if ads_radii is None:
            ads_radii = tabulated_radii(list(syms_key), kind="covalent")
            cov_cache[syms_key] = ads_radii
        ratio = _min_covalent_ratio_from_arrays(
            np.asarray(ads.get_positions(), dtype=float),
            ads_radii,
            occ_pos,
            occ_radii,
            cell=cell_arr,
            pbc=pbc,
        )
        sigma_scale[pool_i] = occupancy_sigma_scale(ratio, mult)
    return sigma_scale


def _train_surrogate_for_bo(
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    *,
    config: AdsorptionConfig,
    sample_weight: np.ndarray | None = None,
    is_penalty: Sequence[bool] | np.ndarray | None = None,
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
        is_penalty=is_penalty,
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
    combined = (
        int(config_seed)
        + _BO_RNG_SLAB_SEED_MIXER * int(n_slab_atoms)
        + _BO_RNG_MOL_SEED_MIXER * mol_key
    )
    return np.random.RandomState(combined % _INT32_SEED_MODULUS)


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
    current_is_penalty: Sequence[bool] | None = None,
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
    can_try = (
        transfer.enabled
        and transfer_memory is not None
        and len(transfer_memory.observed_X_rows) > 0
        and len(transfer_memory.observed_y) > 0
        and not state.disabled
        and len(X_current) >= transfer.min_step_observations
        and transfer.mode in ("cumulative_refit", "weighted")
    )
    if can_try and transfer_memory is not None:
        common_kwargs: dict[str, Any] = {
            "surrogate": require_transfer_capable_surrogate(config.bo.surrogate),
            "n_estimators": config.bo.n_estimators,
            "random_state": config.seed,
            "n_jobs": config.n_jobs,
            "weight_cap": transfer.weight_cap,
            "mae_tolerance": transfer.mae_tolerance,
            "transfer_bad_rounds": state.bad_rounds,
            "trust_patience": transfer.trust_patience,
            "current_is_penalty": current_is_penalty,
            "prior_is_penalty": (
                transfer_memory.observed_is_penalty
                if transfer_memory.observed_is_penalty is not None
                and len(transfer_memory.observed_is_penalty)
                == len(transfer_memory.observed_y)
                else None
            ),
        }
        if transfer.mode == "cumulative_refit":
            transfer_result = build_cumulative_refit_surrogate(
                X_current,
                y_current,
                transfer_memory.observed_X_rows,
                transfer_memory.observed_y,
                proximity_lengthscale=transfer.proximity_lengthscale,
                proximity_floor=transfer.proximity_floor,
                **common_kwargs,
            )
        else:
            transfer_result = build_transfer_surrogate(
                X_current,
                y_current,
                transfer_memory.observed_X_rows,
                transfer_memory.observed_y,
                similarity_lengthscale=transfer.similarity_lengthscale,
                min_similarity=transfer.min_similarity,
                prior_step_ages=transfer_memory.step_ages,
                recency_lengthscale=transfer.recency_lengthscale,
                **common_kwargs,
            )
        surrogate = _apply_transfer_result(state, transfer_result)

    transfer_active = can_try and not state.disabled
    if surrogate is None:
        surrogate = _train_surrogate_for_bo(
            X_current,
            y_current,
            config=config,
            is_penalty=current_is_penalty,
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
    observed_is_penalty: list[bool] = field(default_factory=list)
    best_energy: float = float("inf")
    best_X_row: dict[str, float] | None = None
    evaluated: set[int] = field(default_factory=set)
    total_evaluated: int = 0
    n_independent_trials: int = 0


def _bo_failure_penalty(config: AdsorptionConfig, stage: str, reason: str) -> float:
    """Resolve BO penalty label from reason/stage overrides or default."""
    overrides = config.bo.failure_penalty_overrides
    if reason in overrides:
        return float(overrides[reason])
    if stage in overrides:
        return float(overrides[stage])
    return float(config.bo.failure_penalty_default)


def _pack_bo_outputs(
    state: _BOAcquisitionState,
    transfer_state: _TransferRoundState,
    *,
    label_kind: str = "e_ads",
    molecule: str | None = None,
    smiles: str | None = None,
) -> tuple[BOStepMemory, BOTransferInfo]:
    """Build step memory and transfer diagnostics from acquisition bookkeeping."""
    has_pen = len(state.observed_is_penalty) == len(state.observed_y) and any(
        state.observed_is_penalty
    )
    memory = BOStepMemory(
        observed_X_rows=[dict(r) for r in state.observed_X_rows],
        observed_y=[float(v) for v in state.observed_y],
        best_energy=(state.best_energy if np.isfinite(state.best_energy) else None),
        best_X_row=(dict(state.best_X_row) if state.best_X_row is not None else None),
        molecule=molecule,
        smiles=smiles,
        label_kind=label_kind,
        observed_is_penalty=(
            [bool(p) for p in state.observed_is_penalty] if has_pen else None
        ),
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
) -> int:
    """Select pool indices; *evaluate_batch* owns labels and eval counts.

    Pass a precomputed *sigma_scale* when occupancy inflation is fixed for the
    screening call.
    """
    initial_random, bo_batch_size = require_resolved_bo_batch_fields(
        config, context="acquisition"
    )
    bo_eval_budget = initial_random + config.bo.total_batches * bo_batch_size
    n_slab = len(slab_atoms)
    rng = bo_exploration_rng(config.seed, n_slab, molecule=molecule_name)
    # Separate stream from *rng* so initial sampling does not advance exploration.
    initial_seed = int(
        bo_exploration_rng(config.seed, n_slab, molecule=molecule_name).randint(
            0, _INT32_SEED_MODULUS - 1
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
        if state.n_independent_trials < DEFAULT_BO_SURROGATE_WARMUP_TRIALS:
            n_extra = min(bo_batch_size, len(unevaluated), room)
            next_positions = rng.choice(
                unevaluated, size=n_extra, replace=False
            ).tolist()
        else:
            cur_pen = (
                state.observed_is_penalty
                if len(state.observed_is_penalty) == len(state.observed_y)
                else None
            )
            surrogate, transfer_active = _build_round_surrogate(
                X_current=pd.DataFrame(state.observed_X_rows),
                y_current=np.array(state.observed_y),
                transfer_memory=bo_step_memory_in,
                state=transfer_state,
                config=config,
                current_is_penalty=cur_pen,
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
                xi=config.bo.acquisition_xi,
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
    base_slab_for_sites: Atoms | None = None,
    slab_energy_override: float | None = None,
    symmetry_broken: bool = False,
    bo_step_memory_in: BOStepMemory | None = None,
    conformers: list[Atoms] | None = None,
    conformer_energies: list[float] | None = None,
    skip_workload_autotune: bool = False,
    site_context: SiteContext | None = None,
    debug_sites_step: int | None = None,
    expected_adsorbate_units: int | None = None,
    permanent_slab_len: int | None = None,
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
        TorchSim model (optional).
    config
        Adsorption configuration (required).
    surface_type
        Surface type label.
    reference_smiles
        SMILES used for reference energy lookup.
    base_slab_for_frozen
        Base slab for freeze constraints.
    base_slab_for_sites
        Optional site/occupancy prefix (length defines the cut). When omitted,
        *base_slab_for_frozen* keeps the dual site+freeze role.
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
    site_context
        Pre-resolved site catalog (optional).
    debug_sites_step
        Saturation step index for ``debug_write_sites`` filenames (optional).
    expected_adsorbate_units
        Expected connected adsorbate component count for saturation topology
        filtering (optional).
    permanent_slab_len
        Atom count of the permanent substrate prefix when counting adsorbate
        components (optional; defaults to ``len(slab.atoms)``).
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

        ctx, stage, reference_smiles, early_failure = _prepare_bo_screening_context(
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
            bo_context_label="Bayesian screening",
        )
        if ctx is None or stage is None or stage.pool is None:
            assert early_failure is not None
            return _bail_outcome(early_failure)

        pool = stage.pool
        config = ctx.config
        slab = ctx.slab
        bo_eval_budget = resolved_bo_eval_budget(config)

        logger.info(
            "BO: %d/%d candidate specs, batches=%d (initial=%d, batch=%d, eval_budget=%d, kappa=%.2f)",
            len(pool.all_specs),
            stage.max_enumerated_specs,
            config.bo.total_batches,
            config.bo.initial_random,
            config.bo.batch_size,
            bo_eval_budget,
            config.bo.ucb_kappa,
        )
        if stage.grid_info is not None:
            log_site_sample(stage.grid_info, bo_eval_budget)

        surface_prefix_atoms = len(ctx.slab_for_sites)
        all_results: list[ScreeningResult] = []
        # Maps placement_id → index in observed_* for valid batch hits so a later
        # filter rejection can replace (not double-append) the y label.
        observed_result_index_by_pid: dict[int, int] = {}
        bo_failure_events: list[PlacementFailureEvent] = []
        n_topo_rejected = 0
        transfer_state = _TransferRoundState()
        acq_state = _BOAcquisitionState()

        def _flush_bo_outputs() -> None:
            nonlocal bo_memory, transfer_info
            bo_memory, transfer_info = _pack_bo_outputs(
                acq_state,
                transfer_state,
                molecule=molecule_name,
                smiles=smiles,
            )

        def _pool_feature_dict(pool_pos: int) -> dict[str, float]:
            return {
                str(k): float(v)
                for k, v in pool.candidate_features.iloc[pool_pos].to_dict().items()
            }

        def _recompute_best_from_observations() -> None:
            acq_state.best_energy = float("inf")
            acq_state.best_X_row = None
            for i, (features, y) in enumerate(
                zip(acq_state.observed_X_rows, acq_state.observed_y, strict=True)
            ):
                is_pen = (
                    acq_state.observed_is_penalty[i]
                    if i < len(acq_state.observed_is_penalty)
                    else False
                )
                if not is_pen and y < acq_state.best_energy:
                    acq_state.best_energy = float(y)
                    acq_state.best_X_row = dict(features)

        def _record_failure_penalties(
            events: Sequence[PlacementFailureEvent],
            *,
            replace_existing: bool = False,
        ) -> None:
            replaced = False
            for event in events:
                pool_pos = pool.pid_to_pool_position.get(event.placement_id)
                if pool_pos is not None:
                    fail_features = _pool_feature_dict(pool_pos)
                elif event.descriptor is not None:
                    fail_features = extract_descriptor_features(event.descriptor)
                else:
                    continue
                penalty = _bo_failure_penalty(config, event.stage, event.reason)
                idx = (
                    observed_result_index_by_pid.pop(event.placement_id, None)
                    if replace_existing
                    else None
                )
                if idx is not None:
                    acq_state.observed_X_rows[idx] = fail_features
                    acq_state.observed_y[idx] = penalty
                    if idx < len(acq_state.observed_is_penalty):
                        acq_state.observed_is_penalty[idx] = True
                    replaced = True
                else:
                    acq_state.observed_X_rows.append(fail_features)
                    acq_state.observed_y.append(penalty)
                    acq_state.observed_is_penalty.append(True)
                    acq_state.n_independent_trials += 1
            if replaced:
                _recompute_best_from_observations()

        ref_fp: _ReferenceFingerprint | None = None
        if not config.skip_topology_check and reference_smiles is not None:
            require_rdkit_chem("check_decomposition")
            ref_mol = _mol_from_smiles(reference_smiles)
            ref_fp = _fingerprint_from_mol(ref_mol) if ref_mol is not None else None

        def _check_batch_topology(result: ScreeningResult) -> str | None:
            if config.skip_topology_check:
                return None
            ok, reason = check_decomposition(
                result.atoms,
                reference_smiles=reference_smiles,
                surface_symbols=None,
                connectivity_multiplier=config.connectivity_multiplier,
                adsorbate_prefix_atoms=result.slab_size,
                material_type=slab.material_type,
                reference_fingerprint=ref_fp,
            )
            if not ok:
                return f"decomposed: {reason}"
            if expected_adsorbate_units is not None:
                base_len = (
                    len(slab.atoms)
                    if permanent_slab_len is None
                    else int(permanent_slab_len)
                )
                ok_units, unit_reason = _adsorbate_unit_count_ok(
                    result.atoms,
                    base_slab_len=base_len,
                    expected_units=expected_adsorbate_units,
                    config=config,
                    material_type=slab.material_type,
                )
                if not ok_units:
                    return f"rearranged: {unit_reason}"
            return None

        def _run_batch(pool_positions: list[int]) -> None:
            nonlocal n_topo_rejected
            batch_specs = [
                pool.all_specs[pool.valid_spec_indices[p]] for p in pool_positions
            ]

            raw_results, batch_failures = _evaluate_placement_batch(
                batch_specs,
                ctx.conformers,
                slab,
                calculator,
                ts_model,
                config,
                smiles,
                ctx.E_slab,
                ctx.E_mol,
                molecule_name,
                site_context=ctx.site_context,
                base_slab_for_frozen=ctx.effective_base_slab_for_frozen,
                slab_for_sites=ctx.slab_for_sites,
                materialization_cache=pool.materialization_cache,
                surface_prefix_atoms=surface_prefix_atoms,
                capacity=stage.max_enumerated_specs,
                surface_type=surface_type,
            )

            batch_results: list[ScreeningResult] = []
            for r in raw_results:
                topo_reason = _check_batch_topology(r)
                if topo_reason is not None:
                    n_topo_rejected += 1
                    batch_failures.append(
                        PlacementFailureEvent(
                            placement_id=r.placement_id,
                            stage="filter",
                            reason=topo_reason,
                            descriptor=r.placement_descriptor,
                        )
                    )
                    continue
                batch_results.append(r)

            acq_state.evaluated.update(pool_positions)
            acq_state.total_evaluated += len(pool_positions)
            all_results.extend(batch_results)
            bo_failure_events.extend(batch_failures)

            for r in batch_results:
                pool_pos = pool.pid_to_pool_position.get(r.placement_id)
                features = (
                    _pool_feature_dict(pool_pos)
                    if pool_pos is not None
                    else extract_descriptor_features(r.placement_descriptor)
                )
                observed_result_index_by_pid[r.placement_id] = len(
                    acq_state.observed_X_rows
                )
                acq_state.observed_X_rows.append(features)
                acq_state.observed_y.append(r.energy_adsorption)
                acq_state.observed_is_penalty.append(False)
                acq_state.n_independent_trials += 1
                if r.energy_adsorption < acq_state.best_energy:
                    acq_state.best_energy = r.energy_adsorption
                    acq_state.best_X_row = dict(features)

            if config.bo.include_failure_negatives:
                _record_failure_penalties(batch_failures)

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
            candidate_features=pool.candidate_features,
            scaled_candidate_features=pool.scaled_candidate_features,
            n_pool=len(pool.valid_spec_indices),
            molecule_name=molecule_name,
            slab_atoms=slab.atoms,
            bo_step_memory_in=bo_step_memory_in,
            transfer_state=transfer_state,
            state=acq_state,
            evaluate_batch=_run_batch,
            sigma_scale=pool.sigma_scale,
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
            if n_topo_rejected > 0:
                return _bail_outcome(
                    FilterFailure(
                        n_before_filter=n_topo_rejected,
                        n_after_filter=0,
                    )
                )
            return _bail_outcome(
                BOValidationFailure(
                    n_candidate_specs=len(pool.all_specs),
                    n_valid_pool=len(pool.valid_spec_indices),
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
            expected_adsorbate_units=expected_adsorbate_units,
            permanent_slab_len=permanent_slab_len,
            already_desorption_checked=True,
            already_topology_checked=True,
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
                _record_failure_penalties(filter_failures, replace_existing=True)
            else:
                drop_indices = {
                    idx
                    for r in rejected_non_duplicate
                    if (idx := observed_result_index_by_pid.pop(r.placement_id, None))
                    is not None
                }
                if drop_indices:
                    acq_state.observed_X_rows = [
                        row
                        for i, row in enumerate(acq_state.observed_X_rows)
                        if i not in drop_indices
                    ]
                    acq_state.observed_y = [
                        y
                        for i, y in enumerate(acq_state.observed_y)
                        if i not in drop_indices
                    ]
                    acq_state.observed_is_penalty = [
                        p
                        for i, p in enumerate(acq_state.observed_is_penalty)
                        if i not in drop_indices
                    ]
                    _recompute_best_from_observations()

        uniqueness = _unique_relaxed_message(
            n_unique=len(filtered),
            n_collapsed=len(bo_duplicate_results),
        )
        if not filtered:
            logger.warning("%s", uniqueness)
            _flush_bo_outputs()
            assert filter_failure is not None
            return _bail_outcome(filter_failure)
        logger.info(
            "%s, E_ads range [%.4f, %.4f]",
            uniqueness,
            min(r.energy_adsorption for r in filtered),
            max(r.energy_adsorption for r in filtered),
        )
        _flush_bo_outputs()
        return _outcome(filtered)
