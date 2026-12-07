"""Batched TorchSim relaxations, single-point batching, and capacity probing.

The heavy call paths here (``ts.optimize`` / ``ts.static`` / ``ts.initialize_state``)
require the MLIP stack and a GPU to be meaningful, so they are marked
``# pragma: no cover``; the surrounding pure logic lives in :mod:`._validation`
and :mod:`._cache` and is unit-tested on CPU.
"""

import gc
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from ase import Atoms

from .._logging import log_prefix_context, torchsim_output_capture
from .._numeric_defaults import (
    DEFAULT_DEVICE,
    DEFAULT_DISPERSION,
    DEFAULT_FMAX,
    DEFAULT_MODEL_NAME,
    DEFAULT_TASK_NAME,
)
from ..config import AdsorptionConfig
from ..exceptions import DependencyMissingError, OptimizationError
from ..surface_prep.freeze import frozen_indices_from_constraints
from . import _deps
from ._cache import (
    ParallelCapacity,
    _get_inflight_autobatcher,
    _maybe_clear_cuda_cache,
    capacity_cache_get,
    capacity_cache_set,
    clear_autobatcher_cache,
    pop_autobatcher,
)
from ._model import (
    TorchSimCalculator,
    _unpack_static_energy_forces,
    setup_torchsim_model,
)
from ._validation import (
    _DYNAMIC_AUTOBATCHER_CAP_BUCKET,
    _DYNAMIC_AUTOBATCHER_CAP_MULTIPLIER,
    _device_is_cuda,
    _is_batcher_capacity_error,
    _is_cuda_oom_error,
    _parallel_capacity_cache_key,
    _positions_cell_hash,
    _resolve_autobatcher_max_atoms_to_try,
    _resolve_device,
    _resolve_model_device,
    _resolve_ts_optimizer,
    _validate_model_pbc,
)

logger = logging.getLogger(__name__)


def _warn_dropped_systems(reason: str, idxs: list[int]) -> None:
    """Log a warning when batched optimisation drops systems for *reason*."""
    if not idxs:
        return
    logger.warning(
        "Batched optimisation dropped %d system(s) with %s (indices: %s)",
        len(idxs),
        reason,
        idxs,
    )


@dataclass(frozen=True)
class _AutobatcherSetup:
    autobatcher: Any
    cache_key: tuple | None
    max_n_atoms: int
    resolved_max_atoms_to_try: int
    cap_source: str


def _setup_inflight_autobatcher(
    systems: Sequence[Atoms],
    ts_model,
    config: AdsorptionConfig,
    *,
    log_prefix: str,
    fetch: bool,
    saturation_reuse: bool = False,
) -> _AutobatcherSetup:
    """Resolve probe cap, log it, and optionally fetch an InFlightAutoBatcher."""
    max_n_atoms = max(len(a) for a in systems)
    resolved_max_atoms_to_try, cap_source = _resolve_autobatcher_max_atoms_to_try(
        max_n_atoms=max_n_atoms,
        n_systems=len(systems),
        config=config,
    )
    with log_prefix_context(log_prefix):
        logger.info(
            "cap=%d (source=%s, max_n_atoms=%d, n_systems=%d, multiplier=%.2f, bucket=%d)",
            resolved_max_atoms_to_try,
            cap_source,
            max_n_atoms,
            len(systems),
            _DYNAMIC_AUTOBATCHER_CAP_MULTIPLIER,
            _DYNAMIC_AUTOBATCHER_CAP_BUCKET,
        )
    ab: Any = None
    cache_key: tuple | None = None
    if fetch:
        ab, cache_key = _get_inflight_autobatcher(
            ts_model,
            max_n_atoms,
            config=config,
            saturation_reuse=saturation_reuse,
            max_atoms_to_try=resolved_max_atoms_to_try,
        )
    return _AutobatcherSetup(
        autobatcher=ab,
        cache_key=cache_key,
        max_n_atoms=max_n_atoms,
        resolved_max_atoms_to_try=resolved_max_atoms_to_try,
        cap_source=cap_source,
    )


def _prepare_relaxation(
    *,
    ts_model,
    config: AdsorptionConfig,
    fmax: float,
    context: str,
    require_inflight: bool = False,
) -> tuple[Any, Any, Any]:
    """Resolve dependencies, optimizer, and convergence function for a relax.

    Also clears CUDA caches; *require_inflight* additionally requires the
    autobatcher and constraint modules.
    """
    ts = _deps.ts
    if ts is None or (
        require_inflight
        and (_deps.InFlightAutoBatcher is None or _deps.ts_constraints is None)
    ):
        raise _deps.missing_torch_sim(context)
    if ts_model is None:
        raise ValueError("ts_model must not be None")
    optimizer = _resolve_ts_optimizer(config.ts_optimizer)
    with torchsim_output_capture():
        conv = ts.generate_force_convergence_fn(
            force_tol=fmax, include_cell_forces=False
        )
    _maybe_clear_cuda_cache(ts_model)
    return ts, optimizer, conv


def setup_single_model(  # pragma: no cover - requires MLIP stack / GPU
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    task_name: str = DEFAULT_TASK_NAME,
    *,
    dispersion: str = DEFAULT_DISPERSION,
):
    """Create a single FairChemModel shared by calculator and TorchSim.

    Returns (calculator, ts_model) where calculator wraps ts_model.
    Prefer this over separate calculator and TorchSim model setup to reduce GPU memory.

    Parameters
    ----------
    model_name
        FairChem model name.
    device
        Device string (e.g. "cuda" or "cpu").
    task_name
        UMA/FairChem task head used for energy/force evaluation.
        ``"oc25"`` targets (electro)catalysis and is only available on
        ``*-1p2`` checkpoints; use ``"oc20"`` with ``uma-s-1p1`` /
        ``uma-m-1p1`` models.
    dispersion
        ``"none"`` (default) or ``"d3"`` for the PBE / r²SCAN presets.
    """
    ts_model = setup_torchsim_model(
        model_name, device, task_name=task_name, dispersion=dispersion
    )
    resolved_device = _resolve_device(device)
    assert resolved_device is not None
    calculator = TorchSimCalculator(
        ts_model,
        model_name=model_name,
        device=resolved_device,
        task_name=task_name,
        dispersion=dispersion,
    )
    return calculator, ts_model


def _clip_frozen_indices_to_slab(
    frozen_indices: list[int],
    *,
    slab_size: int,
) -> list[int]:
    """Drop freeze indices that fall outside the combined-system slab prefix."""
    if not frozen_indices:
        return []
    kept = [i for i in frozen_indices if 0 <= i < slab_size]
    dropped = len(frozen_indices) - len(kept)
    if dropped:
        logger.warning(
            "Dropped %d frozen index(es) >= slab_size=%d (max was %d)",
            dropped,
            slab_size,
            max(frozen_indices),
        )
    return kept


def _make_state_with_frozen_constraint(  # pragma: no cover - requires MLIP stack / GPU
    atoms: Atoms,
    frozen_indices: list[int],
    ts_model,
    device,
):
    """Build a TorchSim state for one system with FixAtoms constraint applied."""
    torch = _deps.torch
    state = _deps.ts.initialize_state(atoms, device=device, dtype=ts_model.dtype)
    target_dev = state.positions.device
    idx_tensor = torch.tensor(frozen_indices, dtype=torch.long, device=target_dev)

    # Align atom_idx device before TorchSim select_sub_constraint (CPU/CUDA mix).
    base_cls = _deps.ts_constraints.FixAtoms

    class _DeviceAlignedFixAtoms(base_cls):  # type: ignore[misc,valid-type]
        def select_sub_constraint(self, atom_idx, sys_idx):
            if hasattr(atom_idx, "device") and atom_idx.device != self.atom_idx.device:
                atom_idx = atom_idx.to(device=self.atom_idx.device)
            return super().select_sub_constraint(atom_idx, sys_idx)

    state.constraints = [_DeviceAlignedFixAtoms(atom_idx=idx_tensor)]
    return state


def _run_optimize_with_oom_retry(
    run_optimize: Callable[[Any, Any], Any],
    *,
    build_systems: Callable[[], Any],
    initial_autobatcher: Any,
    ts_model,
    max_n_atoms: int,
    config: AdsorptionConfig,
    cache_key: tuple | None,
    resolved_max_atoms_to_try: int,
    context: str,
) -> Any:
    """Run *run_optimize* once; on a GPU-capacity failure rebuild and retry once.

    Retryable failures are CUDA OOM and TorchSim's batcher capacity refusal
    (``ValueError`` "...greater than max_metric..."), raised when incoming
    systems outgrow the capacity probed by the current — often cached/reused —
    autobatcher. The retry rebuilds with an explicit ``autobatcher_max_memory_scaler``
    of ``max_n_atoms`` so single-system batches are always admissible (see the
    comment at the retry site for why the probe alone cannot be trusted).

    The retried attempt gets freshly built systems: a failed CUDA attempt may
    leave mutated / NaN state behind, and holding the originals would also keep
    the failed attempt's device tensors alive across
    :func:`_maybe_clear_cuda_cache`.
    """
    systems = build_systems()
    retry_exc: Exception | None = None
    retry_exc_msg = ""
    try:
        return run_optimize(initial_autobatcher, systems)
    except RuntimeError as exc:
        if not _is_cuda_oom_error(exc):
            raise
        retry_exc_msg = str(exc)
        retry_exc = exc.with_traceback(None)
    except ValueError as exc:
        if not _is_batcher_capacity_error(exc):
            raise
        # Drop the traceback: its frames reference the states handed to
        # the optimizer and would otherwise pin them for the whole retry.
        retry_exc_msg = str(exc)
        retry_exc = exc.with_traceback(None)
    del systems
    gc.collect()
    if cache_key is not None:
        pop_autobatcher(cache_key)
    _maybe_clear_cuda_cache(ts_model)
    logger.warning(
        "GPU capacity failure during %s (%s: %s); dropped autobatcher cache "
        "entry, cleared memory scaler, rebuilding systems and retrying once",
        context,
        type(retry_exc).__name__,
        retry_exc_msg[:500],
    )
    # TorchSim's auto-probe sets max_memory_scaler = n_systems * metric * 0.8,
    # which is BELOW the metric of a single system when only one system fits
    # (e.g. 1 * 866 * 0.8 = 692.8 < 866): the probe's safety margin excludes
    # the very batch it just proved fits, and _get_next_states then hard-fails
    # with "greater than max_metric". A scaler-free re-probe reproduces the
    # same value, so the retry pins an explicit scaler of max_n_atoms: with
    # the n_atoms metric every state (<= max_n_atoms) then fits into a
    # one-system batch, which the probe demonstrated is within VRAM.
    retry_config = replace(
        config, autobatcher_max_memory_scaler=float(max(1, max_n_atoms))
    )
    ab, _ = _get_inflight_autobatcher(
        ts_model,
        max_n_atoms,
        config=retry_config,
        saturation_reuse=False,
        max_atoms_to_try=resolved_max_atoms_to_try,
    )
    if ab is None:
        raise OptimizationError("Could not create autobatcher after OOM") from retry_exc
    return run_optimize(ab, build_systems())


def _optimize_inflight_from_iterator(  # pragma: no cover - requires MLIP stack / GPU
    *,
    autobatcher: Any,
    systems_iter: Any,
    ts_model,
    step_fn: Callable[..., Any],
    convergence_fn: Callable[..., Any],
    max_steps: int,
    steps_between_swaps: int,
) -> Any:
    """Drive ``InFlightAutoBatcher`` from a lazy OptimState iterator.

    Same hot-swap loop as ``ts.optimize``, but waiting systems stay on CPU
    until the batcher pulls them. Each yielded state must already be
    optimizer-inited (FIRE/LBFGS/…).
    """
    ts = _deps.ts
    autobatcher.max_iterations = max(1, max_steps // steps_between_swaps)

    with torchsim_output_capture():
        autobatcher.load_states(systems_iter)

        all_converged_states: list[Any] = []
        convergence_tensor = None
        state = None
        while True:
            result = autobatcher.next_batch(state, convergence_tensor)
            if result[0] is None:
                all_converged_states.extend(result[1])
                break
            state, converged_states = result
            all_converged_states.extend(converged_states)

            last_energy = None
            for _ in range(steps_between_swaps):
                if hasattr(state, "energy"):
                    last_energy = state.energy
                state = step_fn(state=state, model=ts_model)

            convergence_tensor = convergence_fn(state, last_energy)

        final_states = autobatcher.restore_original_order(all_converged_states)
        return ts.concatenate_states(final_states)


def estimate_parallel_relaxation_capacity(
    ts_model,
    representative_atoms: Atoms,
    config: AdsorptionConfig,
    *,
    frozen_indices: list[int],
) -> ParallelCapacity:
    """Estimate how many slab+adsorbate relaxations can run in parallel on GPU.

    Mirrors TorchSim ``InFlightAutoBatcher`` memory probing. ``n_systems`` is
    at least 1. ``max_memory_scaler`` is set when a metric is available so
    later autobatcher construction can skip a second GPU probe.

    Parameters
    ----------
    ts_model
        TorchSim model instance.
    representative_atoms
        Representative ASE Atoms for the systems to relax.
    config
        Adsorption configuration.
    frozen_indices
        Atom indices that are frozen during relaxation.
    """
    max_n_atoms = len(representative_atoms)
    cache_key = _parallel_capacity_cache_key(
        ts_model, max_n_atoms, config, frozen_indices=frozen_indices
    )
    cached_capacity = capacity_cache_get(cache_key)
    if cached_capacity is not None:
        return cached_capacity

    fallback = ParallelCapacity(n_systems=1)
    uses_explicit_scaler = config.autobatcher_max_memory_scaler is not None
    if (
        _deps.ts is None
        or _deps.ts_constraints is None
        or _deps.calculate_memory_scalers is None
        or ts_model is None
        or (not uses_explicit_scaler and _deps.determine_max_batch_size is None)
    ):
        logger.warning(
            "TorchSim unavailable; using parallel relaxation capacity=%d",
            fallback.n_systems,
        )
        return fallback

    try:
        _validate_model_pbc(
            representative_atoms,
            context="estimate_parallel_relaxation_capacity",
        )
        model_device = _resolve_model_device(ts_model, config)

        with torchsim_output_capture():
            state = _make_state_with_frozen_constraint(
                representative_atoms,
                frozen_indices,
                ts_model,
                model_device,
            )

        memory_scales_with = "n_atoms"
        first_metric = float(
            _deps.calculate_memory_scalers(state, memory_scales_with)[0]
        )
        padding = config.autobatcher_max_memory_padding

        if first_metric <= 0 or not np.isfinite(first_metric):
            raise OptimizationError(
                f"Invalid memory scaler metric from probe: {first_metric!r}"
            )

        if config.autobatcher_max_memory_scaler is not None:
            n_systems = max(
                1,
                int(config.autobatcher_max_memory_scaler * padding // first_metric),
            )
            scaler = float(config.autobatcher_max_memory_scaler)
        else:
            resolved_max_atoms_to_try, _ = _resolve_autobatcher_max_atoms_to_try(
                max_n_atoms=max_n_atoms,
                n_systems=1,
                config=config,
            )
            try:
                probed = _deps.determine_max_batch_size(
                    state,
                    ts_model,
                    max_atoms=resolved_max_atoms_to_try,
                )
            except _deps._CAPACITY_PROBE_ERRORS as probe_exc:
                logger.warning(
                    "determine_max_batch_size failed (%s); using single-system "
                    "capacity with scaler=max_n_atoms=%d (not cached)",
                    probe_exc,
                    max_n_atoms,
                )
                return ParallelCapacity(
                    n_systems=1,
                    max_memory_scaler=float(max(1, max_n_atoms)),
                )
            n_systems = max(1, int(probed * padding))
            scaler = float(n_systems) * first_metric

        capacity = ParallelCapacity(n_systems=n_systems, max_memory_scaler=scaler)
        capacity_cache_set(cache_key, capacity)
        logger.info(
            "Probed parallel relaxation capacity=%d (max_n_atoms=%d, "
            "padding=%.2f, scaler=%.3g)",
            n_systems,
            max_n_atoms,
            padding,
            scaler,
        )
        return capacity
    except OptimizationError:
        raise
    except DependencyMissingError:
        raise
    except _deps._CAPACITY_PROBE_ERRORS as exc:
        # Soft-fallback for state/setup RuntimeError/MemoryError/OSError so
        # autotune can serialize; PBC failures raise ValueError and propagate.
        # Seed scaler=max_n_atoms (same heuristic as the inner probe-fail path).
        serial = ParallelCapacity(
            n_systems=1,
            max_memory_scaler=float(max(1, max_n_atoms)),
        )
        logger.warning(
            "Parallel capacity probe failed (%s); using capacity=%d with "
            "scaler=max_n_atoms=%d (not cached). Autotune will serialize "
            "relaxations; set autobatcher_max_memory_scaler or fix the probe "
            "environment if throughput matters.",
            exc,
            serial.n_systems,
            max_n_atoms,
        )
        return serial


def batch_static(
    atoms_list: list[Atoms],
    ts_model,
    *,
    validate_pbc: bool = True,
    require_energy: bool = True,
) -> list[tuple[float, np.ndarray | None]]:
    """Batched single-point via ``ts.static(system=atoms_list, model=...)``.

    Returns a list of ``(energy, forces)`` tuples, one per input Atoms.
    Much faster than calling ``ts.static`` once per system because the model
    forward pass is fused across all systems.

    Missing forces yield ``None``. When *validate_pbc* is False, the per-system
    PBC check is skipped (callers that already validated the inputs can pass
    False for a hot path). When *require_energy* is False, a missing energy is
    tolerated (substituted with ``NaN``) — used by force-recovery paths that
    only need forces.

    Parameters
    ----------
    atoms_list
        List of ASE Atoms objects.
    ts_model
        TorchSim model instance.
    validate_pbc
        Validate per-system PBC before running the model.
    require_energy
        Raise if a system returns no energy when True, else substitute ``NaN``.
    """
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("batch_static")
    if not atoms_list:
        return []
    for i, atoms in enumerate(atoms_list):
        if validate_pbc:
            _validate_model_pbc(atoms, context=f"batch_static system[{i}]")
    with torchsim_output_capture():
        result_list = ts.static(system=atoms_list, model=ts_model)
    if len(result_list) != len(atoms_list):
        raise OptimizationError(
            "ML model returned mismatched batch size in ts.static: "
            f"expected {len(atoms_list)}, got {len(result_list)}."
        )
    out: list[tuple[float, np.ndarray | None]] = []
    for _atoms, res in zip(atoms_list, result_list, strict=True):
        out.append(_unpack_static_energy_forces(res, require_energy=require_energy))
    return out


def _split_forces_by_system(
    batch, n_systems: int, atom_counts: list[int]
) -> list[np.ndarray] | None:
    """Split a torch-sim batch's per-atom force tensor into per-system arrays.

    ``forces`` is an *atom* attribute on torch-sim ``OptimState`` (unlike
    ``energy``/``stress``, which are *system* attributes), so it is a single
    ``(n_atoms_total, 3)`` tensor for the whole concatenated batch. Indexing it
    with a system index silently yields the force vector of one atom, which
    makes downstream per-adsorbate force-convergence checks operate on a
    ``(3,)`` array and never fire. Prefer ``system_idx`` when present; a single
    system without ``system_idx`` is an unambiguous contiguous split, but a
    multi-system batch without ``system_idx`` now raises because the contiguous
    per-atom-count split cannot be verified.

    Returns ``None`` when forces are unavailable or cannot be aligned, and
    raises ``OptimizationError`` if a ``system_idx`` split does not reproduce
    *atom_counts*.
    """
    forces = getattr(batch, "forces", None)
    if forces is None:
        return None
    forces_np = np.asarray(forces.detach().cpu().numpy(), dtype=float)
    if forces_np.ndim != 2 or forces_np.shape[1] != 3:
        return None
    expected_atoms = int(sum(atom_counts))
    if forces_np.shape[0] != expected_atoms:
        return None

    system_idx = getattr(batch, "system_idx", None)
    if system_idx is None:
        if n_systems > 1:
            raise OptimizationError(
                "Batched forces cannot be split per system: the returned batch has "
                f"{n_systems} systems but no per-atom system_idx, and a contiguous "
                "split by atom count cannot be verified."
            )
        per_system = [forces_np]
    else:
        idx_np = np.asarray(system_idx.detach().cpu().numpy()).reshape(-1)
        if forces_np.shape[0] != idx_np.shape[0]:
            raise OptimizationError(
                "Batched forces do not align with the per-atom system index: "
                f"forces shape {forces_np.shape}, system_idx length {idx_np.shape[0]}."
            )
        idx_int = idx_np.astype(np.intp, copy=False)
        if idx_int.size and (int(idx_int.min()) < 0 or int(idx_int.max()) >= n_systems):
            raise OptimizationError(
                "Batched forces system_idx out of range: "
                f"expected ids in [0, {n_systems}), got "
                f"[{int(idx_int.min())}, {int(idx_int.max())}]."
            )
        counts = np.bincount(idx_int, minlength=n_systems)
        order = np.argsort(idx_int, kind="mergesort")
        per_system = list(np.split(forces_np[order], np.cumsum(counts)[:-1]))

    for k, (got, expected) in enumerate(zip(per_system, atom_counts, strict=True)):
        if got.shape != (expected, 3):
            raise OptimizationError(
                "Batched forces could not be split per system: system "
                f"{k} has {got.shape[0]} force rows but {expected} atoms."
            )
    return per_system


def _batch_energies_to_numpy(energies) -> np.ndarray | None:
    """Pull batched or per-system energies to a 1-D float64 array.

    Accepts a single tensor (one device→CPU transfer) or a sequence of
    per-system tensors/scalars (as used by some TorchSim fakes/backends).
    """
    if energies is None:
        return None
    detach = getattr(energies, "detach", None)
    if callable(detach):
        try:
            return np.asarray(energies.detach().cpu().numpy(), dtype=float).reshape(-1)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            # Fall through to the per-element conversion below.
            pass
    try:
        out: list[float] = []
        for e in energies:
            if e is None:
                out.append(float("nan"))
                continue
            detach_e = getattr(e, "detach", None)
            if callable(detach_e):
                out.append(float(e.detach().cpu().numpy().squeeze()))
            else:
                out.append(float(np.asarray(e).squeeze()))
        return np.asarray(out, dtype=float)
    except (TypeError, ValueError, AttributeError, RuntimeError):
        return None


def _forces_for_optimized_systems(
    batch,
    energies,
    result: list[Atoms],
    ts_model,
    *,
    energy_arr: np.ndarray | None = None,
) -> Sequence[np.ndarray | None]:
    """Return per-system force arrays, recovering them when the batched run hid them.

    Tries :func:`_split_forces_by_system` first (the fast path). If that returns
    ``None`` (forces unavailable or unaligned with atom counts), runs **one**
    ``ts.static`` over the finite-energy survivors and extracts per-system
    forces — the same fused path as :func:`batch_static`, but without its
    zero-force fallback. Systems whose forces are still missing yield ``None``
    (never zeros) so downstream force-convergence checks never see a spurious
    ``|F| == 0``. The optimised energies are kept as-is.
    """
    n_systems = len(result)
    atom_counts = [len(a) for a in result]
    forces_list = _split_forces_by_system(batch, n_systems, atom_counts)
    if forces_list is not None:
        return forces_list

    logger.warning(
        "Batched optimisation returned no splitable per-system forces; "
        "recovering via a single ts.static over %d survivors",
        n_systems,
    )
    survivor_idx: list[int] = []
    if energy_arr is None:
        energy_arr = _batch_energies_to_numpy(energies)
    if energy_arr is not None:
        for i in range(n_systems):
            if i < len(energy_arr) and np.isfinite(energy_arr[i]):
                survivor_idx.append(i)
    else:
        survivor_idx = list(range(n_systems))
    if not survivor_idx:
        return [None] * n_systems

    survivor_atoms = [result[i] for i in survivor_idx]
    try:
        recovered = batch_static(
            survivor_atoms,
            ts_model,
            validate_pbc=False,
            require_energy=False,
        )
    except (RuntimeError, MemoryError, OSError):
        logger.warning("ts.static force recovery failed")
        logger.debug("ts.static force recovery traceback", exc_info=True)
        return [None] * n_systems

    per_system = [forces for _energy, forces in recovered]
    if len(per_system) != len(survivor_idx):
        return [None] * n_systems

    out: list[np.ndarray | None] = [None] * n_systems
    for k, i in enumerate(survivor_idx):
        out[i] = per_system[k]
    return out


# ---------------------------------------------------------------------------
# isolated molecule optimisation
# ---------------------------------------------------------------------------


def optimize_isolated_molecules_batched(  # pragma: no cover - requires MLIP stack / GPU
    conformers: list[Atoms],
    ts_model,
    fmax: float = DEFAULT_FMAX,
    steps: int = 100,
    *,
    config: AdsorptionConfig,
) -> list[tuple[Atoms, float]]:
    """Batch-optimise isolated molecule conformers (no constraints).

    Parameters
    ----------
    conformers
        List of ASE Atoms conformers.
    ts_model
        TorchSim model instance.
    fmax
        Force convergence threshold in eV/Å.
    steps
        Maximum optimization steps.
    config
        Adsorption configuration.
    """
    if not conformers:
        return []
    ts, optimizer, conv = _prepare_relaxation(
        ts_model=ts_model,
        config=config,
        fmax=fmax,
        context="optimize_isolated_molecules_batched",
    )
    swaps = config.steps_between_swaps
    logger.info("Batched optimisation of %d isolated conformers", len(conformers))
    try:
        ab = None
        cache_key: tuple | None = None
        max_n_atoms = 0
        resolved_max_atoms_to_try = 0
        if not config.optimize_isolated_sequentially and _device_is_cuda(
            _resolve_model_device(ts_model, config)
        ):
            setup = _setup_inflight_autobatcher(
                conformers,
                ts_model,
                config,
                log_prefix="Isolated autobatcher probe",
                fetch=True,
            )
            ab = setup.autobatcher
            cache_key = setup.cache_key
            max_n_atoms = setup.max_n_atoms
            resolved_max_atoms_to_try = setup.resolved_max_atoms_to_try

        def _run_optimize(autobatcher, systems):
            with torchsim_output_capture():
                return ts.optimize(
                    system=systems,
                    model=ts_model,
                    optimizer=optimizer,
                    convergence_fn=conv,
                    max_steps=steps,
                    steps_between_swaps=swaps,
                    autobatcher=autobatcher if autobatcher is not None else False,
                )

        if ab is not None:
            state = _run_optimize_with_oom_retry(
                _run_optimize,
                build_systems=lambda: conformers,
                initial_autobatcher=ab,
                ts_model=ts_model,
                max_n_atoms=max_n_atoms,
                config=config,
                cache_key=cache_key,
                resolved_max_atoms_to_try=resolved_max_atoms_to_try,
                context="isolated-molecule",
            )
        else:
            state = _run_optimize(None, conformers)
        atoms_list = state.to_atoms()
        energies = state.energy
        if len(atoms_list) != len(energies):
            raise OptimizationError(
                "TorchSim optimize returned mismatched lengths for atoms/energies: "
                f"{len(atoms_list)} vs {len(energies)}."
            )
        results = []
        for a, e in zip(atoms_list, energies, strict=True):
            results.append((a, e.item()))
        logger.info("Isolated optimisation complete: %d conformers", len(results))
        return results
    finally:
        clear_autobatcher_cache()


# ---------------------------------------------------------------------------
# slab+adsorbate batched optimisation
# ---------------------------------------------------------------------------


def optimize_adsorbate_slab_batched(  # pragma: no cover - requires MLIP stack / GPU
    combined_atoms_list: list[Atoms],
    slab: Atoms,
    ts_model,
    config: AdsorptionConfig,
    base_slab_for_frozen: Atoms | None = None,
    saturation_reuse: bool = False,
) -> list[Atoms | None]:
    """Batch-optimise slab+adsorbate systems, selectively freezing sub-surface.

    Uses TorchSim's ``InFlightAutoBatcher`` for GPU-efficient batching.

    Frozen indices are read from ASE ``FixAtoms`` on the freeze reference
    (:func:`frozen_indices_from_constraints`). When *base_slab_for_frozen* is
    provided (e.g. for sequential saturation or adatom workflows), it supplies
    the constraint-bearing substrate reference instead of *slab*.

    On CUDA, constrained OptimStates are streamed into
    ``InFlightAutoBatcher.load_states`` so waiting placements stay on CPU. On
    CPU, ``ts.optimize`` builds the full state list up front.

    Ordering guarantee: both paths end with
    ``autobatcher.restore_original_order(...)``, which pairs completed states
    with their original input indices and raises on any count mismatch. The
    returned list is therefore in the original input order and has the same
    length as *combined_atoms_list*, which is what lets callers (e.g.
    :func:`metalsurfer.workflow.shared._optimize_and_evaluate_placements`) zip
    the results positionally against their placement descriptors. A violation
    of that invariant raises :class:`RuntimeError` rather than silently
    returning misaligned or all-``None`` results.

    Parameters
    ----------
    combined_atoms_list
        List of combined slab+adsorbate ASE Atoms.
    slab
        Reference slab Atoms.
    ts_model
        TorchSim model instance.
    config
        Adsorption configuration.
    base_slab_for_frozen
        Substrate reference used to read freeze constraints.
    saturation_reuse
        Whether to reuse autobatcher estimates across saturation steps.
    """
    if not combined_atoms_list:
        return []

    ts, optimizer, conv = _prepare_relaxation(
        ts_model=ts_model,
        config=config,
        fmax=config.fmax,
        context="optimize_adsorbate_slab_batched",
        require_inflight=True,
    )
    for i, atoms in enumerate(combined_atoms_list):
        _validate_model_pbc(
            atoms, context=f"optimize_adsorbate_slab_batched system[{i}]"
        )

    slab_for_frozen = base_slab_for_frozen if base_slab_for_frozen is not None else slab
    slab_size = len(slab)
    ref_len = len(slab_for_frozen)
    if base_slab_for_frozen is not None and ref_len > slab_size:
        logger.warning(
            "Base_slab_for_frozen has %d atoms but slab reference has %d; "
            "frozen indices may not align with the substrate prefix",
            ref_len,
            slab_size,
        )
    frozen_indices = _clip_frozen_indices_to_slab(
        frozen_indices_from_constraints(slab_for_frozen),
        slab_size=slab_size,
    )

    logger.info(
        "Batched optimisation of %d systems (slab=%d atoms, freeze_ref=%d, frozen=%d)",
        len(combined_atoms_list),
        slab_size,
        ref_len,
        len(frozen_indices),
    )

    max_steps = config.stage1_steps + config.stage2_steps
    swaps = config.steps_between_swaps

    model_device = _resolve_model_device(ts_model, config)

    max_n_atoms = 0
    try:
        use_saturation_reuse = saturation_reuse and config.saturation_autobatcher_reuse
        # TorchSim memory probing is CUDA-only; CPU uses a single sequential batch.
        use_autobatcher = _device_is_cuda(model_device)
        setup = _setup_inflight_autobatcher(
            combined_atoms_list,
            ts_model,
            config,
            log_prefix="Autobatcher probe",
            fetch=use_autobatcher,
            saturation_reuse=use_saturation_reuse,
        )
        max_n_atoms = setup.max_n_atoms
        resolved_max_atoms_to_try = setup.resolved_max_atoms_to_try
        ab = setup.autobatcher
        cache_key = setup.cache_key
        if use_autobatcher:
            if ab is None:
                raise OptimizationError(
                    "Could not create autobatcher "
                    f"(n_systems={len(combined_atoms_list)}, "
                    f"max_n_atoms={max_n_atoms}, "
                    f"optimizer={optimizer!r}, device={model_device!r})"
                )
            if _deps.OPTIM_REGISTRY is None:
                raise _deps.missing_torch_sim("optimize_adsorbate_slab_batched")
            init_fn, step_fn = _deps.OPTIM_REGISTRY[optimizer]

            def _build_optim_state_iter():
                # Outer capture in _optimize_inflight_from_iterator already
                # wraps load_states; avoid nested per-system stream swaps.
                for atoms in combined_atoms_list:
                    sim = _make_state_with_frozen_constraint(
                        atoms, frozen_indices, ts_model, model_device
                    )
                    yield init_fn(model=ts_model, state=sim)

            def _run_optimize(autobatcher, systems_iter):
                return _optimize_inflight_from_iterator(
                    autobatcher=autobatcher,
                    systems_iter=systems_iter,
                    ts_model=ts_model,
                    step_fn=step_fn,
                    convergence_fn=conv,
                    max_steps=max_steps,
                    steps_between_swaps=swaps,
                )

            batch = _run_optimize_with_oom_retry(
                _run_optimize,
                build_systems=_build_optim_state_iter,
                initial_autobatcher=ab,
                ts_model=ts_model,
                max_n_atoms=max_n_atoms,
                config=config,
                cache_key=cache_key,
                resolved_max_atoms_to_try=resolved_max_atoms_to_try,
                context="slab+adsorbate",
            )
        else:

            def _build_sim_states():
                with torchsim_output_capture():
                    return [
                        _make_state_with_frozen_constraint(
                            atoms, frozen_indices, ts_model, model_device
                        )
                        for atoms in combined_atoms_list
                    ]

            def _run_optimize(_autobatcher, systems):
                with torchsim_output_capture():
                    return ts.optimize(
                        system=systems,
                        model=ts_model,
                        optimizer=optimizer,
                        convergence_fn=conv,
                        max_steps=max_steps,
                        steps_between_swaps=swaps,
                        autobatcher=False,
                    )

            batch = _run_optimize_with_oom_retry(
                _run_optimize,
                build_systems=_build_sim_states,
                initial_autobatcher=None,
                ts_model=ts_model,
                max_n_atoms=max_n_atoms,
                config=config,
                cache_key=None,
                resolved_max_atoms_to_try=resolved_max_atoms_to_try,
                context="slab+adsorbate",
            )
        result = batch.to_atoms()
        energies = batch.energy
        n_input = len(combined_atoms_list)
        n_returned = len(result)
        if n_returned != n_input:
            # Autobatcher output is ordered positionally; a count mismatch cannot
            # be realigned without per-system ids.
            raise OptimizationError(
                "Autobatcher returned mismatched batch size: "
                f"expected {n_input}, got {n_returned}. Results are mapped to "
                "inputs positionally and cannot be realigned."
            )
        energy_arr = _batch_energies_to_numpy(energies)
        forces_list = _forces_for_optimized_systems(
            batch, energies, result, ts_model, energy_arr=energy_arr
        )
        out: list[Atoms | None] = []
        bad_energy_idxs: list[int] = []
        bad_force_idxs: list[int] = []
        for i, atoms in enumerate(result):
            energy_val: float | None = None
            if energy_arr is not None and i < len(energy_arr):
                energy_val = float(energy_arr[i])
            if energy_val is None or not np.isfinite(energy_val):
                bad_energy_idxs.append(i)
                out.append(None)
                continue
            forces_i = forces_list[i] if forces_list is not None else None
            if forces_i is None or not np.all(np.isfinite(forces_i)):
                bad_force_idxs.append(i)
                out.append(None)
                continue
            calc = TorchSimCalculator(
                ts_model,
                model_name=config.model_name,
                device=model_device,
                task_name=config.task_name,
                dispersion=config.dispersion,
            )
            calc.results["energy"] = energy_val
            calc.results["forces"] = forces_i
            calc._last_positions_hash = _positions_cell_hash(atoms)
            atoms.calc = calc
            out.append(atoms)
        _warn_dropped_systems(
            "non-finite energy",
            bad_energy_idxs,
        )
        _warn_dropped_systems(
            "missing/non-finite forces",
            bad_force_idxs,
        )
        n_ok = sum(1 for a in out if a is not None)
        logger.info(
            "Autobatcher optimisation succeeded: %d/%d systems",
            n_ok,
            n_returned,
        )
        return out
    finally:
        clear_autobatcher_cache(max_n_atoms_threshold=max_n_atoms)
