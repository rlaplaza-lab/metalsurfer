"""Batched TorchSim 0.7+ relaxations, single-point batching, and scaler caching."""

import contextlib
import gc
import logging
import math
import numbers
import threading
import warnings
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from .._logging import log_prefix_context, torchsim_output_capture
from .._numeric_defaults import (
    AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT,
    DEFAULT_FMAX,
    DEFAULT_REFERENCE_OPTIMIZATION_STEPS,
    DEFAULT_SLAB_RELAXATION_STEPS,
    OOM_BACKOFF_FACTOR,
    OOM_BACKOFF_STEPS,
)
from ..config import (
    SLAB_RELAXATION_MODE,
    SLAB_RELAXATION_MODE_OPTIONS,
    TS_OPTIMIZER_OPTIONS,
    AdsorptionConfig,
)
from ..exceptions import DependencyMissingError, OptimizationError
from ..surface_prep.freeze import frozen_indices_from_constraints
from . import _deps
from ._model import (
    TorchSimCalculator,
    _atoms_to_sim_state,
    _device_is_cuda,
    _device_key,
    _resolve_model_device,
    _to_numpy,
    _unpack_static_energy_forces,
    _validate_model_pbc,
)

logger = logging.getLogger(__name__)

# Dynamic policy for TorchSim ``max_atoms_to_try`` memory probing.
_DYNAMIC_AUTOBATCHER_CAP_MULTIPLIER = 2.0
_DYNAMIC_AUTOBATCHER_CAP_MIN = 5_000
_DYNAMIC_AUTOBATCHER_CAP_MAX = 200_000
_DYNAMIC_AUTOBATCHER_CAP_BUCKET = 5_000
_OOM_ERROR_LOG_MAX_CHARS = 500
# Memory/capacity probe errors caught when probing parallel batch width.
_CAPACITY_PROBE_ERRORS: tuple[type[BaseException], ...] = (
    RuntimeError,
    MemoryError,
    OSError,
    ValueError,
)

_MAX_CACHE_ENTRIES = 128
_CACHE_LOCK = threading.RLock()


@dataclass(frozen=True)
class ParallelCapacity:
    """GPU parallel width from a memory probe, plus the matching TorchSim scaler.

    ``max_memory_scaler`` is ``None`` when TorchSim is unavailable or probing
    fell back without a metric.
    """

    n_systems: int
    max_memory_scaler: float | None = None


@dataclass(frozen=True)
class _ScalerKey:
    model_id: int
    device: str
    padding: float
    mode: str = "optimize"
    periodic_3d: bool = True
    include_cell_forces: bool = False
    optimizer_name: str = "fire"


_SCALER_CACHE: dict[_ScalerKey, float] = {}
_BACKOFF_SCALER_CAPS: dict[_ScalerKey, float] = {}
_MODEL_FINALIZERS: dict[int, weakref.finalize] = {}


def _valid_positive_scaler(value: Any) -> float | None:
    """Return ``float(value)`` when *value* is a positive finite non-bool number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        return None
    return fval


def _scaler_key(
    ts_model: Any,
    *,
    device: Any,
    padding: float,
    mode: str = "optimize",
    periodic_3d: bool = True,
    include_cell_forces: bool = False,
    optimizer_name: str = "fire",
) -> _ScalerKey:
    return _ScalerKey(
        model_id=id(ts_model),
        device=_device_key(device),
        padding=float(padding),
        mode=str(mode),
        periodic_3d=bool(periodic_3d),
        include_cell_forces=bool(include_cell_forces),
        optimizer_name=str(optimizer_name),
    )


def _evict_for_model_id(model_id: int) -> None:
    with _CACHE_LOCK:
        _MODEL_FINALIZERS.pop(model_id, None)
        for cache in (_SCALER_CACHE, _BACKOFF_SCALER_CAPS):
            stale = [k for k in cache if k.model_id == model_id]
            for k in stale:
                del cache[k]


def _register_model_finalizer(ts_model: Any) -> None:
    if ts_model is None:
        return
    model_id = id(ts_model)
    with _CACHE_LOCK:
        existing = _MODEL_FINALIZERS.get(model_id)
        if existing is not None and existing.alive:
            return
        try:
            fin = weakref.finalize(ts_model, _evict_for_model_id, model_id)
        except TypeError:
            return
        _MODEL_FINALIZERS[model_id] = fin


def _get_cached_scaler(key: _ScalerKey) -> float | None:
    with _CACHE_LOCK:
        return _SCALER_CACHE.get(key)


def _put_bounded_cache(
    cache: dict[_ScalerKey, float],
    key: _ScalerKey | None,
    value: Any,
    *,
    ts_model: Any = None,
    keep_min: bool = False,
) -> None:
    scaler = _valid_positive_scaler(value)
    if key is None or scaler is None:
        return
    with _CACHE_LOCK:
        if keep_min:
            prev = cache.get(key)
            scaler = min(prev, scaler) if prev is not None else scaler
        if key in cache:
            del cache[key]
        else:
            while len(cache) >= _MAX_CACHE_ENTRIES:
                evicted_key = next(iter(cache))
                del cache[evicted_key]
                evicted_id = evicted_key.model_id
                if not any(k.model_id == evicted_id for k in _SCALER_CACHE) and not any(
                    k.model_id == evicted_id for k in _BACKOFF_SCALER_CAPS
                ):
                    fin = _MODEL_FINALIZERS.pop(evicted_id, None)
                    if fin is not None:
                        fin.detach()
        cache[key] = scaler
        _register_model_finalizer(ts_model)


def _record_scaler(
    key: _ScalerKey | None,
    value: Any,
    *,
    ts_model: Any = None,
) -> None:
    _put_bounded_cache(_SCALER_CACHE, key, value, ts_model=ts_model, keep_min=False)


def _record_backoff_cap(
    key: _ScalerKey | None,
    value: Any,
    *,
    ts_model: Any = None,
) -> None:
    _put_bounded_cache(
        _BACKOFF_SCALER_CAPS, key, value, ts_model=ts_model, keep_min=True
    )


def _resolve_effective_scaler(
    key: _ScalerKey,
    configured_scaler: float | None,
    max_n_atoms: int,
) -> float | None:
    """Resolve effective scaler from config/cache clamped by any recorded OOM cap."""
    with _CACHE_LOCK:
        cached = _SCALER_CACHE.get(key)
        backoff_cap = _BACKOFF_SCALER_CAPS.get(key)
    raw = configured_scaler or cached
    if backoff_cap is not None:
        raw = min(raw, backoff_cap) if raw is not None else backoff_cap
    return None if raw is None else max(raw, float(max(1, max_n_atoms)))


def _pop_scaler(key: _ScalerKey | None) -> float | None:
    if key is None:
        return None
    with _CACHE_LOCK:
        return _SCALER_CACHE.pop(key, None)


def _drain_cuda() -> None:
    """Run ``gc.collect`` and drain the CUDA caching allocator."""
    gc.collect()
    torch = _deps.torch
    if torch is not None and torch.cuda.is_available():  # pragma: no cover - needs GPU
        with contextlib.suppress(RuntimeError):
            torch.cuda.synchronize()
        with contextlib.suppress(RuntimeError):
            torch.cuda.empty_cache()
        ipc = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc):
            with contextlib.suppress(RuntimeError):
                ipc()


def clear_autobatcher_cache(drain_cuda: bool = False) -> None:
    """Clear cached TorchSim memory scalers and optionally drain CUDA memory.

    Call with ``drain_cuda=True`` at stage or model boundaries (for example,
    after isolated gas-phase conformer relaxations before dense periodic slab
    relaxations) so memory scalers are re-probed on the new regime and CUDA
    allocator blocks are released.

    Parameters
    ----------
    drain_cuda
        Synchronize and empty the CUDA caching allocator after clearing.
    """
    with _CACHE_LOCK:
        _SCALER_CACHE.clear()
        _BACKOFF_SCALER_CAPS.clear()
        for fin in _MODEL_FINALIZERS.values():
            fin.detach()
        _MODEL_FINALIZERS.clear()
    logger.debug("Cleared memory-scaler cache (drain_cuda=%s)", drain_cuda)
    if drain_cuda:
        _drain_cuda()


_ACTIVE_SLAB_RELAXATION_MODES: tuple[str, ...] = tuple(
    m for m in SLAB_RELAXATION_MODE_OPTIONS if m != "none"
)


def _validate_ts_optimizer(name: str) -> str:
    """Validate *name* against :data:`TS_OPTIMIZER_OPTIONS`."""
    if name not in TS_OPTIMIZER_OPTIONS:
        raise ValueError(
            f"Unknown ts_optimizer {name!r}; expected one of {list(TS_OPTIMIZER_OPTIONS)}"
        )
    return name


def _resolve_ts_optimizer(name: str) -> Any:
    """Map optimizer name (``'fire'``, ``'lbfgs'``, ``'bfgs'``) to ``ts.Optimizer``."""
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("_resolve_ts_optimizer")
    return getattr(ts.Optimizer, _validate_ts_optimizer(name))


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True when *exc* represents a CUDA / Warp / cuEquivariance OOM error."""
    torch = _deps.torch
    if torch is not None:
        oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_type is not None and isinstance(exc, oom_type):
            return True
    message = str(exc).lower()
    return (
        "out of memory" in message
        or "cuda oom" in message
        or "failed to allocate" in message
    )


def _is_batcher_capacity_error(exc: BaseException) -> bool:
    """Return True when TorchSim's batcher refused a system larger than ``max_metric``."""
    return "greater than max_metric" in str(exc)


def _is_autobatcher_oom_or_capacity(exc: BaseException) -> bool:
    return _is_cuda_oom_error(exc) or _is_batcher_capacity_error(exc)


def _is_capacity_probe_error(exc: BaseException) -> bool:
    """Return True when *exc* is a memory/capacity failure during batch-size probing."""
    if isinstance(exc, (MemoryError, OSError)) or _is_autobatcher_oom_or_capacity(exc):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "oom" in msg.split() or "memory" in msg or "alloc" in msg
    return False


def _dynamic_max_atoms_to_try(max_n_atoms: int, n_systems: int) -> int:
    """Compute a bucketed ``max_atoms_to_try`` cap from batch size."""
    estimated = _DYNAMIC_AUTOBATCHER_CAP_MULTIPLIER * max_n_atoms * n_systems
    bucketed = int(
        math.ceil(estimated / _DYNAMIC_AUTOBATCHER_CAP_BUCKET)
        * _DYNAMIC_AUTOBATCHER_CAP_BUCKET
    )
    return max(
        _DYNAMIC_AUTOBATCHER_CAP_MIN, min(_DYNAMIC_AUTOBATCHER_CAP_MAX, bucketed)
    )


def _resolve_autobatcher_max_atoms_to_try(
    *,
    max_n_atoms: int,
    n_systems: int,
    config: AdsorptionConfig,
) -> tuple[int, str]:
    """Resolve ``(max_atoms_to_try, source)`` for TorchSim memory probing."""
    override = config.autobatcher_max_atoms_to_try
    if override is not None:
        return int(override), "config_override"
    return _dynamic_max_atoms_to_try(max_n_atoms, n_systems), "dynamic"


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
            "Dropped %d out-of-range frozen index(es) outside [0, %d) (min=%d, max=%d)",
            dropped,
            slab_size,
            min(frozen_indices),
            max(frozen_indices),
        )
    return kept


def _validate_systems_pbc(systems: Sequence[Atoms], label: str) -> None:
    for i, atoms in enumerate(systems):
        _validate_model_pbc(atoms, context=f"{label}[{i}]")


def _warn_dropped_systems(reason: str, idxs: list[int]) -> None:
    if not idxs:
        return
    logger.warning(
        "Batched optimisation dropped %d system(s) with %s (indices: %s)",
        len(idxs),
        reason,
        idxs,
    )


def _filter_finite_batch(
    atoms_list: Sequence[Atoms],
    energy_arr: np.ndarray,
    forces_list: Sequence[np.ndarray | None],
    *,
    require_forces: bool = False,
    label_prefix: str = "",
) -> list[tuple[Atoms, float, np.ndarray | None] | None]:
    """Filter a batched optimization result to finite entries, warning on drops."""
    bad_energy_idxs: list[int] = []
    bad_force_idxs: list[int] = []
    bad_geom_idxs: list[int] = []
    filtered: list[tuple[Atoms, float, np.ndarray | None] | None] = []
    for i, (atoms, raw_e, forces_i) in enumerate(
        zip(atoms_list, energy_arr, forces_list, strict=True)
    ):
        e_val = float(raw_e)
        if not np.isfinite(e_val):
            bad_energy_idxs.append(i)
            filtered.append(None)
            continue
        if (require_forces and forces_i is None) or (
            forces_i is not None and not bool(np.all(np.isfinite(forces_i)))
        ):
            bad_force_idxs.append(i)
            filtered.append(None)
            continue
        if not (
            bool(np.all(np.isfinite(atoms.get_positions())))
            and bool(np.all(np.isfinite(np.asarray(atoms.get_cell(), dtype=float))))
        ):
            bad_geom_idxs.append(i)
            filtered.append(None)
            continue
        filtered.append((atoms, e_val, forces_i))
    prefix = f"{label_prefix} " if label_prefix else ""
    _warn_dropped_systems(f"non-finite {prefix}energy", bad_energy_idxs)
    force_kind = "missing/non-finite" if require_forces else "non-finite"
    _warn_dropped_systems(f"{force_kind} {prefix}forces", bad_force_idxs)
    _warn_dropped_systems(f"non-finite {prefix}positions/cell", bad_geom_idxs)
    return filtered


def _validate_frozen_indices(
    items: Sequence[Atoms],
    frozen_indices_per_system: Sequence[Sequence[int]] | None,
) -> list[int]:
    """Validate per-system freeze lists and return merged global atom indices."""
    if not frozen_indices_per_system:
        return []
    if len(frozen_indices_per_system) != len(items):
        raise ValueError(
            f"frozen_indices_per_system length ({len(frozen_indices_per_system)}) "
            f"!= systems length ({len(items)})"
        )
    offset = 0
    global_frozen: list[int] = []
    for sys_i, (atoms_i, frozen_i) in enumerate(
        zip(items, frozen_indices_per_system, strict=True)
    ):
        n_atoms_i = len(atoms_i)
        seen_i: set[int] = set()
        for idx in frozen_i:
            idx_int = int(idx)
            if idx_int < 0 or idx_int >= n_atoms_i:
                raise ValueError(
                    f"Frozen index {idx_int} out of range [0, {n_atoms_i}) "
                    f"for system {sys_i}"
                )
            seen_i.add(idx_int)
        global_frozen.extend(offset + idx_int for idx_int in sorted(seen_i))
        offset += n_atoms_i
    return global_frozen


def _build_constrained_sim_state(
    systems: Sequence[Atoms],
    *,
    ts_model: Any,
    device: Any,
    frozen_indices_per_system: Sequence[Sequence[int]] | None = None,
    global_frozen: Sequence[int] | None = None,
) -> Any:
    """Convert *systems* into one batched ``SimState`` with merged ``FixAtoms``."""
    items = list(systems)
    arg: Atoms | list[Atoms] = items[0] if len(items) == 1 else items
    state = _atoms_to_sim_state(
        arg,
        device=device,
        dtype=getattr(ts_model, "dtype", None),
    )
    if not hasattr(state, "positions"):
        return state
    if global_frozen is None:
        if not frozen_indices_per_system:
            return state
        resolved_frozen = _validate_frozen_indices(items, frozen_indices_per_system)
    else:
        resolved_frozen = list(global_frozen)
        if not resolved_frozen and not frozen_indices_per_system:
            return state
    if not resolved_frozen:
        state.constraints = []
        return state
    torch = _deps.torch
    if torch is None or _deps.ts_constraints is None:
        raise _deps.missing_torch_sim("_build_constrained_sim_state")
    idx_t = torch.tensor(
        resolved_frozen, dtype=torch.long, device=state.positions.device
    )
    state.constraints = [_deps.ts_constraints.FixAtoms(atom_idx=idx_t)]
    return state


def estimate_parallel_relaxation_capacity(
    ts_model: Any,
    representative_atoms: Atoms,
    config: AdsorptionConfig,
    *,
    frozen_indices: list[int],
) -> ParallelCapacity:
    """Estimate how many slab+adsorbate relaxations fit in parallel on GPU.

    Reuses the cached ``(model_id, device, padding)`` memory scaler when
    available so repeated BO rounds or multi-molecule screenings do not re-probe
    VRAM.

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
    fallback = ParallelCapacity(n_systems=1)
    configured_scaler = _valid_positive_scaler(config.autobatcher_max_memory_scaler)
    if (
        _deps.ts is None
        or _deps.ts_constraints is None
        or _deps.calculate_memory_scalers is None
        or (frozen_indices and _deps.torch is None)
        or ts_model is None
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
        if not _device_is_cuda(model_device) and configured_scaler is None:
            logger.debug(
                "Skipping parallel relaxation capacity probe on non-CUDA device %r; "
                "using capacity=1",
                model_device,
            )
            return ParallelCapacity(n_systems=1, max_memory_scaler=None)
        padding = float(config.autobatcher_max_memory_padding)
        key = _scaler_key(
            ts_model,
            device=model_device,
            padding=padding,
            mode="optimize",
            periodic_3d=bool(np.any(representative_atoms.get_pbc())),
            include_cell_forces=False,
            optimizer_name=config.ts_optimizer,
        )

        with torchsim_output_capture():
            state = _build_constrained_sim_state(
                [representative_atoms],
                ts_model=ts_model,
                device=model_device,
                frozen_indices_per_system=[frozen_indices],
            )

        first_metric = float(_deps.calculate_memory_scalers(state, "n_atoms")[0])
        if first_metric <= 0 or not np.isfinite(first_metric):
            raise OptimizationError(
                f"Invalid memory scaler metric from probe: {first_metric!r}"
            )

        resolved_scaler = _resolve_effective_scaler(key, configured_scaler, max_n_atoms)
        if resolved_scaler is not None:
            scaler = resolved_scaler
            n_systems = max(1, int(scaler // first_metric))
        else:
            if _deps.determine_max_batch_size is None:
                logger.warning(
                    "TorchSim determine_max_batch_size unavailable; using capacity=1"
                )
                return fallback
            resolved_max_atoms_to_try = (
                int(config.autobatcher_max_atoms_to_try)
                if config.autobatcher_max_atoms_to_try is not None
                else _DYNAMIC_AUTOBATCHER_CAP_MAX
            )
            try:
                with torchsim_output_capture():
                    probed = _deps.determine_max_batch_size(
                        state,
                        ts_model,
                        max_atoms=resolved_max_atoms_to_try,
                    )
            finally:
                _drain_cuda()
            probed_val = _valid_positive_scaler(probed)
            if probed_val is None:
                logger.warning(
                    "TorchSim determine_max_batch_size returned invalid value %r; "
                    "using capacity=1 (not cached)",
                    probed,
                )
                return ParallelCapacity(
                    n_systems=1, max_memory_scaler=float(max(1, max_n_atoms))
                )
            n_systems = max(1, int(probed_val * padding))
            scaler = max(float(n_systems) * first_metric, first_metric)
            _record_scaler(key, scaler, ts_model=ts_model)

        logger.info(
            "Parallel relaxation capacity=%d (max_n_atoms=%d, padding=%.2f, scaler=%.3g)",
            n_systems,
            max_n_atoms,
            padding,
            scaler,
        )
        return ParallelCapacity(n_systems=n_systems, max_memory_scaler=scaler)
    except (OptimizationError, DependencyMissingError):
        raise
    except _CAPACITY_PROBE_ERRORS as exc:
        if not _is_capacity_probe_error(exc):
            raise
        serial = ParallelCapacity(
            n_systems=1,
            max_memory_scaler=float(max(1, max_n_atoms)),
        )
        logger.warning(
            "Parallel capacity probe failed (%s); using capacity=%d with "
            "scaler=max_n_atoms=%d (not cached)",
            exc,
            serial.n_systems,
            max_n_atoms,
        )
        return serial


def _invoke_with_autobatcher_backoff(
    invoke_fn: Callable[[Any], Any],
    *,
    initial_batcher: Any,
    make_retry_batcher: Callable[[float], Any],
    key: _ScalerKey | None,
    seeded_scaler: float | None,
    max_n_atoms: int,
    ts_model: Any,
    record_cache: bool,
    context: str,
) -> Any:
    """Invoke *invoke_fn* with progressive ``0.5 * failed -> max_n_atoms`` OOM backoff."""
    if initial_batcher is None:
        return invoke_fn(None)
    try:
        out = invoke_fn(initial_batcher)
        if record_cache:
            _record_scaler(
                key,
                getattr(initial_batcher, "max_memory_scaler", None),
                ts_model=ts_model,
            )
        return out
    except (RuntimeError, ValueError) as exc:
        if not _is_autobatcher_oom_or_capacity(exc):
            raise
        last_exc: Exception = exc.with_traceback(None)

    failed = (
        _valid_positive_scaler(getattr(initial_batcher, "max_memory_scaler", None))
        or seeded_scaler
    )
    initial_batcher = None
    floor = float(max(1, max_n_atoms))
    retry_targets: list[float] = []
    if failed is not None and failed > floor:
        target = failed
        for _ in range(OOM_BACKOFF_STEPS):
            target = max(floor, OOM_BACKOFF_FACTOR * target)
            if target <= floor:
                break
            retry_targets.append(target)
    retry_targets.append(floor)
    _pop_scaler(key)
    retry_ab: Any = None
    for idx, attempt_scaler in enumerate(retry_targets):
        retry_ab = None
        _drain_cuda()
        logger.warning(
            "GPU capacity failure during %s (%s: %s); retrying with scaler=%.3g",
            context,
            type(last_exc).__name__,
            str(last_exc)[:_OOM_ERROR_LOG_MAX_CHARS],
            attempt_scaler,
        )
        retry_ab = make_retry_batcher(attempt_scaler)
        try:
            out = invoke_fn(retry_ab)
            backed_off = (
                _valid_positive_scaler(getattr(retry_ab, "max_memory_scaler", None))
                or attempt_scaler
            )
            if not (failed is None and attempt_scaler <= floor):
                _record_backoff_cap(key, backed_off, ts_model=ts_model)
                if record_cache:
                    _record_scaler(key, backed_off, ts_model=ts_model)
            return out
        except (RuntimeError, ValueError) as exc2:
            retry_ab = None
            if not _is_autobatcher_oom_or_capacity(exc2) or idx + 1 >= len(
                retry_targets
            ):
                raise
            last_exc = exc2.with_traceback(None)
    raise AssertionError("retry_targets must be non-empty")


def _prepare_autobatcher(
    batcher_cls: Any,
    *,
    ts_model: Any,
    items: Sequence[Atoms],
    device: Any,
    padding: float,
    mode: str,
    context: str,
    include_cell_forces: bool = False,
    optimizer_name: str = "none",
    config: AdsorptionConfig | None = None,
    require_batcher_cls: bool = False,
    log_prefix: str | None = None,
) -> tuple[Any, Callable[[float | None], Any], _ScalerKey | None, float | None, int]:
    """Prepare a CUDA autobatcher, retry factory, cache key, and seeded scaler."""
    max_n_atoms = max(len(a) for a in items)
    if len(items) <= 1 or not _device_is_cuda(device):
        return None, (lambda _s: None), None, None, max_n_atoms
    if batcher_cls is None:
        if require_batcher_cls:
            raise _deps.missing_torch_sim(context)
        return None, (lambda _s: None), None, None, max_n_atoms

    periodic_3d = any(bool(np.any(a.get_pbc())) for a in items)
    if config is not None:
        max_atoms_to_try, cap_source = _resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=max_n_atoms,
            n_systems=len(items),
            config=config,
        )
        if log_prefix is not None:
            with log_prefix_context(log_prefix):
                logger.info(
                    "cap=%d (source=%s, max_n_atoms=%d, n_systems=%d)",
                    max_atoms_to_try,
                    cap_source,
                    max_n_atoms,
                    len(items),
                )
        configured_scaler = _valid_positive_scaler(config.autobatcher_max_memory_scaler)
    else:
        max_atoms_to_try = _dynamic_max_atoms_to_try(max_n_atoms, len(items))
        configured_scaler = None

    key = _scaler_key(
        ts_model,
        device=device,
        padding=padding,
        mode=mode,
        periodic_3d=periodic_3d,
        include_cell_forces=include_cell_forces,
        optimizer_name=optimizer_name,
    )
    seeded_scaler = _resolve_effective_scaler(key, configured_scaler, max_n_atoms)
    cls_name = getattr(batcher_cls, "__name__", type(batcher_cls).__name__)

    def _make_batcher(scaler: float | None) -> Any:
        kwargs: dict[str, Any] = {
            "memory_scales_with": "n_atoms",
            "max_memory_padding": float(padding),
            "max_atoms_to_try": max_atoms_to_try,
        }
        if scaler is not None:
            kwargs["max_memory_scaler"] = scaler
        try:
            return batcher_cls(ts_model, **kwargs)
        except DependencyMissingError:
            raise
        except RuntimeError as exc:
            raise OptimizationError(
                f"Failed to create {cls_name} on CUDA device {device!r}: {exc}"
            ) from exc

    return _make_batcher(seeded_scaler), _make_batcher, key, seeded_scaler, max_n_atoms


def batch_static(
    atoms_list: list[Atoms],
    ts_model: Any,
    *,
    validate_pbc: bool = True,
    require_energy: bool = True,
    require_finite_energy: bool = True,
    max_memory_padding: float | None = None,
    config: AdsorptionConfig | None = None,
) -> list[tuple[float, np.ndarray | None]]:
    """Evaluate a batch of single points via ``ts.static()``.

    Forwards ``charge`` and ``spin`` from ``Atoms.info`` and uses TorchSim's
    ``BinningAutoBatcher`` on CUDA when evaluating multiple structures so large
    conformer or variant batches cannot exceed VRAM.

    Parameters
    ----------
    atoms_list
        List of ASE Atoms objects.
    ts_model
        TorchSim model instance.
    validate_pbc
        Validate per-system PBC before running the model.
    require_energy
        Raise if a system returns no energy when ``True``, else substitute ``NaN``.
    require_finite_energy
        Raise if a system returns non-finite energy when ``True`` (and
        *require_energy* is ``True``).
    max_memory_padding
        Optional safety factor applied to ``BinningAutoBatcher`` GPU memory
        scaling; defaults to ``config.autobatcher_max_memory_padding`` when
        *config* is provided, else :data:`AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT`.
    config
        Optional configuration forwarding explicit memory-scaler / atom-try caps.
    """
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("batch_static")
    if ts_model is None:
        raise ValueError("ts_model must not be None")
    if not atoms_list:
        return []
    if validate_pbc:
        _validate_systems_pbc(atoms_list, "batch_static system")

    model_dev = (
        _resolve_model_device(ts_model, config)
        if config is not None
        else getattr(ts_model, "device", None)
    )
    dtype = getattr(ts_model, "dtype", None)
    if max_memory_padding is not None:
        padding = float(max_memory_padding)
    elif config is not None:
        padding = float(config.autobatcher_max_memory_padding)
    else:
        padding = float(AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT)
    binning_ab, make_binning, key, seeded_scaler, max_n_atoms = _prepare_autobatcher(
        _deps.BinningAutoBatcher,
        ts_model=ts_model,
        items=atoms_list,
        device=model_dev,
        padding=padding,
        mode="static",
        context="batch_static",
        config=config,
    )

    def _invoke_static(batcher: Any) -> Any:
        state = _atoms_to_sim_state(atoms_list, device=model_dev, dtype=dtype)
        with torchsim_output_capture():
            if batcher is not None:
                return ts.static(system=state, model=ts_model, autobatcher=batcher)
            return ts.static(system=state, model=ts_model)

    result_list = _invoke_with_autobatcher_backoff(
        _invoke_static,
        initial_batcher=binning_ab,
        make_retry_batcher=make_binning,
        key=key,
        seeded_scaler=seeded_scaler,
        max_n_atoms=max_n_atoms,
        ts_model=ts_model,
        record_cache=config is None or config.autobatcher_max_memory_scaler is None,
        context="batch_static",
    )

    if len(result_list) != len(atoms_list):
        raise OptimizationError(
            "ML model returned mismatched batch size in ts.static: "
            f"expected {len(atoms_list)}, got {len(result_list)}."
        )
    enforce_finite = bool(require_energy and require_finite_energy)
    return [
        _unpack_static_energy_forces(
            res,
            require_energy=require_energy,
            require_finite_energy=enforce_finite,
        )
        for res in result_list
    ]


def _make_convergence_fn(
    ts: Any,
    *,
    fmax: float,
    include_cell_forces: bool = False,
) -> Callable[..., Any]:
    """Build a force convergence predicate that also retires non-finite states early."""
    with torchsim_output_capture():
        force_conv = ts.generate_force_convergence_fn(
            force_tol=fmax, include_cell_forces=include_cell_forces
        )
    torch = _deps.torch
    if torch is None:
        return force_conv

    def _conv(state: Any, last_energy: Any = None) -> Any:
        converged = force_conv(state, last_energy)
        energy = getattr(state, "energy", None)
        forces = getattr(state, "forces", None)
        out = converged
        if energy is not None and hasattr(energy, "device"):
            bad_energy = (~torch.isfinite(energy)).reshape(converged.shape)
            out = out | bad_energy
        if forces is not None and hasattr(forces, "device"):
            atom_bad_force = ~torch.isfinite(forces).all(dim=-1)
            system_idx = getattr(state, "system_idx", None)
            if system_idx is not None:
                n_sys = int(converged.numel())
                bad_force_counts = torch.zeros(
                    n_sys, dtype=torch.int32, device=forces.device
                )
                bad_force_counts.index_add_(
                    0, system_idx, atom_bad_force.to(torch.int32)
                )
                bad_force = (bad_force_counts > 0).reshape(converged.shape)
            else:
                bad_force = atom_bad_force.any().expand_as(converged)
            out = out | bad_force
        if include_cell_forces:
            cell_forces = getattr(state, "cell_forces", None)
            if cell_forces is not None and hasattr(cell_forces, "device"):
                n_sys = int(converged.numel())
                bad_cell = (
                    ~torch.isfinite(cell_forces).reshape(n_sys, -1).all(dim=-1)
                ).reshape(converged.shape)
                out = out | bad_cell
        return out

    return _conv


def _batch_energies_to_numpy(energies: Any) -> np.ndarray | None:
    """Convert batched or per-system energies to a 1-D float64 NumPy array."""
    if energies is None:
        return None
    try:
        if callable(getattr(energies, "detach", None)):
            return _to_numpy(energies, dtype=float).reshape(-1)
        out: list[float] = [
            float("nan") if e is None else float(_to_numpy(e).squeeze())
            for e in energies
        ]
        return np.asarray(out, dtype=float)
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        raise OptimizationError(
            f"Failed to convert TorchSim batch energies to NumPy: {exc}"
        ) from exc


def _unpack_per_system_forces(
    state: Any,
    atom_counts: list[int],
) -> list[np.ndarray | None]:
    """Split a batched TorchSim ``(n_atoms_total, 3)`` force tensor per system."""
    n_systems = len(atom_counts)
    forces = getattr(state, "forces", None)
    if forces is None:
        return [None] * n_systems
    forces_np = _to_numpy(forces, dtype=float)
    expected_atoms = int(sum(atom_counts))
    if forces_np.shape != (expected_atoms, 3):
        logger.warning(
            "Unexpected batched forces shape %s (expected (%d, 3)); discarding forces",
            forces_np.shape,
            expected_atoms,
        )
        return [None] * n_systems

    system_idx = getattr(state, "system_idx", None)
    if system_idx is None:
        if n_systems > 1:
            raise OptimizationError(
                "Batched forces cannot be split per system: multi-system batch "
                f"({n_systems}) has no system_idx."
            )
        return [forces_np]

    idx_np = _to_numpy(system_idx).reshape(-1)
    if idx_np.shape[0] != expected_atoms:
        raise OptimizationError(
            "Batched forces do not align with system_idx: "
            f"forces shape {forces_np.shape}, system_idx length {idx_np.shape[0]}."
        )
    idx_int = idx_np.astype(np.intp, copy=False)
    if idx_int.size and (int(idx_int.min()) < 0 or int(idx_int.max()) >= n_systems):
        raise OptimizationError(
            f"Batched forces system_idx out of range [0, {n_systems})."
        )
    counts = np.bincount(idx_int, minlength=n_systems)
    if [int(c) for c in counts] != atom_counts:
        raise OptimizationError(
            "Batched forces system_idx counts do not match output atom counts: "
            f"{counts.tolist()} vs {atom_counts}."
        )
    if idx_int.size <= 1 or bool(np.all(idx_int[:-1] <= idx_int[1:])):
        ordered = forces_np
    else:
        ordered = forces_np[np.argsort(idx_int, kind="mergesort")]
    splits = np.cumsum(atom_counts)[:-1]
    return list(np.split(ordered, splits))


def _run_batched_optimize(
    systems: Sequence[Atoms],
    *,
    ts_model: Any,
    config: AdsorptionConfig,
    fmax: float,
    max_steps: int,
    context: str,
    optimizer_name: str | None = None,
    frozen_indices_per_system: Sequence[Sequence[int]] | None = None,
    include_cell_forces: bool = False,
    init_kwargs: dict[str, Any] | None = None,
    require_constraints: bool = False,
    log_prefix: str = "Autobatcher probe",
) -> tuple[list[Atoms], np.ndarray, list[np.ndarray | None], str]:
    """Run ``ts.optimize`` across *systems* with unified caching and progressive OOM backoff."""
    if not systems:
        return [], np.empty(0, dtype=float), [], _resolve_model_device(ts_model, config)
    items = list(systems)
    resolved_opt_name = _validate_ts_optimizer(
        str(optimizer_name or config.ts_optimizer)
    )
    global_frozen = _validate_frozen_indices(items, frozen_indices_per_system)
    ts = _deps.ts
    if ts is None or (
        (require_constraints or bool(global_frozen))
        and (_deps.ts_constraints is None or _deps.torch is None)
    ):
        raise _deps.missing_torch_sim(context)
    if ts_model is None:
        raise ValueError("ts_model must not be None")

    model_device = _resolve_model_device(ts_model, config)
    if max_steps <= 0:
        static_res = batch_static(
            items,
            ts_model,
            validate_pbc=False,
            require_energy=False,
            require_finite_energy=False,
            config=config,
        )
        return (
            [a.copy() for a in items],
            np.asarray([e for e, _ in static_res], dtype=float),
            [f for _, f in static_res],
            model_device,
        )

    optimizer = _resolve_ts_optimizer(resolved_opt_name)
    conv = _make_convergence_fn(ts, fmax=fmax, include_cell_forces=include_cell_forces)

    effective_swaps = max(1, min(int(config.steps_between_swaps), int(max_steps)))
    ab, make_inflight, key, seeded_scaler, max_n_atoms = _prepare_autobatcher(
        _deps.InFlightAutoBatcher,
        ts_model=ts_model,
        items=items,
        device=model_device,
        padding=float(config.autobatcher_max_memory_padding),
        mode="optimize",
        context=context,
        include_cell_forces=bool(include_cell_forces),
        optimizer_name=resolved_opt_name,
        config=config,
        require_batcher_cls=True,
        log_prefix=log_prefix,
    )

    def _invoke(batcher: Any) -> Any:
        sim_state = _build_constrained_sim_state(
            items,
            ts_model=ts_model,
            device=model_device,
            frozen_indices_per_system=frozen_indices_per_system,
            global_frozen=global_frozen,
        )
        opt_kwargs: dict[str, Any] = {
            "system": sim_state,
            "model": ts_model,
            "optimizer": optimizer,
            "convergence_fn": conv,
            "max_steps": max_steps,
            "steps_between_swaps": effective_swaps,
            "autobatcher": batcher if batcher is not None else False,
        }
        if init_kwargs:
            opt_kwargs["init_kwargs"] = init_kwargs
        with torchsim_output_capture(), warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*reached the maximum number of steps.*",
                category=UserWarning,
            )
            return ts.optimize(**opt_kwargs)

    final_state = _invoke_with_autobatcher_backoff(
        _invoke,
        initial_batcher=ab,
        make_retry_batcher=make_inflight,
        key=key,
        seeded_scaler=seeded_scaler,
        max_n_atoms=max_n_atoms,
        ts_model=ts_model,
        record_cache=config.autobatcher_max_memory_scaler is None,
        context=context,
    )

    atoms_list = final_state.to_atoms()
    if len(atoms_list) != len(items):
        raise OptimizationError(
            f"TorchSim optimize returned mismatched batch size in {context}: "
            f"expected {len(items)}, got {len(atoms_list)}."
        )
    for src, dst in zip(items, atoms_list, strict=True):
        if src.info:
            dst.info.update(src.info)
    energy_arr = _batch_energies_to_numpy(getattr(final_state, "energy", None))
    if energy_arr is None or len(energy_arr) != len(atoms_list):
        got_e = 0 if energy_arr is None else len(energy_arr)
        raise OptimizationError(
            "TorchSim optimize returned mismatched lengths for atoms/energies: "
            f"{len(atoms_list)} vs {got_e}."
        )
    forces_list = _unpack_per_system_forces(final_state, [len(a) for a in atoms_list])
    return atoms_list, energy_arr, forces_list, model_device


def optimize_isolated_molecules_batched(
    conformers: list[Atoms],
    ts_model: Any,
    fmax: float = DEFAULT_FMAX,
    steps: int = DEFAULT_REFERENCE_OPTIMIZATION_STEPS,
    *,
    config: AdsorptionConfig,
) -> list[tuple[Atoms, float] | None]:
    """Batch-optimise isolated molecule conformers without constraints.

    Returned entries align 1-to-1 with *conformers*; non-finite systems map to
    ``None`` at their input index.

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
    _validate_systems_pbc(conformers, "optimize_isolated_molecules_batched conformer")
    logger.info("Batched optimisation of %d isolated conformers", len(conformers))
    atoms_list, energy_arr, forces_list, _ = _run_batched_optimize(
        conformers,
        ts_model=ts_model,
        config=config,
        fmax=fmax,
        max_steps=steps,
        context="optimize_isolated_molecules_batched",
        log_prefix="Isolated autobatcher probe",
    )
    filtered = _filter_finite_batch(
        atoms_list, energy_arr, forces_list, label_prefix="isolated"
    )
    results: list[tuple[Atoms, float] | None] = [
        None if item is None else (item[0], item[1]) for item in filtered
    ]
    n_ok = sum(1 for item in results if item is not None)
    logger.info("Isolated optimisation complete: %d/%d conformers", n_ok, len(results))
    return results


def optimize_adsorbate_slab_batched(
    combined_atoms_list: list[Atoms],
    slab: Atoms,
    ts_model: Any,
    config: AdsorptionConfig,
    base_slab_for_frozen: Atoms | None = None,
) -> list[Atoms | None]:
    """Batch-optimise slab+adsorbate systems with frozen substrate constraints.

    Frozen indices are extracted from ASE ``FixAtoms`` on *base_slab_for_frozen*
    (or *slab* when omitted). Returned results preserve input ordering and have
    the same length as *combined_atoms_list*; non-finite systems map to ``None``.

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
        Optional substrate reference used to read freeze constraints.
    """
    if not combined_atoms_list:
        return []
    _validate_systems_pbc(combined_atoms_list, "optimize_adsorbate_slab_batched system")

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

    atoms_list, energy_arr, forces_list, model_device = _run_batched_optimize(
        combined_atoms_list,
        ts_model=ts_model,
        config=config,
        fmax=config.fmax,
        max_steps=config.relaxation_steps,
        context="optimize_adsorbate_slab_batched",
        frozen_indices_per_system=[frozen_indices] * len(combined_atoms_list),
        require_constraints=True,
    )

    filtered = _filter_finite_batch(
        atoms_list, energy_arr, forces_list, require_forces=True
    )
    out: list[Atoms | None] = []
    for item in filtered:
        if item is None:
            out.append(None)
            continue
        atoms, e_val, forces_i = item
        if frozen_indices:
            atoms.set_constraint(FixAtoms(indices=list(frozen_indices)))
        else:
            atoms.set_constraint()
        atoms.calc = TorchSimCalculator.from_precomputed(
            ts_model,
            atoms,
            energy=e_val,
            forces=forces_i,
            model_name=config.model_name,
            device=model_device,
            task_name=config.task_name,
            dispersion=config.dispersion,
            compute_stress=bool(getattr(ts_model, "compute_stress", False)),
        )
        out.append(atoms)

    n_ok = sum(1 for a in out if a is not None)
    logger.info(
        "Autobatcher optimisation succeeded: %d/%d systems",
        n_ok,
        len(atoms_list),
    )
    return out


def relax_structures_batched(
    structures: Sequence[Atoms],
    ts_model: Any,
    *,
    config: AdsorptionConfig,
    mode: SLAB_RELAXATION_MODE = "ionic_only",
    optimizer_name: str = "lbfgs",
    fmax: float = DEFAULT_FMAX,
    steps: int = DEFAULT_SLAB_RELAXATION_STEPS,
    frozen_indices_per_system: Sequence[Sequence[int]] | None = None,
    context: str = "slab",
) -> list[tuple[Atoms, float, np.ndarray | None] | None]:
    """Batch-relax substrate or adatom variants via native ``ts.optimize()``.

    Supports ``ionic_only``, ``cell_only``, and ``full`` (unmasked 3D
    ``CellFilter.unit``). Individual structures whose energy or forces become
    non-finite return ``None`` at their slot so multi-variant callers can skip
    failed variants while single-structure callers raise :class:`OptimizationError`.

    Parameters
    ----------
    structures
        Calculator-PBC-ready ASE Atoms structures to relax.
    ts_model
        TorchSim model instance.
    config
        Adsorption configuration.
    mode
        ``"ionic_only"``, ``"cell_only"``, or ``"full"``.
    optimizer_name
        Optimizer preset (``"lbfgs"``, ``"bfgs"``, or ``"fire"``).
    fmax
        Force convergence threshold in eV/Å.
    steps
        Maximum optimization steps.
    frozen_indices_per_system
        Per-structure frozen atom indices.
    context
        Diagnostic label for logs and error messages.
    """
    if mode not in _ACTIVE_SLAB_RELAXATION_MODES:
        raise ValueError(
            f"Unknown relaxation mode {mode!r}; expected one of "
            f"{list(_ACTIVE_SLAB_RELAXATION_MODES)}"
        )
    items = list(structures)
    if not items:
        return []
    _validate_systems_pbc(items, context)
    include_cell = mode in ("cell_only", "full")
    if include_cell:
        if getattr(ts_model, "compute_stress", None) is False:
            raise ValueError(
                f"{context}: mode={mode!r} requires stress computation, but "
                "ts_model has compute_stress=False"
            )
        for i, atoms in enumerate(items):
            if not any(atoms.get_pbc()):
                raise ValueError(
                    f"{context}[{i}]: mode={mode!r} requires a periodic structure "
                    "(got pbc=[False, False, False])"
                )
    if mode == "cell_only":
        frozen_indices_per_system = [list(range(len(a))) for a in items]

    init_kwargs: dict[str, Any] | None = None
    if include_cell:
        ts = _deps.ts
        if ts is None:
            raise _deps.missing_torch_sim(context)
        init_kwargs = {"cell_filter": ts.CellFilter.unit}

    try:
        atoms_list, energy_arr, forces_list, _ = _run_batched_optimize(
            items,
            ts_model=ts_model,
            config=config,
            fmax=fmax,
            max_steps=steps,
            context=context,
            optimizer_name=optimizer_name,
            frozen_indices_per_system=frozen_indices_per_system,
            include_cell_forces=include_cell,
            init_kwargs=init_kwargs,
            log_prefix=f"{context} autobatcher probe",
        )
    except (OptimizationError, DependencyMissingError):
        raise
    except (RuntimeError, ValueError) as exc:
        raise OptimizationError(
            f"{context} relaxation failed in mode={mode!r}: {exc}"
        ) from exc

    return _filter_finite_batch(
        atoms_list, energy_arr, forces_list, label_prefix=context
    )
