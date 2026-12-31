"""Batched TorchSim 0.8+ relaxations, single-point batching, and scaler caching."""

import contextlib
import copy
import gc
import logging
import math
import numbers
import re
import threading
import warnings
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from .._logging import log_context, torchsim_output_capture
from .._numeric_defaults import (
    AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT,
    DEFAULT_FMAX,
    DEFAULT_REFERENCE_OPTIMIZATION_STEPS,
    DEFAULT_SLAB_RELAXATION_STEPS,
    OOM_BACKOFF_FACTOR,
    OOM_BACKOFF_STEPS,
)
from .._utils import check_positive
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
    _stress_3x3_to_voigt,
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
class _BatchOptimizeResult:
    atoms_list: list[Atoms]
    energy_arr: np.ndarray
    forces_list: list[np.ndarray | None]
    model_device: str
    converged: list[bool]
    cell_forces_list: list[np.ndarray | None] | None = None
    stress_list: list[np.ndarray | None] | None = None
    max_ionic_forces: list[float | None] = field(default_factory=list)
    max_cell_forces: list[float | None] = field(default_factory=list)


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
    return fval if math.isfinite(fval) and fval > 0.0 else None


def _scaler_key(
    ts_model: Any,
    *,
    device: Any,
    padding: float,
    optimizer_name: str,
    mode: str = "optimize",
    periodic_3d: bool = True,
    include_cell_forces: bool = False,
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
        if keep_min and (prev := cache.get(key)) is not None:
            scaler = min(prev, scaler)
        cache.pop(key, None)
        while len(cache) >= _MAX_CACHE_ENTRIES:
            evicted_key = next(iter(cache))
            del cache[evicted_key]
            evicted_id = evicted_key.model_id
            if (
                not any(
                    k.model_id == evicted_id
                    for c in (_SCALER_CACHE, _BACKOFF_SCALER_CAPS)
                    for k in c
                )
                and (fin := _MODEL_FINALIZERS.pop(evicted_id, None)) is not None
            ):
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
    *,
    max_cap: float | None = None,
) -> float | None:
    """Resolve effective scaler from config/cache clamped by any recorded OOM cap."""
    with _CACHE_LOCK:
        cached = _SCALER_CACHE.get(key)
        backoff_cap = _BACKOFF_SCALER_CAPS.get(key)
    raw = configured_scaler if configured_scaler is not None else cached
    if backoff_cap is not None:
        raw = min(raw, backoff_cap) if raw is not None else backoff_cap
    if configured_scaler is None and max_cap is not None and raw is not None:
        raw = min(raw, max_cap)
    return None if raw is None else max(raw, float(max(1, max_n_atoms)))


def _pop_scaler(key: _ScalerKey | None) -> float | None:
    if key is None:
        return None
    with _CACHE_LOCK:
        # _BACKOFF_SCALER_CAPS intentionally persists across _pop_scaler to
        # prevent OOM retry loops until clear_autobatcher_cache() or model GC.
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
    """Map validated optimizer name (``'fire'``, ``'lbfgs'``, ``'bfgs'``) to ``ts.Optimizer``."""
    _validate_ts_optimizer(name)
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("_resolve_ts_optimizer")
    return getattr(ts.Optimizer, name)


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True when *exc* represents a CUDA / Warp / cuEquivariance OOM error."""
    oom_type = getattr(getattr(_deps.torch, "cuda", None), "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    message = str(exc).lower()
    return any(
        tok in message for tok in ("out of memory", "cuda oom", "failed to allocate")
    )


def _is_batcher_capacity_error(exc: BaseException) -> bool:
    """Return True when TorchSim's batcher refused a system larger than ``max_metric``."""
    return "greater than max_metric" in str(exc)


def _is_autobatcher_oom_or_capacity(exc: BaseException) -> bool:
    return (
        isinstance(exc, MemoryError)
        or _is_cuda_oom_error(exc)
        or _is_batcher_capacity_error(exc)
    )


def _is_capacity_probe_error(exc: BaseException) -> bool:
    """Return True when *exc* is a memory/capacity failure during batch-size probing."""
    if isinstance(exc, OSError) or _is_autobatcher_oom_or_capacity(exc):
        return True
    return isinstance(exc, RuntimeError) and (
        re.search(r"\boom\b|memory|alloc", str(exc).lower()) is not None
    )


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
    """Resolve ``(max_atoms_to_try, source)`` for TorchSim memory probing.

    Returns source ``"config_override"`` when
    ``config.autobatcher_max_atoms_to_try`` is set, and ``"dynamic"`` for the
    bucketed runtime batch cap.
    """
    if config.autobatcher_max_atoms_to_try is not None:
        return int(config.autobatcher_max_atoms_to_try), "config_override"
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


def _normalize_frozen_indices(
    items: Sequence[Atoms],
    frozen_indices_per_system: Sequence[Sequence[int]] | None,
) -> tuple[list[int], list[tuple[int, ...]] | None]:
    """Validate per-system freeze lists and return ``(global_frozen, per_system)``."""
    if frozen_indices_per_system is None or len(frozen_indices_per_system) == 0:
        return [], None
    if len(frozen_indices_per_system) != len(items):
        raise ValueError(
            f"frozen_indices_per_system length ({len(frozen_indices_per_system)}) "
            f"!= systems length ({len(items)})"
        )
    offset = 0
    global_frozen: list[int] = []
    per_system: list[tuple[int, ...]] = []
    cached_key: tuple[int, int] | None = None
    cached_sorted: tuple[int, ...] = ()
    for sys_i, (atoms_i, frozen_i) in enumerate(
        zip(items, frozen_indices_per_system, strict=True)
    ):
        n_atoms_i = len(atoms_i)
        if cached_key == (id(frozen_i), n_atoms_i):
            sorted_i = cached_sorted
        else:
            seen_i: set[int] = set()
            for idx in frozen_i:
                idx_int = int(idx)
                if not (0 <= idx_int < n_atoms_i):
                    raise ValueError(
                        f"Frozen index {idx_int} out of range [0, {n_atoms_i}) "
                        f"for system {sys_i}"
                    )
                seen_i.add(idx_int)
            sorted_i = tuple(sorted(seen_i))
            cached_key = (id(frozen_i), n_atoms_i)
            cached_sorted = sorted_i
        per_system.append(sorted_i)
        global_frozen.extend(offset + idx_int for idx_int in sorted_i)
        offset += n_atoms_i
    return global_frozen, per_system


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
    has_frozen_spec = (
        frozen_indices_per_system is not None and len(frozen_indices_per_system) > 0
    )
    if global_frozen is None:
        if not has_frozen_spec:
            return state
        resolved_frozen, _ = _normalize_frozen_indices(items, frozen_indices_per_system)
    else:
        resolved_frozen = list(global_frozen)
        if not resolved_frozen and not has_frozen_spec:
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
        or (
            frozen_indices is not None
            and len(frozen_indices) > 0
            and _deps.torch is None
        )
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
        if max_n_atoms <= 0:
            raise OptimizationError(
                f"Invalid representative_atoms length for capacity probe: {max_n_atoms}"
            )
        first_metric = float(max_n_atoms)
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

        configured_cap = _valid_positive_scaler(config.autobatcher_max_atoms_to_try)
        resolved_scaler = _resolve_effective_scaler(
            key, configured_scaler, max_n_atoms, max_cap=configured_cap
        )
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
                int(configured_cap)
                if configured_cap is not None
                else _DYNAMIC_AUTOBATCHER_CAP_MAX
            )
            with torchsim_output_capture():
                state = _build_constrained_sim_state(
                    [representative_atoms],
                    ts_model=ts_model,
                    device=model_device,
                    frozen_indices_per_system=[frozen_indices],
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
                return ParallelCapacity(n_systems=1, max_memory_scaler=None)
            scaler = max(
                min(
                    float(probed_val) * padding * first_metric,
                    float(resolved_max_atoms_to_try),
                ),
                first_metric,
            )
            n_systems = max(1, int(scaler // first_metric))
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
        logger.warning(
            "Parallel capacity probe failed (%s); using capacity=1 (not cached)",
            exc,
        )
        return ParallelCapacity(n_systems=1, max_memory_scaler=None)


def _invoke_with_autobatcher_backoff(
    invoke_fn: Callable[[Any], Any],
    *,
    make_batcher: Callable[[float | None], Any] | None,
    key: _ScalerKey | None,
    seeded_scaler: float | None,
    max_n_atoms: int,
    ts_model: Any,
    record_cache: bool,
    context: str,
) -> Any:
    """Invoke *invoke_fn* with progressive ``0.5 * failed -> max_n_atoms`` OOM backoff."""
    if make_batcher is None:
        return invoke_fn(None)
    initial_batcher: Any = None
    try:
        initial_batcher = make_batcher(seeded_scaler)
        out = invoke_fn(initial_batcher)
    except (RuntimeError, ValueError, MemoryError) as exc:
        if not _is_autobatcher_oom_or_capacity(exc):
            raise
        failed = (
            _valid_positive_scaler(getattr(initial_batcher, "max_memory_scaler", None))
            or seeded_scaler
        )
        initial_batcher = None
        floor = float(max(1, max_n_atoms))
        retry_targets: list[float] = []
        if failed is None or failed > floor:
            if failed is not None:
                target = failed
                for _ in range(OOM_BACKOFF_STEPS):
                    target = max(floor, OOM_BACKOFF_FACTOR * target)
                    if target <= floor:
                        break
                    retry_targets.append(target)
            retry_targets.append(floor)
        elif failed < floor and _is_batcher_capacity_error(exc):
            retry_targets.append(floor)
        _pop_scaler(key)
        if not retry_targets:
            raise
        last_exc: Exception = exc.with_traceback(None)
    else:
        if record_cache:
            _record_scaler(
                key,
                getattr(initial_batcher, "max_memory_scaler", None),
                ts_model=ts_model,
            )
        return out

    for idx, attempt_scaler in enumerate(retry_targets):
        _drain_cuda()
        logger.warning(
            "GPU capacity failure during %s (%s: %s); retrying with scaler=%.3g",
            context,
            type(last_exc).__name__,
            str(last_exc)[:_OOM_ERROR_LOG_MAX_CHARS],
            attempt_scaler,
        )
        retry_ab: Any = None
        try:
            retry_ab = make_batcher(attempt_scaler)
            out = invoke_fn(retry_ab)
        except (RuntimeError, ValueError, MemoryError) as exc2:
            retry_ab = None
            if not _is_autobatcher_oom_or_capacity(exc2) or idx + 1 >= len(
                retry_targets
            ):
                raise
            last_exc = exc2.with_traceback(None)
            continue
        backed_off = (
            _valid_positive_scaler(getattr(retry_ab, "max_memory_scaler", None))
            or attempt_scaler
        )
        _record_backoff_cap(key, backed_off, ts_model=ts_model)
        if record_cache:
            _record_scaler(key, backed_off, ts_model=ts_model)
        return out
    raise last_exc


def _prepare_autobatcher(
    batcher_cls: Any,
    *,
    ts_model: Any,
    items: Sequence[Atoms],
    device: Any,
    padding: float,
    mode: str,
    context: str,
    optimizer_name: str,
    include_cell_forces: bool = False,
    config: AdsorptionConfig | None = None,
    require_batcher_cls: bool = False,
    log_prefix: str | None = None,
) -> tuple[Callable[[float | None], Any] | None, _ScalerKey | None, float | None, int]:
    """Prepare a CUDA autobatcher factory, cache key, and seeded scaler."""
    max_n_atoms = max(len(a) for a in items)
    if len(items) <= 1 or not _device_is_cuda(device):
        return None, None, None, max_n_atoms
    if batcher_cls is None:
        if require_batcher_cls:
            raise _deps.missing_torch_sim(context)
        return None, None, None, max_n_atoms

    # Conservatively segregate mixed 0D/3D batches into the 3D scaler bucket.
    periodic_3d = any(bool(np.any(a.get_pbc())) for a in items)
    if config is not None:
        max_atoms_to_try, cap_source = _resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=max_n_atoms,
            n_systems=len(items),
            config=config,
        )
        if log_prefix is not None:
            with log_context(phase=log_prefix):
                logger.info(
                    "cap=%d (source=%s, max_n_atoms=%d, n_systems=%d)",
                    max_atoms_to_try,
                    cap_source,
                    max_n_atoms,
                    len(items),
                )
        configured_scaler = _valid_positive_scaler(config.autobatcher_max_memory_scaler)
        configured_cap = _valid_positive_scaler(config.autobatcher_max_atoms_to_try)
    else:
        max_atoms_to_try = _dynamic_max_atoms_to_try(max_n_atoms, len(items))
        configured_scaler = None
        configured_cap = None

    key = _scaler_key(
        ts_model,
        device=device,
        padding=padding,
        mode=mode,
        periodic_3d=periodic_3d,
        include_cell_forces=include_cell_forces,
        optimizer_name=optimizer_name,
    )
    seeded_scaler = _resolve_effective_scaler(
        key, configured_scaler, max_n_atoms, max_cap=configured_cap
    )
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
            if _is_autobatcher_oom_or_capacity(exc):
                raise
            raise OptimizationError(
                f"Failed to create {cls_name} on CUDA device {device!r}: {exc}"
            ) from exc

    return _make_batcher, key, seeded_scaler, max_n_atoms


def _run_batch_static_raw(
    atoms_list: list[Atoms],
    ts_model: Any,
    *,
    validate_pbc: bool = True,
    max_memory_padding: float | None = None,
    config: AdsorptionConfig | None = None,
) -> tuple[list[dict[str, Any]], _ScalerKey | None]:
    """Run ``ts.static()`` with CUDA autobatching and return raw per-system dicts."""
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("batch_static")
    if ts_model is None:
        raise ValueError("ts_model must not be None")
    if max_memory_padding is not None:
        padding = check_positive("max_memory_padding", max_memory_padding)
    elif config is not None:
        padding = float(config.autobatcher_max_memory_padding)
    else:
        padding = float(AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT)
    if not atoms_list:
        return [], None
    if validate_pbc:
        _validate_systems_pbc(atoms_list, "batch_static system")

    model_dev = _resolve_model_device(ts_model, config)
    dtype = getattr(ts_model, "dtype", None)
    make_binning, key, seeded_scaler, max_n_atoms = _prepare_autobatcher(
        _deps.BinningAutoBatcher,
        ts_model=ts_model,
        items=atoms_list,
        device=model_dev,
        padding=padding,
        mode="static",
        context="batch_static",
        optimizer_name="none",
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
        make_batcher=make_binning,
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
    return result_list, key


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
    result_list, key = _run_batch_static_raw(
        atoms_list,
        ts_model,
        validate_pbc=validate_pbc,
        max_memory_padding=max_memory_padding,
        config=config,
    )
    if not result_list:
        return []
    enforce_finite = bool(require_energy and require_finite_energy)
    out = [
        _unpack_static_energy_forces(
            res,
            require_energy=require_energy,
            require_finite_energy=enforce_finite,
        )
        for res in result_list
    ]
    if key is not None and not any(np.isfinite(e) for e, _ in out):
        _pop_scaler(key)
    return out


def _or_bad(out: Any, mask: Any) -> Any:
    """Align *mask* onto ``out.device`` and OR it into *out*."""
    target_device = getattr(out, "device", None)
    if target_device is not None and mask.device != target_device:
        mask = mask.to(target_device)
    return out | mask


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
        out = converged
        energy = getattr(state, "energy", None)
        if energy is not None and hasattr(energy, "device"):
            out = _or_bad(out, (~torch.isfinite(energy)).reshape(converged.shape))
        forces = getattr(state, "forces", None)
        if forces is not None and hasattr(forces, "device"):
            atom_bad = ~torch.isfinite(forces).all(dim=-1)
            system_idx = getattr(state, "system_idx", None)
            if system_idx is not None:
                counts = torch.zeros(
                    int(converged.numel()), dtype=torch.int32, device=forces.device
                )
                counts.index_add_(0, system_idx, atom_bad.to(torch.int32))
                bad_force = (counts > 0).reshape(converged.shape)
            else:
                bad_force = atom_bad.any().expand_as(converged)
            out = _or_bad(out, bad_force)
        if (
            include_cell_forces
            and (cell_forces := getattr(state, "cell_forces", None)) is not None
            and hasattr(cell_forces, "device")
            and (n_sys := int(converged.numel())) > 0
        ):
            bad_cell = (
                ~torch.isfinite(cell_forces).reshape(n_sys, -1).all(dim=-1)
            ).reshape(converged.shape)
            out = _or_bad(out, bad_cell)
        return out

    return _conv


def _batch_energies_to_numpy(energies: Any) -> np.ndarray | None:
    """Convert batched or per-system energies to a 1-D float64 NumPy array."""
    if energies is None:
        return None
    try:
        if callable(getattr(energies, "detach", None)):
            return _to_numpy(energies, dtype=float).reshape(-1)
        if isinstance(energies, np.ndarray) and energies.dtype != object:
            return np.asarray(energies, dtype=float).reshape(-1)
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


def _unpack_per_system_3x3(
    state: Any,
    attr: str,
    n_systems: int,
    *,
    warn_msg: str,
    debug_only: bool = False,
) -> list[np.ndarray] | None:
    """Split a batched TorchSim ``(n_systems, 3, 3)`` tensor attribute per system."""
    tensor = getattr(state, attr, None)
    if tensor is None:
        return None
    arr = _to_numpy(tensor, dtype=float)
    if arr.shape == (n_systems, 3, 3):
        return [arr[i] for i in range(n_systems)]
    if n_systems == 1 and arr.shape == (3, 3):
        return [arr]
    log_fn = logger.debug if debug_only else logger.warning
    log_fn(warn_msg, arr.shape, n_systems)
    return None


def _unpack_per_system_cell_forces(
    state: Any,
    n_systems: int,
) -> list[np.ndarray | None]:
    """Split a batched TorchSim ``(n_systems, 3, 3)`` cell_forces tensor per system."""
    tensors = _unpack_per_system_3x3(
        state,
        "cell_forces",
        n_systems,
        warn_msg=(
            "Unexpected batched cell_forces shape %s (expected (%d, 3, 3)); "
            "skipping cell-force convergence check"
        ),
    )
    return [None] * n_systems if tensors is None else [*tensors]


def _unpack_per_system_stress(
    state: Any,
    n_systems: int,
) -> list[np.ndarray | None] | None:
    """Split a batched TorchSim ``(n_systems, 3, 3)`` stress tensor into Voigt-6 arrays."""
    tensors = _unpack_per_system_3x3(
        state,
        "stress",
        n_systems,
        warn_msg=(
            "Unexpected batched stress shape %s (expected (%d, 3, 3)); "
            "omitting precomputed stress"
        ),
        debug_only=True,
    )
    if tensors is None:
        return None
    out: list[np.ndarray | None] = []
    for i, s_i in enumerate(tensors):
        _, voigt = _stress_3x3_to_voigt(s_i)
        if voigt is None:
            logger.debug(
                "Omitting non-finite precomputed stress tensor for system %d", i
            )
        out.append(voigt)
    return out


def _copy_atoms_info(src_info: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy ``Atoms.info`` entries, falling back to shallow copy per key."""
    try:
        return copy.deepcopy(src_info)
    except (TypeError, copy.Error):
        copied: dict[str, Any] = {}
        for k, v in src_info.items():
            try:
                copied[k] = copy.deepcopy(v)
            except (TypeError, copy.Error):
                copied[k] = v
        return copied


def _max_force_norm(
    forces: np.ndarray | None,
    frozen: Sequence[int] | None = None,
) -> float | None:
    """Return max free-atom force norm, ``0.0`` when all frozen, or ``None`` if absent."""
    if forces is None:
        return None
    arr = np.asarray(forces, dtype=float)
    if not bool(np.all(np.isfinite(arr))):
        return float("nan")
    if frozen is not None and len(frozen) > 0:
        mask = np.ones(len(arr), dtype=bool)
        mask[list(frozen)] = False
        arr = arr[mask]
    return float(np.max(np.linalg.norm(arr, axis=-1))) if len(arr) else 0.0


def _compute_batch_converged(
    energy_arr: np.ndarray,
    forces_list: Sequence[np.ndarray | None],
    *,
    fmax: float,
    frozen_indices_per_system: Sequence[Sequence[int]] | None = None,
    cell_forces_list: Sequence[np.ndarray | None] | None = None,
    check_ionic_forces: bool = True,
    include_cell_forces: bool = False,
) -> tuple[list[bool], list[float | None], list[float | None]]:
    """Evaluate per-system convergence and precompute ionic/cell max force norms."""
    n = len(forces_list)
    frozen_seq: Sequence[Sequence[int] | None] = (
        frozen_indices_per_system
        if frozen_indices_per_system is not None
        else [None] * n
    )
    cf_seq: Sequence[np.ndarray | None] = (
        cell_forces_list if cell_forces_list is not None else [None] * n
    )
    converged: list[bool] = []
    max_ionic_forces: list[float | None] = []
    max_cell_forces: list[float | None] = []
    for e_val, forces_i, frozen_i, cf_i in zip(
        energy_arr, forces_list, frozen_seq, cf_seq, strict=True
    ):
        max_f = (
            _max_force_norm(forces_i, frozen=frozen_i) if check_ionic_forces else None
        )
        max_cf = _max_force_norm(cf_i) if include_cell_forces else None
        ionic_ok = (not check_ionic_forces) or (
            max_f is not None and math.isfinite(max_f) and max_f <= fmax
        )
        cell_ok = (not include_cell_forces) or (
            max_cf is not None and math.isfinite(max_cf) and max_cf <= fmax
        )
        converged.append(math.isfinite(float(e_val)) and ionic_ok and cell_ok)
        max_ionic_forces.append(max_f)
        max_cell_forces.append(max_cf)
    return converged, max_ionic_forces, max_cell_forces


def _finalize_batch_result(
    opt_res: _BatchOptimizeResult,
    *,
    label: str,
    fmax: float,
    steps: int,
    require_forces: bool = False,
    include_cell_forces: bool = False,
    label_prefix: str = "",
    warn_unconverged: bool = True,
) -> list[tuple[Atoms, float, np.ndarray | None] | None]:
    """Filter non-finite entries from *opt_res* and stamp ``atoms.info['converged']``."""
    cf_iter: Sequence[np.ndarray | None] = (
        opt_res.cell_forces_list
        if include_cell_forces and opt_res.cell_forces_list is not None
        else [None] * len(opt_res.atoms_list)
    )
    bad_energy_idxs: list[int] = []
    bad_force_idxs: list[int] = []
    bad_cell_force_idxs: list[int] = []
    bad_geom_idxs: list[int] = []
    filtered: list[tuple[Atoms, float, np.ndarray | None] | None] = []
    n_ok = 0
    n_unconverged = 0
    for i, (atoms, raw_e, forces_i, cf_i, is_conv) in enumerate(
        zip(
            opt_res.atoms_list,
            opt_res.energy_arr,
            opt_res.forces_list,
            cf_iter,
            opt_res.converged,
            strict=True,
        )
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
        if cf_i is not None and not bool(np.all(np.isfinite(cf_i))):
            bad_cell_force_idxs.append(i)
            filtered.append(None)
            continue
        if not (
            bool(np.all(np.isfinite(atoms.get_positions())))
            and bool(np.all(np.isfinite(np.asarray(atoms.get_cell(), dtype=float))))
        ):
            bad_geom_idxs.append(i)
            filtered.append(None)
            continue
        n_ok += 1
        atoms.info["converged"] = bool(is_conv)
        if not is_conv:
            n_unconverged += 1
        filtered.append((atoms, e_val, forces_i))
    prefix = f"{label_prefix} " if label_prefix else ""
    _warn_dropped_systems(f"non-finite {prefix}energy", bad_energy_idxs)
    force_kind = "missing/non-finite" if require_forces else "non-finite"
    _warn_dropped_systems(f"{force_kind} {prefix}forces", bad_force_idxs)
    _warn_dropped_systems(f"non-finite {prefix}cell forces", bad_cell_force_idxs)
    _warn_dropped_systems(f"non-finite {prefix}positions/cell", bad_geom_idxs)
    if warn_unconverged and n_unconverged:
        logger.warning(
            "%s: %d/%d finite systems did not reach fmax=%.4g eV/A within %d steps",
            label,
            n_unconverged,
            n_ok,
            fmax,
            steps,
        )
    return filtered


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
    check_ionic_forces: bool = True,
    include_cell_forces: bool = False,
    init_kwargs: dict[str, Any] | None = None,
    require_constraints: bool = False,
    log_prefix: str = "Autobatcher probe",
) -> _BatchOptimizeResult:
    """Run ``ts.optimize`` across *systems* with unified caching and progressive OOM backoff."""
    if not systems:
        return _BatchOptimizeResult(
            [],
            np.empty(0, dtype=float),
            [],
            _resolve_model_device(ts_model, config),
            converged=[],
            max_ionic_forces=[],
            max_cell_forces=[],
        )
    items = list(systems)
    resolved_opt_name = _validate_ts_optimizer(
        str(optimizer_name or config.ts_optimizer)
    )
    global_frozen, normalized_frozen = _normalize_frozen_indices(
        items, frozen_indices_per_system
    )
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
        raw_static, static_key = _run_batch_static_raw(
            items,
            ts_model,
            validate_pbc=False,
            config=config,
        )
        unpacked = [
            _unpack_static_energy_forces(
                res, require_energy=False, require_finite_energy=False
            )
            for res in raw_static
        ]
        e_arr = np.asarray([e for e, _ in unpacked], dtype=float)
        f_list = [f for _, f in unpacked]
        if static_key is not None and not bool(np.any(np.isfinite(e_arr))):
            _pop_scaler(static_key)
        static_stress_list: list[np.ndarray | None] = []
        static_cf_list: list[np.ndarray | None] = []
        for i, res in enumerate(raw_static):
            st = res.get("stress")
            if st is None:
                static_stress_list.append(None)
                static_cf_list.append(None)
                continue
            s_arr, voigt = _stress_3x3_to_voigt(st)
            if voigt is not None and s_arr is not None:
                static_stress_list.append(voigt)
                if include_cell_forces:
                    vol = abs(
                        float(
                            np.linalg.det(np.asarray(items[i].get_cell(), dtype=float))
                        )
                    )
                    n_atoms = len(items[i])
                    cf_arr = (
                        -(vol / n_atoms) * s_arr if vol > 0.0 and n_atoms > 0 else None
                    )
                    static_cf_list.append(cf_arr)
                else:
                    static_cf_list.append(None)
            else:
                logger.debug("Omitting invalid static stress tensor for system %d", i)
                static_stress_list.append(None)
                # Preserve non-finite 3x3 stress in cell_forces_list so
                # _finalize_batch_result drops the corrupt system when cell
                # forces are active (matching max_steps > 0).
                static_cf_list.append(s_arr if include_cell_forces else None)
        cell_forces_0 = static_cf_list if include_cell_forces else None
        stress_0 = (
            static_stress_list
            if any(s is not None for s in static_stress_list)
            else None
        )
        converged_list, max_ionic_list, max_cell_list = _compute_batch_converged(
            e_arr,
            f_list,
            fmax=fmax,
            frozen_indices_per_system=normalized_frozen,
            cell_forces_list=cell_forces_0,
            check_ionic_forces=check_ionic_forces,
            include_cell_forces=include_cell_forces,
        )
        return _BatchOptimizeResult(
            [a.copy() for a in items],
            e_arr,
            f_list,
            model_device,
            converged=converged_list,
            cell_forces_list=cell_forces_0,
            stress_list=stress_0,
            max_ionic_forces=max_ionic_list,
            max_cell_forces=max_cell_list,
        )

    optimizer = _resolve_ts_optimizer(resolved_opt_name)
    conv = _make_convergence_fn(ts, fmax=fmax, include_cell_forces=include_cell_forces)

    effective_swaps = max(1, min(int(config.steps_between_swaps), int(max_steps)))
    make_inflight, key, seeded_scaler, max_n_atoms = _prepare_autobatcher(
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
            frozen_indices_per_system=normalized_frozen,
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
        make_batcher=make_inflight,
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
            dst.info.update(_copy_atoms_info(src.info))
    energy_arr = _batch_energies_to_numpy(getattr(final_state, "energy", None))
    if energy_arr is None or len(energy_arr) != len(atoms_list):
        got_e = 0 if energy_arr is None else len(energy_arr)
        raise OptimizationError(
            "TorchSim optimize returned mismatched lengths for atoms/energies: "
            f"{len(atoms_list)} vs {got_e}."
        )
    if key is not None and not bool(np.any(np.isfinite(energy_arr))):
        _pop_scaler(key)
    forces_list = _unpack_per_system_forces(final_state, [len(a) for a in atoms_list])
    cell_forces_list = (
        _unpack_per_system_cell_forces(final_state, len(atoms_list))
        if include_cell_forces
        else None
    )
    stress_list = _unpack_per_system_stress(final_state, len(atoms_list))
    converged_list, max_ionic_list, max_cell_list = _compute_batch_converged(
        energy_arr,
        forces_list,
        fmax=fmax,
        frozen_indices_per_system=normalized_frozen,
        cell_forces_list=cell_forces_list,
        check_ionic_forces=check_ionic_forces,
        include_cell_forces=include_cell_forces,
    )
    return _BatchOptimizeResult(
        atoms_list,
        energy_arr,
        forces_list,
        model_device,
        converged=converged_list,
        cell_forces_list=cell_forces_list,
        stress_list=stress_list,
        max_ionic_forces=max_ionic_list,
        max_cell_forces=max_cell_list,
    )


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
    opt_res = _run_batched_optimize(
        conformers,
        ts_model=ts_model,
        config=config,
        fmax=fmax,
        max_steps=steps,
        context="optimize_isolated_molecules_batched",
        log_prefix="Isolated autobatcher probe",
    )
    filtered = _finalize_batch_result(
        opt_res,
        label="Isolated optimisation",
        fmax=fmax,
        steps=steps,
        label_prefix="isolated",
    )
    results: list[tuple[Atoms, float] | None] = [
        None if item is None else (item[0], item[1]) for item in filtered
    ]
    n_ok = sum(item is not None for item in results)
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

    opt_res = _run_batched_optimize(
        combined_atoms_list,
        ts_model=ts_model,
        config=config,
        fmax=config.fmax,
        max_steps=config.relaxation_steps,
        context="optimize_adsorbate_slab_batched",
        frozen_indices_per_system=[tuple(frozen_indices)] * len(combined_atoms_list),
        require_constraints=True,
    )

    filtered = _finalize_batch_result(
        opt_res,
        label="Autobatcher optimisation",
        fmax=config.fmax,
        steps=config.relaxation_steps,
        require_forces=True,
    )
    stress_buf = opt_res.stress_list
    out: list[Atoms | None] = []
    for i, item in enumerate(filtered):
        if item is None:
            out.append(None)
            continue
        atoms, e_val, forces_i = item
        atoms.set_constraint(
            FixAtoms(indices=list(frozen_indices)) if frozen_indices else None
        )
        atoms.calc = TorchSimCalculator.from_precomputed(
            ts_model,
            atoms,
            energy=e_val,
            forces=forces_i,
            stress=stress_buf[i] if stress_buf is not None else None,
            model_name=config.model_name,
            device=opt_res.model_device,
            task_name=config.task_name,
            dispersion=config.dispersion,
        )
        out.append(atoms)

    n_ok = sum(a is not None for a in out)
    logger.info(
        "Autobatcher optimisation succeeded: %d/%d systems",
        n_ok,
        len(opt_res.atoms_list),
    )
    return out


def _warn_unconverged_relaxed_structures(
    filtered: Sequence[tuple[Atoms, float, np.ndarray | None] | None],
    *,
    converged: Sequence[bool],
    max_ionic_forces: Sequence[float | None],
    max_cell_forces: Sequence[float | None],
    check_ionic_forces: bool,
    include_cell_forces: bool,
    fmax: float,
    steps: int,
    context: str,
) -> None:
    """Log one per-structure warning naming every unconverged ionic/cell force term."""
    for res, is_conv, max_f, max_cf in zip(
        filtered, converged, max_ionic_forces, max_cell_forces, strict=True
    ):
        if res is None or is_conv:
            continue
        exceeded_terms: list[str] = []
        unverified_terms: list[str] = []
        if check_ionic_forces:
            if max_f is None:
                unverified_terms.append("ionic forces unavailable")
            elif not math.isfinite(max_f) or max_f > fmax:
                exceeded_terms.append(f"max force {max_f:.4f}")
        if include_cell_forces:
            if max_cf is None:
                unverified_terms.append("cell forces unavailable")
            elif not math.isfinite(max_cf) or max_cf > fmax:
                exceeded_terms.append(f"max cell force {max_cf:.4f}")
        parts: list[str] = []
        if exceeded_terms:
            parts.append(f"{', '.join(exceeded_terms)} > fmax {fmax:.4f} eV/A")
        if unverified_terms:
            parts.append(", ".join(unverified_terms))
        if not exceeded_terms:
            parts.append(f"fmax {fmax:.4f} eV/A")
        logger.warning(
            "%s TorchSim relaxation did not converge within %d steps (%s)",
            context,
            steps,
            "; ".join(parts),
        )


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
) -> list[tuple[Atoms, float, np.ndarray | None, np.ndarray | None] | None]:
    """Batch-relax substrate or adatom variants via native ``ts.optimize()``.

    Returns 4-tuples ``(atoms, energy, forces, stress)`` per structure (with
    Voigt-6 ``stress`` when precomputed, else ``None``). Supports
    ``ionic_only``, ``cell_only``, and ``full`` (unmasked 3D
    ``CellFilter.unit``). Individual structures whose energy, forces, or cell
    forces become non-finite return ``None`` at their slot so multi-variant
    callers can skip failed variants while single-structure callers raise
    :class:`OptimizationError`.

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
    _validate_ts_optimizer(str(optimizer_name))
    if ts_model is None:
        raise ValueError("ts_model must not be None")
    check_ionic = mode != "cell_only"
    include_cell = mode in ("cell_only", "full")
    init_kwargs: dict[str, Any] | None = None
    if include_cell:
        if (cs := getattr(ts_model, "compute_stress", None)) is not None and not bool(
            cs
        ):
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
        ts = _deps.ts
        if ts is None:
            raise _deps.missing_torch_sim(context)
        init_kwargs = {"cell_filter": ts.CellFilter.unit}
    if mode == "cell_only":
        if frozen_indices_per_system is not None:
            logger.warning(
                "%s: mode='cell_only' freezes all atoms; ignoring explicit "
                "frozen_indices_per_system",
                context,
            )
        frozen_indices_per_system = [list(range(len(a))) for a in items]

    try:
        opt_res = _run_batched_optimize(
            items,
            ts_model=ts_model,
            config=config,
            fmax=fmax,
            max_steps=steps,
            context=context,
            optimizer_name=optimizer_name,
            frozen_indices_per_system=frozen_indices_per_system,
            check_ionic_forces=check_ionic,
            include_cell_forces=include_cell,
            init_kwargs=init_kwargs,
            log_prefix=f"{context} autobatcher probe",
        )
    except (OptimizationError, DependencyMissingError):
        raise
    except RuntimeError as exc:
        raise OptimizationError(
            f"{context} relaxation failed in mode={mode!r}: {exc}"
        ) from exc

    filtered = _finalize_batch_result(
        opt_res,
        label=f"{context} TorchSim relaxation",
        fmax=fmax,
        steps=steps,
        include_cell_forces=include_cell,
        label_prefix=context,
        warn_unconverged=False,
    )
    _warn_unconverged_relaxed_structures(
        filtered,
        converged=opt_res.converged,
        max_ionic_forces=opt_res.max_ionic_forces,
        max_cell_forces=opt_res.max_cell_forces,
        check_ionic_forces=check_ionic,
        include_cell_forces=include_cell,
        fmax=fmax,
        steps=steps,
        context=context,
    )
    stress_buf = opt_res.stress_list
    return [
        None
        if item is None
        else (
            item[0],
            item[1],
            item[2],
            stress_buf[i] if stress_buf is not None else None,
        )
        for i, item in enumerate(filtered)
    ]
