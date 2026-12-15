"""Batched TorchSim 0.7+ relaxations, single-point batching, and scaler caching."""

import contextlib
import gc
import logging
import math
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
    DEFAULT_DEVICE,
    DEFAULT_DISPERSION,
    DEFAULT_FMAX,
    DEFAULT_MODEL_NAME,
    DEFAULT_REFERENCE_OPTIMIZATION_STEPS,
    DEFAULT_SLAB_RELAXATION_STEPS,
    DEFAULT_TASK_NAME,
)
from ..config import SLAB_RELAXATION_MODE, AdsorptionConfig
from ..exceptions import DependencyMissingError, OptimizationError
from ..surface_prep.freeze import frozen_indices_from_constraints
from . import _deps
from ._model import (
    TorchSimCalculator,
    _atoms_to_sim_state,
    _device_is_cuda,
    _device_key,
    _resolve_device,
    _resolve_model_device,
    _unpack_static_energy_forces,
    _validate_model_pbc,
    setup_torchsim_model,
)

logger = logging.getLogger(__name__)

# Dynamic policy for TorchSim ``max_atoms_to_try`` memory probing.
_DYNAMIC_AUTOBATCHER_CAP_MULTIPLIER = 2.0
_DYNAMIC_AUTOBATCHER_CAP_MIN = 5_000
_DYNAMIC_AUTOBATCHER_CAP_MAX = 200_000
_DYNAMIC_AUTOBATCHER_CAP_BUCKET = 5_000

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
_MODEL_FINALIZERS: dict[int, weakref.finalize] = {}


def _valid_positive_scaler(value: Any) -> float | None:
    """Return ``float(value)`` when *value* is a positive finite non-bool number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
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
        stale = [k for k in _SCALER_CACHE if k.model_id == model_id]
        for k in stale:
            del _SCALER_CACHE[k]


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


def _record_scaler(
    key: _ScalerKey | None,
    value: Any,
    *,
    ts_model: Any = None,
) -> None:
    scaler = _valid_positive_scaler(value)
    if key is None or scaler is None:
        return
    _register_model_finalizer(ts_model)
    with _CACHE_LOCK:
        if key in _SCALER_CACHE:
            del _SCALER_CACHE[key]
        else:
            while len(_SCALER_CACHE) >= _MAX_CACHE_ENTRIES:
                _SCALER_CACHE.pop(next(iter(_SCALER_CACHE)))
        _SCALER_CACHE[key] = scaler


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


def _maybe_clear_cuda_cache(ts_model: Any) -> None:
    """Empty the CUDA allocator when *ts_model* targets a CUDA device."""
    torch = _deps.torch
    if torch is None or not torch.cuda.is_available():
        return
    if _device_is_cuda(getattr(ts_model, "device", None)):
        torch.cuda.empty_cache()


def clear_autobatcher_cache(
    *,
    clear_capacity: bool = False,
    drain_cuda: bool = False,
) -> None:
    """Clear cached TorchSim memory scalers and optionally drain CUDA memory.

    Call with ``clear_capacity=True`` at stage or model boundaries (for example,
    after isolated gas-phase conformer relaxations before dense periodic slab
    relaxations) so memory scalers are re-probed on the new regime and CUDA
    allocator blocks are released.

    Parameters
    ----------
    clear_capacity
        Trigger a full stage-boundary clear including CUDA allocator draining.
    drain_cuda
        Synchronize and empty the CUDA caching allocator after clearing.
    """
    with _CACHE_LOCK:
        _SCALER_CACHE.clear()
    logger.debug(
        "Cleared memory-scaler cache (clear_capacity=%s, drain_cuda=%s)",
        clear_capacity,
        drain_cuda,
    )
    if drain_cuda or clear_capacity:
        _drain_cuda()


def _resolve_ts_optimizer(name: str) -> Any:
    """Map optimizer name (``'fire'``, ``'lbfgs'``, ``'bfgs'``) to ``ts.Optimizer``."""
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("_resolve_ts_optimizer")
    mapping = {
        "fire": ts.Optimizer.fire,
        "lbfgs": ts.Optimizer.lbfgs,
        "bfgs": ts.Optimizer.bfgs,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown ts_optimizer {name!r}; expected one of {sorted(mapping)}"
        ) from exc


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
    return (
        _is_cuda_oom_error(exc)
        if isinstance(exc, RuntimeError)
        else _is_batcher_capacity_error(exc)
    )


def _progressive_retry_scalers(
    batcher: Any, seeded_scaler: float | None, max_n_atoms: int
) -> list[float]:
    failed = (
        _valid_positive_scaler(getattr(batcher, "max_memory_scaler", None))
        or seeded_scaler
    )
    floor = float(max(1, max_n_atoms))
    halved = (
        max(floor, 0.5 * failed) if failed is not None and failed > floor else floor
    )
    return [halved, floor] if halved > floor else [floor]


def _is_capacity_probe_error(exc: BaseException) -> bool:
    """Return True when *exc* is a memory/capacity failure during batch-size probing."""
    if isinstance(exc, (MemoryError, OSError)):
        return True
    if _is_cuda_oom_error(exc) or _is_batcher_capacity_error(exc):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "oom" in msg.split() or "memory" in msg or "alloc" in msg
    return False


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
    estimated = _DYNAMIC_AUTOBATCHER_CAP_MULTIPLIER * max_n_atoms * n_systems
    bucketed = int(
        math.ceil(estimated / _DYNAMIC_AUTOBATCHER_CAP_BUCKET)
        * _DYNAMIC_AUTOBATCHER_CAP_BUCKET
    )
    cap = max(_DYNAMIC_AUTOBATCHER_CAP_MIN, min(_DYNAMIC_AUTOBATCHER_CAP_MAX, bucketed))
    return cap, "dynamic"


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


def setup_single_model(  # pragma: no cover - requires MLIP stack / GPU
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    task_name: str = DEFAULT_TASK_NAME,
    *,
    dispersion: str = DEFAULT_DISPERSION,
    compute_stress: bool = False,
):
    """Create a single FairChemModel shared by :class:`TorchSimCalculator` and TorchSim.

    Parameters
    ----------
    model_name
        FairChem model name.
    device
        Device string (e.g. ``"cuda"`` or ``"cpu"``).
    task_name
        UMA/FairChem task head used for energy/force evaluation.
    dispersion
        ``"none"`` (default) or ``"d3"`` for the PBE / r²SCAN presets.
    compute_stress
        Whether to enable stress tensor computation on the model.
    """
    ts_model = setup_torchsim_model(
        model_name,
        device,
        task_name=task_name,
        dispersion=dispersion,
        compute_stress=compute_stress,
    )
    resolved_device = _resolve_device(device)
    assert resolved_device is not None
    calculator = TorchSimCalculator(
        ts_model,
        model_name=model_name,
        device=resolved_device,
        task_name=task_name,
        dispersion=dispersion,
        compute_stress=compute_stress,
    )
    return calculator, ts_model


def _build_constrained_sim_state(
    systems: Sequence[Atoms],
    *,
    ts_model: Any,
    device: Any,
    frozen_indices_per_system: Sequence[Sequence[int]] | None = None,
) -> Any:
    """Convert *systems* into one batched ``SimState`` with merged ``FixAtoms``."""
    items = list(systems)
    arg: Atoms | list[Atoms] = items[0] if len(items) == 1 else items
    state = _atoms_to_sim_state(
        arg,
        device=device,
        dtype=getattr(ts_model, "dtype", None),
    )
    if not frozen_indices_per_system or not hasattr(state, "positions"):
        return state
    offset = 0
    global_frozen: list[int] = []
    for atoms_i, frozen_i in zip(items, frozen_indices_per_system, strict=True):
        global_frozen.extend(offset + int(idx) for idx in frozen_i)
        offset += len(atoms_i)
    if not global_frozen:
        state.constraints = []
        return state
    torch = _deps.torch
    if torch is not None and _deps.ts_constraints is not None:
        idx_t = torch.tensor(
            global_frozen, dtype=torch.long, device=state.positions.device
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

        known_scaler = configured_scaler or _get_cached_scaler(key)
        if known_scaler is not None:
            scaler = known_scaler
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
                probed = _deps.determine_max_batch_size(
                    state,
                    ts_model,
                    max_atoms=resolved_max_atoms_to_try,
                )
            except _deps._CAPACITY_PROBE_ERRORS as probe_exc:
                if not _is_capacity_probe_error(probe_exc):
                    raise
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
    except _deps._CAPACITY_PROBE_ERRORS as exc:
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

    retry_targets = _progressive_retry_scalers(
        initial_batcher, seeded_scaler, max_n_atoms
    )
    _pop_scaler(key)
    for idx, attempt_scaler in enumerate(retry_targets):
        _drain_cuda()
        logger.warning(
            "GPU capacity failure during %s (%s: %s); retrying with scaler=%.3g",
            context,
            type(last_exc).__name__,
            str(last_exc)[:500],
            attempt_scaler,
        )
        retry_ab = make_retry_batcher(attempt_scaler)
        if retry_ab is None:
            raise OptimizationError(
                "Could not create autobatcher after OOM"
            ) from last_exc
        try:
            out = invoke_fn(retry_ab)
            if record_cache:
                _record_scaler(
                    key,
                    getattr(retry_ab, "max_memory_scaler", None) or attempt_scaler,
                    ts_model=ts_model,
                )
            return out
        except (RuntimeError, ValueError) as exc2:
            if not _is_autobatcher_oom_or_capacity(exc2) or idx + 1 >= len(
                retry_targets
            ):
                raise
            last_exc = exc2.with_traceback(None)
    raise AssertionError("retry_targets must be non-empty")


def batch_static(
    atoms_list: list[Atoms],
    ts_model: Any,
    *,
    validate_pbc: bool = True,
    require_energy: bool = True,
    require_finite_energy: bool = True,
    max_memory_padding: float = AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT,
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
        Safety factor applied to ``BinningAutoBatcher`` GPU memory scaling.
    """
    ts = _deps.ts
    if ts is None:
        raise _deps.missing_torch_sim("batch_static")
    if not atoms_list:
        return []
    if validate_pbc:
        _validate_systems_pbc(atoms_list, "batch_static system")

    model_dev = getattr(ts_model, "device", None)
    dtype = getattr(ts_model, "dtype", None)
    periodic_3d = any(bool(np.any(a.get_pbc())) for a in atoms_list)
    max_n_atoms = max(len(a) for a in atoms_list)

    binning_ab: Any = None
    key: _ScalerKey | None = None
    seeded_scaler: float | None = None
    if (
        len(atoms_list) > 1
        and _device_is_cuda(model_dev)
        and _deps.BinningAutoBatcher is not None
    ):
        key = _scaler_key(
            ts_model,
            device=model_dev,
            padding=float(max_memory_padding),
            mode="static",
            periodic_3d=periodic_3d,
            optimizer_name="none",
        )
        seeded_scaler = _get_cached_scaler(key)
        binning_ab = _deps.BinningAutoBatcher(
            ts_model,
            memory_scales_with="n_atoms",
            max_memory_padding=float(max_memory_padding),
            max_memory_scaler=seeded_scaler,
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
        make_retry_batcher=lambda retry_scaler: _deps.BinningAutoBatcher(
            ts_model,
            memory_scales_with="n_atoms",
            max_memory_padding=float(max_memory_padding),
            max_memory_scaler=retry_scaler,
        ),
        key=key,
        seeded_scaler=seeded_scaler,
        max_n_atoms=max_n_atoms,
        ts_model=ts_model,
        record_cache=True,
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
    sys_max_force = getattr(ts, "system_wise_max_force", None)
    if torch is None or not callable(sys_max_force):
        return force_conv

    def _conv(state: Any, last_energy: Any = None) -> Any:
        converged = force_conv(state, last_energy)
        energy = getattr(state, "energy", None)
        forces = getattr(state, "forces", None)
        if energy is None or forces is None or not hasattr(energy, "device"):
            return converged
        finite = torch.isfinite(energy) & torch.isfinite(sys_max_force(state))
        return converged | ~finite

    return _conv


def _batch_energies_to_numpy(energies: Any) -> np.ndarray | None:
    """Convert batched or per-system energies to a 1-D float64 NumPy array."""
    if energies is None:
        return None
    detach = getattr(energies, "detach", None)
    if callable(detach):
        try:
            return np.asarray(energies.detach().cpu().numpy(), dtype=float).reshape(-1)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            pass
    try:
        out: list[float] = []
        for e in energies:
            if e is None:
                out.append(float("nan"))
            elif callable(getattr(e, "detach", None)):
                out.append(float(e.detach().cpu().numpy().squeeze()))
            else:
                out.append(float(np.asarray(e).squeeze()))
        return np.asarray(out, dtype=float)
    except (TypeError, ValueError, AttributeError, RuntimeError):
        return None


def _unpack_per_system_forces(
    state: Any,
    atom_counts: list[int],
) -> list[np.ndarray | None]:
    """Split a batched TorchSim ``(n_atoms_total, 3)`` force tensor per system."""
    n_systems = len(atom_counts)
    forces = getattr(state, "forces", None)
    if forces is None:
        return [None] * n_systems
    detach = getattr(forces, "detach", None)
    forces_np = (
        np.asarray(forces.detach().cpu().numpy(), dtype=float)
        if callable(detach)
        else np.asarray(forces, dtype=float)
    )
    expected_atoms = int(sum(atom_counts))
    if forces_np.shape != (expected_atoms, 3):
        return [None] * n_systems

    system_idx = getattr(state, "system_idx", None)
    if system_idx is None:
        if n_systems > 1:
            raise OptimizationError(
                "Batched forces cannot be split per system: multi-system batch "
                f"({n_systems}) has no system_idx."
            )
        return [forces_np]

    idx_np = (
        np.asarray(system_idx.detach().cpu().numpy()).reshape(-1)
        if callable(getattr(system_idx, "detach", None))
        else np.asarray(system_idx).reshape(-1)
    )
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


def _make_inflight_autobatcher(
    ts_model: Any,
    *,
    device: str,
    padding: float,
    max_atoms_to_try: int,
    max_memory_scaler: float | None,
) -> Any:
    kwargs: dict[str, Any] = {
        "memory_scales_with": "n_atoms",
        "max_memory_padding": padding,
        "max_atoms_to_try": max_atoms_to_try,
    }
    if max_memory_scaler is not None:
        kwargs["max_memory_scaler"] = max_memory_scaler
    try:
        return _deps.InFlightAutoBatcher(ts_model, **kwargs)
    except DependencyMissingError:
        raise
    except RuntimeError as exc:
        if _device_is_cuda(device):
            raise OptimizationError(
                f"Failed to create InFlightAutoBatcher on CUDA device {device!r}: {exc}"
            ) from exc
        logger.warning("Failed to create InFlightAutoBatcher: %s", exc)
        return None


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
    """Run ``ts.optimize`` across *systems* with unified caching and 1-retry OOM recovery."""
    ts = _deps.ts
    has_frozen = bool(
        frozen_indices_per_system and any(len(f) > 0 for f in frozen_indices_per_system)
    )
    if ts is None or (
        (require_constraints or has_frozen) and _deps.ts_constraints is None
    ):
        raise _deps.missing_torch_sim(context)
    if ts_model is None:
        raise ValueError("ts_model must not be None")

    model_device = _resolve_model_device(ts_model, config)
    if max_steps <= 0:
        static_res = batch_static(
            list(systems),
            ts_model,
            validate_pbc=False,
            require_energy=False,
            require_finite_energy=False,
            max_memory_padding=config.autobatcher_max_memory_padding,
        )
        return (
            [a.copy() for a in systems],
            np.asarray([e for e, _ in static_res], dtype=float),
            [f for _, f in static_res],
            model_device,
        )

    resolved_opt_name = str(optimizer_name or config.ts_optimizer)
    optimizer = _resolve_ts_optimizer(resolved_opt_name)
    conv = _make_convergence_fn(ts, fmax=fmax, include_cell_forces=include_cell_forces)

    items = list(systems)
    periodic_3d = any(bool(np.any(a.get_pbc())) for a in items)
    max_n_atoms = max(len(a) for a in items)
    effective_swaps = max(1, min(int(config.steps_between_swaps), int(max_steps)))
    use_autobatcher = _device_is_cuda(model_device) and len(items) > 1

    ab: Any = None
    key: _ScalerKey | None = None
    seeded_scaler: float | None = None
    padding = float(config.autobatcher_max_memory_padding)
    max_atoms_to_try = _DYNAMIC_AUTOBATCHER_CAP_MAX
    if use_autobatcher:
        if _deps.InFlightAutoBatcher is None:
            raise _deps.missing_torch_sim(context)
        max_atoms_to_try, cap_source = _resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=max_n_atoms,
            n_systems=len(items),
            config=config,
        )
        with log_prefix_context(log_prefix):
            logger.info(
                "cap=%d (source=%s, max_n_atoms=%d, n_systems=%d)",
                max_atoms_to_try,
                cap_source,
                max_n_atoms,
                len(items),
            )
        key = _scaler_key(
            ts_model,
            device=model_device,
            padding=padding,
            mode="optimize",
            periodic_3d=periodic_3d,
            include_cell_forces=bool(include_cell_forces),
            optimizer_name=resolved_opt_name,
        )
        seeded_scaler = _valid_positive_scaler(
            config.autobatcher_max_memory_scaler
        ) or _get_cached_scaler(key)
        ab = _make_inflight_autobatcher(
            ts_model,
            device=model_device,
            padding=padding,
            max_atoms_to_try=max_atoms_to_try,
            max_memory_scaler=seeded_scaler,
        )

    def _invoke(batcher: Any) -> Any:
        sim_state = _build_constrained_sim_state(
            items,
            ts_model=ts_model,
            device=model_device,
            frozen_indices_per_system=frozen_indices_per_system,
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
        make_retry_batcher=lambda attempt_scaler: _make_inflight_autobatcher(
            ts_model,
            device=model_device,
            padding=padding,
            max_atoms_to_try=max_atoms_to_try,
            max_memory_scaler=attempt_scaler,
        ),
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
    bad_energy_idxs: list[int] = []
    bad_force_idxs: list[int] = []
    results: list[tuple[Atoms, float] | None] = []
    for i, atoms in enumerate(atoms_list):
        e_val = float(energy_arr[i])
        if not np.isfinite(e_val):
            bad_energy_idxs.append(i)
            results.append(None)
            continue
        forces_i = forces_list[i]
        if forces_i is not None and not bool(np.all(np.isfinite(forces_i))):
            bad_force_idxs.append(i)
            results.append(None)
            continue
        results.append((atoms, e_val))

    _warn_dropped_systems("non-finite isolated energy", bad_energy_idxs)
    _warn_dropped_systems("non-finite isolated forces", bad_force_idxs)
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

    out: list[Atoms | None] = []
    bad_energy_idxs: list[int] = []
    bad_force_idxs: list[int] = []
    for i, atoms in enumerate(atoms_list):
        e_val = float(energy_arr[i])
        if not np.isfinite(e_val):
            bad_energy_idxs.append(i)
            out.append(None)
            continue
        forces_i = forces_list[i]
        if forces_i is None or not bool(np.all(np.isfinite(forces_i))):
            bad_force_idxs.append(i)
            out.append(None)
            continue
        if frozen_indices:
            atoms.set_constraint(FixAtoms(indices=list(frozen_indices)))
        atoms.calc = TorchSimCalculator.from_precomputed(
            ts_model,
            atoms,
            energy=e_val,
            forces=forces_i,
            model_name=config.model_name,
            device=model_device,
            task_name=config.task_name,
            dispersion=config.dispersion,
        )
        out.append(atoms)

    _warn_dropped_systems("non-finite energy", bad_energy_idxs)
    _warn_dropped_systems("missing/non-finite forces", bad_force_idxs)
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
    items = list(structures)
    if not items:
        return []
    _validate_systems_pbc(items, context)

    include_cell = mode in ("cell_only", "full")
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

    results: list[tuple[Atoms, float, np.ndarray | None] | None] = []
    for i, atoms in enumerate(atoms_list):
        e_val = float(energy_arr[i])
        forces_i = forces_list[i]
        if not np.isfinite(e_val) or (
            forces_i is not None and not bool(np.all(np.isfinite(forces_i)))
        ):
            results.append(None)
            continue
        results.append((atoms, e_val, forces_i))
    return results
