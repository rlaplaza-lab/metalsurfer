"""TorchSim model setup, device/PBC helpers, and ``TorchSimCalculator``."""

import contextlib
import logging
import os
import pickle
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)
from ase.stress import full_3x3_to_voigt_6_stress

from .._csv_coerce import _parse_float_nonmissing
from .._logging import torchsim_output_capture
from .._numeric_defaults import (
    DEFAULT_DEVICE,
    DEFAULT_DISPERSION,
    DEFAULT_MODEL_NAME,
    DEFAULT_TASK_NAME,
)
from .._utils import cell_has_volume
from ..config import (
    AdsorptionConfig,
    D3BJParameters,
    require_d3_preset,
    validate_uma_setup,
)
from ..exceptions import DependencyMissingError, OptimizationError
from . import _deps

logger = logging.getLogger(__name__)

# Per-system ``Atoms.info`` keys forwarded to TorchSim (FairChem reads both).
_SYSTEM_EXTRA_KEYS: tuple[str, ...] = ("charge", "spin")


def _validate_model_pbc(atoms: Atoms, *, context: str) -> None:
    """Reject mixed-PBC systems before passing them to UMA/FairChem."""
    pbc = np.array(atoms.get_pbc(), dtype=bool)
    if pbc.shape != (3,):
        raise ValueError(
            f"{context}: invalid PBC shape {pbc.shape}; expected 3 components."
        )
    if bool(pbc.all()) or bool((~pbc).all()):
        return
    raise ValueError(
        f"{context}: mixed PBC {pbc.tolist()} is not supported by the UMA model. "
        "Use either [True, True, True] with sufficient vacuum or [False, False, False]."
    )


def _device_is_cuda(device: Any) -> bool:
    """Return True when *device* names a CUDA target (str or torch.device)."""
    if isinstance(device, str):
        return device.lower().startswith("cuda")
    type_attr = getattr(device, "type", None)
    return isinstance(type_attr, str) and type_attr.lower() == "cuda"


def _device_key(device: Any) -> str:
    """Return a stable string key for cache entries (``None`` -> ``'unknown'``).

    Canonicalizes bare ``"cuda"`` to ``"cuda:<current_device>"`` (defaulting to
    ``"cuda:0"`` when CUDA is unavailable) and strips leading zeros on indexed
    CUDA strings (e.g. ``"cuda:007"`` -> ``"cuda:7"``) so equivalent device
    specs match consistently across calculator reuse checks and autobatcher
    caches.
    """
    if device is None:
        return "unknown"
    raw = str(device).strip().lower()
    if raw == "cuda":
        torch = _deps.torch
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    return f"cuda:{int(torch.cuda.current_device())}"
            except (RuntimeError, AttributeError):
                pass
        return "cuda:0"
    if raw.startswith("cuda:"):
        suffix = raw[5:]
        if suffix.isascii() and suffix.isdigit():
            return f"cuda:{int(suffix)}"
    return raw


def _resolve_device(device: str | None) -> str | None:
    """Resolve device string, falling back to CPU when CUDA is unavailable."""
    if device is None or not _device_is_cuda(device):
        return device
    torch = _deps.torch
    if torch is None:
        return "cpu"
    try:
        if not torch.cuda.is_available():
            logger.warning(
                "CUDA requested (%s) but not available; falling back to CPU", device
            )
            return "cpu"
    except (RuntimeError, AttributeError) as exc:
        logger.warning("CUDA probe failed (%s); falling back to CPU", exc)
        return "cpu"
    return device


def _resolve_model_device(
    ts_model: Any,
    config: AdsorptionConfig | None = None,
    *,
    fallback_device: str | None = None,
) -> str:
    """Resolve the device used for TorchSim state and autobatcher decisions."""
    model_device = getattr(ts_model, "device", None)
    if model_device is None:
        requested = config.device if config is not None else fallback_device
        model_device = _resolve_device(requested)
    if model_device is None:
        model_device = "cpu"
    return str(model_device)


def _parse_system_extra_scalar(raw: Any, key: str, idx: int) -> float:
    """Validate and normalize one ``Atoms.info[key]`` scalar extra."""
    if raw is None:
        return 0.0
    if isinstance(raw, np.ndarray):
        if raw.ndim != 0 or raw.dtype == bool:
            raise ValueError(
                f"Invalid {key!r} value {raw!r} on system {idx}: "
                "expected a finite numeric scalar"
            )
        raw = raw.item()
    try:
        return _parse_float_nonmissing(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {key!r} value {raw!r} on system {idx}: {exc}"
        ) from None


def _extract_system_extra_values(
    atoms_list: Sequence[Atoms],
    key: str,
) -> list[float]:
    """Validate and normalize a per-system ``Atoms.info`` scalar extra.

    Rejects booleans, non-scalar arrays, non-numeric or empty strings, and
    non-finite floats; maps ``None`` (or absent keys) to ``0.0``.
    """
    return [
        _parse_system_extra_scalar(at.info.get(key), key, idx)
        for idx, at in enumerate(atoms_list)
    ]


def _atoms_to_sim_state(
    atoms_or_list: Atoms | list[Atoms],
    *,
    device: Any,
    dtype: Any,
) -> Any:
    """Convert ASE Atoms to a TorchSim SimState carrying per-system charge/spin.

    ``ts.io.atoms_to_state`` only reads an extra when *every* system sets it in
    ``Atoms.info``; FairChem reads ``charge``/``spin`` unconditionally. Missing
    values therefore default to ``0`` per system so mixed and bare batches work.
    """
    ts = _deps.ts
    atoms_to_state_fn = getattr(getattr(ts, "io", None), "atoms_to_state", None)
    if not callable(atoms_to_state_fn):
        return atoms_or_list
    atoms_list = (
        [atoms_or_list] if isinstance(atoms_or_list, Atoms) else list(atoms_or_list)
    )
    validated_extras = {
        key: _extract_system_extra_values(atoms_list, key) for key in _SYSTEM_EXTRA_KEYS
    }
    extras_map = {
        key: key
        for key in _SYSTEM_EXTRA_KEYS
        if atoms_list
        and all(
            (val := at.info.get(key)) is not None
            and not isinstance(val, (bool, np.bool_))
            and (
                isinstance(val, (int, float, np.integer, np.floating))
                or (isinstance(val, np.ndarray) and val.dtype.kind in ("i", "u", "f"))
            )
            for at in atoms_list
        )
    }
    state = atoms_to_state_fn(
        atoms_or_list,
        device=device,
        dtype=dtype,
        system_extras_map=extras_map,
    )
    sys_extras = getattr(state, "_system_extras", None)
    torch = _deps.torch
    if isinstance(sys_extras, dict) and torch is not None:
        positions = state.positions
        for key in _SYSTEM_EXTRA_KEYS:
            if key not in sys_extras:
                sys_extras[key] = torch.tensor(
                    validated_extras[key],
                    dtype=positions.dtype,
                    device=positions.device,
                )
    return state


def _to_numpy(value: Any, *, dtype: Any = None) -> np.ndarray:
    """Convert a Torch tensor or array-like to a NumPy array (detaching to CPU)."""
    detach = getattr(value, "detach", None)
    raw = value.detach().cpu().numpy() if callable(detach) else value
    return np.asarray(raw) if dtype is None else np.asarray(raw, dtype=dtype)


def _unpack_static_energy_forces(
    res: Mapping[str, Any],
    *,
    require_energy: bool = True,
    require_finite_energy: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Unpack ``potential_energy`` and ``forces`` from one ``ts.static`` result dict."""
    energy_t = res.get("potential_energy")
    forces_t = res.get("forces")
    if energy_t is None:
        if require_energy:
            raise OptimizationError(
                "ML model returned no energy (out['potential_energy'] is None). "
                "Check GPU memory and model output."
            )
        energy = float("nan")
    else:
        energy_arr = _to_numpy(energy_t, dtype=float)
        if energy_arr.size != 1:
            raise OptimizationError(
                f"ML model returned non-scalar energy with shape {energy_arr.shape}; "
                "expected a single scalar value."
            )
        energy = float(energy_arr.reshape(()))
        if require_finite_energy and not np.isfinite(energy):
            raise OptimizationError(
                f"ML model returned non-finite energy: {energy}. "
                "Check GPU stability and model output."
            )
    forces = _to_numpy(forces_t, dtype=float) if forces_t is not None else None
    return energy, forces


@contextlib.contextmanager
def _e3nn_safe_globals() -> Iterator[None]:
    """Allowlist ``slice`` for ``e3nn.o3._wigner`` ``constants.pt`` under PyTorch 2.6+."""
    safe_globals_fn = getattr(
        getattr(_deps.torch, "serialization", None), "safe_globals", None
    )
    if callable(safe_globals_fn):
        with safe_globals_fn([slice]):
            yield
        return
    yield


@contextlib.contextmanager
def _cuda_device_context(dev: Any, device_str: str) -> Iterator[None]:
    """Activate ``torch.cuda.device(dev)`` when targeting an indexed CUDA device."""
    torch = _deps.torch
    has_explicit_index = (
        getattr(dev, "type", None) == "cuda" and getattr(dev, "index", None) is not None
    ) or device_str.lower().startswith("cuda:")
    if torch is not None and has_explicit_index:
        device_cm_fn = getattr(getattr(torch, "cuda", None), "device", None)
        if callable(device_cm_fn):
            try:
                cm = device_cm_fn(dev)
            except (TypeError, ValueError, RuntimeError):
                cm = None
            if cm is not None and hasattr(cm, "__enter__") and hasattr(cm, "__exit__"):
                with cm:
                    yield
                return
    yield


def _move_fairchem_predictor_to_device(model: Any, dev: Any) -> None:
    """Move FairChem predictor weights and task normalizers/refs to *dev* eagerly."""
    predictor = getattr(model, "predictor", None)
    if predictor is None or dev is None:
        return
    try:
        target = getattr(predictor, "device", None)
        dev_str = str(dev)
        target_str = str(target) if target is not None else ""
        if target is not None:
            both_cuda = _device_is_cuda(target) and _device_is_cuda(dev)
            if target_str != dev_str and not both_cuda:
                return
        resolved_dev = (
            target
            if dev_str.lower() == "cuda"
            and target is not None
            and target_str.lower().startswith("cuda:")
            else dev
        )
        with contextlib.suppress(AttributeError, TypeError):
            predictor.device = resolved_dev
        move_fn = getattr(predictor, "move_to_device", None)
        if callable(move_fn):
            move_fn()
        elif hasattr(getattr(predictor, "model", None), "to"):
            predictor.model.to(resolved_dev)
    except (AttributeError, TypeError, RuntimeError) as exc:
        logger.debug("FairChem predictor pre-move skipped: %s", exc)


def fairchem_backbone(model: Any) -> Any:
    """Return the FairChem model inside a dispersion ``SumModel``, or *model* itself.

    Parameters
    ----------
    model
        Bare FairChem model or ``SumModel`` wrapping a FairChem backbone.
    """
    if model is None or getattr(model, "predictor", None) is not None:
        return model
    children = getattr(model, "models", None)
    if children is None:
        return model
    for child in children:
        if getattr(child, "predictor", None) is not None:
            return child
    return model


def setup_torchsim_model(  # pragma: no cover - requires MLIP stack / GPU
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    task_name: str = DEFAULT_TASK_NAME,
    *,
    dispersion: str = DEFAULT_DISPERSION,
    compute_stress: bool = False,
):
    """Create a TorchSim ``FairChemModel`` wrapper (with optional DFT-D3(BJ)).

    Parameters
    ----------
    model_name
        FairChem model name.
    device
        Device string (e.g. ``"cuda"`` or ``"cpu"``).
    task_name
        UMA/FairChem task head used for energy/force evaluation.
        ``"oc25"`` targets (electro)catalysis and is only available on
        ``*-1p2`` checkpoints; use ``"oc20"`` with ``uma-s-1p1`` /
        ``uma-m-1p1`` models.
    dispersion
        ``"none"`` (default) or ``"d3"``. D3 is only legal for base UMA
        ``omat`` (PBE) and ``uma-s-1p2p1-ft-r2scan`` (r²SCAN).
    compute_stress
        Whether to enable stress tensor computation on the model (and D3 term
        when ``dispersion="d3"``). Defaults to ``False``.
    """
    validate_uma_setup(model_name, task_name, dispersion)
    if _deps.ts is None:
        raise _deps.missing_torch_sim("setup_torchsim_model")
    # PyTorch 2.13+ removed torch.jit.script while fairchem-core still decorates
    # RadialMLP with @torch.jit.script; install an eager no-op fallback before
    # importing torch_sim.models.fairchem.
    if (
        _deps.torch is not None
        and hasattr(_deps.torch, "jit")
        and not hasattr(_deps.torch.jit, "script")
    ):

        def _jit_script_noop(fn: Any = None, *_args: Any, **_kwargs: Any) -> Any:
            if fn is not None:
                return fn
            return lambda inner: inner

        _deps.torch.jit.script = _jit_script_noop
    FairChemModel = _deps.require_fairchem_model("setup_torchsim_model")

    torch = _deps.torch
    if torch is None:
        raise DependencyMissingError(
            "torch",
            "setup_torchsim_model",
            "Install PyTorch (e.g. pip install torch) to load TorchSim models",
        )
    resolved_device = _resolve_device(device)
    assert resolved_device is not None
    device = resolved_device
    want_stress = bool(compute_stress)
    logger.info(
        "Initializing TorchSim FairChemModel (%s, task=%s, dispersion=%s, stress=%s) on %s",
        model_name,
        task_name,
        dispersion,
        want_stress,
        device,
    )
    dev = torch.device(device)
    try:
        with (
            _e3nn_safe_globals(),
            _cuda_device_context(dev, device),
            torchsim_output_capture(),
        ):
            model = cast(Any, FairChemModel)(
                model=model_name,
                device=dev,
                task_name=task_name,
                compute_stress=want_stress,
            )
            _move_fairchem_predictor_to_device(model, dev)
    except DependencyMissingError:
        raise
    except ImportError as exc:
        missing_pkg = getattr(exc, "name", None) or "fairchem-core"
        raise DependencyMissingError(
            str(missing_pkg),
            "setup_torchsim_model",
            f"Install missing dependency for FairChemModel ({exc})",
        ) from exc
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        pickle.UnpicklingError,
    ) as exc:
        raise OptimizationError(
            f"FairChem model loading failed: {exc}. "
            f"Check HF token, network, and model name {model_name!r}. "
            "See https://github.com/facebookresearch/fairchem"
        ) from exc

    if dispersion == "d3":
        model = _attach_d3(
            model,
            require_d3_preset(model_name, task_name),
            compute_stress=want_stress,
        )
    logger.info("TorchSim model created successfully")
    return model


_D3_PARAM_KEYS: tuple[str, ...] = ("rcov", "r4r2", "c6ab", "cn_ref")
_D3_OFFLINE_HINT = (
    "Stage dftd3_parameters.pt at ~/.cache/nvalchemiops/dftd3_parameters.pt "
    "or set METALSURFER_D3_PARAM_FILE."
)


def _load_d3_params(
    *,
    device: Any,
    dtype: Any,
    param_file: str | os.PathLike[str] | None = None,
) -> Any:
    """Load Grimme DFT-D3 reference tables as ``D3Parameters`` on *(device, dtype)*."""
    resolved_file: str | os.PathLike[str] | None = (
        param_file
        if param_file is not None
        else (os.environ.get("METALSURFER_D3_PARAM_FILE", "").strip() or None)
    )
    D3Parameters = _deps.import_d3_parameters_cls()
    _load_dftd3_parameters = _deps.import_fairchem_d3_loader()

    torch = _deps.torch
    if _load_dftd3_parameters is not None:
        raw_params = _load_dftd3_parameters(resolved_file, auto_download=True)
    else:
        if torch is None:
            raise DependencyMissingError(
                "torch",
                "setup_torchsim_model",
                "Install PyTorch (e.g. pip install torch) to load DFT-D3 parameters",
            )
        cache_path = (
            Path(resolved_file)
            if resolved_file is not None
            else Path.home() / ".cache" / "nvalchemiops" / "dftd3_parameters.pt"
        )
        if not cache_path.exists():
            raise OptimizationError(
                f"DFT-D3 parameter file not found at {cache_path}. {_D3_OFFLINE_HINT}"
            )
        raw_params = torch.load(cache_path, map_location="cpu", weights_only=True)

    if not isinstance(raw_params, Mapping) or not set(_D3_PARAM_KEYS) <= set(
        raw_params
    ):
        raise OptimizationError(
            f"Invalid DFT-D3 parameter table; expected keys {sorted(_D3_PARAM_KEYS)}"
        )

    f32, f64 = getattr(torch, "float32", None), getattr(torch, "float64", None)
    target_dtype = (
        f32
        if (
            f32 is not None
            and f64 is not None
            and type(f32).__name__ == "dtype"
            and dtype not in (f32, f64)
        )
        else dtype
    )
    return D3Parameters(**{k: raw_params[k] for k in _D3_PARAM_KEYS}).to(
        device=device, dtype=target_dtype
    )


def _attach_d3(
    model: Any,
    preset: D3BJParameters,
    *,
    compute_stress: bool = False,
) -> Any:
    """Add DFT-D3(BJ) with the same dtype and device as ``model``."""
    try:
        D3DispersionModel, SumModel = _deps.import_d3_sum_models()

        d3_params = _load_d3_params(device=model.device, dtype=model.dtype)
        d3 = D3DispersionModel(
            a1=preset.a1,
            a2=preset.a2,
            s8=preset.s8,
            s6=preset.s6,
            d3_params=d3_params,
            device=model.device,
            dtype=model.dtype,
            compute_forces=True,
            compute_stress=bool(compute_stress),
        )
        return SumModel(model, d3)
    except (DependencyMissingError, OptimizationError):
        raise
    except ImportError as exc:
        missing_pkg = getattr(exc, "name", None) or "nvalchemiops"
        if missing_pkg == "torch_sim" or str(missing_pkg).startswith("torch_sim."):
            raise DependencyMissingError(
                "torch-sim-atomistic",
                "setup_torchsim_model",
                "dispersion='d3' needs torch-sim-atomistic>=0.8.0 "
                "(D3DispersionModel and SumModel)",
            ) from exc
        raise DependencyMissingError(
            str(missing_pkg),
            "setup_torchsim_model",
            f"dispersion='d3' requires optional dependency {missing_pkg!r} ({exc})",
        ) from exc
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise OptimizationError(
            f"Failed to initialize DFT-D3 dispersion parameters: {exc}. "
            f"{_D3_OFFLINE_HINT}"
        ) from exc


class TorchSimCalculator(Calculator):
    """ASE :class:`~ase.calculators.calculator.Calculator` wrapping a TorchSim model.

    Evaluates single points via ``ts.static()`` with ``charge`` / ``spin``
    ``Atoms.info`` forwarding. ``check_state`` ignores ``"pbc"`` only when
    periodicity class is preserved (e.g. ``[True, True, True]`` <->
    ``[True, True, False]``) so restoring material-aware slab PBC does not
    invalidate cached results while periodic <-> non-periodic switches do.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        ts_model: Any,
        *,
        model_name: str | None = None,
        device: str | None = None,
        task_name: str | None = None,
        dispersion: str = DEFAULT_DISPERSION,
        compute_stress: bool = False,
    ) -> None:
        """Wrap a TorchSim model instance for ASE compatibility.

        Parameters
        ----------
        ts_model
            TorchSim model instance.
        model_name
            FairChem checkpoint name used to build *ts_model*, if known.
        device
            Resolved device string used at construction, if known.
        task_name
            FairChem task head used at construction, if known.
        dispersion
            ``"none"`` or ``"d3"``.
        compute_stress
            Whether *ts_model* was initialized with stress tensor evaluation.
        """
        super().__init__()
        self._model = ts_model
        self._model_name = model_name
        self._device = device
        self._task_name = task_name
        self._dispersion = dispersion
        self._compute_stress = bool(compute_stress)

    @classmethod
    def from_precomputed(
        cls,
        ts_model: Any,
        atoms: Atoms,
        *,
        energy: float,
        forces: np.ndarray | None = None,
        stress: np.ndarray | None = None,
        model_name: str | None = None,
        device: str | None = None,
        task_name: str | None = None,
        dispersion: str = DEFAULT_DISPERSION,
        compute_stress: bool = False,
    ) -> "TorchSimCalculator":
        """Construct a calculator pre-populated with known results for *atoms*.

        Parameters
        ----------
        ts_model
            TorchSim model instance.
        atoms
            Structure corresponding to the precomputed *energy* / *forces*.
        energy
            Potential energy in eV.
        forces
            Per-atom force array in eV/Å, shape ``(n_atoms, 3)``.
        stress
            Optional Voigt 6-component stress tensor.
        model_name
            FairChem checkpoint name used to build *ts_model*, if known.
        device
            Resolved device string used at construction, if known.
        task_name
            FairChem task head used at construction, if known.
        dispersion
            ``"none"`` or ``"d3"``.
        compute_stress
            Whether *ts_model* was initialized with stress tensor evaluation.
        """
        calc = cls(
            ts_model,
            model_name=model_name,
            device=device,
            task_name=task_name,
            dispersion=dispersion,
            compute_stress=compute_stress,
        )
        calc.atoms = atoms.copy()
        e_val = float(energy)
        calc.results = {"energy": e_val, "free_energy": e_val}
        if forces is not None:
            calc.results["forces"] = np.asarray(forces, dtype=float)
        if stress is not None:
            calc.results["stress"] = np.asarray(stress, dtype=float)
        return calc

    def matches_setup(
        self,
        model_name: str,
        device: str,
        task_name: str,
        dispersion: str = DEFAULT_DISPERSION,
        *,
        require_stress: bool = False,
    ) -> bool:
        """Return whether this calculator was built for the given setup arguments.

        Parameters
        ----------
        model_name
            Expected model name.
        device
            Expected device string.
        task_name
            Expected task head name.
        dispersion
            Expected dispersion mode.
        require_stress
            Require stress computation to be enabled when ``True``.
        """
        if (
            self._model is None
            or self._model_name != model_name
            or self._task_name != task_name
            or self._dispersion != dispersion
            or (require_stress and not self._compute_stress)
            or self._device is None
        ):
            return False
        return _device_key(self._device) == _device_key(_resolve_device(device))

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """Return changed ASE state keys, ignoring periodic-slab PBC toggles and tracking charge/spin.

        Parameters
        ----------
        atoms
            Candidate ASE Atoms object to compare against cached state.
        tol
            Floating-point comparison tolerance.
        """
        changes = super().check_state(atoms, tol=tol)
        if self.atoms is not None and "pbc" in changes:
            old_pbc = tuple(bool(x) for x in self.atoms.pbc)
            new_pbc = tuple(bool(x) for x in atoms.pbc)
            slab_pbc_pair = ((True, True, True), (True, True, False))
            if old_pbc in slab_pbc_pair and new_pbc in slab_pbc_pair:
                changes = [c for c in changes if c != "pbc"]
        if self.atoms is not None:
            for k in _SYSTEM_EXTRA_KEYS:
                try:
                    old_val = _parse_system_extra_scalar(self.atoms.info.get(k), k, 0)
                    new_val = _parse_system_extra_scalar(atoms.info.get(k), k, 0)
                except ValueError:
                    changes.append("info")
                    break
                if old_val != new_val:
                    changes.append("info")
                    break
        return changes

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Run single-point evaluation via ``ts.static()``.

        Parameters
        ----------
        atoms
            ASE Atoms object to evaluate.
        properties
            Requested ASE property names.
        system_changes
            ASE system-change list since the previous evaluation.
        """
        target = atoms if atoms is not None else self.atoms
        if target is None:
            return
        ts = _deps.ts
        if ts is None:
            raise _deps.missing_torch_sim("TorchSimCalculator.calculate")
        _validate_model_pbc(target, context="TorchSimCalculator.calculate")
        req_properties = properties or ["energy", "forces"]
        super().calculate(target, req_properties, system_changes)
        self.results = {}
        try:
            sys_arg = _atoms_to_sim_state(
                target,
                device=_resolve_model_device(self._model, fallback_device=self._device),
                dtype=getattr(self._model, "dtype", None),
            )
            with torchsim_output_capture():
                result_list = ts.static(system=sys_arg, model=self._model)
            if not result_list:
                raise OptimizationError(
                    "ML model returned empty result list in ts.static."
                )
            out = result_list[0]
            e_val, forces = _unpack_static_energy_forces(
                out, require_energy=True, require_finite_energy=True
            )
            new_results: dict[str, Any] = {
                "energy": e_val,
                "free_energy": e_val,
            }
            if forces is not None:
                if not bool(np.all(np.isfinite(forces))):
                    raise OptimizationError(
                        "ML model returned non-finite forces. "
                        "Check GPU stability and model output."
                    )
                new_results["forces"] = forces
            stress_t = out.get("stress")
            if stress_t is not None:
                stress_requested = "stress" in req_properties
                is_periodic_boxed = bool(np.any(target.get_pbc())) and cell_has_volume(
                    target.get_cell()
                )
                try:
                    stress_3x3: np.ndarray | None = _to_numpy(
                        stress_t, dtype=float
                    ).reshape(3, 3)
                except ValueError as exc:
                    if stress_requested or is_periodic_boxed:
                        raise OptimizationError(
                            f"ML model returned malformed stress tensor shape: {exc}"
                        ) from exc
                    logger.debug(
                        "Ignoring malformed stress tensor on unrequested/non-periodic system: %s",
                        exc,
                    )
                    stress_3x3 = None
                if stress_3x3 is not None:
                    if not bool(np.all(np.isfinite(stress_3x3))):
                        if stress_requested or is_periodic_boxed:
                            raise OptimizationError(
                                "ML model returned non-finite stress. "
                                "Check GPU stability and model output."
                            )
                        logger.debug(
                            "Ignoring non-finite stress tensor on unrequested/non-periodic system"
                        )
                    else:
                        new_results["stress"] = full_3x3_to_voigt_6_stress(stress_3x3)
        except BaseException:
            self.atoms = None
            self.results = {}
            raise
        self.results = new_results

    def get_property(
        self,
        name: str,
        atoms: Atoms | None = None,
        allow_calculation: bool = True,
    ) -> Any:
        """Return *name* from cache or compute it, raising :class:`OptimizationError` on model omission.

        Parameters
        ----------
        name
            ASE property name.
        atoms
            Optional ASE Atoms object.
        allow_calculation
            Whether to trigger ``calculate`` on a cache miss.
        """
        if (
            atoms is None
            and self.atoms is None
            and name not in self.results
            and allow_calculation
        ):
            raise OptimizationError(
                f"Calculator has no {name!r} result and no atoms were provided."
            )
        try:
            val = super().get_property(
                name, atoms=atoms, allow_calculation=allow_calculation
            )
        except PropertyNotImplementedError as exc:
            if name in self.implemented_properties:
                raise OptimizationError(
                    f"Calculator has no {name!r}; the model failed to produce "
                    f"{name!r} for this system."
                ) from exc
            raise
        if (
            allow_calculation
            and name in ("energy", "free_energy")
            and (val is None or not np.isfinite(val))
        ):
            raise OptimizationError(f"Calculator has no valid energy (got {val}).")
        return val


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
    resolved_device = _resolve_model_device(ts_model, fallback_device=device)
    calculator = TorchSimCalculator(
        ts_model,
        model_name=model_name,
        device=resolved_device,
        task_name=task_name,
        dispersion=dispersion,
        compute_stress=compute_stress,
    )
    return calculator, ts_model
