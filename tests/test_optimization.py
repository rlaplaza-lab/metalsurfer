"""Tests for consolidated TorchSim 0.8+ optimization package."""

import gc
import logging
import sys
import threading
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.constraints import FixAtoms

from metalsurfer.config import D3_BJ_PBE, D3_BJ_R2SCAN, AdsorptionConfig
from metalsurfer.exceptions import DependencyMissingError, OptimizationError
from metalsurfer.optimization import (
    TorchSimCalculator,
    _deps,
    _model,
    _optimize,
    batch_static,
    clear_autobatcher_cache,
    estimate_parallel_relaxation_capacity,
    optimize_adsorbate_slab_batched,
    optimize_isolated_molecules_batched,
)
from metalsurfer.surface_prep.freeze import frozen_indices_from_constraints

from .conftest import make_slab
from .mlip_marks import cpu_mlip_test, gpu_mlip_test, load_uma


class _FakeTensor:
    """Minimal stand-in for a torch tensor supporting ``.detach().cpu().numpy()``."""

    def __init__(self, array: Any) -> None:
        self._array = np.asarray(array)

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array

    def squeeze(self) -> "_FakeTensor":
        return _FakeTensor(self._array.squeeze())

    def item(self) -> float:
        return float(self._array.squeeze())


def _fake_batch_forces(
    n_systems: int, n_atoms_each: int
) -> tuple[_FakeTensor, _FakeTensor]:
    forces = _FakeTensor(np.zeros((n_systems * n_atoms_each, 3)))
    system_idx = _FakeTensor(np.repeat(np.arange(n_systems), n_atoms_each))
    return forces, system_idx


class _FakeSimState:
    def __init__(self, items: list[Atoms], *, device: str = "cuda:0") -> None:
        self.items = items
        self.positions = SimpleNamespace(dtype="float32", device=device)
        self.constraints: list[Any] = []
        self._system_extras: dict[str, Any] = {}


class _FakeFinalBatch:
    def __init__(
        self,
        items: list[Atoms],
        *,
        energies: list[float] | None = None,
        clear_constraints: bool = False,
        clear_info: bool = False,
    ) -> None:
        self._items = items
        self._clear_constraints = clear_constraints
        self._clear_info = clear_info
        vals = (
            energies if energies is not None else [-5.0 - i for i in range(len(items))]
        )
        self.energy = [_FakeTensor([e]) for e in vals]
        self.forces, self.system_idx = _fake_batch_forces(len(items), len(items[0]))

    def to_atoms(self) -> list[Atoms]:
        out = []
        for a in self._items:
            cp = a.copy()
            if self._clear_constraints:
                cp.set_constraint()
            if self._clear_info:
                cp.info.clear()
            out.append(cp)
        return out


def _make_recording_batcher(
    seen_kwargs: dict[str, Any] | None = None,
    seen_scalers: list[float | None] | None = None,
    *,
    default_scaler: float | None = None,
) -> type:
    class _RecordedBatcher:
        def __init__(self, model: Any, **kwargs: Any) -> None:
            self.model = model
            if seen_kwargs is not None:
                seen_kwargs.update(kwargs)
            raw = kwargs.get("max_memory_scaler")
            if seen_scalers is not None:
                seen_scalers.append(raw)
            self.max_memory_scaler = (
                default_scaler if raw is None and default_scaler is not None else raw
            )

    return _RecordedBatcher


def _make_atoms_with_cell() -> Atoms:
    slab = make_slab(nx=2, ny=2, n_layers=2)
    slab.set_pbc([True, True, True])
    return slab


def _fake_ts_result(energy_val: float, n_atoms: int) -> list[dict[str, _FakeTensor]]:
    return [
        {
            "potential_energy": _FakeTensor([[energy_val]]),
            "forces": _FakeTensor(np.zeros((n_atoms, 3))),
            "stress": _FakeTensor(np.eye(3) * 0.1),
        }
    ]


def _fake_torch(
    *, tensor_fn: Any = None, cuda_available: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        long="int64",
        tensor=tensor_fn or (lambda vals, dtype=None, device=None: list(vals)),
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
    )


def _make_fake_ts(
    *,
    static_fn: Any = None,
    optimize_fn: Any = None,
    atoms_to_state: Any = None,
    convergence_fn: Any = None,
    with_optimizer: bool = False,
    with_cell_filter: bool = False,
) -> SimpleNamespace:
    ns: dict[str, Any] = {
        "io": SimpleNamespace(
            atoms_to_state=atoms_to_state or (lambda items, **_kw: items)
        ),
    }
    if static_fn is not None:
        ns["static"] = static_fn
    if optimize_fn is not None:
        ns["optimize"] = optimize_fn
    if convergence_fn is not None:
        ns["generate_force_convergence_fn"] = convergence_fn
    elif optimize_fn is not None:
        ns["generate_force_convergence_fn"] = lambda *_a, **_k: lambda *_x: True
    if with_optimizer or optimize_fn is not None:
        ns["Optimizer"] = MagicMock()
    if with_cell_filter:
        ns["CellFilter"] = SimpleNamespace(unit="unit_cell_filter")
    return SimpleNamespace(**ns)


def _patch_capacity_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    probe_fn: Any = None,
    fix_atoms: Any = None,
    patch_torch: bool = False,
) -> None:
    monkeypatch.setattr(_deps, "ts", _make_fake_ts())
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=fix_atoms if fix_atoms is not None else MagicMock()),
    )
    if patch_torch:
        monkeypatch.setattr(_deps, "torch", _fake_torch())
    if probe_fn is not None:
        monkeypatch.setattr(_deps, "determine_max_batch_size", probe_fn)


def _cached_scaler(key: _optimize._ScalerKey) -> float | None:
    with _optimize._CACHE_LOCK:
        return _optimize._SCALER_CACHE.get(key)


# ---------------------------------------------------------------------------
# Pure validation, device resolution, OOM classification & probe caps
# ---------------------------------------------------------------------------


def test_validate_model_pbc_rejects_mixed_and_bad_shape():
    atoms = _make_atoms_with_cell()
    atoms.set_pbc([True, False, True])
    with pytest.raises(ValueError, match="mixed PBC"):
        _model._validate_model_pbc(atoms, context="test")

    with (
        patch.object(Atoms, "get_pbc", return_value=np.array([True, True])),
        pytest.raises(ValueError, match="invalid PBC shape"),
    ):
        _model._validate_model_pbc(atoms, context="test")


@pytest.mark.parametrize("pbc", [[True, True, True], [False, False, False]])
def test_validate_model_pbc_passes(pbc):
    atoms = _make_atoms_with_cell()
    atoms.set_pbc(pbc)
    assert _model._validate_model_pbc(atoms, context="test") is None
    assert list(atoms.get_pbc()) == pbc


def test_resolve_ts_optimizer(monkeypatch: pytest.MonkeyPatch):
    fire = object()
    ts_stub = MagicMock()
    ts_stub.Optimizer.fire = fire
    ts_stub.Optimizer.lbfgs = object()
    ts_stub.Optimizer.bfgs = object()
    monkeypatch.setattr(_deps, "ts", ts_stub)
    assert _optimize._resolve_ts_optimizer("fire") is fire
    with pytest.raises(ValueError, match="Unknown ts_optimizer"):
        _optimize._resolve_ts_optimizer("does-not-exist")

    monkeypatch.setattr(_deps, "ts", None)
    with pytest.raises(DependencyMissingError, match="torch-sim"):
        _optimize._resolve_ts_optimizer("fire")


def test_resolve_device_and_cuda_detection(monkeypatch: pytest.MonkeyPatch, caplog):
    assert _model._resolve_device(None) is None
    assert _model._resolve_device("cpu") == "cpu"
    assert _model._device_is_cuda("cuda") is True
    assert _model._device_is_cuda("cuda:0") is True
    assert _model._device_is_cuda("cpu") is False
    assert _model._device_is_cuda(None) is False
    assert _model._device_key(None) == "unknown"
    assert _model._device_key("cuda:0") == "cuda:0"

    torch_dev = SimpleNamespace(type="cuda")
    assert _model._device_is_cuda(torch_dev) is True
    assert _model._device_is_cuda(SimpleNamespace(type="cpu")) is False

    monkeypatch.setattr(_deps, "torch", None)
    assert _model._resolve_device("cuda") == "cpu"

    torch_stub = MagicMock()
    torch_stub.cuda.is_available.return_value = False
    monkeypatch.setattr(_deps, "torch", torch_stub)
    assert _model._resolve_device("cuda") == "cpu"

    torch_stub.cuda.is_available = MagicMock(side_effect=RuntimeError("driver failure"))
    with caplog.at_level(logging.WARNING):
        assert _model._resolve_device("cuda") == "cpu"
    assert "CUDA probe failed" in caplog.text

    torch_stub.cuda.is_available = MagicMock(return_value=True)
    assert _model._resolve_device("cuda") == "cuda"

    assert (
        _model._resolve_model_device(
            SimpleNamespace(device="cuda:1"), AdsorptionConfig(device="cpu")
        )
        == "cuda:1"
    )
    monkeypatch.setattr(_model, "_resolve_device", lambda _d: None)
    assert (
        _model._resolve_model_device(object(), AdsorptionConfig(device="cuda")) == "cpu"
    )


@pytest.mark.parametrize(
    "msg",
    [
        "CUDA out of memory",
        "CUDA OOM",
        "cuda out of memory during forward",
        "Warp RuntimeError: Failed to allocate 536870912 bytes on device",
    ],
)
def test_is_cuda_oom_error_true(msg):
    assert _optimize._is_cuda_oom_error(RuntimeError(msg)) is True


def test_is_cuda_oom_error_type_and_false(monkeypatch: pytest.MonkeyPatch):
    class FakeCudaOOM(RuntimeError):
        pass

    monkeypatch.setattr(
        _deps,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=FakeCudaOOM)),
    )
    assert _optimize._is_cuda_oom_error(FakeCudaOOM("boom")) is True
    assert _optimize._is_cuda_oom_error(RuntimeError("shape mismatch")) is False
    assert _optimize._is_batcher_capacity_error(
        ValueError("metric 870 is greater than max_metric 696.0")
    )
    assert not _optimize._is_batcher_capacity_error(ValueError("other"))


def test_resolve_autobatcher_max_atoms_to_try_policies():
    override_cfg = AdsorptionConfig(autobatcher_max_atoms_to_try=12_345)
    assert _optimize._resolve_autobatcher_max_atoms_to_try(
        max_n_atoms=400, n_systems=40, config=override_cfg
    ) == (12_345, "config_override")

    dyn_cfg = AdsorptionConfig(autobatcher_max_atoms_to_try=None)
    for max_n, n_sys, expected in (
        (400, 10, 10_000),
        (400, 11, 10_000),
        (20, 2, 5_000),
        (2_000, 100, 200_000),
    ):
        assert _optimize._resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=max_n, n_systems=n_sys, config=dyn_cfg
        ) == (expected, "dynamic")


def test_clip_frozen_indices_to_slab():
    assert _optimize._clip_frozen_indices_to_slab([0, 1, 5, 10], slab_size=5) == [0, 1]
    assert _optimize._clip_frozen_indices_to_slab([0, 1, 2], slab_size=5) == [0, 1, 2]
    assert _optimize._clip_frozen_indices_to_slab([], slab_size=5) == []


# ---------------------------------------------------------------------------
# Unified (model_id, device, padding) memory-scaler cache
# ---------------------------------------------------------------------------


def test_scaler_cache_clear_and_cuda_drain(monkeypatch: pytest.MonkeyPatch):
    key = _optimize._ScalerKey(model_id=1, device="cuda:0", padding=0.5)
    _optimize._record_scaler(key, 640.0)
    assert _cached_scaler(key) == 640.0

    torch_stub = MagicMock()
    torch_stub.cuda.is_available.return_value = True
    torch_stub.cuda.ipc_collect = MagicMock()
    monkeypatch.setattr(_deps, "torch", torch_stub)

    clear_autobatcher_cache()
    assert _cached_scaler(key) is None
    torch_stub.cuda.synchronize.assert_not_called()
    torch_stub.cuda.empty_cache.assert_not_called()

    _optimize._record_scaler(key, 640.0)
    clear_autobatcher_cache(drain_cuda=True)
    assert _cached_scaler(key) is None
    torch_stub.cuda.synchronize.assert_called_once()
    torch_stub.cuda.empty_cache.assert_called_once()

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        clear_autobatcher_cache(clear_capacity=True)  # type: ignore[call-arg]


def test_scaler_cache_weakref_eviction():
    class _WeakModel:
        device = "cuda:0"

    model = _WeakModel()
    key = _optimize._scaler_key(
        model, device="cuda:0", padding=0.5, optimizer_name="fire"
    )
    _optimize._record_scaler(key, 480.0, ts_model=model)
    assert _cached_scaler(key) == 480.0

    del model
    gc.collect()
    assert _cached_scaler(key) is None


@pytest.mark.slow
def test_scaler_cache_thread_safety():
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=30)
            for i in range(40):
                k = _optimize._ScalerKey(model_id=tid, device="cuda:0", padding=0.5)
                _optimize._record_scaler(k, float(100 + i))
                _cached_scaler(k)
                if i % 10 == 9:
                    barrier.wait(timeout=30)
                    if tid == 0:
                        clear_autobatcher_cache()
                    barrier.wait(timeout=30)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    assert errors == []


class _CellForceBatch(_FakeFinalBatch):
    def __init__(self, items: list[Atoms], cell_forces: np.ndarray) -> None:
        super().__init__(items)
        self.cell_forces = _FakeTensor(cell_forces)


def _ensure_torchsim_package(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    monkeypatch.setattr(mod, "__path__", [], raising=False)
    monkeypatch.setattr(mod, "__package__", name, raising=False)
    monkeypatch.setitem(sys.modules, name, mod)


class _FakeD3Params:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.moved_to: tuple[Any, Any] | None = None

    def to(self, *, device: Any = None, dtype: Any = None) -> "_FakeD3Params":
        self.moved_to = (device, dtype)
        return self


_FAKE_D3_TABLE: dict[str, Any] = {"rcov": 1, "r4r2": 2, "c6ab": 3, "cn_ref": 4}


def _install_fake_torchsim_models(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fairchem_cls: Any,
    d3_cls: Any,
    d3_params_cls: Any = _FakeD3Params,
    d3_loader: Any = None,
) -> None:
    for pkg in (
        "torch_sim",
        "torch_sim.models",
        "nvalchemiops",
        "nvalchemiops.torch",
        "nvalchemiops.torch.interactions",
        "fairchem",
        "fairchem.core",
        "fairchem.core.calculate",
    ):
        _ensure_torchsim_package(monkeypatch, pkg)
    loader = d3_loader or (lambda *_a, **_kw: dict(_FAKE_D3_TABLE))
    for mod_name, attrs in (
        ("torch_sim.models.fairchem", {"FairChemModel": fairchem_cls}),
        (
            "torch_sim.models.dispersion",
            {"D3DispersionModel": d3_cls, "D3Parameters": d3_params_cls},
        ),
        ("torch_sim.models.interface", {"SumModel": lambda *m: m}),
        ("nvalchemiops.torch.interactions.dispersion", {"D3Parameters": d3_params_cls}),
        (
            "fairchem.core.calculate.dftd3_calculator",
            {"_load_dftd3_parameters": loader},
        ),
    ):
        mod: Any = types.ModuleType(mod_name)
        for attr, val in attrs.items():
            setattr(mod, attr, val)
        monkeypatch.setitem(sys.modules, mod_name, mod)


def test_setup_torchsim_model_forwarding_d3_and_multi_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, Any] = {}
    entered_cuda_devices: list[Any] = []
    move_called = {"count": 0}

    class _FakePredictor:
        def __init__(self) -> None:
            self.device: Any = "cuda:0"

        def move_to_device(self) -> None:
            move_called["count"] += 1

    class _FakeFairChem:
        def __init__(self, **kwargs: Any) -> None:
            captured["fairchem"] = kwargs
            self.device = kwargs["device"]
            self.dtype = "float32"
            self.predictor = _FakePredictor()

    def _fake_loader(param_file: Any, auto_download: bool) -> dict[str, Any]:
        captured["d3_loader"] = (param_file, auto_download)
        return dict(_FAKE_D3_TABLE)

    class _FakeD3:
        def __init__(self, **kwargs: Any) -> None:
            captured["d3"] = kwargs

    class _FakeCudaCM:
        def __init__(self, dev: Any) -> None:
            self._dev = dev

        def __enter__(self) -> "_FakeCudaCM":
            entered_cuda_devices.append(self._dev)
            return self

        def __exit__(self, *_exc: Any) -> bool:
            return False

    class _CudaDev:
        type = "cuda"
        index = 1

        def __str__(self) -> str:
            return "cuda:1"

    cuda1 = _CudaDev()
    torch_stub = MagicMock()
    torch_stub.cuda.is_available.return_value = True
    torch_stub.device.return_value = cuda1
    torch_stub.cuda.device = MagicMock(side_effect=_FakeCudaCM)

    _install_fake_torchsim_models(
        monkeypatch,
        fairchem_cls=_FakeFairChem,
        d3_cls=_FakeD3,
        d3_loader=_fake_loader,
    )
    monkeypatch.delenv("METALSURFER_D3_PARAM_FILE", raising=False)
    monkeypatch.setattr(_deps, "ts", object())
    monkeypatch.setattr(_deps, "torch", torch_stub)

    loaded = _model.setup_torchsim_model("uma-s-1p2", "cuda:1")
    assert captured["fairchem"]["task_name"] == "oc25"
    assert captured["fairchem"]["compute_stress"] is False
    assert entered_cuda_devices == [cuda1]
    assert loaded.predictor.device is cuda1
    assert move_called["count"] == 1

    with pytest.raises(ValueError, match="double-count"):
        _model.setup_torchsim_model("uma-s-1p2", "cpu", dispersion="d3")

    for model_name, preset in [
        ("uma-s-1p2", D3_BJ_PBE),
        ("uma-s-1p2p1-ft-r2scan", D3_BJ_R2SCAN),
    ]:
        wrapped = _model.setup_torchsim_model(
            model_name,
            "cuda:1",
            task_name="omat",
            dispersion="d3",
            compute_stress=True,
        )
        assert isinstance(wrapped, tuple) and len(wrapped) == 2
        assert captured["fairchem"]["compute_stress"] is True
        assert captured["d3"]["compute_stress"] is True
        assert captured["d3"]["a1"] == preset.a1
        assert captured["d3"]["s8"] == preset.s8
        assert isinstance(captured["d3"]["d3_params"], _FakeD3Params)
        assert captured["d3"]["d3_params"].moved_to == (cuda1, "float32")
        assert captured["d3_loader"] == (None, True)
        assert (
            _model.fairchem_backbone(SimpleNamespace(models=list(wrapped)))
            is wrapped[0]
        )

    assert _model.fairchem_backbone(None) is None


def test_load_d3_params_env_fallback_and_dtype_coercion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    loader_calls: list[tuple[Any, bool]] = []
    _install_fake_torchsim_models(
        monkeypatch,
        fairchem_cls=object,
        d3_cls=object,
        d3_loader=lambda p, auto_download: (
            loader_calls.append((p, auto_download)) or {**_FAKE_D3_TABLE, "extra": 99}
        ),
    )
    custom_pt = tmp_path / "custom_d3.pt"
    monkeypatch.setenv("METALSURFER_D3_PARAM_FILE", str(custom_pt))

    # Env override + fp32/fp64 preservation vs non-fp32/fp64 (bfloat16/None) coercion.
    class dtype:
        pass

    f32, f64, bf16 = dtype(), dtype(), dtype()
    monkeypatch.setattr(
        _deps, "torch", SimpleNamespace(float32=f32, float64=f64, bfloat16=bf16)
    )
    params = _model._load_d3_params(_FakeD3Params, device="cpu", dtype=f64)
    assert loader_calls == [(str(custom_pt), True)]
    assert params.kwargs == _FAKE_D3_TABLE
    assert params.moved_to == ("cpu", f64)
    assert _model._load_d3_params(_FakeD3Params, device="cpu", dtype=f32).moved_to == (
        "cpu",
        f32,
    )

    # _attach_d3 coerces half-precision / None backbone dtypes to float32 for both
    # D3DispersionModel and D3Parameters so they match.
    d3_seen: list[dict[str, Any]] = []
    _install_fake_torchsim_models(
        monkeypatch,
        fairchem_cls=object,
        d3_cls=lambda **kw: d3_seen.append(kw) or kw,
        d3_loader=lambda *_a, **_k: dict(_FAKE_D3_TABLE),
    )
    _model._attach_d3(
        SimpleNamespace(device="cpu", dtype=bf16), D3_BJ_PBE, compute_stress=False
    )
    _model._attach_d3(
        SimpleNamespace(device="cpu", dtype=None), D3_BJ_PBE, compute_stress=False
    )
    assert [d["dtype"] for d in d3_seen] == [f32, f32]
    assert [d["d3_params"].moved_to for d in d3_seen] == [("cpu", f32), ("cpu", f32)]

    # Direct torch.load fallback when FairChem's loader is absent + invalid table guard.
    monkeypatch.setitem(sys.modules, "fairchem.core.calculate.dftd3_calculator", None)
    torch_stub = MagicMock()
    torch_stub.load.return_value = dict(_FAKE_D3_TABLE)
    monkeypatch.setattr(_deps, "torch", torch_stub)
    with pytest.raises(OptimizationError, match="METALSURFER_D3_PARAM_FILE"):
        _model._load_d3_params(_FakeD3Params, device="cpu", dtype="float32")
    custom_pt.write_bytes(b"stub")
    assert (
        _model._load_d3_params(_FakeD3Params, device="cpu", dtype="float32").kwargs
        == _FAKE_D3_TABLE
    )
    torch_stub.load.assert_called_once_with(
        custom_pt, map_location="cpu", weights_only=True
    )
    torch_stub.load.return_value = {"rcov": 1}
    with pytest.raises(OptimizationError, match="Invalid DFT-D3 parameter table"):
        _model._load_d3_params(_FakeD3Params, device="cpu", dtype="float32")

    # Offline / download OSError from _load_dftd3_parameters maps to OptimizationError.
    def _offline_loader(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("network unreachable")

    _install_fake_torchsim_models(
        monkeypatch,
        fairchem_cls=lambda **kw: SimpleNamespace(
            device=kw["device"], dtype="float32", predictor=None
        ),
        d3_cls=lambda **kw: kw,
        d3_loader=_offline_loader,
    )
    monkeypatch.setattr(_deps, "ts", object())
    with pytest.raises(OptimizationError, match="METALSURFER_D3_PARAM_FILE"):
        _model.setup_torchsim_model(
            "uma-s-1p2", "cpu", task_name="omat", dispersion="d3"
        )


def test_setup_torchsim_model_error_mapping(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_deps, "ts", None)
    with pytest.raises(DependencyMissingError, match="torch-sim-atomistic"):
        _model.setup_torchsim_model("uma-s-1p2", "cpu")

    monkeypatch.setattr(_deps, "ts", object())
    monkeypatch.setattr(_deps, "torch", MagicMock())

    class _BrokenD3Params:
        def __init__(self, **_kwargs: Any) -> None:
            raise ModuleNotFoundError(
                "No module named 'nvalchemiops'", name="nvalchemiops"
            )

    _install_fake_torchsim_models(
        monkeypatch,
        fairchem_cls=lambda **kw: SimpleNamespace(
            device=kw["device"], dtype="float32", predictor=None
        ),
        d3_cls=lambda **kw: kw,
        d3_params_cls=_BrokenD3Params,
    )

    with pytest.raises(DependencyMissingError, match="nvalchemiops"):
        _model.setup_torchsim_model(
            "uma-s-1p2", "cpu", task_name="omat", dispersion="d3"
        )


# ---------------------------------------------------------------------------
# TorchSimCalculator & batch_static
# ---------------------------------------------------------------------------


def test_torchsim_calculator_ase_subclass_extras_and_pbc_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    assert issubclass(TorchSimCalculator, Calculator)
    atoms = _make_atoms_with_cell()[:6]
    atoms.set_cell([10, 10, 20])
    atoms.set_pbc([True, True, True])
    atoms.info["charge"] = -1
    atoms.info["spin"] = 2

    seen_extras: list[Any] = []
    static_calls = {"n": 0}

    def _fake_atoms_to_state(atoms_arg: Any, **kwargs: Any) -> Any:
        _ = kwargs
        state = _FakeSimState(
            [atoms_arg] if isinstance(atoms_arg, Atoms) else list(atoms_arg)
        )
        seen_extras.append(state)
        return state

    def _static(system: Any, model: Any) -> list[dict[str, _FakeTensor]]:
        _ = (system, model)
        static_calls["n"] += 1
        return _fake_ts_result(-42.5, 6)

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(atoms_to_state=_fake_atoms_to_state, static_fn=_static),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    assert "stress" not in TorchSimCalculator(object()).implemented_properties
    calc = TorchSimCalculator(SimpleNamespace(compute_stress=True))
    assert "stress" in calc.implemented_properties
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-42.5)
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(-42.5)
    assert atoms.get_forces().shape == (6, 3)
    np.testing.assert_allclose(atoms.get_stress(), [0.1, 0.1, 0.1, 0.0, 0.0, 0.0])
    assert static_calls["n"] == 1
    assert seen_extras[0]._system_extras == {"charge": [-1.0], "spin": [2.0]}

    # Restoring material-aware [True, True, False] PBC must NOT invalidate cache!
    atoms.set_pbc([True, True, False])
    assert calc.check_state(atoms) == []
    assert atoms.get_potential_energy() == pytest.approx(-42.5)
    assert static_calls["n"] == 1

    # Position mutation MUST invalidate cache.
    atoms.set_pbc([True, True, True])
    atoms.positions[0, 0] += 0.25
    assert "positions" in calc.check_state(atoms)
    assert atoms.get_potential_energy() == pytest.approx(-42.5)
    assert static_calls["n"] == 2

    # Unimplemented ASE property raises PropertyNotImplementedError.
    with pytest.raises(PropertyNotImplementedError, match="dipole"):
        calc.get_property("dipole", atoms)


def test_voigt_6_mapping_off_diagonal_shear_order(monkeypatch):
    """TorchSimCalculator maps asymmetric 3x3 stress tensor to ASE Voigt-6 (xx,yy,zz,yz,xz,xy)."""
    from metalsurfer.optimization._model import TorchSimCalculator

    stress_3x3 = np.array(
        [[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]], dtype=float
    )
    atoms = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6, 3.6, 3.6], pbc=True
    )

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda **_k: [
                {
                    "potential_energy": _FakeTensor(np.array(-10.0)),
                    "forces": _FakeTensor(np.zeros((2, 3))),
                    "stress": _FakeTensor(stress_3x3),
                }
            ]
        ),
    )
    calc = TorchSimCalculator(SimpleNamespace(compute_stress=True))
    atoms.calc = calc
    # ASE Voigt-6 order: (xx=1, yy=2, zz=3, yz=4, xz=5, xy=6)
    np.testing.assert_allclose(atoms.get_stress(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_estimate_parallel_capacity_respects_oom_backoff_cap(monkeypatch):
    """OOM backoff caps must constrain subsequent capacity estimates instead of re-probing uncapped."""

    atoms = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]],
        cell=[6, 6, 12],
        pbc=True,
    )
    cfg = AdsorptionConfig(device="cuda", autobatcher_max_memory_padding=0.5)
    model = SimpleNamespace(device="cuda")
    key = _optimize._scaler_key(
        model,
        device="cuda",
        padding=0.5,
        mode="optimize",
        periodic_3d=True,
        include_cell_forces=False,
        optimizer_name=cfg.ts_optimizer,
    )
    _optimize._SCALER_CACHE.clear()
    _optimize._BACKOFF_SCALER_CAPS.clear()
    _optimize._record_backoff_cap(key, 12.0, ts_model=model)
    probed_calls: list[int] = []
    _patch_capacity_probe(
        monkeypatch,
        probe_fn=lambda *_a, **_k: (probed_calls.append(1), 100)[1],
    )
    monkeypatch.setattr(_optimize, "_device_is_cuda", lambda _d: True)
    monkeypatch.setattr(
        _optimize, "_build_constrained_sim_state", lambda *a, **k: object()
    )
    try:
        cap = _optimize.estimate_parallel_relaxation_capacity(
            model, atoms, cfg, frozen_indices=()
        )
        assert probed_calls == []
        assert cap.max_memory_scaler == pytest.approx(12.0)
        assert cap.n_systems == 3
    finally:
        _optimize._SCALER_CACHE.clear()
        _optimize._BACKOFF_SCALER_CAPS.clear()


def test_relax_structures_batched_cell_only_always_freezes_all_atoms(monkeypatch):
    """mode='cell_only' must freeze all atoms even if caller passes empty frozen_indices_per_system."""

    atoms = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6, 3.6, 3.6], pbc=True
    )
    seen_frozen: list[Any] = []

    def _fake_run_batched(items, **kwargs):
        seen_frozen.append(kwargs.get("frozen_indices_per_system"))
        return _optimize._BatchOptimizeResult(
            [a.copy() for a in items],
            np.array([-5.0]),
            [np.zeros((2, 3))],
            "cpu",
            converged=[True],
            max_ionic_forces=[None],
            max_cell_forces=[0.0],
        )

    monkeypatch.setattr(
        _deps, "ts", SimpleNamespace(CellFilter=SimpleNamespace(unit="unit"))
    )
    monkeypatch.setattr(_optimize, "_run_batched_optimize", _fake_run_batched)
    _optimize.relax_structures_batched(
        [atoms],
        ts_model=object(),
        config=AdsorptionConfig(device="cpu"),
        mode="cell_only",
        frozen_indices_per_system=[[]],
    )
    assert seen_frozen == [[[0, 1]]]


@cpu_mlip_test
def test_atoms_to_sim_state_defaults_missing_charge_and_spin_per_system():
    """FairChem reads charge/spin on every system; absent info keys default to 0."""
    pytest.importorskip("torch_sim")
    torch = pytest.importorskip("torch")

    def _h2(**info: int) -> Atoms:
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8, 8, 8])
        atoms.set_pbc(True)
        atoms.info.update(info)
        return atoms

    def _extras(atoms_or_list: Atoms | list[Atoms]) -> tuple[list[float], list[float]]:
        state = _model._atoms_to_sim_state(
            atoms_or_list, device=torch.device("cpu"), dtype=torch.float64
        )
        return state.charge.tolist(), state.spin.tolist()

    assert _extras(_h2()) == ([0.0], [0.0])
    assert _extras([_h2(charge=-1, spin=2), _h2()]) == ([-1.0, 0.0], [2.0, 0.0])
    assert _extras([_h2(charge=1, spin=1), _h2(charge=0, spin=3)]) == (
        [1.0, 0.0],
        [1.0, 3.0],
    )


def test_torchsim_calculator_from_precomputed_and_matches_setup(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = _make_atoms_with_cell()[:4]
    atoms.set_constraint()
    forces = np.full((4, 3), 0.25)
    calc = TorchSimCalculator.from_precomputed(
        object(),
        atoms,
        energy=-19.0,
        forces=forces,
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
    )
    atoms.set_pbc([True, True, False])
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-19.0)
    np.testing.assert_allclose(atoms.get_forces(), forces)

    assert calc.matches_setup("uma-s-1p1", "cpu", "oc20")
    assert not calc.matches_setup("uma-s-1p2", "cpu", "oc20")
    assert not calc.matches_setup("uma-s-1p1", "cpu", "oc20", require_stress=True)
    monkeypatch.setattr(
        "metalsurfer.optimization._model._resolve_device",
        lambda d: "cpu" if str(d).startswith("cuda") else d,
    )
    assert calc.matches_setup("uma-s-1p1", "cuda", "oc20")


def test_torchsim_calculator_error_handling(monkeypatch: pytest.MonkeyPatch):
    empty_calc = TorchSimCalculator(object())
    with pytest.raises(OptimizationError, match="no 'energy' result"):
        empty_calc.get_potential_energy()

    monkeypatch.setattr(_deps, "ts", None)
    with pytest.raises(DependencyMissingError, match="torch-sim"):
        empty_calc.calculate(_make_atoms_with_cell()[:3])

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda **_k: [{"potential_energy": _FakeTensor([[float("nan")]])}]
        ),
    )
    with pytest.raises(OptimizationError, match="non-finite energy"):
        TorchSimCalculator(object()).calculate(_make_atoms_with_cell()[:3])

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda **_k: [{"potential_energy": _FakeTensor([[-5.0]])}]
        ),
    )
    calc = TorchSimCalculator(object())
    atoms = _make_atoms_with_cell()[:3]
    with pytest.raises(OptimizationError, match="no 'forces'"):
        calc.get_forces(atoms)


def test_batch_static_forwards_extras_and_uses_binning_autobatcher_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(_deps, "ts", None)
    with pytest.raises(DependencyMissingError, match="torch-sim-atomistic"):
        batch_static([_make_atoms_with_cell()[:3]], ts_model=object())

    seen: dict[str, Any] = {}
    fake_binning = _make_recording_batcher(
        seen_kwargs=seen.setdefault("binning_kwargs", {}), default_scaler=512.0
    )

    def _fake_atoms_to_state(atoms_list: list[Atoms], **kwargs: Any) -> Any:
        _ = kwargs
        state = _FakeSimState(atoms_list)
        seen["state"] = state
        return state

    def _static(
        system: Any, model: Any, autobatcher: Any = False
    ) -> list[dict[str, _FakeTensor]]:
        _ = model
        seen["autobatcher"] = autobatcher
        items = system.items if hasattr(system, "items") else system
        return [_fake_ts_result(-1.0 - i, len(a))[0] for i, a in enumerate(items)]

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(atoms_to_state=_fake_atoms_to_state, static_fn=_static),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    monkeypatch.setattr(_deps, "BinningAutoBatcher", fake_binning)

    assert batch_static([], ts_model=object()) == []

    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    a1, a2 = _make_atoms_with_cell()[:3], _make_atoms_with_cell()[:4]
    a1.info["charge"] = 1
    a2.info["charge"] = 0
    a1.info["spin"] = 2
    a2.info["spin"] = 1
    out = batch_static([a1, a2], ts_model=cuda_model, max_memory_padding=0.6)
    assert len(out) == 2
    assert out[0][0] == pytest.approx(-1.0)
    assert out[1][1] is not None and out[1][1].shape == (4, 3)
    assert seen["state"]._system_extras == {"charge": [1.0, 0.0], "spin": [2.0, 1.0]}
    assert isinstance(seen["autobatcher"], fake_binning)
    key = _optimize._scaler_key(
        cuda_model,
        device="cuda:0",
        padding=0.6,
        mode="static",
        periodic_3d=True,
        optimizer_name="none",
    )
    assert _cached_scaler(key) == 512.0
    # 3D optimize and 0D isolated keys stay segregated from static cache entry.
    assert (
        _cached_scaler(
            _optimize._scaler_key(
                cuda_model, device="cuda:0", padding=0.6, optimizer_name="fire"
            )
        )
        is None
    )
    # Explicit max_memory_padding overrides config.autobatcher_max_memory_padding.
    seen["binning_kwargs"].clear()
    batch_static(
        [a1, a2],
        ts_model=cuda_model,
        max_memory_padding=0.35,
        config=AdsorptionConfig(autobatcher_max_memory_padding=0.1),
    )
    assert seen["binning_kwargs"]["max_memory_padding"] == pytest.approx(0.35)


@pytest.mark.parametrize("mode", ["full", "cell_only"])
def test_relax_structures_batched_rejects_cell_modes_without_stress(mode: str):
    """Cell-relaxing modes require a model with compute_stress enabled."""
    atoms = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6, 3.6, 3.6], pbc=True
    )
    with pytest.raises(ValueError, match="compute_stress=False"):
        _optimize.relax_structures_batched(
            [atoms],
            ts_model=SimpleNamespace(compute_stress=False),
            config=AdsorptionConfig(device="cpu"),
            mode=mode,  # type: ignore[arg-type]
        )


def test_setup_torchsim_model_installs_jit_script_noop_before_fairchem_import(
    monkeypatch: pytest.MonkeyPatch,
):
    """PyTorch 2.13+ shim for torch.jit.script is installed prior to FairChem import."""
    import builtins

    fake_jit = SimpleNamespace()
    fake_torch = SimpleNamespace(
        jit=fake_jit,
        device=lambda d: d,
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setattr(_deps, "torch", fake_torch)
    monkeypatch.setattr(_deps, "ts", object())
    monkeypatch.delitem(sys.modules, "torch_sim.models.fairchem", raising=False)

    order: list[str] = []
    real_import = builtins.__import__

    class _FakeFC:
        def __init__(self, **_kw: Any) -> None:
            pass

    fairchem_mod: Any = types.ModuleType("torch_sim.models.fairchem")
    fairchem_mod.FairChemModel = _FakeFC

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch_sim.models.fairchem":
            assert callable(getattr(fake_jit, "script", None))
            # Verify both @torch.jit.script and @torch.jit.script() decorator forms.
            sample = lambda x: x  # noqa: E731
            assert fake_jit.script(sample) is sample
            assert fake_jit.script()(sample) is sample
            order.append("import_fairchem")
            return fairchem_mod
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    model = _model.setup_torchsim_model("uma-s-1p2", "cpu")
    assert isinstance(model, _FakeFC)
    assert order == ["import_fairchem"]


# ---------------------------------------------------------------------------
# Parallel capacity estimation & unified _run_batched_optimize
# ---------------------------------------------------------------------------


def test_estimate_parallel_relaxation_capacity_caches_and_reuses_scaler(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = _make_atoms_with_cell()
    config = AdsorptionConfig(autobatcher_max_memory_padding=0.5)

    monkeypatch.setattr(_deps, "ts", None)
    cap_missing = estimate_parallel_relaxation_capacity(
        object(), atoms, config, frozen_indices=[]
    )
    assert cap_missing == _optimize.ParallelCapacity(
        n_systems=1, max_memory_scaler=None
    )

    probe_calls = {"n": 0}

    def _fake_probe(*_args: Any, **_kwargs: Any) -> int:
        probe_calls["n"] += 1
        return 10

    _patch_capacity_probe(
        monkeypatch,
        probe_fn=_fake_probe,
        patch_torch=True,
    )

    model = SimpleNamespace(device="cuda:0", dtype="float32")
    cap1 = estimate_parallel_relaxation_capacity(
        model, atoms, config, frozen_indices=[0, 1]
    )
    assert cap1 == _optimize.ParallelCapacity(
        n_systems=5, max_memory_scaler=5.0 * len(atoms)
    )
    assert probe_calls["n"] == 1

    # Larger system (e.g. next saturation step) reuses cached scaler without re-probing!
    bigger = atoms.repeat((1, 1, 2))
    bigger.set_pbc([True, True, True])
    cap2 = estimate_parallel_relaxation_capacity(
        model, bigger, config, frozen_indices=[0, 1]
    )
    assert probe_calls["n"] == 1
    assert cap2.n_systems == 2
    assert cap2.max_memory_scaler == cap1.max_memory_scaler

    # Explicit config scaler overrides cached scaler without probing.
    explicit_cfg = AdsorptionConfig(
        autobatcher_max_memory_scaler=1200.0, autobatcher_max_memory_padding=0.5
    )
    cap_explicit = estimate_parallel_relaxation_capacity(
        model, atoms, explicit_cfg, frozen_indices=[]
    )
    assert cap_explicit.n_systems == int(1200.0 // len(atoms))
    assert cap_explicit.max_memory_scaler == 1200.0


def test_estimate_parallel_relaxation_capacity_error_branches(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = _make_atoms_with_cell()
    monkeypatch.setattr(_deps, "ts", _make_fake_ts())
    monkeypatch.setattr(_deps, "ts_constraints", SimpleNamespace(FixAtoms=MagicMock()))

    cuda_model = SimpleNamespace(device="cuda")
    with pytest.raises(OptimizationError, match="Invalid representative_atoms length"):
        estimate_parallel_relaxation_capacity(
            cuda_model,
            Atoms(cell=[10, 10, 10], pbc=True),
            AdsorptionConfig(autobatcher_max_memory_scaler=100.0),
            frozen_indices=[],
        )

    monkeypatch.setattr(
        _optimize,
        "_build_constrained_sim_state",
        lambda *_a, **_k: SimpleNamespace(),
    )
    monkeypatch.setattr(
        _deps,
        "determine_max_batch_size",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("probe OOM")),
    )
    fallback = estimate_parallel_relaxation_capacity(
        cuda_model, atoms, AdsorptionConfig(), frozen_indices=[]
    )
    assert fallback.n_systems == 1
    assert fallback.max_memory_scaler is None

    monkeypatch.setattr(
        _optimize,
        "_build_constrained_sim_state",
        lambda *_a, **_k: (_ for _ in ()).throw(
            DependencyMissingError("torch-sim", "capacity_probe")
        ),
    )
    with pytest.raises(DependencyMissingError, match="capacity_probe"):
        estimate_parallel_relaxation_capacity(
            cuda_model, atoms, AdsorptionConfig(), frozen_indices=[]
        )


def test_unpack_per_system_forces_contiguous_unsorted_and_errors():
    forces = np.arange(24, dtype=float).reshape(8, 3)
    state_contig = SimpleNamespace(
        forces=_FakeTensor(forces),
        system_idx=_FakeTensor([0, 0, 0, 1, 1, 1, 1, 1]),
    )
    out = _optimize._unpack_per_system_forces(state_contig, [3, 5])
    assert out[0] is not None and out[1] is not None
    assert [out[0].shape, out[1].shape] == [(3, 3), (5, 3)]
    np.testing.assert_allclose(out[0], forces[:3])
    np.testing.assert_allclose(out[1], forces[3:])

    # Unsorted system_idx is stably reordered per system.
    perm = np.array([1, 0, 1, 0, 1, 0, 1, 1])
    state_perm = SimpleNamespace(
        forces=_FakeTensor(forces),
        system_idx=_FakeTensor(perm),
    )
    out_perm = _optimize._unpack_per_system_forces(state_perm, [3, 5])
    assert out_perm[0] is not None and out_perm[1] is not None
    np.testing.assert_allclose(out_perm[0], forces[perm == 0])
    np.testing.assert_allclose(out_perm[1], forces[perm == 1])

    # Single system without system_idx works; multi-system without system_idx raises.
    single = SimpleNamespace(forces=_FakeTensor(forces[:4]), system_idx=None)
    assert _optimize._unpack_per_system_forces(single, [4])[0] is not None
    multi_no_idx = SimpleNamespace(forces=_FakeTensor(forces), system_idx=None)
    with pytest.raises(OptimizationError, match="no system_idx"):
        _optimize._unpack_per_system_forces(multi_no_idx, [3, 5])

    with pytest.raises(OptimizationError, match="do not match output atom counts"):
        _optimize._unpack_per_system_forces(state_contig, [4, 4])


@cpu_mlip_test
def test_make_convergence_fn_retires_nonfinite_states_early(
    monkeypatch: pytest.MonkeyPatch,
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_deps, "torch", torch)

    conv = _optimize._make_convergence_fn(
        _make_fake_ts(
            convergence_fn=lambda force_tol, include_cell_forces=False: (
                lambda state, _last_e=None: torch.zeros(
                    state.energy.shape, dtype=torch.bool, device=state.energy.device
                )
            )
        ),
        fmax=0.05,
    )
    state = SimpleNamespace(
        energy=torch.tensor([-10.0, float("nan"), -12.0], dtype=torch.float64),
        forces=torch.tensor(
            [
                [0.1, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, float("nan"), 0.0],
                [0.1, 0.0, 0.0],
            ],
            dtype=torch.float64,
        ),
        system_idx=torch.tensor([0, 0, 1, 2, 2], dtype=torch.long),
    )
    res = conv(state, None)
    # System 0 healthy, system 1 NaN energy, system 2 one atom NaN force.
    assert res.tolist() == [False, True, True]


def test_torchsim_calculator_pbc_check_state_and_atomic_results(
    monkeypatch: pytest.MonkeyPatch,
):
    from metalsurfer.optimization._model import TorchSimCalculator

    slab_xy = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.diag([5.0, 5.0, 10.0]),
        pbc=[True, True, False],
    )
    slab_3d = slab_xy.copy()
    slab_3d.set_pbc([True, True, True])
    wire_z = slab_xy.copy()
    wire_z.set_pbc([False, False, True])

    calc = TorchSimCalculator(object())
    calc.atoms = slab_xy.copy()
    assert "pbc" not in calc.check_state(slab_3d)
    assert "pbc" in calc.check_state(wire_z)

    # Non-finite forces must not leave self.results["energy"] poisoned.
    fake_ts = SimpleNamespace(
        static=lambda **_k: [
            {
                "potential_energy": _FakeTensor([-1.5]),
                "forces": _FakeTensor([[0.0, float("nan"), 0.0]]),
            }
        ]
    )
    monkeypatch.setattr(_deps, "ts", fake_ts)
    monkeypatch.setattr(
        "metalsurfer.optimization._model._atoms_to_sim_state",
        lambda *_a, **_k: object(),
    )
    with pytest.raises(OptimizationError, match="non-finite forces"):
        calc.calculate(slab_3d)
    assert calc.results == {}
    assert calc.atoms is None


def test_optimize_adsorbate_slab_batched_oom_retry_and_fixatoms_restoration(
    monkeypatch: pytest.MonkeyPatch,
):
    seen_scalers: list[float | None] = []
    state_refs: list[weakref.ref[Any]] = []
    calls = {"n": 0}

    def _fake_atoms_to_state(items: Any, **_kwargs: Any) -> _FakeSimState:
        st = _FakeSimState([items] if isinstance(items, Atoms) else list(items))
        state_refs.append(weakref.ref(st))
        return st

    def _optimize_oom(**kwargs: Any) -> _FakeFinalBatch:
        calls["n"] += 1
        st: _FakeSimState = kwargs["system"]
        assert len(st.constraints) == 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return _FakeFinalBatch(
            st.items, energies=[-12.0, float("nan")], clear_constraints=True
        )

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(atoms_to_state=_fake_atoms_to_state, optimize_fn=_optimize_oom),
    )
    monkeypatch.setattr(
        _deps,
        "torch",
        _fake_torch(
            tensor_fn=lambda vals, dtype=None, device=None: (vals, dtype, device)
        ),
    )
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )
    monkeypatch.setattr(
        _deps,
        "InFlightAutoBatcher",
        _make_recording_batcher(seen_scalers=seen_scalers, default_scaler=320.0),
    )

    slab = _make_atoms_with_cell()
    slab.set_constraint(FixAtoms(indices=[0, 2, 4]))
    combined = [slab.copy(), slab.copy()]
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    key = _optimize._scaler_key(
        cuda_model, device="cuda:0", padding=0.5, optimizer_name="fire"
    )
    _optimize._record_scaler(key, 999.0, ts_model=cuda_model)

    out = optimize_adsorbate_slab_batched(
        combined,
        slab,
        ts_model=cuda_model,
        config=AdsorptionConfig(device="cuda", relaxation_steps=8),
    )
    gc.collect()
    assert calls["n"] == 2
    assert seen_scalers == [999.0, 499.5]
    assert _cached_scaler(key) == pytest.approx(499.5)
    assert state_refs[0]() is None
    assert len(out) == 2
    assert out[0] is not None and out[1] is None
    assert frozen_indices_from_constraints(out[0]) == [0, 2, 4]
    assert out[0].get_potential_energy() == pytest.approx(-12.0)


def test_optimize_isolated_and_relax_structures_batched(
    monkeypatch: pytest.MonkeyPatch,
):
    captured_opt: dict[str, Any] = {}

    def _conv(force_tol: float, include_cell_forces: bool = False):
        captured_opt["include_cell_forces"] = include_cell_forces
        _ = force_tol
        return lambda *_a: True

    def _opt(**kwargs: Any) -> _FakeFinalBatch:
        captured_opt.update(kwargs)
        items = kwargs["system"]
        item_list = [items] if isinstance(items, Atoms) else list(items)
        return _FakeFinalBatch(
            item_list, energies=[-3.0 - i for i in range(len(item_list))]
        )

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(optimize_fn=_opt, convergence_fn=_conv, with_cell_filter=True),
    )
    monkeypatch.setattr(_deps, "torch", None)

    c1 = Atoms("H2", positions=[[0, 0, 0], [0.75, 0, 0]], pbc=False)
    iso = optimize_isolated_molecules_batched(
        [c1, c1.copy()],
        ts_model=SimpleNamespace(device="cpu", dtype="float32"),
        steps=5,
        config=AdsorptionConfig(device="cpu"),
    )
    assert len(iso) == 2
    assert captured_opt["include_cell_forces"] is False
    assert "init_kwargs" not in captured_opt

    slab3d = _make_atoms_with_cell()
    relaxed = _optimize.relax_structures_batched(
        [slab3d],
        SimpleNamespace(device="cpu", dtype="float32"),
        config=AdsorptionConfig(device="cpu"),
        mode="full",
        optimizer_name="lbfgs",
        fmax=0.03,
        steps=6,
    )
    assert len(relaxed) == 1 and relaxed[0] is not None
    assert captured_opt["include_cell_forces"] is True
    assert captured_opt["init_kwargs"] == {"cell_filter": "unit_cell_filter"}


def test_torchsim_calculator_check_state_invalidates_on_charge_and_spin(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = _make_atoms_with_cell()[:4]
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    calls = {"n": 0}

    def _static(system: Any, model: Any) -> list[dict[str, _FakeTensor]]:
        _ = (system, model)
        calls["n"] += 1
        return _fake_ts_result(-10.0 - calls["n"], 4)

    monkeypatch.setattr(_deps, "ts", _make_fake_ts(static_fn=_static))
    calc = TorchSimCalculator(object())
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-11.0)
    assert calls["n"] == 1

    # Unchanged charge/spin stays cached.
    assert calc.check_state(atoms) == []
    # Mutating charge or spin appends "info" and triggers recalculation.
    atoms.info["charge"] = -1
    assert "info" in calc.check_state(atoms)
    assert atoms.get_potential_energy() == pytest.approx(-12.0)
    assert calls["n"] == 2

    atoms.info["spin"] = 3
    assert "info" in calc.check_state(atoms)
    assert atoms.get_potential_energy() == pytest.approx(-13.0)
    assert calls["n"] == 3


def _patch_fake_torchsim_batch_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    nan_second: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
    """Patch TorchSim batching deps with recording autobatchers for scaler-clamping tests."""
    seen_binning: dict[str, Any] = {}
    seen_inflight: dict[str, Any] = {}
    seen_constraints: list[Any] = []

    def _opt_info(**kwargs: Any) -> _FakeFinalBatch:
        st: _FakeSimState = kwargs["system"]
        seen_constraints.append(list(st.constraints))
        energies = [-5.0 - i for i in range(len(st.items))]
        if nan_second and len(energies) > 1:
            energies[1] = float("nan")
        return _FakeFinalBatch(st.items, energies=energies, clear_info=True)

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            atoms_to_state=lambda items, **_kw: _FakeSimState(
                [items] if isinstance(items, Atoms) else list(items)
            ),
            static_fn=lambda system, model, autobatcher=False: [
                _fake_ts_result(-1.0, len(a))[0] for a in system.items
            ],
            optimize_fn=_opt_info,
            with_cell_filter=True,
        ),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )
    monkeypatch.setattr(
        _deps, "BinningAutoBatcher", _make_recording_batcher(seen_kwargs=seen_binning)
    )
    monkeypatch.setattr(
        _deps,
        "InFlightAutoBatcher",
        _make_recording_batcher(seen_kwargs=seen_inflight),
    )
    return seen_binning, seen_inflight, seen_constraints


def test_optimization_package_reexports():
    from metalsurfer.optimization import (
        ParallelCapacity,
        relax_structures_batched,
        setup_single_model,
    )

    assert ParallelCapacity is _optimize.ParallelCapacity
    assert relax_structures_batched is _optimize.relax_structures_batched
    assert setup_single_model is _model.setup_single_model


def test_batch_static_clamps_stale_scaler_and_rejects_none_model(
    monkeypatch: pytest.MonkeyPatch,
):
    seen_binning, _, _ = _patch_fake_torchsim_batch_env(monkeypatch)
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    slab = _make_atoms_with_cell()
    static_key = _optimize._scaler_key(
        cuda_model,
        device="cuda:0",
        padding=0.5,
        mode="static",
        periodic_3d=True,
        optimizer_name="none",
    )
    _optimize._record_scaler(static_key, 2.0, ts_model=cuda_model)
    batch_static([slab, slab.copy()], cuda_model, max_memory_padding=0.5)
    assert seen_binning["max_memory_scaler"] == float(len(slab))
    assert seen_binning["max_atoms_to_try"] == 5_000

    with pytest.raises(ValueError, match="ts_model"):
        batch_static([slab], None)


def test_relax_structures_batched_rejects_invalid_mode():
    slab = _make_atoms_with_cell()
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    with pytest.raises(ValueError, match="Unknown relaxation mode"):
        _optimize.relax_structures_batched(
            [slab],
            cuda_model,
            config=AdsorptionConfig(device="cuda"),
            mode="bogus",  # type: ignore[arg-type]
        )


def test_relax_structures_batched_clamps_stale_scaler_preserves_info_and_drops_nonfinite(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    _, seen_inflight, seen_constraints = _patch_fake_torchsim_batch_env(
        monkeypatch, nan_second=True
    )
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    slab = _make_atoms_with_cell()
    slab.info["charge"] = -1
    slab.info["spin"] = 2

    opt_key = _optimize._scaler_key(
        cuda_model,
        device="cuda:0",
        padding=0.5,
        mode="optimize",
        periodic_3d=True,
        include_cell_forces=True,
        optimizer_name="lbfgs",
    )
    _optimize._record_scaler(opt_key, 2.0, ts_model=cuda_model)
    with caplog.at_level(logging.WARNING):
        res = _optimize.relax_structures_batched(
            [slab, slab.copy()],
            cuda_model,
            config=AdsorptionConfig(device="cuda"),
            mode="cell_only",
            optimizer_name="lbfgs",
            steps=4,
            context="slab_cell",
        )
    assert seen_inflight["max_memory_scaler"] == float(len(slab))
    assert seen_constraints[-1] == [("FixAtoms", list(range(2 * len(slab))))]
    assert res[0] is not None and res[1] is None
    assert res[0][0].info["charge"] == -1
    assert res[0][0].info["spin"] == 2
    assert "non-finite slab_cell energy" in caplog.text


def test_validate_frozen_indices_deduplicates():
    slab = _make_atoms_with_cell()
    assert _optimize._normalize_frozen_indices([slab], [[0, 1, 0, 1]]) == (
        [0, 1],
        [(0, 1)],
    )


def test_finalize_batch_result_drops_nonfinite_positions():
    slab = _make_atoms_with_cell()
    bad_pos = slab.copy()
    bad_pos.positions[0, 0] = float("nan")
    bad_res = _optimize._BatchOptimizeResult(
        [bad_pos], np.array([-1.0]), [None], "cpu", converged=[False]
    )
    assert _optimize._finalize_batch_result(
        bad_res, label="test", fmax=0.05, steps=1
    ) == [None]


def test_device_key_normalization():
    assert _model._device_key("CUDA:0") == "cuda:0"
    assert _model._device_key("CPU") == "cpu"
    assert _model._device_key("cuda:007") == "cuda:7"
    assert _model._device_key("CUDA:00") == "cuda:0"
    assert _model._device_key("cuda:07") == _model._device_key("cuda:7")


# ---------------------------------------------------------------------------
# Live MLIP + TorchSim 0.7 CPU integration tests
# ---------------------------------------------------------------------------


@cpu_mlip_test
@pytest.mark.hf_model
def test_real_uma_torchsim_07_single_point_and_batched_optimize():
    from scipy.spatial.transform import Rotation as _Rot

    calculator, ts_model = load_uma("uma-s-1p1", "cpu", "oc20")
    assert isinstance(calculator, TorchSimCalculator)

    atoms = _make_atoms_with_cell()
    atoms.calc = calculator
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert np.isfinite(energy)
    assert forces.shape == (len(atoms), 3)
    assert np.linalg.norm(forces.sum(axis=0)) < 1e-2

    rot = _Rot.from_euler("z", 30.0, degrees=True).as_matrix()
    rotated = atoms.copy()
    rotated.set_positions(rotated.get_positions() @ rot.T)
    rotated.set_cell(np.asarray(rotated.get_cell(), dtype=float) @ rot.T)
    rotated.calc = calculator
    assert np.allclose(rotated.get_forces(), forces @ rot.T, atol=1e-2)

    water = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.98, 0.0, 0.0], [-0.25, 0.95, 0.0]],
        pbc=False,
    )
    out = optimize_isolated_molecules_batched(
        [water],
        ts_model,
        fmax=0.1,
        steps=3,
        config=AdsorptionConfig(device="cpu"),
    )
    assert len(out) == 1 and out[0] is not None and np.isfinite(out[0][1])


@gpu_mlip_test
def test_real_uma_gpu_autobatching_and_adatom_prep(tmp_path):
    from metalsurfer.surface_prep import Substrate
    from metalsurfer.surface_prep._surfaces import deposit_adatoms

    clear_autobatcher_cache(drain_cuda=True)
    calculator, ts_model = load_uma("uma-s-1p1", "cuda", "oc20")
    config = AdsorptionConfig(
        model_name="uma-s-1p1",
        task_name="oc20",
        device="cuda",
        relaxation_steps=6,
        slab_relaxation_mode="ionic_only",
        slab_relaxation_steps=4,
    )

    slab = make_slab(nx=2, ny=2, n_layers=2)
    slab.set_pbc([True, True, False])
    deposited = deposit_adatoms(
        Substrate(slab, material_type="slab"),
        "Cu",
        coverage_fraction=0.25,
        calculator=calculator,
        n_variants=3,
        results_dir=str(tmp_path / "gpu_adatoms"),
        config=config,
    )
    assert list(deposited.atoms.get_pbc()) == [True, True, False]
    assert "Cu" in deposited.atoms.get_chemical_symbols()

    work = deposited.atoms.copy()
    work.set_pbc([True, True, True])
    static_out = batch_static([work, work.copy()], ts_model)
    assert len(static_out) == 2
    assert all(np.isfinite(e) for e, _ in static_out)

    cap1 = estimate_parallel_relaxation_capacity(
        ts_model, work, config, frozen_indices=[0, 1]
    )
    assert cap1.n_systems >= 1 and cap1.max_memory_scaler is not None
    cap2 = estimate_parallel_relaxation_capacity(
        ts_model, work, config, frozen_indices=[0, 1]
    )
    assert cap2 == cap1

    relaxed = optimize_adsorbate_slab_batched(
        [work, work.copy()],
        work,
        ts_model,
        config=config,
    )
    assert len(relaxed) == 2
    assert all(r is not None and np.isfinite(r.get_potential_energy()) for r in relaxed)


# ---------------------------------------------------------------------------
# Pre-v1.0.0 hardening regression tests
# ---------------------------------------------------------------------------


def test_calculator_pbc_switch_nonfinite_stress_and_missing_torch(
    monkeypatch: pytest.MonkeyPatch,
):
    atoms = _make_atoms_with_cell()[:4]
    atoms.set_pbc([True, True, True])
    calc = TorchSimCalculator.from_precomputed(
        object(), atoms, energy=-5.0, forces=np.zeros((4, 3))
    )
    # [T,T,T] -> [F,F,F] switches periodic <-> non-periodic -> invalidated.
    atoms_nonpbc = atoms.copy()
    atoms_nonpbc.set_pbc([False, False, False])
    assert "pbc" in calc.check_state(atoms_nonpbc)

    # Non-finite stress raises OptimizationError.
    bad_s = np.eye(3)
    bad_s[0, 0] = float("inf")
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda **_kw: [
                {
                    "potential_energy": _FakeTensor([[-5.0]]),
                    "forces": _FakeTensor(np.zeros((4, 3))),
                    "stress": _FakeTensor(bad_s),
                }
            ]
        ),
    )
    with pytest.raises(OptimizationError, match="non-finite stress"):
        TorchSimCalculator(object()).calculate(atoms)

    # setup_torchsim_model raises DependencyMissingError when torch is None.
    _ensure_torchsim_package(monkeypatch, "torch_sim")
    _ensure_torchsim_package(monkeypatch, "torch_sim.models")
    fairchem_mod: Any = types.ModuleType("torch_sim.models.fairchem")

    class _DummyFC:
        pass

    _DummyFC.__module__ = "torch_sim.models.fairchem"
    fairchem_mod.FairChemModel = _DummyFC
    monkeypatch.setitem(sys.modules, "torch_sim.models.fairchem", fairchem_mod)
    monkeypatch.setattr(_deps, "ts", object())
    monkeypatch.setattr(_deps, "torch", None)
    with pytest.raises(DependencyMissingError, match="torch"):
        _model.setup_torchsim_model("uma-s-1p2", "cpu")

    # TorchSimCalculator.check_state tracks normalized charge/spin and flags invalid values.
    base = _make_atoms_with_cell()[:2]
    calc = TorchSimCalculator.from_precomputed(
        object(), base, energy=-1.0, forces=np.zeros((2, 3))
    )
    same_str = base.copy()
    same_str.info["charge"] = "0"
    assert calc.check_state(same_str) == []
    for bad in ("", False, np.bool_(False), np.array([0, 1])):
        bad_atoms = base.copy()
        bad_atoms.info["charge"] = bad
        assert "info" in calc.check_state(bad_atoms)


def test_atoms_to_sim_state_none_extra_and_optimize_guards(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    seen_extras_maps: list[Any] = []

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            atoms_to_state=lambda items, **kw: (
                seen_extras_maps.append(kw.get("system_extras_map"))
                or _FakeSimState(
                    [items] if isinstance(items, Atoms) else list(items), device="cpu"
                )
            )
        ),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )

    a1, a2 = _make_atoms_with_cell()[:3], _make_atoms_with_cell()[:3]
    a1.info["charge"] = None
    a2.info["charge"] = 1
    a1.info["spin"] = 2
    a2.info["spin"] = 3
    st = _model._atoms_to_sim_state([a1, a2], device="cpu", dtype="float32")
    assert st._system_extras["charge"] == [0.0, 1.0]
    assert st._system_extras["spin"] == [2.0, 3.0]

    # _build_constrained_sim_state rejects out-of-range frozen indices.
    with pytest.raises(ValueError, match="out of range"):
        _optimize._build_constrained_sim_state(
            [a1, a2],
            ts_model=SimpleNamespace(dtype="float32"),
            device="cpu",
            frozen_indices_per_system=[[0, 3], []],
        )
    with pytest.raises(ValueError, match="out of range"):
        _optimize._build_constrained_sim_state(
            [a1],
            ts_model=SimpleNamespace(dtype="float32"),
            device="cpu",
            frozen_indices_per_system=[[-1]],
        )

    # _clip_frozen_indices_to_slab warns with [0, slab_size) bounds.
    with caplog.at_level(logging.WARNING):
        assert _optimize._clip_frozen_indices_to_slab([-1, 0, 5], slab_size=3) == [0]
    assert "[0, 3)" in caplog.text

    # _unpack_per_system_forces warns on unexpected shape.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        bad = SimpleNamespace(forces=_FakeTensor(np.zeros((2, 3))), system_idx=None)
        assert _optimize._unpack_per_system_forces(bad, [4]) == [None]
    assert "Unexpected batched forces shape" in caplog.text

    # _run_batched_optimize guards empty systems.
    empty_res = _optimize._run_batched_optimize(
        [],
        ts_model=None,
        config=AdsorptionConfig(device="cpu"),
        fmax=0.05,
        max_steps=5,
        context="empty",
    )
    assert (
        empty_res.atoms_list == []
        and empty_res.energy_arr.size == 0
        and empty_res.forces_list == []
    )

    # relax_structures_batched rejects non-periodic systems for cell_only/full.
    mol = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], pbc=False)
    for mode in ("cell_only", "full"):
        with pytest.raises(ValueError, match="requires a periodic structure"):
            _optimize.relax_structures_batched(
                [mol],
                SimpleNamespace(device="cpu", dtype="float32"),
                config=AdsorptionConfig(device="cpu"),
                mode=mode,
            )


def test_backoff_uncached_floor_and_capacity_drain_and_stress_forwarding(
    monkeypatch: pytest.MonkeyPatch,
):
    # Backoff with failed=None records the max_n_atoms floor cap and scaler so
    # subsequent batches do not repeatedly OOM.
    key = _optimize._ScalerKey(model_id=999, device="cuda:0", padding=0.5)
    calls = {"n": 0}

    def _invoke(batcher: Any) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return f"ok:{batcher.max_memory_scaler}"

    try:
        res = _optimize._invoke_with_autobatcher_backoff(
            _invoke,
            make_batcher=lambda s: SimpleNamespace(max_memory_scaler=s),
            key=key,
            seeded_scaler=None,
            max_n_atoms=12,
            ts_model=None,
            record_cache=True,
            context="test_backoff",
        )
        assert res == "ok:12.0"
        assert _cached_scaler(key) == pytest.approx(12.0)
        assert _optimize._BACKOFF_SCALER_CAPS.get(key) == pytest.approx(12.0)
    finally:
        clear_autobatcher_cache()

    # estimate_parallel_relaxation_capacity drains CUDA in finally.
    drain_calls = {"n": 0}
    monkeypatch.setattr(
        _optimize,
        "_drain_cuda",
        lambda: drain_calls.__setitem__("n", drain_calls["n"] + 1),
    )
    _patch_capacity_probe(
        monkeypatch,
        probe_fn=lambda *_a, **_k: 4,
    )
    estimate_parallel_relaxation_capacity(
        SimpleNamespace(device="cuda:0", dtype="float32"),
        _make_atoms_with_cell(),
        AdsorptionConfig(autobatcher_max_memory_padding=0.5),
        frozen_indices=[],
    )
    assert drain_calls["n"] == 1

    # optimize_adsorbate_slab_batched forwards ts_model.compute_stress to from_precomputed.
    slab = _make_atoms_with_cell()
    monkeypatch.setattr(
        _optimize,
        "_run_batched_optimize",
        lambda items, **_kw: _optimize._BatchOptimizeResult(
            [a.copy() for a in items],
            np.array([-10.0]),
            [np.zeros((len(items[0]), 3))],
            "cpu",
            converged=[True],
            max_ionic_forces=[0.0],
            max_cell_forces=[None],
        ),
    )
    model_with_stress = SimpleNamespace(
        device="cpu", dtype="float32", compute_stress=True
    )
    relaxed = optimize_adsorbate_slab_batched(
        [slab.copy()],
        slab,
        ts_model=model_with_stress,
        config=AdsorptionConfig(device="cpu"),
    )
    assert relaxed[0] is not None
    assert isinstance(relaxed[0].calc, TorchSimCalculator)
    assert relaxed[0].calc._compute_stress is True


def test_missing_torch_sim_cpu_capacity_backoff_cap_and_empty_static(monkeypatch):
    err = _deps.missing_torch_sim("test_feature")
    assert err.dependency == "torch-sim-atomistic"
    assert "pip install torch-sim-atomistic" in str(err)

    slab = _make_atoms_with_cell()
    monkeypatch.setattr(_deps, "ts", _make_fake_ts())
    monkeypatch.setattr(_deps, "ts_constraints", SimpleNamespace(FixAtoms=object))
    monkeypatch.setattr(
        _deps,
        "determine_max_batch_size",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no CPU probe")),
    )
    cap = estimate_parallel_relaxation_capacity(
        SimpleNamespace(device="cpu"),
        slab,
        AdsorptionConfig(device="cpu"),
        frozen_indices=[],
    )
    assert cap.n_systems == 1 and cap.max_memory_scaler is None

    # Configured OOM backoff cap persists across subsequent batches.
    model = SimpleNamespace(device="cuda")
    cfg = AdsorptionConfig(autobatcher_max_memory_scaler=400.0)
    seen_scalers: list[float | None] = []
    fake_batcher = _make_recording_batcher(seen_scalers=seen_scalers)

    def _invoke(batcher):
        if batcher.max_memory_scaler > 250.0:
            raise RuntimeError("CUDA out of memory")
        return "ok"

    for _ in range(2):
        make_ab, key, seeded, max_n = _optimize._prepare_autobatcher(
            fake_batcher,
            ts_model=model,
            items=[slab, slab],
            device="cuda",
            padding=0.8,
            mode="optimize",
            context="test",
            optimizer_name="fire",
            config=cfg,
        )
        assert (
            _optimize._invoke_with_autobatcher_backoff(
                _invoke,
                make_batcher=make_ab,
                key=key,
                seeded_scaler=seeded,
                max_n_atoms=max_n,
                ts_model=model,
                record_cache=False,
                context="test",
            )
            == "ok"
        )
    assert seen_scalers == [400.0, 200.0, 200.0]

    # Empty ts.static result leaves TorchSimCalculator.atoms=None and results={}.
    monkeypatch.setattr(_deps, "ts", SimpleNamespace(static=lambda **_k: []))
    monkeypatch.setattr(_model, "_atoms_to_sim_state", lambda *_a, **_k: object())
    calc = TorchSimCalculator(SimpleNamespace(device="cpu"))
    with pytest.raises(OptimizationError, match="empty result list"):
        calc.calculate(slab, ["energy"], ["positions"])
    assert calc.atoms is None and calc.results == {}


def test_cuda_device_key_and_matches_setup_canonicalize_cuda_zero(monkeypatch):
    """'cuda' and 'cuda:0' match across TorchSimCalculator.matches_setup and _scaler_key."""
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, current_device=lambda: 0)
    )
    monkeypatch.setattr(_deps, "torch", fake_torch)
    assert _model._device_key("cuda") == "cuda:0"
    assert _model._device_key("cuda:1") == "cuda:1"
    calc = TorchSimCalculator(
        SimpleNamespace(device="cuda:0"),
        model_name="uma-s-1p1",
        device="cuda:0",
        task_name="oc20",
    )
    assert calc.matches_setup("uma-s-1p1", "cuda", "oc20")
    assert not calc.matches_setup("uma-s-1p1", "cuda:1", "oc20")


def test_estimate_parallel_capacity_rejects_non_positive_probe(monkeypatch):
    """Non-positive determine_max_batch_size results fall back without polluting cache."""
    _optimize.clear_autobatcher_cache(drain_cuda=False)
    slab = make_slab()
    slab.set_pbc([True, True, True])
    model = SimpleNamespace(device="cuda:0", dtype=None)
    _patch_capacity_probe(
        monkeypatch,
        probe_fn=lambda *_a, **_k: 0,
    )
    monkeypatch.setattr(
        _optimize, "_build_constrained_sim_state", lambda *_a, **_k: object()
    )
    monkeypatch.setattr(_optimize, "_drain_cuda", lambda: None)

    cap = _optimize.estimate_parallel_relaxation_capacity(
        model, slab, AdsorptionConfig(device="cuda"), frozen_indices=()
    )
    assert cap.n_systems == 1
    assert not _optimize._SCALER_CACHE

    # _valid_positive_scaler accepts NumPy numeric scalars and rejects np.bool_.
    assert _optimize._valid_positive_scaler(np.int64(12)) == 12.0
    assert _optimize._valid_positive_scaler(np.float32(2.5)) == pytest.approx(2.5)
    assert _optimize._valid_positive_scaler(np.bool_(True)) is None

    # _batch_energies_to_numpy raises OptimizationError instead of returning None on failure.
    class _BadTensor:
        def detach(self):
            raise RuntimeError("cuda device-side assert")

    with pytest.raises(OptimizationError, match="cuda device-side assert"):
        _optimize._batch_energies_to_numpy(_BadTensor())

    # clear_autobatcher_cache detaches and clears weakref finalizers.
    class _TrackedModel:
        device = "cuda:0"
        dtype = "float32"

    tracked = _TrackedModel()
    k_fin = _optimize._scaler_key(
        tracked, device="cuda:0", padding=0.5, optimizer_name="fire"
    )
    _optimize._record_scaler(k_fin, 256.0, ts_model=tracked)
    assert id(tracked) in _optimize._MODEL_FINALIZERS
    _optimize.clear_autobatcher_cache()
    assert not _optimize._MODEL_FINALIZERS


def test_capacity_probe_errors_cache_eviction_and_force_unpack_guards(monkeypatch):
    """Cover _is_capacity_probe_error, bounded cache eviction, _pop_scaler, and force shape guard."""
    assert _optimize._is_capacity_probe_error(MemoryError())
    assert _optimize._is_capacity_probe_error(OSError("cannot allocate"))
    assert _optimize._is_capacity_probe_error(RuntimeError("CUDA out of memory"))
    assert _optimize._is_capacity_probe_error(RuntimeError("greater than max_metric"))
    assert _optimize._is_capacity_probe_error(RuntimeError("hit oom during step"))
    assert _optimize._is_capacity_probe_error(RuntimeError("OOM: cannot allocate"))
    assert _optimize._is_capacity_probe_error(RuntimeError("GPU (OOM)"))
    assert _optimize._is_capacity_probe_error(RuntimeError("alloc failed"))
    assert not _optimize._is_capacity_probe_error(RuntimeError("unrelated failure"))
    assert not _optimize._is_capacity_probe_error(ValueError("bad value"))

    assert _optimize._pop_scaler(None) is None

    # Eviction removes oldest entry and detaches finalizer when model has no remaining keys.
    _optimize.clear_autobatcher_cache()
    monkeypatch.setattr(_optimize, "_MAX_CACHE_ENTRIES", 2)

    class _M:
        pass

    m1, m2, m3 = _M(), _M(), _M()
    k1 = _optimize._scaler_key(m1, device="cpu", padding=0.5, optimizer_name="fire")
    k2 = _optimize._scaler_key(m2, device="cpu", padding=0.5, optimizer_name="fire")
    k3 = _optimize._scaler_key(m3, device="cpu", padding=0.5, optimizer_name="fire")
    _optimize._record_scaler(k1, 100.0, ts_model=m1)
    _optimize._record_scaler(k2, 200.0, ts_model=m2)
    _optimize._record_scaler(k3, 300.0, ts_model=m3)
    assert _cached_scaler(k1) is None
    assert id(m1) not in _optimize._MODEL_FINALIZERS
    assert _optimize._pop_scaler(k2) == 200.0

    # _unpack_per_system_forces handles missing forces and shape mismatch gracefully.
    assert _optimize._unpack_per_system_forces(
        SimpleNamespace(forces=None), [2, 3]
    ) == [None, None]
    bad_state = SimpleNamespace(forces=np.zeros((2, 3), dtype=float))
    assert _optimize._unpack_per_system_forces(bad_state, [2, 3]) == [None, None]

    # _unpack_static_energy_forces returns float64 forces and rejects non-scalar energy.
    e_ok, f_ok = _model._unpack_static_energy_forces(
        {
            "potential_energy": _FakeTensor(np.array([[-3.5]], dtype=np.float32)),
            "forces": _FakeTensor(np.ones((2, 3), dtype=np.float32)),
        }
    )
    assert e_ok == pytest.approx(-3.5)
    assert f_ok is not None and f_ok.dtype == np.float64
    with pytest.raises(OptimizationError, match="non-scalar energy"):
        _model._unpack_static_energy_forces(
            {"potential_energy": _FakeTensor(np.array([1.0, 2.0]))}
        )
    with pytest.raises(OptimizationError, match="ML model returned no energy"):
        _model._unpack_static_energy_forces(
            {"potential_energy": None}, require_energy=True
        )
    e_missing, _ = _model._unpack_static_energy_forces(
        {"potential_energy": None}, require_energy=False
    )
    assert np.isnan(e_missing)
    with pytest.raises(OptimizationError, match="ML model returned non-finite energy"):
        _model._unpack_static_energy_forces(
            {"potential_energy": _FakeTensor(np.array([float("nan")]))},
            require_finite_energy=True,
        )

    # batch_static pops cached scaler when len(atoms_list) > 1 and all energies are non-finite.
    _optimize.clear_autobatcher_cache()
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    slab = _make_atoms_with_cell()[:3]
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda system, model, autobatcher=False: [
                {
                    "potential_energy": _FakeTensor([[float("nan")]]),
                    "forces": _FakeTensor(np.ones((len(a), 3), dtype=np.float32)),
                }
                for a in system
            ]
        ),
    )
    monkeypatch.setattr(
        _deps, "BinningAutoBatcher", _make_recording_batcher(default_scaler=256.0)
    )
    static_key = _optimize._scaler_key(
        cuda_model,
        device="cuda:0",
        padding=0.5,
        mode="static",
        periodic_3d=True,
        optimizer_name="none",
    )
    out_nan = batch_static(
        [slab, slab.copy()],
        ts_model=cuda_model,
        max_memory_padding=0.5,
        require_energy=False,
        require_finite_energy=False,
    )
    assert len(out_nan) == 2 and all(
        np.isnan(e) and f is not None and f.dtype == np.float64 for e, f in out_nan
    )
    assert _cached_scaler(static_key) is None


def test_calculator_stress_nonperiodic_zero_cell_and_malformed_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    """Non-finite/malformed stress is ignored when unrequested on 0D/zero-cell systems."""
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], pbc=False)
    zero_cell_periodic = Atoms(
        "H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], pbc=True
    )
    boxed = _make_atoms_with_cell()[:2]
    boxed.set_pbc([True, True, True])

    bad_stress = np.full((3, 3), float("nan"))
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda **_kw: [
                {
                    "potential_energy": _FakeTensor([[-2.5]]),
                    "forces": _FakeTensor(np.zeros((2, 3))),
                    "stress": _FakeTensor(bad_stress),
                }
            ]
        ),
    )

    for atoms in (mol, zero_cell_periodic):
        calc = TorchSimCalculator(object(), compute_stress=True)
        atoms_copy = atoms.copy()
        atoms_copy.calc = calc
        assert atoms_copy.get_potential_energy() == pytest.approx(-2.5)
        assert "stress" not in calc.results

    # Explicitly requesting stress still raises OptimizationError on non-finite stress.
    calc_req = TorchSimCalculator(object(), compute_stress=True)
    with pytest.raises(OptimizationError, match="non-finite stress"):
        calc_req.calculate(mol, properties=["energy", "forces", "stress"])

    # Malformed stress shape: ignored on unrequested 0D, wrapped as OptimizationError when requested or boxed periodic.
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda **_kw: [
                {
                    "potential_energy": _FakeTensor([[-2.5]]),
                    "forces": _FakeTensor(np.zeros((2, 3))),
                    "stress": _FakeTensor(np.zeros((6,))),
                }
            ]
        ),
    )
    calc_0d = TorchSimCalculator(object(), compute_stress=True)
    calc_0d.calculate(mol, properties=["energy", "forces"])
    assert calc_0d.results["energy"] == pytest.approx(-2.5)
    assert "stress" not in calc_0d.results

    with pytest.raises(OptimizationError, match="malformed stress tensor shape"):
        TorchSimCalculator(object(), compute_stress=True).calculate(
            mol, properties=["stress"]
        )
    with pytest.raises(OptimizationError, match="malformed stress tensor shape"):
        TorchSimCalculator(object(), compute_stress=True).calculate(
            boxed, properties=["energy", "forces"]
        )


def test_relax_structures_batched_validation_errors_and_cell_force_convergence(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Caller ValueErrors propagate cleanly; unconverged cell_forces emit warning."""
    atoms = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6, 3.6, 20.0], pbc=True
    )
    cfg = AdsorptionConfig(device="cpu")

    with pytest.raises(ValueError, match="Unknown ts_optimizer"):
        _optimize.relax_structures_batched(
            [atoms], object(), config=cfg, optimizer_name="bogus"
        )
    with pytest.raises(ValueError, match="ts_model must not be None"):
        _optimize.relax_structures_batched([atoms], None, config=cfg)
    with pytest.raises(ValueError, match="out of range"):
        _optimize.relax_structures_batched(
            [atoms],
            object(),
            config=cfg,
            mode="ionic_only",
            frozen_indices_per_system=[[99]],
        )
    with pytest.raises(ValueError, match="frozen_indices_per_system length"):
        _optimize.relax_structures_batched(
            [atoms],
            object(),
            config=cfg,
            mode="ionic_only",
            frozen_indices_per_system=[[], []],
        )

    # Cell-force convergence check in relax_structures_batched and _relax_structures_with_torchsim.
    high_cf = np.zeros((1, 3, 3))
    high_cf[0, 0, 0] = 0.25  # norm = 0.25 > fmax=0.05
    fake_ts = _make_fake_ts(
        optimize_fn=lambda **_kw: _CellForceBatch([atoms], high_cf),
    )
    fake_ts.CellFilter = SimpleNamespace(unit="unit")
    monkeypatch.setattr(_deps, "ts", fake_ts)
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )

    with caplog.at_level(logging.WARNING):
        caplog.clear()
        _optimize.relax_structures_batched(
            [atoms],
            SimpleNamespace(device="cpu", dtype="float32", compute_stress=True),
            config=cfg,
            mode="cell_only",
            fmax=0.05,
            steps=5,
            context="porous_cell",
        )
    assert "max cell force 0.2500 > fmax 0.0500" in caplog.text

    from metalsurfer.surface_prep._surfaces import _relax_structures_with_torchsim

    ts_calc = TorchSimCalculator(
        SimpleNamespace(device="cpu", dtype="float32", compute_stress=True),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        _relax_structures_with_torchsim(
            [atoms],
            ts_calc,
            mode="cell_only",
            optimizer_name="lbfgs",
            fmax=0.05,
            steps=5,
            config=cfg,
            context="porous_ts",
        )
    assert "porous_ts TorchSim relaxation did not converge" in caplog.text
    assert "max cell force 0.2500 > fmax 0.0500" in caplog.text


def test_run_batched_optimize_deepcopies_info_and_batch_static_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    """_run_batched_optimize deep-copies Atoms.info; batch_static validates padding & device."""
    atoms = _make_atoms_with_cell()[:2]
    atoms.info["meta"] = {"tags": ["orig"]}

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            optimize_fn=lambda **_kw: _FakeFinalBatch([atoms], clear_info=True),
            static_fn=lambda system, model, autobatcher=False: [
                _fake_ts_result(-1.0, len(a))[0] for a in system
            ],
        ),
    )
    out_atoms = _optimize._run_batched_optimize(
        [atoms],
        ts_model=SimpleNamespace(device="cpu", dtype="float32"),
        config=AdsorptionConfig(device="cpu"),
        fmax=0.05,
        max_steps=3,
        context="deepcopy_test",
    ).atoms_list
    out_atoms[0].info["meta"]["tags"].append("mutated")
    assert atoms.info["meta"]["tags"] == ["orig"]

    # batch_static rejects invalid max_memory_padding.
    for bad_pad in (0.0, -0.2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_memory_padding"):
            batch_static([atoms], object(), max_memory_padding=bad_pad)  # type: ignore[arg-type]

    # batch_static resolves device via _resolve_model_device when config is None.
    seen_dev: list[Any] = []
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            atoms_to_state=lambda items, **kw: (
                seen_dev.append(kw.get("device")),
                items,
            )[1],
            static_fn=lambda system, model, autobatcher=False: [
                _fake_ts_result(-1.0, len(a))[0] for a in system
            ],
        ),
    )
    batch_static([atoms], SimpleNamespace(dtype="float32"), config=None)
    assert seen_dev == ["cpu"]


@pytest.mark.parametrize("mode", ["full", "cell_only"])
def test_relax_structures_batched_drops_nonfinite_cell_forces(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
):
    """Finite energy/forces/geometry with NaN cell_forces must be dropped to None."""
    good = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6, 3.6, 20.0], pbc=True
    )
    bad = good.copy()

    cf = np.zeros((2, 3, 3), dtype=float)
    cf[0, 0, 0] = 0.01  # finite & converged
    cf[1, 0, 0] = float("nan")  # non-finite cell force

    fake_ts = _make_fake_ts(optimize_fn=lambda **_kw: _CellForceBatch([good, bad], cf))
    fake_ts.CellFilter = SimpleNamespace(unit="unit")
    monkeypatch.setattr(_deps, "ts", fake_ts)
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )

    cfg = AdsorptionConfig(device="cpu")
    model = SimpleNamespace(device="cpu", dtype="float32", compute_stress=True)
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        out = _optimize.relax_structures_batched(
            [good, bad],
            model,
            config=cfg,
            mode=mode,  # type: ignore[arg-type]
            fmax=0.05,
            steps=5,
            context="slab_cf",
        )
    assert out[0] is not None
    assert out[1] is None
    assert "non-finite slab_cf cell forces" in caplog.text


def test_atoms_to_sim_state_validates_charge_and_spin_consistently(
    monkeypatch: pytest.MonkeyPatch,
):
    """Invalid charge/spin values raise ValueError in both homogeneous and mixed batches."""
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            atoms_to_state=lambda items, **_kw: _FakeSimState(
                [items] if isinstance(items, Atoms) else list(items), device="cpu"
            )
        ),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())

    invalid_values: list[Any] = [
        True,
        False,
        np.bool_(True),
        "",
        "   ",
        "not_a_number",
        float("nan"),
        float("inf"),
        -float("inf"),
        np.array([1.0, 2.0]),
    ]
    for key in ("charge", "spin"):
        for bad_val in invalid_values:
            # Homogeneous batch: every system sets the key.
            a1, a2 = _make_atoms_with_cell()[:2], _make_atoms_with_cell()[:2]
            a1.info[key] = bad_val
            a2.info[key] = 0
            with pytest.raises(ValueError, match=key):
                _model._atoms_to_sim_state([a1, a2], device="cpu", dtype="float32")

            # Mixed batch: one system sets invalid value, other is None/absent.
            b1, b2 = _make_atoms_with_cell()[:2], _make_atoms_with_cell()[:2]
            b1.info[key] = bad_val
            b2.info[key] = None
            with pytest.raises(ValueError, match=key):
                _model._atoms_to_sim_state([b1, b2], device="cpu", dtype="float32")

    # Valid numeric values (int, float, numeric string, None -> 0.0) are normalized consistently.
    c1, c2, c3 = (
        _make_atoms_with_cell()[:2],
        _make_atoms_with_cell()[:2],
        _make_atoms_with_cell()[:2],
    )
    c1.info["charge"] = "-1.5"
    c2.info["charge"] = None
    c3.info["charge"] = 2
    assert _model._extract_system_extra_values([c1, c2, c3], "charge") == [
        -1.5,
        0.0,
        2.0,
    ]
    st = _model._atoms_to_sim_state([c1, c2, c3], device="cpu", dtype="float32")
    assert st._system_extras["charge"] == [-1.5, 0.0, 2.0]
    assert st._system_extras["spin"] == [0.0, 0.0, 0.0]


def test_batched_optimize_tracks_per_system_convergence_and_warns(monkeypatch, caplog):
    """optimize_adsorbate_slab_batched stamps atoms.info['converged'] and warns on non-convergence."""
    slab = make_slab()
    slab.set_constraint(FixAtoms(indices=[0, 1]))
    s0 = slab.copy()
    s1 = slab.copy()
    s0.set_pbc([True, True, True])
    s1.set_pbc([True, True, True])
    n = len(slab)
    f0 = np.zeros((n, 3), dtype=float)
    f0[0] = [5.0, 0.0, 0.0]  # frozen atom force ignored
    f0[2] = [0.01, 0.0, 0.0]  # below fmax=0.05 -> converged
    f1 = np.zeros((n, 3), dtype=float)
    f1[2] = [0.25, 0.0, 0.0]  # free atom above fmax=0.05 -> unconverged

    converged, max_ionic, max_cell = _optimize._compute_batch_converged(
        np.array([-10.0, -9.5]),
        [f0, f1],
        fmax=0.05,
        frozen_indices_per_system=[[0, 1], [0, 1]],
    )
    fake_res = _optimize._BatchOptimizeResult(
        atoms_list=[s0, s1],
        energy_arr=np.array([-10.0, -9.5]),
        forces_list=[f0, f1],
        model_device="cpu",
        converged=converged,
        max_ionic_forces=max_ionic,
        max_cell_forces=max_cell,
    )
    assert fake_res.converged == [True, False]
    assert max_ionic[0] == pytest.approx(0.01)
    assert max_ionic[1] == pytest.approx(0.25)
    assert max_cell == [None, None]

    monkeypatch.setattr(_optimize, "_run_batched_optimize", lambda *_a, **_k: fake_res)
    cfg = AdsorptionConfig(fmax=0.05, relaxation_steps=10, device="cpu")
    with caplog.at_level(logging.WARNING, logger="metalsurfer.optimization._optimize"):
        caplog.clear()
        out = optimize_adsorbate_slab_batched([s0, s1], slab, object(), cfg)
    assert out[0] is not None and out[0].info["converged"] is True
    assert out[1] is not None and out[1].info["converged"] is False
    assert "1/2 finite systems did not reach fmax" in caplog.text


def test_atoms_to_sim_state_skips_non_numeric_ndarray_in_extras_map(monkeypatch):
    from types import SimpleNamespace

    from metalsurfer.optimization import _model

    seen: dict = {}

    def _fake_atoms_to_state(atoms, *, device, dtype):
        _ = (device, dtype)
        state = _FakeSimState(list(atoms))
        seen["state"] = state
        return state

    monkeypatch.setattr(
        _model._deps,
        "ts",
        SimpleNamespace(io=SimpleNamespace(atoms_to_state=_fake_atoms_to_state)),
    )
    monkeypatch.setattr(_model._deps, "torch", _fake_torch())
    slab = make_slab()
    slab.info["charge"] = np.array("1")
    slab.info["spin"] = np.array(2)
    _model._atoms_to_sim_state([slab], device="cpu", dtype=None)
    assert seen["state"]._system_extras == {"charge": [1.0], "spin": [2.0]}


def test_make_convergence_fn_nonfinite_and_cell_forces_quick(monkeypatch):
    """Quick (no-torch) coverage of _or_bad and _make_convergence_fn branches."""
    from types import SimpleNamespace

    class _Arr:
        def __init__(self, data, device="cpu"):
            self.arr = np.asarray(data)
            self.device = device
            self.shape = self.arr.shape

        def numel(self):
            return int(self.arr.size)

        def to(self, target=None, *, device=None, dtype=None):
            if target in (bool, np.int32, int, float):
                dtype = target
            elif target is not None and device is None:
                device = target
            arr = self.arr.astype(dtype) if dtype is not None else self.arr
            return _Arr(arr, device=device or self.device)

        def reshape(self, *s):
            return _Arr(self.arr.reshape(*s), self.device)

        def any(self, dim=None):
            return _Arr(np.any(self.arr, axis=dim), self.device)

        def all(self, dim=None):
            return _Arr(np.all(self.arr, axis=dim), self.device)

        def expand_as(self, other):
            return _Arr(np.broadcast_to(self.arr, other.shape).copy(), self.device)

        def __invert__(self):
            return _Arr(~self.arr, self.device)

        def __or__(self, other):
            o = other.arr if isinstance(other, _Arr) else other
            return _Arr(self.arr | o, self.device)

        def __gt__(self, other):
            o = other.arr if isinstance(other, _Arr) else other
            return _Arr(self.arr > o, self.device)

        def index_add_(self, _dim, index, source):
            idx = index.arr if isinstance(index, _Arr) else index
            src = source.arr if isinstance(source, _Arr) else source
            np.add.at(self.arr, idx, src)
            return self

        def tolist(self):
            return self.arr.tolist()

    fake_torch = SimpleNamespace(
        bool=bool,
        int32=np.int32,
        isfinite=lambda t: _Arr(np.isfinite(t.arr), t.device),
        zeros=lambda shape, dtype=bool, device="cpu": _Arr(
            np.zeros(shape, dtype=dtype), device
        ),
    )
    fake_ts = SimpleNamespace(
        generate_force_convergence_fn=lambda **_k: (
            lambda state, _lp: _Arr([False] * state.energy.numel(), device="cpu")
        ),
    )
    monkeypatch.setattr(_optimize._deps, "torch", fake_torch)

    fn = _optimize._make_convergence_fn(fake_ts, fmax=0.05, include_cell_forces=True)
    zero_cf = np.zeros((3, 3))
    bad_cf = np.array([[0, 0, 0], [0, 0, 0], [float("nan"), 0, 0]])
    state = SimpleNamespace(
        energy=_Arr([float("nan"), -1.0, -1.0, -1.0], device="cuda:0"),
        forces=_Arr(
            [
                [0.0, 0.0, 0.0],
                [0.0, float("inf"), 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            device="cpu",
        ),
        system_idx=_Arr([0, 1, 2, 3], device="cpu"),
        cell_forces=_Arr([zero_cf, zero_cf, bad_cf, zero_cf], device="cpu"),
    )
    assert fn(state, None).tolist() == [True, True, True, False]

    # Single-system fallback when system_idx is None.
    fn_no_cell = _optimize._make_convergence_fn(
        fake_ts, fmax=0.05, include_cell_forces=False
    )
    st_single = SimpleNamespace(
        energy=_Arr([-1.0]),
        forces=_Arr([[0.0, float("nan"), 0.0]]),
        system_idx=None,
    )
    assert fn_no_cell(st_single, None).tolist() == [True]


def test_optimize_cell_forces_copy_info_zero_steps_and_probe_fallbacks(
    monkeypatch, caplog
):
    """Cover _unpack_per_system_cell_forces, _copy_atoms_info fallback, max_steps=0, and probe edge paths."""
    from types import SimpleNamespace

    # 1. _unpack_per_system_cell_forces: None, (n,3,3), (3,3) for n=1, and bad shape warning.
    assert _optimize._unpack_per_system_cell_forces(SimpleNamespace(), 2) == [
        None,
        None,
    ]
    cf2 = np.ones((2, 3, 3))
    assert (
        len(
            _optimize._unpack_per_system_cell_forces(
                SimpleNamespace(cell_forces=cf2), 2
            )
        )
        == 2
    )
    cf1 = np.eye(3)
    assert (
        len(
            _optimize._unpack_per_system_cell_forces(
                SimpleNamespace(cell_forces=cf1), 1
            )
        )
        == 1
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.optimization._optimize"):
        caplog.clear()
        bad_cf = _optimize._unpack_per_system_cell_forces(
            SimpleNamespace(cell_forces=np.ones((4, 3))), 2
        )
    assert bad_cf == [None, None]
    assert "Unexpected batched cell_forces shape" in caplog.text

    # 2. _copy_atoms_info falls back to per-key shallow copy for un-deepcopyable values.
    class _NoDeepCopy:
        def __deepcopy__(self, _memo):
            raise TypeError("cannot deepcopy")

    sentinel = _NoDeepCopy()
    copied = _optimize._copy_atoms_info({"ok": [1, 2], "raw": sentinel})
    assert copied["ok"] == [1, 2] and copied["raw"] is sentinel

    # 3. _run_batched_optimize with max_steps=0 routes to batch_static; ts_model=None raises.
    slab = make_slab()
    slab.set_pbc([True, True, True])
    monkeypatch.setattr(_optimize._deps, "ts", SimpleNamespace())
    monkeypatch.setattr(_optimize._deps, "ts_constraints", SimpleNamespace())
    monkeypatch.setattr(_optimize._deps, "torch", SimpleNamespace())
    with pytest.raises(ValueError, match="ts_model must not be None"):
        _optimize._run_batched_optimize(
            [slab],
            ts_model=None,
            fmax=0.05,
            max_steps=0,
            context="test",
            config=AdsorptionConfig(device="cpu"),
        )
    monkeypatch.setattr(
        _optimize,
        "_run_batch_static_raw",
        lambda items, *_a, **_k: (
            [_fake_ts_result(-5.0, len(a))[0] for a in items],
            None,
        ),
    )
    res0 = _optimize._run_batched_optimize(
        [slab],
        ts_model=SimpleNamespace(device="cpu"),
        fmax=0.05,
        max_steps=0,
        context="test",
        config=AdsorptionConfig(device="cpu"),
    )
    assert res0.converged == [True] and float(res0.energy_arr[0]) == pytest.approx(-5.0)

    # 4. estimate_parallel_relaxation_capacity: empty atoms raises; missing determine_max_batch_size falls back.
    monkeypatch.setattr(
        _optimize, "_build_constrained_sim_state", lambda *_a, **_k: SimpleNamespace()
    )
    with pytest.raises(OptimizationError, match="Invalid representative_atoms length"):
        _optimize.estimate_parallel_relaxation_capacity(
            SimpleNamespace(device="cuda:0"),
            Atoms(cell=[10, 10, 10], pbc=True),
            frozen_indices=[],
            config=AdsorptionConfig(device="cuda"),
        )
    monkeypatch.setattr(_optimize._deps, "determine_max_batch_size", None)
    cap = _optimize.estimate_parallel_relaxation_capacity(
        SimpleNamespace(device="cuda:0"),
        slab,
        frozen_indices=[],
        config=AdsorptionConfig(device="cuda"),
    )
    assert cap.n_systems == 1


def test_relax_structures_batched_full_mode_reports_both_ionic_and_cell_warnings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """mode='full' reports both ionic and cell unconverged terms per system."""
    a0 = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6, 3.6, 20.0], pbc=True
    )
    a1 = a0.copy()
    f_ionic_bad = np.array([[0.30, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=float)
    f_ionic_ok = np.array([[0.01, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=float)
    cf_bad = np.zeros((3, 3), dtype=float)
    cf_bad[0, 0] = 0.20

    fake_res = _optimize._BatchOptimizeResult(
        atoms_list=[a0, a1],
        energy_arr=np.array([-10.0, -9.8]),
        forces_list=[f_ionic_bad, f_ionic_ok],
        model_device="cpu",
        converged=[False, False],
        cell_forces_list=[cf_bad, cf_bad],
        max_ionic_forces=[0.30, 0.01],
        max_cell_forces=[0.20, 0.20],
    )
    monkeypatch.setattr(_optimize, "_run_batched_optimize", lambda *_a, **_k: fake_res)
    monkeypatch.setattr(
        _deps, "ts", SimpleNamespace(CellFilter=SimpleNamespace(unit="u"))
    )

    cfg = AdsorptionConfig(device="cpu")
    model = SimpleNamespace(device="cpu", dtype="float32", compute_stress=True)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.optimization._optimize"):
        caplog.clear()
        _optimize.relax_structures_batched(
            [a0, a1],
            model,
            config=cfg,
            mode="full",
            fmax=0.05,
            steps=7,
            context="full_pool",
        )
    # System 0 failed BOTH ionic and cell; system 1 failed cell only.
    assert "max force 0.3000, max cell force 0.2000 > fmax 0.0500" in caplog.text
    assert "max cell force 0.2000 > fmax 0.0500" in caplog.text
    assert len(caplog.records) == 2

    # OOM backoff must not retry the identical floor scaler when already at floor.
    attempts: list[object] = []

    def _always_oom(batcher: object) -> None:
        attempts.append(batcher)
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        _optimize._invoke_with_autobatcher_backoff(
            _always_oom,
            make_batcher=lambda s: SimpleNamespace(max_memory_scaler=s),
            key=None,
            seeded_scaler=10.0,
            max_n_atoms=10,
            ts_model=model,
            record_cache=False,
            context="floor_oom",
        )
    assert len(attempts) == 1

    # Capacity error with max_memory_scaler shrunk below floor still retries at floor.
    cap_scalers: list[float] = []

    def _cap_then_ok(batcher: Any) -> str:
        cap_scalers.append(float(batcher.max_memory_scaler))
        if len(cap_scalers) == 1:
            batcher.max_memory_scaler = 4.0
            raise ValueError("system metric 10 is greater than max_metric 4")
        return "ok"

    assert (
        _optimize._invoke_with_autobatcher_backoff(
            _cap_then_ok,
            make_batcher=lambda s: SimpleNamespace(
                max_memory_scaler=20.0 if s is None else s
            ),
            key=None,
            seeded_scaler=None,
            max_n_atoms=10,
            ts_model=model,
            record_cache=False,
            context="cap_floor",
        )
        == "ok"
    )
    assert cap_scalers == [20.0, 10.0]

    # Bare MemoryError is recognized as OOM and triggers backoff.
    mem_scalers: list[float] = []

    def _mem_then_ok(batcher: Any) -> str:
        mem_scalers.append(float(batcher.max_memory_scaler))
        if len(mem_scalers) == 1:
            raise MemoryError()
        return "recovered"

    assert (
        _optimize._invoke_with_autobatcher_backoff(
            _mem_then_ok,
            make_batcher=lambda s: SimpleNamespace(max_memory_scaler=s),
            key=None,
            seeded_scaler=20.0,
            max_n_atoms=10,
            ts_model=model,
            record_cache=False,
            context="bare_mem",
        )
        == "recovered"
    )
    assert mem_scalers == [20.0, 10.0]


def test_atoms_to_sim_state_rejects_boolean_charge(
    monkeypatch: pytest.MonkeyPatch,
):
    slab_bool = _make_atoms_with_cell()
    slab_bool.info["charge"] = True
    monkeypatch.setattr(
        _model._deps,
        "ts",
        SimpleNamespace(io=SimpleNamespace(atoms_to_state=lambda *_a, **_k: object())),
    )
    with pytest.raises(ValueError, match="charge"):
        _model._atoms_to_sim_state([slab_bool], device="cpu", dtype=None)


@pytest.mark.parametrize(
    ("bad_stress", "expected_msg"),
    [
        (np.zeros((2, 2)), "Ignoring malformed stress tensor"),
        (np.full((3, 3), np.nan), "Ignoring non-finite stress tensor"),
    ],
)
def test_calculator_ignores_bad_stress_on_0d_systems(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bad_stress: np.ndarray,
    expected_msg: str,
):
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], pbc=False)
    monkeypatch.setattr(_model, "_atoms_to_sim_state", lambda *_a, **_k: object())
    calc = TorchSimCalculator(SimpleNamespace(device="cpu"))
    monkeypatch.setattr(
        _deps,
        "ts",
        SimpleNamespace(
            static=lambda _stress=bad_stress, **_k: [
                {
                    "potential_energy": np.array(-1.0),
                    "forces": np.zeros((2, 3)),
                    "stress": _stress,
                }
            ]
        ),
    )
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.optimization._model"):
        caplog.clear()
        calc.calculate(mol, ["energy", "forces"], ["positions"])
    assert "stress" not in calc.results
    assert expected_msg in caplog.text


@pytest.mark.parametrize("falsy_stress", [np.bool_(False), 0])
def test_relax_structures_batched_rejects_falsy_compute_stress(falsy_stress: Any):
    with pytest.raises(ValueError, match="compute_stress=False"):
        _optimize.relax_structures_batched(
            [_make_atoms_with_cell()],
            SimpleNamespace(device="cpu", compute_stress=falsy_stress),
            config=AdsorptionConfig(device="cpu"),
            mode="cell_only",
        )


def test_compute_batch_converged_cell_only_ignores_none_ionic_forces():
    cf_ok = np.full((3, 3), 0.001, dtype=float)
    conv_cell, max_ion_cell, max_cf_cell = _optimize._compute_batch_converged(
        np.array([-5.0]),
        [None],
        fmax=0.05,
        cell_forces_list=[cf_ok],
        check_ionic_forces=False,
        include_cell_forces=True,
    )
    assert conv_cell == [True]
    assert max_ion_cell == [None]
    assert max_cf_cell[0] is not None and max_cf_cell[0] < 0.05


def test_zero_step_full_mode_warns_when_cell_forces_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setattr(
        _deps, "ts", SimpleNamespace(CellFilter=SimpleNamespace(unit="u"))
    )
    monkeypatch.setattr(
        _optimize,
        "_run_batch_static_raw",
        lambda items, *_a, **_k: (
            [
                {
                    "potential_energy": _FakeTensor([[-5.0]]),
                    "forces": _FakeTensor(np.zeros((len(a), 3))),
                }
                for a in items
            ],
            None,
        ),
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.optimization._optimize"):
        caplog.clear()
        res_zero = _optimize.relax_structures_batched(
            [_make_atoms_with_cell()],
            SimpleNamespace(device="cpu", dtype="float32", compute_stress=True),
            config=AdsorptionConfig(device="cpu"),
            mode="full",
            fmax=0.05,
            steps=0,
            context="zero_step_full",
        )
    assert res_zero[0] is not None and res_zero[0][0].info["converged"] is False
    assert "cell forces unavailable" in caplog.text


def test_batched_stress_unpacking_and_voigt_forwarding(
    monkeypatch: pytest.MonkeyPatch,
):
    from ase.stress import full_3x3_to_voigt_6_stress

    slab = _make_atoms_with_cell()
    stress_3x3 = np.array(
        [[1.0, 0.2, 0.3], [0.2, 2.0, 0.4], [0.3, 0.4, 3.0]], dtype=float
    )
    expected_voigt = full_3x3_to_voigt_6_stress(stress_3x3)
    unpacked_stress = _optimize._unpack_per_system_stress(
        SimpleNamespace(stress=np.stack([stress_3x3, np.full((3, 3), np.nan)], axis=0)),
        2,
    )
    assert unpacked_stress is not None
    assert unpacked_stress[0] is not None
    np.testing.assert_allclose(unpacked_stress[0], expected_voigt)
    assert unpacked_stress[1] is None

    seen_frozen: list[object] = []

    def _fake_run_opt(systems, **kwargs):
        seen_frozen.append(kwargs.get("frozen_indices_per_system"))
        n_sys = len(systems)
        forces = [np.zeros((len(a), 3), dtype=float) for a in systems]
        return _optimize._BatchOptimizeResult(
            atoms_list=[a.copy() for a in systems],
            energy_arr=np.full(n_sys, -12.0, dtype=float),
            forces_list=forces,
            model_device="cpu",
            converged=[True] * n_sys,
            stress_list=[expected_voigt] * n_sys,
            max_ionic_forces=[0.0] * n_sys,
            max_cell_forces=[None] * n_sys,
        )

    monkeypatch.setattr(_optimize, "_run_batched_optimize", _fake_run_opt)
    slab_frozen = slab.copy()
    slab_frozen.set_constraint(FixAtoms(indices=[0, 1]))
    model_with_stress = SimpleNamespace(device="cpu", compute_stress=True)
    opt_out = optimize_adsorbate_slab_batched(
        [slab_frozen.copy(), slab_frozen.copy()],
        slab_frozen,
        model_with_stress,
        AdsorptionConfig(device="cpu"),
    )
    assert seen_frozen[0] == [(0, 1), (0, 1)]
    assert all(isinstance(entry, tuple) for entry in seen_frozen[0])  # type: ignore[union-attr]
    assert opt_out[0] is not None and opt_out[0].calc is not None
    np.testing.assert_allclose(opt_out[0].calc.results["stress"], expected_voigt)

    relaxed_out = _optimize.relax_structures_batched(
        [slab],
        model_with_stress,
        config=AdsorptionConfig(device="cpu"),
        mode="ionic_only",
    )
    assert relaxed_out[0] is not None and len(relaxed_out[0]) == 4
    np.testing.assert_allclose(relaxed_out[0][3], expected_voigt)  # type: ignore[arg-type]


def test_autobatcher_max_atoms_cap_clamps_cached_and_probed_scalers(
    monkeypatch: pytest.MonkeyPatch,
):
    """autobatcher_max_atoms_to_try caps cached and freshly probed scalers."""
    key = _optimize._ScalerKey(
        model_id=123,
        device="cuda:0",
        padding=0.8,
        mode="optimize",
        periodic_3d=True,
        include_cell_forces=False,
        optimizer_name="fire",
    )
    _optimize._record_scaler(key, 500.0)
    # Cached scaler is clamped by max_cap when configured_scaler is None.
    assert _optimize._resolve_effective_scaler(
        key, None, max_n_atoms=20, max_cap=120.0
    ) == pytest.approx(120.0)
    # Still floored at max_n_atoms when max_cap < max_n_atoms.
    assert _optimize._resolve_effective_scaler(
        key, None, max_n_atoms=20, max_cap=10.0
    ) == pytest.approx(20.0)
    # Explicit configured_scaler is not overridden by max_cap.
    assert _optimize._resolve_effective_scaler(
        key, 300.0, max_n_atoms=20, max_cap=120.0
    ) == pytest.approx(300.0)

    # Fresh probe in estimate_parallel_relaxation_capacity clamps at resolved_max_atoms_to_try
    # and subsequent call with a tighter autobatcher_max_atoms_to_try clamps the cached value.
    slab = _make_atoms_with_cell()
    fake_model = SimpleNamespace(device="cuda:0", dtype="float32")
    _patch_capacity_probe(
        monkeypatch,
        probe_fn=lambda _state, _model, **_kw: 50,
        patch_torch=True,
    )

    cfg_cap_100 = AdsorptionConfig(
        device="cuda:0",
        autobatcher_max_atoms_to_try=100,
        autobatcher_max_memory_padding=0.8,
    )
    cap1 = estimate_parallel_relaxation_capacity(
        fake_model, slab, cfg_cap_100, frozen_indices=[]
    )
    # Unclamped would be 50 * 0.8 * 8 = 320; clamped to 100 -> 12 systems.
    assert cap1.max_memory_scaler == pytest.approx(100.0)
    assert cap1.n_systems == 100 // len(slab)

    cfg_cap_40 = AdsorptionConfig(
        device="cuda:0",
        autobatcher_max_atoms_to_try=40,
        autobatcher_max_memory_padding=0.8,
    )
    cap2 = estimate_parallel_relaxation_capacity(
        fake_model, slab, cfg_cap_40, frozen_indices=[]
    )
    assert cap2.max_memory_scaler == pytest.approx(40.0)
    assert cap2.n_systems == 40 // len(slab)

    # _prepare_autobatcher also clamps cached scaler to config.autobatcher_max_atoms_to_try.
    seen_kwargs: dict[str, Any] = {}
    make_ab, _, seeded, _ = _optimize._prepare_autobatcher(
        _make_recording_batcher(seen_kwargs=seen_kwargs),
        ts_model=fake_model,
        items=[slab.copy(), slab.copy()],
        device="cuda:0",
        padding=0.8,
        mode="optimize",
        context="test",
        optimizer_name=cfg_cap_40.ts_optimizer,
        config=cfg_cap_40,
    )
    assert seeded == pytest.approx(40.0)
    assert make_ab is not None
    make_ab(seeded)
    assert seen_kwargs["max_memory_scaler"] == pytest.approx(40.0)


def test_batched_precomputed_stress_wrapper_and_nonfinite_zero_step_stress(
    monkeypatch: pytest.MonkeyPatch,
):
    """Precomputed stress attaches on wrappers without compute_stress; max_steps=0 drops non-finite stress."""
    slab = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [1.8, 1.8, 1.8]],
        cell=[3.6, 3.6, 3.6],
        pbc=True,
    )
    finite_voigt = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0], dtype=float)
    nan_stress_3x3 = np.full((3, 3), np.nan, dtype=float)

    # 1) Wrapper without .compute_stress still attaches precomputed stress in optimize_adsorbate_slab_batched.
    wrapper = SimpleNamespace(device="cpu", dtype="float32")
    cfg = AdsorptionConfig(device="cpu", relaxation_steps=1)
    monkeypatch.setattr(
        _optimize,
        "_run_batched_optimize",
        lambda systems, **_kw: _optimize._BatchOptimizeResult(
            [a.copy() for a in systems],
            np.array([-5.0], dtype=float),
            [np.zeros((len(systems[0]), 3), dtype=float)],
            "cpu",
            converged=[True],
            stress_list=[finite_voigt],
        ),
    )
    out_finite = optimize_adsorbate_slab_batched(
        [slab.copy()], slab, wrapper, config=cfg
    )
    assert out_finite[0] is not None and out_finite[0].calc is not None
    np.testing.assert_allclose(out_finite[0].calc.results["stress"], finite_voigt)

    # 2) max_steps=0 with include_cell_forces=True preserves non-finite stress so _finalize_batch_result drops it.
    monkeypatch.undo()
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda system, model, **_kw: [
                {
                    "potential_energy": np.array(-5.0),
                    "forces": np.zeros((len(a), 3), dtype=float),
                    "stress": nan_stress_3x3,
                }
                for a in system
            ]
        ),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    opt_res = _optimize._run_batched_optimize(
        [slab.copy()],
        ts_model=wrapper,
        config=cfg,
        fmax=0.05,
        max_steps=0,
        context="zero_step_nan_stress",
        include_cell_forces=True,
    )
    assert np.isfinite(opt_res.energy_arr[0])
    finalized = _optimize._finalize_batch_result(
        opt_res,
        label="test",
        fmax=0.05,
        steps=0,
        require_forces=True,
        include_cell_forces=True,
    )
    assert finalized == [None]


def test_zero_step_finite_stress_scales_to_cell_filter_unit_forces(
    monkeypatch: pytest.MonkeyPatch,
):
    """max_steps=0 converts stress (eV/A^3) to -(vol/n_atoms)*stress cell forces."""
    large_cell = Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6] * 3, pbc=True
    )  # vol / n_atoms = 46.656 / 2 = 23.328
    dense_cell = Atoms(
        "Cu2", positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[1.0] * 3, pbc=True
    )  # vol / n_atoms = 1.0 / 2 = 0.5
    stress_large = np.diag([0.01, 0.0, 0.0])  # raw 0.01 < 0.05; scaled 0.23328 > 0.05
    stress_dense = np.diag([0.08, 0.0, 0.0])  # raw 0.08 > 0.05; scaled 0.04 <= 0.05
    stresses = [stress_large, stress_dense]

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda system, model, **_kw: [
                {
                    "potential_energy": np.array(-5.0),
                    "forces": np.zeros((len(a), 3), dtype=float),
                    "stress": s,
                }
                for a, s in zip(system, stresses, strict=True)
            ]
        ),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    opt_res = _optimize._run_batched_optimize(
        [large_cell, dense_cell],
        ts_model=SimpleNamespace(device="cpu", dtype="float32", compute_stress=True),
        config=AdsorptionConfig(device="cpu"),
        fmax=0.05,
        max_steps=0,
        context="zero_step_cell_scale",
        include_cell_forces=True,
    )
    assert opt_res.cell_forces_list is not None
    np.testing.assert_allclose(
        opt_res.cell_forces_list[0], -(3.6**3 / 2.0) * stress_large
    )
    np.testing.assert_allclose(opt_res.cell_forces_list[1], -(1.0 / 2.0) * stress_dense)
    assert opt_res.converged == [False, True]
    assert opt_res.max_cell_forces[0] == pytest.approx(0.01 * (3.6**3 / 2.0))
    assert opt_res.max_cell_forces[1] == pytest.approx(0.04)


def test_numpy_frozen_index_arrays_lengths_0_1_and_2plus(
    monkeypatch: pytest.MonkeyPatch,
):
    """NumPy frozen index arrays of lengths 0, 1 ([0]), and 2+ work without truthiness bugs."""
    forces = np.array(
        [[50.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.01, 0.0, 0.0], [0.03, 0.0, 0.0]],
        dtype=float,
    )
    frozen_0, frozen_1_zero, frozen_2 = (
        np.array([], dtype=int),
        np.array([0]),
        np.array([0, 3]),
    )
    for arr, expected_max in (
        (frozen_0, 50.0),
        (frozen_1_zero, 0.03),
        (frozen_2, 0.02),
    ):
        assert _optimize._max_force_norm(forces, frozen=arr) == pytest.approx(
            expected_max
        )

    atoms = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        cell=[4.0] * 3,
        pbc=True,
    )

    def _opt_with_forces(**kwargs: Any) -> _FakeFinalBatch:
        st: _FakeSimState = kwargs["system"]
        batch = _FakeFinalBatch(st.items, energies=[-5.0] * len(st.items))
        batch.forces = _FakeTensor(np.vstack([forces] * len(st.items)))
        return batch

    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            atoms_to_state=lambda items, **_kw: _FakeSimState(
                [items] if isinstance(items, Atoms) else list(items), device="cpu"
            ),
            static_fn=lambda system, model, **_kw: [
                {"potential_energy": np.array(-5.0), "forces": forces}
                for _ in system.items
            ],
            optimize_fn=_opt_with_forces,
        ),
    )
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )
    model = SimpleNamespace(device="cpu", dtype="float32")
    cfg = AdsorptionConfig(device="cpu")

    for steps in (0, 2):
        res = _optimize.relax_structures_batched(
            [atoms.copy(), atoms.copy(), atoms.copy()],
            model,
            config=cfg,
            mode="ionic_only",
            fmax=0.05,
            steps=steps,
            frozen_indices_per_system=[frozen_0, frozen_1_zero, frozen_2],
        )
        assert all(item is not None for item in res)
        assert [item[0].info["converged"] for item in res] == [False, True, True]  # type: ignore[index]

    st_arr = _optimize._build_constrained_sim_state(
        [atoms.copy()],
        ts_model=model,
        device="cpu",
        frozen_indices_per_system=np.array([[0]]),
    )
    assert st_arr.constraints == [("FixAtoms", [0])]

    monkeypatch.setattr(_deps, "torch", None)
    for arr_frozen in (frozen_0, frozen_1_zero, frozen_2):
        cap = estimate_parallel_relaxation_capacity(
            model,
            atoms,
            cfg,
            frozen_indices=arr_frozen,  # type: ignore[arg-type]
        )
        assert cap.n_systems == 1


def test_optimize_untested_error_raise_sites(monkeypatch: pytest.MonkeyPatch):
    """Cover mismatched batch outputs, CUDA batcher RuntimeError, and relax_structures_batched guards."""
    slab = _make_atoms_with_cell()
    cpu_model = SimpleNamespace(device="cpu", dtype="float32", compute_stress=True)
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32", compute_stress=True)
    cfg_cpu = AdsorptionConfig(device="cpu")

    # 1) _run_batch_static_raw: mismatched batch size from ts.static -> OptimizationError.
    monkeypatch.setattr(
        _deps,
        "ts",
        _make_fake_ts(
            static_fn=lambda system, model, **_kw: _fake_ts_result(-1.0, len(slab))
        ),
    )
    with pytest.raises(OptimizationError, match="mismatched batch size in ts.static"):
        _optimize._run_batch_static_raw([slab.copy(), slab.copy()], cpu_model)

    # 2 & 3) _run_batched_optimize: mismatched atoms_list or energies length.
    monkeypatch.setattr(_deps, "torch", _fake_torch())
    for opt_fn, match in (
        (
            lambda **kw: _FakeFinalBatch([kw["system"].items[0]]),
            "mismatched batch size",
        ),
        (
            lambda **kw: _FakeFinalBatch(kw["system"].items, energies=[-5.0]),
            "mismatched lengths for atoms/energies",
        ),
    ):
        monkeypatch.setattr(
            _deps,
            "ts",
            _make_fake_ts(
                atoms_to_state=lambda items, **_kw: _FakeSimState(
                    [items] if isinstance(items, Atoms) else list(items), device="cpu"
                ),
                optimize_fn=opt_fn,
            ),
        )
        with pytest.raises(OptimizationError, match=match):
            _optimize._run_batched_optimize(
                [slab.copy(), slab.copy()],
                ts_model=cpu_model,
                config=cfg_cpu,
                fmax=0.05,
                max_steps=2,
                context="mismatch_batch",
            )

    # 4) _prepare_autobatcher._make_batcher: non-OOM RuntimeError on CUDA -> OptimizationError.
    class _FailingBatcher:
        def __init__(self, _model: Any, **_kwargs: Any) -> None:
            raise RuntimeError("cuda driver initialization failed")

    make_batcher, _, _, _ = _optimize._prepare_autobatcher(
        _FailingBatcher,
        ts_model=cuda_model,
        items=[slab.copy(), slab.copy()],
        device="cuda:0",
        padding=0.8,
        mode="optimize",
        context="test_cuda_err",
        optimizer_name="fire",
    )
    assert make_batcher is not None
    with pytest.raises(OptimizationError, match="Failed to create _FailingBatcher"):
        make_batcher(None)

    # 5) relax_structures_batched: missing torch_sim with include_cell=True -> DependencyMissingError.
    monkeypatch.setattr(_deps, "ts", None)
    with pytest.raises(DependencyMissingError, match="torch-sim"):
        _optimize.relax_structures_batched(
            [slab.copy()],
            cpu_model,
            config=cfg_cpu,
            mode="full",
            context="missing_ts_cell",
        )

    # 6) relax_structures_batched: unexpected RuntimeError from _run_batched_optimize -> OptimizationError.
    monkeypatch.setattr(
        _optimize,
        "_run_batched_optimize",
        lambda *_a, **_k: (_ for _ in ()).throw(
            RuntimeError("unexpected kernel fault")
        ),
    )
    with pytest.raises(
        OptimizationError, match="slab_rt relaxation failed in mode='ionic_only'"
    ):
        _optimize.relax_structures_batched(
            [slab.copy()],
            cpu_model,
            config=cfg_cpu,
            mode="ionic_only",
            context="slab_rt",
        )
