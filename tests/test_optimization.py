"""Tests for consolidated TorchSim 0.7+ optimization package."""

import gc
import logging
import sys
import threading
import types
import weakref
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
from .mlip_marks import MLIP_CPU_MARKS, gpu_mlip_test, load_uma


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


@pytest.fixture(autouse=True)
def _restore_optimization_caches():
    saved = dict(_optimize._SCALER_CACHE)
    try:
        yield
    finally:
        _optimize._SCALER_CACHE.clear()
        _optimize._SCALER_CACHE.update(saved)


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
    _model._validate_model_pbc(atoms, context="test")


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
    with pytest.raises(DependencyMissingError):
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
    cap, src = _optimize._resolve_autobatcher_max_atoms_to_try(
        max_n_atoms=400, n_systems=10, config=dyn_cfg
    )
    assert (cap, src) == (10_000, "dynamic")
    assert (
        _optimize._resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=400, n_systems=11, config=dyn_cfg
        )[0]
        == 10_000
    )
    assert (
        _optimize._resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=20, n_systems=2, config=dyn_cfg
        )[0]
        == 5_000
    )
    assert (
        _optimize._resolve_autobatcher_max_atoms_to_try(
            max_n_atoms=2_000, n_systems=100, config=dyn_cfg
        )[0]
        == 200_000
    )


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
    assert _optimize._get_cached_scaler(key) == 640.0

    torch_stub = MagicMock()
    torch_stub.cuda.is_available.return_value = True
    torch_stub.cuda.ipc_collect = MagicMock()
    monkeypatch.setattr(_deps, "torch", torch_stub)

    clear_autobatcher_cache()
    assert _optimize._get_cached_scaler(key) is None
    torch_stub.cuda.synchronize.assert_not_called()
    torch_stub.cuda.empty_cache.assert_not_called()

    _optimize._record_scaler(key, 640.0)
    clear_autobatcher_cache(drain_cuda=True)
    assert _optimize._get_cached_scaler(key) is None
    torch_stub.cuda.synchronize.assert_called_once()
    torch_stub.cuda.empty_cache.assert_called_once()

    torch_stub.cuda.synchronize.reset_mock()
    torch_stub.cuda.empty_cache.reset_mock()
    _optimize._record_scaler(key, 640.0)
    clear_autobatcher_cache(clear_capacity=True)
    torch_stub.cuda.synchronize.assert_called_once()
    torch_stub.cuda.empty_cache.assert_called_once()


def test_scaler_cache_thread_safety_and_weakref_eviction():
    class _WeakModel:
        device = "cuda:0"

    model = _WeakModel()
    key = _optimize._scaler_key(model, device="cuda:0", padding=0.5)
    _optimize._record_scaler(key, 480.0, ts_model=model)
    assert _optimize._get_cached_scaler(key) == 480.0

    del model
    gc.collect()
    assert _optimize._get_cached_scaler(key) is None

    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5)
            for i in range(40):
                k = _optimize._ScalerKey(model_id=tid, device="cuda:0", padding=0.5)
                _optimize._record_scaler(k, float(100 + i))
                _optimize._get_cached_scaler(k)
                if i % 10 == 9:
                    barrier.wait(timeout=5)
                    if tid == 0:
                        clear_autobatcher_cache()
                    barrier.wait(timeout=5)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not any(t.is_alive() for t in threads)
    assert errors == []


def test_maybe_clear_cuda_cache(monkeypatch: pytest.MonkeyPatch):
    torch_stub = MagicMock()
    torch_stub.cuda.is_available.return_value = True
    monkeypatch.setattr(_deps, "torch", torch_stub)
    _optimize._maybe_clear_cuda_cache(SimpleNamespace(device="cuda:0"))
    torch_stub.cuda.empty_cache.assert_called_once()

    monkeypatch.setattr(_deps, "torch", None)
    _optimize._maybe_clear_cuda_cache(SimpleNamespace(device="cuda:0"))


# ---------------------------------------------------------------------------
# FairChem <=2.26 per-system PBC shim & model setup
# ---------------------------------------------------------------------------


def test_ensure_fairchem_torchsim_07_compat_bridges_2d_pbc_and_self_retires():
    class _FakeBoolTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=bool)
            self.ndim = self.arr.ndim

        def bool(self) -> "_FakeBoolTensor":
            return self

        def new_zeros(self, size: int) -> "_FakeBoolTensor":
            return _FakeBoolTensor(np.zeros(size, dtype=bool))

        def unsqueeze(self, axis: int) -> "_FakeBoolTensor":
            return _FakeBoolTensor(np.expand_dims(self.arr, axis=axis))

        def expand(self, n: int, m: int) -> "_FakeBoolTensor":
            if self.arr.shape != (1, 3):
                raise RuntimeError(f"cannot expand {self.arr.shape} to ({n}, {m})")
            return _FakeBoolTensor(np.broadcast_to(self.arr, (n, m)).copy())

        def contiguous(self) -> "_FakeBoolTensor":
            return self

    def _legacy_simstate_to_atomicdata_batch(sim_state: Any, task_name: str = "oc20"):
        pbc = sim_state.pbc.bool()
        pbc = pbc.unsqueeze(0).expand(sim_state.n_systems, 3)
        return SimpleNamespace(pos=sim_state.positions, pbc=pbc, task=task_name)

    legacy_mod: Any = types.ModuleType("fake_fc_legacy")
    legacy_mod._simstate_to_atomicdata_batch = _legacy_simstate_to_atomicdata_batch

    _model._ensure_fairchem_torchsim_07_compat(legacy_mod)
    assert legacy_mod._metalsurfer_pbc_compat is True
    assert (
        legacy_mod._simstate_to_atomicdata_batch
        is not _legacy_simstate_to_atomicdata_batch
    )

    per_sys_pbc = _FakeBoolTensor(np.array([[False, False, False], [True, True, True]]))
    fake_state = SimpleNamespace(
        n_systems=2,
        positions="raw_pos",
        wrap_positions="wrapped_pos",
        pbc=per_sys_pbc,
    )
    batch = legacy_mod._simstate_to_atomicdata_batch(fake_state, "oc25")
    assert batch.pos == "wrapped_pos"
    np.testing.assert_array_equal(batch.pbc.arr, per_sys_pbc.arr)

    # Modern FairChem (>=2.27, no pbc.unsqueeze(0)): shim must leave function untouched.
    def _modern_simstate_to_atomicdata_batch(sim_state: Any):
        return sim_state

    modern_mod: Any = types.ModuleType("fake_fc_modern")
    modern_mod._simstate_to_atomicdata_batch = _modern_simstate_to_atomicdata_batch
    _model._ensure_fairchem_torchsim_07_compat(modern_mod)
    assert modern_mod._metalsurfer_pbc_compat is True
    assert (
        modern_mod._simstate_to_atomicdata_batch is _modern_simstate_to_atomicdata_batch
    )


def _ensure_torchsim_package(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    monkeypatch.setattr(mod, "__path__", [], raising=False)
    monkeypatch.setattr(mod, "__package__", name, raising=False)
    monkeypatch.setitem(sys.modules, name, mod)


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

    _ensure_torchsim_package(monkeypatch, "torch_sim")
    _ensure_torchsim_package(monkeypatch, "torch_sim.models")
    fairchem_mod: Any = types.ModuleType("torch_sim.models.fairchem")
    fairchem_mod.FairChemModel = _FakeFairChem
    dispersion_mod: Any = types.ModuleType("torch_sim.models.dispersion")
    dispersion_mod.D3DispersionModel = _FakeD3
    interface_mod: Any = types.ModuleType("torch_sim.models.interface")
    interface_mod.SumModel = lambda *m: m
    monkeypatch.setitem(sys.modules, "torch_sim.models.fairchem", fairchem_mod)
    monkeypatch.setitem(sys.modules, "torch_sim.models.dispersion", dispersion_mod)
    monkeypatch.setitem(sys.modules, "torch_sim.models.interface", interface_mod)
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
        assert (
            _model.fairchem_backbone(SimpleNamespace(models=list(wrapped)))
            is wrapped[0]
        )

    assert _model.fairchem_backbone(None) is None


def test_setup_torchsim_model_error_mapping(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_deps, "ts", None)
    with pytest.raises(DependencyMissingError, match="torch-sim-atomistic"):
        _model.setup_torchsim_model("uma-s-1p2", "cpu")

    monkeypatch.setattr(_deps, "ts", object())
    monkeypatch.setattr(_deps, "torch", MagicMock())

    class _BrokenD3:
        def __init__(self, **_kwargs: Any) -> None:
            raise ModuleNotFoundError(
                "No module named 'nvalchemiops'", name="nvalchemiops"
            )

    _ensure_torchsim_package(monkeypatch, "torch_sim")
    _ensure_torchsim_package(monkeypatch, "torch_sim.models")
    fairchem_mod: Any = types.ModuleType("torch_sim.models.fairchem")
    fairchem_mod.FairChemModel = lambda **kw: SimpleNamespace(
        device=kw["device"], dtype="float32", predictor=None
    )
    dispersion_mod: Any = types.ModuleType("torch_sim.models.dispersion")
    dispersion_mod.D3DispersionModel = _BrokenD3
    interface_mod: Any = types.ModuleType("torch_sim.models.interface")
    interface_mod.SumModel = lambda *m: m
    monkeypatch.setitem(sys.modules, "torch_sim.models.fairchem", fairchem_mod)
    monkeypatch.setitem(sys.modules, "torch_sim.models.dispersion", dispersion_mod)
    monkeypatch.setitem(sys.modules, "torch_sim.models.interface", interface_mod)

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
        seen_extras.append(kwargs.get("system_extras_map"))
        return atoms_arg

    class _FakeTs:
        io = SimpleNamespace(atoms_to_state=_fake_atoms_to_state)

        @staticmethod
        def static(system: Any, model: Any) -> list[dict[str, _FakeTensor]]:
            _ = (system, model)
            static_calls["n"] += 1
            return _fake_ts_result(-42.5, 6)

    monkeypatch.setattr(_deps, "ts", _FakeTs())
    calc = TorchSimCalculator(object())
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-42.5)
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(-42.5)
    assert atoms.get_forces().shape == (6, 3)
    np.testing.assert_allclose(atoms.get_stress(), [0.1, 0.1, 0.1, 0.0, 0.0, 0.0])
    assert static_calls["n"] == 1
    assert seen_extras == [{"charge": "charge", "spin": "spin"}]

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
    with pytest.raises(PropertyNotImplementedError):
        calc.get_property("dipole", atoms)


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

    class _NanTs:
        @staticmethod
        def static(system: Any, model: Any) -> list[dict[str, _FakeTensor]]:
            _ = (system, model)
            return [{"potential_energy": _FakeTensor([[float("nan")]])}]

    monkeypatch.setattr(_deps, "ts", _NanTs())
    with pytest.raises(OptimizationError, match="non-finite energy"):
        TorchSimCalculator(object()).calculate(_make_atoms_with_cell()[:3])

    class _NoForcesTs:
        @staticmethod
        def static(system: Any, model: Any) -> list[dict[str, _FakeTensor]]:
            _ = (system, model)
            return [{"potential_energy": _FakeTensor([[-5.0]])}]

    monkeypatch.setattr(_deps, "ts", _NoForcesTs())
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

    class _FakeBinning:
        def __init__(self, model: Any, **kwargs: Any) -> None:
            seen["binning_kwargs"] = kwargs
            self.max_memory_scaler = 512.0
            self.model = model

    def _fake_atoms_to_state(atoms_list: list[Atoms], **kwargs: Any) -> list[Atoms]:
        seen["extras_map"] = kwargs.get("system_extras_map")
        return atoms_list

    class _FakeTs:
        io = SimpleNamespace(atoms_to_state=_fake_atoms_to_state)

        @staticmethod
        def static(
            system: list[Atoms], model: Any, autobatcher: Any = False
        ) -> list[dict[str, _FakeTensor]]:
            _ = model
            seen["autobatcher"] = autobatcher
            return [_fake_ts_result(-1.0 - i, len(a))[0] for i, a in enumerate(system)]

    monkeypatch.setattr(_deps, "ts", _FakeTs())
    monkeypatch.setattr(_deps, "BinningAutoBatcher", _FakeBinning)

    assert batch_static([], ts_model=object()) == []

    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    a1, a2 = _make_atoms_with_cell()[:3], _make_atoms_with_cell()[:4]
    a1.info["charge"] = 1
    out = batch_static([a1, a2], ts_model=cuda_model, max_memory_padding=0.6)
    assert len(out) == 2
    assert out[0][0] == pytest.approx(-1.0)
    assert out[1][1] is not None and out[1][1].shape == (4, 3)
    assert seen["extras_map"] == {"charge": "charge", "spin": "spin"}
    assert isinstance(seen["autobatcher"], _FakeBinning)
    key = _optimize._scaler_key(
        cuda_model,
        device="cuda:0",
        padding=0.6,
        mode="static",
        periodic_3d=True,
        optimizer_name="none",
    )
    assert _optimize._get_cached_scaler(key) == 512.0
    # 3D optimize and 0D isolated keys stay segregated from static cache entry.
    assert (
        _optimize._get_cached_scaler(
            _optimize._scaler_key(cuda_model, device="cuda:0", padding=0.6)
        )
        is None
    )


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

    monkeypatch.setattr(_deps, "ts", SimpleNamespace())
    monkeypatch.setattr(_deps, "ts_constraints", SimpleNamespace(FixAtoms=MagicMock()))
    monkeypatch.setattr(
        _deps, "calculate_memory_scalers", lambda state, _metric: [float(len(state))]
    )
    monkeypatch.setattr(_deps, "determine_max_batch_size", _fake_probe)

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
    monkeypatch.setattr(_deps, "ts", SimpleNamespace())
    monkeypatch.setattr(_deps, "ts_constraints", SimpleNamespace(FixAtoms=MagicMock()))

    monkeypatch.setattr(_deps, "calculate_memory_scalers", lambda *_a: [0.0])
    with pytest.raises(OptimizationError, match="Invalid memory scaler metric"):
        estimate_parallel_relaxation_capacity(
            object(),
            atoms,
            AdsorptionConfig(autobatcher_max_memory_scaler=100.0),
            frozen_indices=[],
        )

    monkeypatch.setattr(_deps, "calculate_memory_scalers", lambda *_a: [100.0])
    monkeypatch.setattr(
        _deps,
        "determine_max_batch_size",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("probe OOM")),
    )
    fallback = estimate_parallel_relaxation_capacity(
        object(), atoms, AdsorptionConfig(), frozen_indices=[]
    )
    assert fallback.n_systems == 1
    assert fallback.max_memory_scaler == float(len(atoms))

    monkeypatch.setattr(
        _optimize,
        "_build_constrained_sim_state",
        lambda *_a, **_k: (_ for _ in ()).throw(
            DependencyMissingError("torch-sim", "capacity_probe")
        ),
    )
    with pytest.raises(DependencyMissingError, match="capacity_probe"):
        estimate_parallel_relaxation_capacity(
            object(), atoms, AdsorptionConfig(), frozen_indices=[]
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


def test_make_convergence_fn_retires_nonfinite_states_early(
    monkeypatch: pytest.MonkeyPatch,
):
    class _BoolVec:
        def __init__(self, vals: list[bool]) -> None:
            self.vals = [bool(v) for v in vals]
            self.device = "cpu"

        def __and__(self, other: "_BoolVec") -> "_BoolVec":
            return _BoolVec(
                [a and b for a, b in zip(self.vals, other.vals, strict=True)]
            )

        def __or__(self, other: "_BoolVec") -> "_BoolVec":
            return _BoolVec(
                [a or b for a, b in zip(self.vals, other.vals, strict=True)]
            )

        def __invert__(self) -> "_BoolVec":
            return _BoolVec([not a for a in self.vals])

    fake_torch = SimpleNamespace(
        isfinite=lambda vec: _BoolVec([bool(np.isfinite(x)) for x in vec.vals])
    )
    monkeypatch.setattr(_deps, "torch", fake_torch)

    class _FakeTs:
        @staticmethod
        def generate_force_convergence_fn(
            force_tol: float, include_cell_forces: bool = False
        ):
            _ = (force_tol, include_cell_forces)
            return lambda _state, _last_e=None: _BoolVec([False, False])

        @staticmethod
        def system_wise_max_force(state: Any) -> Any:
            return state.max_f

    conv = _optimize._make_convergence_fn(_FakeTs(), fmax=0.05)
    state = SimpleNamespace(
        energy=SimpleNamespace(vals=[-10.0, float("nan")], device="cpu"),
        forces=SimpleNamespace(device="cpu"),
        max_f=SimpleNamespace(vals=[0.2, 0.2], device="cpu"),
    )
    res = conv(state, None)
    assert res.vals == [False, True]


def test_optimize_adsorbate_slab_batched_oom_retry_and_fixatoms_restoration(
    monkeypatch: pytest.MonkeyPatch,
):
    seen_scalers: list[float | None] = []
    state_refs: list[weakref.ref[Any]] = []
    calls = {"n": 0}

    class _TrackedState:
        def __init__(self, items: list[Atoms]) -> None:
            self.items = items
            self.positions = SimpleNamespace(device="cuda:0")
            self.constraints: list[Any] = []

    def _fake_atoms_to_state(items: Any, **_kwargs: Any) -> _TrackedState:
        st = _TrackedState([items] if isinstance(items, Atoms) else list(items))
        state_refs.append(weakref.ref(st))
        return st

    class _FakeBatcher:
        def __init__(self, _model: Any, **kwargs: Any) -> None:
            seen_scalers.append(kwargs.get("max_memory_scaler"))
            self.max_memory_scaler = kwargs.get("max_memory_scaler") or 320.0

    class _FakeFinalBatch:
        def __init__(self, items: list[Atoms]) -> None:
            self._items = items
            # System 0 finite, system 1 NaN -> system 1 maps to None.
            self.energy = [_FakeTensor([-12.0]), _FakeTensor([float("nan")])]
            self.forces, self.system_idx = _fake_batch_forces(2, len(items[0]))

        def to_atoms(self) -> list[Atoms]:
            out = []
            for a in self._items:
                cp = a.copy()
                cp.set_constraint()
                out.append(cp)
            return out

    class _FakeTs:
        Optimizer = MagicMock()
        io = SimpleNamespace(atoms_to_state=_fake_atoms_to_state)

        @staticmethod
        def generate_force_convergence_fn(
            force_tol: float, include_cell_forces: bool = False
        ):
            _ = (force_tol, include_cell_forces)
            return lambda *_a: True

        @staticmethod
        def optimize(**kwargs: Any) -> _FakeFinalBatch:
            calls["n"] += 1
            st: _TrackedState = kwargs["system"]
            assert len(st.constraints) == 1
            if calls["n"] == 1:
                raise RuntimeError("CUDA out of memory")
            return _FakeFinalBatch(st.items)

    fake_torch = SimpleNamespace(
        long="int64",
        tensor=lambda vals, dtype=None, device=None: (vals, dtype, device),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setattr(_deps, "ts", _FakeTs())
    monkeypatch.setattr(_deps, "torch", fake_torch)
    monkeypatch.setattr(
        _deps,
        "ts_constraints",
        SimpleNamespace(FixAtoms=lambda atom_idx=None: ("FixAtoms", atom_idx)),
    )
    monkeypatch.setattr(_deps, "InFlightAutoBatcher", _FakeBatcher)

    slab = _make_atoms_with_cell()
    slab.set_constraint(FixAtoms(indices=[0, 2, 4]))
    combined = [slab.copy(), slab.copy()]
    cuda_model = SimpleNamespace(device="cuda:0", dtype="float32")
    key = _optimize._scaler_key(cuda_model, device="cuda:0", padding=0.5)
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
    assert _optimize._get_cached_scaler(key) == pytest.approx(499.5)
    assert state_refs[0]() is None
    assert len(out) == 2
    assert out[0] is not None and out[1] is None
    assert frozen_indices_from_constraints(out[0]) == [0, 2, 4]
    assert out[0].get_potential_energy() == pytest.approx(-12.0)


def test_optimize_isolated_and_relax_structures_batched(
    monkeypatch: pytest.MonkeyPatch,
):
    captured_opt: dict[str, Any] = {}

    class _FakeFinal:
        def __init__(self, items: list[Atoms]) -> None:
            self._items = items
            self.energy = [_FakeTensor([-3.0 - i]) for i in range(len(items))]
            self.forces, self.system_idx = _fake_batch_forces(len(items), len(items[0]))

        def to_atoms(self) -> list[Atoms]:
            return [a.copy() for a in self._items]

    class _FakeTs:
        Optimizer = MagicMock()
        CellFilter = SimpleNamespace(unit="unit_cell_filter")
        io = SimpleNamespace(atoms_to_state=lambda items, **_kw: items)

        @staticmethod
        def generate_force_convergence_fn(
            force_tol: float, include_cell_forces: bool = False
        ):
            captured_opt["include_cell_forces"] = include_cell_forces
            _ = force_tol
            return lambda *_a: True

        @staticmethod
        def optimize(**kwargs: Any) -> _FakeFinal:
            captured_opt.update(kwargs)
            items = kwargs["system"]
            return _FakeFinal([items] if isinstance(items, Atoms) else list(items))

    monkeypatch.setattr(_deps, "ts", _FakeTs())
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


# ---------------------------------------------------------------------------
# Live MLIP + TorchSim 0.7 CPU integration tests
# ---------------------------------------------------------------------------


def _cpu_mlip_test(fn: Any) -> Any:
    for mark in reversed(MLIP_CPU_MARKS):
        fn = mark(fn)
    return fn


@_cpu_mlip_test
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

    clear_autobatcher_cache(clear_capacity=True)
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
