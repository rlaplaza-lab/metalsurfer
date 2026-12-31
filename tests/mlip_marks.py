"""MLIP and GPU pytest marks.

Torch, FairChem, and CUDA are imported only when the session can run ``mlip``
or ``gpu`` tests. ``pytest -m quick`` leaves that stack unloaded.
"""

from __future__ import annotations

import functools
import importlib.util

import pytest

from . import _session_flags

_MLIP_REASON = "MLIP stack (torch/fairchem/torch-sim-atomistic) not installed"
_CUDA_REASON = "CUDA GPU required; skipped in CI (no GPU)"


def torch_is_installed() -> bool:
    """Whether ``torch`` is installed, checked via ``find_spec`` without importing."""
    return importlib.util.find_spec("torch") is not None


def _check_importable(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


@functools.lru_cache(maxsize=1)
def _has_mlip_stack() -> bool:
    """Whether the full MLIP stack (torch/fairchem/torch-sim/fairchem-data-oc) imports."""
    return all(
        _check_importable(pkg)
        for pkg in ("torch", "fairchem", "torch_sim", "fairchem.data.oc")
    )


@functools.lru_cache(maxsize=1)
def _cuda_available() -> bool:
    """Whether torch is importable and reports an available CUDA device."""
    if not _check_importable("torch"):
        return False
    try:
        import torch as _t

        return bool(_t.cuda.is_available())
    except (ImportError, RuntimeError, AttributeError):
        return False


def _skip_without_mlip() -> pytest.MarkDecorator:
    return pytest.mark.skipif(not _has_mlip_stack(), reason=_MLIP_REASON)


def _skip_without_cuda() -> pytest.MarkDecorator:
    return pytest.mark.skipif(not _cuda_available(), reason=_CUDA_REASON)


def _cpu_marks() -> list[pytest.MarkDecorator]:
    marks = [pytest.mark.mlip]
    if _session_flags.mlip_probe_enabled:
        marks.append(_skip_without_mlip())
    return marks


def _gpu_marks() -> list[pytest.MarkDecorator]:
    marks = [pytest.mark.mlip, pytest.mark.gpu]
    if _session_flags.mlip_probe_enabled:
        marks.append(_skip_without_mlip())
        marks.append(_skip_without_cuda())
    return marks


MLIP_CPU_MARKS = _cpu_marks()
GPU_MLIP_MARKS = _gpu_marks()


def cpu_mlip_test(fn):
    for mark in reversed(MLIP_CPU_MARKS):
        fn = mark(fn)
    return fn


def gpu_mlip_test(fn):
    for mark in reversed(GPU_MLIP_MARKS):
        fn = mark(fn)
    return fn


@functools.lru_cache(maxsize=4)
def load_uma(model_name: str, device: str, task_name: str):
    """One UMA load per process. Imported here so collection stays free of MLIP."""
    from metalsurfer.optimization import setup_single_model

    return setup_single_model(model_name, device, task_name=task_name)
