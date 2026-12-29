#!/usr/bin/env python3
"""Kaggle kernel entry point for metalsurfer GPU CI (rendered by kaggle-gpu.yml).

Modes (__GPU_MODE__):
  smoke    -- gpu_smoke test subset (~15 min on T4)
  full     -- full GPU test suite via run_gpu_tests.sh (~50-85 min on T4)
  examples -- run_all_examples.sh, optionally sharded via __EXAMPLE_SHARD__
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import tomllib
import traceback
from pathlib import Path
from typing import Any

GPU_MODE = "__GPU_MODE__"
RUN_STAMP = "__RUN_STAMP__"
EXAMPLE_SHARD = "__EXAMPLE_SHARD__"
PYTEST_MARKER = "__PYTEST_MARKER__"
TIMEOUT_SECONDS = "__TIMEOUT_SECONDS__"
HF_TOKEN = "__HF_TOKEN__"
CONDA_ENV = "metalsurfer-gpu"
# Use /tmp so pytest/pip artifacts are not saved as Kaggle kernel output.
WORKDIR = Path("/tmp/metalsurfer")
DATASET_OWNER = "rlaplaza"
DATASET_SLUG = "metalsurfercisrc"
SOURCE_ARCHIVE = "metalsurfer-src.tar.gz"
SOURCE_ARCHIVE_STEM = SOURCE_ARCHIVE.removesuffix(".tar.gz")
_MIN_CUDA_SM_MAJOR = 7
_MAX_COLLECTED_OOM_LINES = 20
_TIMEOUT_CLEANUP_MARGIN_SECONDS = 120
_TERM_GRACE_SECONDS = 10.0


def log(message: str) -> None:
    print(message, flush=True)


def run(
    cmd: list[str], *, cwd: str | Path | None = None, env: dict[str, str] | None = None
) -> None:
    log("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


def _log_kaggle_inputs() -> None:
    inputs_root = Path("/kaggle/input")
    if not inputs_root.is_dir():
        log("No /kaggle/input directory mounted")
        return
    log("Kaggle input mounts:")
    for path in sorted(inputs_root.rglob("*")):
        if path.is_file():
            log(f"  {path} ({path.stat().st_size} bytes)")


def _conda_exe() -> str | None:
    """Return a usable conda executable, or None when conda is unavailable."""
    for candidate in (
        os.environ.get("CONDA_EXE", ""),
        "/opt/conda/bin/conda",
        "conda",
    ):
        if not candidate:
            continue
        if os.path.isfile(candidate):
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _conda_python(conda: str) -> list[str]:
    conda_env = os.environ.copy()
    conda_env["CONDA_PLUGINS_AUTO_ACCEPT_TOS"] = "yes"
    for tos_cmd in (
        [
            conda,
            "tos",
            "accept",
            "--override-channels",
            "--channel",
            "https://repo.anaconda.com/pkgs/main",
        ],
        [
            conda,
            "tos",
            "accept",
            "--override-channels",
            "--channel",
            "https://repo.anaconda.com/pkgs/r",
        ],
    ):
        subprocess.run(tos_cmd, env=conda_env, check=False)
    run([conda, "create", "-y", "-n", CONDA_ENV, "python=3.12"], env=conda_env)
    return [conda, "run", "--no-capture-output", "-n", CONDA_ENV, "python"]


def _resolve_python() -> list[str]:
    """Prefer the conda env interpreter; fall back to system Python when absent."""
    conda = _conda_exe()
    if conda is not None:
        return _conda_python(conda)
    log(f"conda not found; using system interpreter {sys.executable}")
    return [sys.executable]


def _safe_extractall(tar: tarfile.TarFile, path: Path) -> None:
    tar.extractall(path=path, filter="data")


def _extract_dataset_archive(archive: Path) -> None:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir(parents=True, exist_ok=True)
    log(f"Extracting bundled source from {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        _safe_extractall(tar, WORKDIR)


def _resolve_dataset_dir(
    *, require_archive: bool = True, input_root: Path = Path("/kaggle/input")
) -> Path | None:
    """Locate the mounted CI source dataset regardless of Kaggle's mount layout."""
    marker = SOURCE_ARCHIVE if require_archive else "pyproject.toml"
    roots = [
        input_root / DATASET_SLUG,
        input_root / "datasets" / DATASET_OWNER / DATASET_SLUG,
    ]
    if input_root.is_dir():
        roots.extend(
            match
            for match in sorted(input_root.rglob(DATASET_SLUG))
            if match not in roots
        )
    for base in roots:
        if not base.is_dir():
            continue
        candidates = (base,) if require_archive else (base, base / SOURCE_ARCHIVE_STEM)
        for cand in candidates:
            if cand.is_dir() and (cand / marker).is_file():
                return cand
    return None


def _fetch_repo_from_dataset() -> bool:
    archive_dir = _resolve_dataset_dir(require_archive=True)
    if archive_dir is not None:
        _extract_dataset_archive(archive_dir / SOURCE_ARCHIVE)
        return True
    tree_dir = _resolve_dataset_dir(require_archive=False)
    if tree_dir is not None:
        if WORKDIR.exists():
            shutil.rmtree(WORKDIR)
        log(f"Copying bundled source tree from {tree_dir}")
        shutil.copytree(
            tree_dir,
            WORKDIR,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            dirs_exist_ok=True,
        )
        return True
    return False


def _fetch_repo() -> None:
    if not _fetch_repo_from_dataset():
        raise FileNotFoundError(
            "Kaggle dataset bundle 'rlaplaza/metalsurfercisrc' not found in the "
            "kernel input; the kaggle-gpu.yml workflow publishes and polls it to "
            "'complete' before launching the kernel."
        )
    log("Using CI source bundle from Kaggle dataset input")


def _verify_bundle_stamp() -> None:
    expected = RUN_STAMP.strip()
    if not expected or expected.startswith("__"):
        return
    stamp_file = WORKDIR / ".ci_bundle_stamp.json"
    if not stamp_file.is_file():
        raise RuntimeError(
            f"CI source bundle missing {stamp_file}; dataset version may be stale "
            f"(expected {expected!r})"
        )
    payload = json.loads(stamp_file.read_text(encoding="utf-8"))
    actual = str(payload.get("run_stamp", ""))
    if actual != expected:
        raise RuntimeError(
            f"Stale Kaggle dataset bundle: expected run_stamp={expected!r}, "
            f"found {actual!r}"
        )
    log(f"Verified CI source bundle stamp: {actual}")


@functools.lru_cache(maxsize=4)
def _load_project_metadata(pyproject_path: Path) -> dict[str, Any]:
    return tomllib.loads(pyproject_path.read_text(encoding="utf-8"))


def _project_metadata() -> dict[str, Any]:
    return _load_project_metadata(WORKDIR / "pyproject.toml")


def _install_metalsurfer_mlip(pip: list[str]) -> None:
    """Install ``metalsurfer[mlip]`` + ``pytest`` coherently from PyPI.

    PyPI Linux x86_64 ``torch`` wheels bundle the CUDA runtime compatible with
    ``fairchem-core`` and ``torch-sim-atomistic``, so a single resolver pass
    keeps the full MLIP dependency graph consistent.
    """
    run(
        [
            *pip,
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--upgrade-strategy",
            "only-if-needed",
            "-e",
            ".[mlip]",
            "pytest",
        ]
    )


def _shadow_broken_system_pkg_resources(py: list[str], pip: list[str]) -> None:
    """Reinstall ``setuptools<81`` only if ``import pkg_resources`` fails in *py*."""
    probe = subprocess.run(
        [*py, "-c", "import pkg_resources"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        log("pkg_resources imports cleanly; no shadowing needed")
        return
    # setuptools 80.9.0 is the last release shipping pkg_resources.
    run([*pip, "install", "--no-cache-dir", "--force-reinstall", "setuptools<81"])
    log("Installed setuptools<81 to provide a working pkg_resources")


def _assert_cuda_usable(py: list[str]) -> None:
    run(
        [
            *py,
            "-c",
            (
                "import torch\n"
                "if not torch.cuda.is_available():\n"
                "    raise SystemExit('CUDA required')\n"
                "name = torch.cuda.get_device_name()\n"
                "cap = torch.cuda.get_device_capability()\n"
                "print(f'GPU: {name}, capability sm_{cap[0]}{cap[1]}')\n"
                f"if cap[0] < {_MIN_CUDA_SM_MAJOR}:\n"
                "    raise SystemExit(\n"
                "        f'GPU {name} (sm_{cap[0]}{cap[1]}) is incompatible with the '\n"
                "        'installed PyTorch CUDA build; use machine_shape NvidiaTeslaT4'\n"
                "    )\n"
                "torch.ones(1, device='cuda')\n"
                "print('CUDA smoke test passed')\n"
            ),
        ]
    )


def _assert_mlip_stack(py: list[str]) -> None:
    data = _project_metadata()
    reqs = list(data["project"]["dependencies"]) + list(
        data["project"]["optional-dependencies"]["mlip"]
    )
    run(
        [
            *py,
            "-c",
            (
                "import fairchem.core, numpy as np, torch, torch_sim\n"
                "import importlib.metadata as md\n"
                "from packaging.requirements import Requirement\n"
                "from packaging.version import Version\n"
                f"for raw in {reqs!r}:\n"
                "    req = Requirement(raw)\n"
                "    if req.marker is not None and not req.marker.evaluate():\n"
                "        continue\n"
                "    ver = Version(md.version(req.name))\n"
                "    if not req.specifier.contains(ver, prereleases=True):\n"
                "        raise SystemExit(f'{req.name}=={ver} does not satisfy {raw!r}')\n"
                "nv_ver = md.version('nvalchemi-toolkit-ops')\n"
                "fdoc_ver = md.version('fairchem-data-oc')\n"
                "print(\n"
                "    f'MLIP stack: numpy={np.__version__} torch={torch.__version__} '\n"
                "    f'torch_sim={torch_sim.__version__} '\n"
                "    f'fairchem_core={fairchem.core.__version__} '\n"
                "    f'fairchem_data_oc={fdoc_ver} '\n"
                "    f'nvalchemi_toolkit_ops={nv_ver}'\n"
                ")\n"
            ),
        ]
    )


def _configure_hf_auth(env: dict[str, str]) -> None:
    token = (HF_TOKEN or "").strip()
    if not token or token.startswith("__HF_"):
        raise SystemExit(
            "HF_TOKEN placeholder was not rendered; gated UMA weights cannot download."
        )
    env["HF_TOKEN"] = token
    env["HUGGING_FACE_HUB_TOKEN"] = token


def _resolve_python_bin(py: list[str]) -> str:
    """Return an absolute interpreter path suitable for run_gpu_tests.sh."""
    if len(py) == 1:
        return py[0]
    completed = subprocess.run(
        [*py, "-c", "import sys; print(sys.executable)"],
        check=True,
        capture_output=True,
        text=True,
    )
    path = completed.stdout.strip()
    if not path:
        raise RuntimeError("failed to resolve Python executable for GPU runner")
    return path


_PYTEST_OK_TAIL_RE = re.compile(r"\b(?:PASSED|SKIPPED|XFAIL|XPASS)(?:\s+\[\s*\d+%\])?$")
_PYTEST_OK_HEAD_RE = re.compile(r"^(?:PASSED|SKIPPED|XFAIL|XPASS)\s+tests/")


def _is_unexpected_oom_line(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith("tests/") and _PYTEST_OK_TAIL_RE.search(stripped):
        return False
    if _PYTEST_OK_HEAD_RE.match(stripped):
        return False
    lowered = stripped.lower()
    if "gpu capacity failure during" in lowered and "retrying with scaler=" in lowered:
        return False
    if "parallel capacity probe failed" in lowered and "using capacity=" in lowered:
        return False
    return (
        "cuda out of memory" in lowered
        or "hip out of memory" in lowered
        or "torch.outofmemoryerror" in lowered
        or "torch.cuda.outofmemoryerror" in lowered
        or "outofmemoryerror:" in lowered
    )


def _resolve_timeout_seconds() -> int | None:
    """Return internal runner deadline (leaving margin before Kaggle hard kill)."""
    raw = str(TIMEOUT_SECONDS).strip()
    if not raw or raw.startswith("__TIMEOUT_"):
        return None
    total = int(raw)
    if total <= 0:
        return None
    if total > _TIMEOUT_CLEANUP_MARGIN_SECONDS + 60:
        return total - _TIMEOUT_CLEANUP_MARGIN_SECONDS
    return total


def _terminate_process_group(
    proc: subprocess.Popen[str], *, grace_seconds: float = _TERM_GRACE_SECONDS
) -> None:
    """Terminate *proc* and its entire process group (SIGTERM then SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=max(0.0, float(grace_seconds)))
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)


def _run_streaming(
    cmd: list[str],
    env: dict[str, str],
    *,
    timeout_seconds: float | None = None,
) -> tuple[int, list[str]]:
    """Run *cmd* in its own process group, tee output, and cancel on timeout/signal."""
    oom_lines: list[str] = []
    timed_out = threading.Event()
    received_signal: list[int] = []
    term_lock = threading.Lock()

    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    ) as proc:

        def _cancel_proc() -> None:
            with term_lock:
                _terminate_process_group(proc)

        def _on_timeout() -> None:
            timed_out.set()
            log(
                f"ERROR: Kaggle runner hit internal timeout ({timeout_seconds}s); "
                "terminating subprocess group"
            )
            _cancel_proc()

        def _on_signal(signum: int, _frame: Any) -> None:
            # Keep signal handler async-signal-safe: no buffered stdout I/O or
            # non-reentrant lock acquisition; ``finally`` performs full teardown.
            received_signal.append(signum)
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)

        timer: threading.Timer | None = None
        if timeout_seconds is not None and timeout_seconds > 0:
            timer = threading.Timer(float(timeout_seconds), _on_timeout)
            timer.daemon = True
            timer.start()

        prev_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                if len(
                    oom_lines
                ) < _MAX_COLLECTED_OOM_LINES and _is_unexpected_oom_line(line):
                    oom_lines.append(line.rstrip())
            returncode = proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
            _cancel_proc()

    if timed_out.is_set():
        return 124, oom_lines
    if received_signal:
        return 128 + received_signal[0], oom_lines
    return returncode, oom_lines


def main() -> int:
    rc = 1
    try:
        if RUN_STAMP and not RUN_STAMP.startswith("__"):
            log(f"KAGGLE_CI_RUN_STAMP={RUN_STAMP}")
        _log_kaggle_inputs()
        _fetch_repo()
        _verify_bundle_stamp()
        os.chdir(WORKDIR)

        py = _resolve_python()
        pip = [*py, "-m", "pip"]
        run([*pip, "install", "--upgrade", "pip"])
        log("Installing metalsurfer[mlip] + pytest for GPU suite")
        _install_metalsurfer_mlip(pip)
        # After all installs: shadow any Python-3.12-incompatible system
        # pkg_resources if import pkg_resources fails.
        _shadow_broken_system_pkg_resources(py, pip)
        _assert_cuda_usable(py)
        _assert_mlip_stack(py)

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env["METALSURFER_CLEAR_GPU_PYTHON"] = "0"
        _configure_hf_auth(env)

        mode = (GPU_MODE or "smoke").strip().lower()
        if mode.startswith("__gpu_"):
            mode = "smoke"
        if mode not in ("smoke", "full", "examples"):
            raise SystemExit(
                f"Unsupported GPU_MODE={mode!r}; expected smoke, full, or examples"
            )

        runner_timeout = _resolve_timeout_seconds()
        if runner_timeout is not None:
            log(f"Internal subprocess timeout budget: {runner_timeout}s")

        marker_override = (PYTEST_MARKER or "").strip()
        if marker_override.startswith("__PYTEST_"):
            marker_override = ""
        if marker_override:
            env["METALSURFER_MP_SPAWN"] = "1"
            pytest_cmd = [
                *py,
                "-m",
                "pytest",
                "tests/",
                "-m",
                marker_override,
                "-v",
                "--tb=short",
                "--capture=tee-sys",
                "--log-cli-level=INFO",
                "-rA",
                "--durations=25",
            ]
            log("+ " + " ".join(pytest_cmd))
            returncode, oom_lines = _run_streaming(
                pytest_cmd, env, timeout_seconds=runner_timeout
            )
        elif mode == "examples":
            script = WORKDIR / "scripts" / "run_all_examples.sh"
            if not script.is_file():
                raise FileNotFoundError(f"Missing examples runner: {script}")
            shard = (EXAMPLE_SHARD or "all").strip().lower()
            if shard.startswith("__example_"):
                shard = "all"
            env["METALSURFER_EXAMPLE_SHARD"] = shard
            python_bin = _resolve_python_bin(py)
            cmd = ["bash", str(script), python_bin]
            log("+ " + " ".join(cmd))
            returncode, oom_lines = _run_streaming(
                cmd, env, timeout_seconds=runner_timeout
            )
        else:
            env["METALSURFER_GPU_MODE"] = mode
            script = WORKDIR / "scripts" / "run_gpu_tests.sh"
            if not script.is_file():
                raise FileNotFoundError(f"Missing GPU runner script: {script}")
            python_bin = _resolve_python_bin(py)
            cmd = ["bash", str(script), python_bin]
            log("+ " + " ".join(cmd))
            returncode, oom_lines = _run_streaming(
                cmd, env, timeout_seconds=runner_timeout
            )

        if oom_lines:
            log("")
            log(
                "metalsurfer GPU CI: CUDA out-of-memory observed in kernel log. "
                "Failing the job even if pytest exit code was zero."
            )
            for line in oom_lines:
                log(f"  OOM> {line}")
            rc = returncode or 1
            return rc
        rc = int(returncode)
        return rc
    except Exception:
        log("metalsurfer Kaggle runner failed:")
        log(traceback.format_exc())
        rc = 1
        return 1
    finally:
        log(f"KAGGLE_CI_EXIT_CODE={rc}")


if __name__ == "__main__":
    sys.exit(main())
