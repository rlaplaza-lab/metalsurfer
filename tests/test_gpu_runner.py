"""GPU runner collects node ids instead of a hardcoded list."""

import subprocess
from pathlib import Path

from tests.gpu_nodes import node_ids_from_collect_output

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "run_gpu_tests.sh"


def test_node_ids_from_collect_output_keeps_nodeids_only():
    text = """
tests/test_bayesian.py::test_bayesian_two_generations_on_defect_surface
tests/test_integration_mlip_pipeline.py::test_mlip_pipeline[ethene_ru]
tests/test_integration_water_cu_slab.py::test_run_adsorption_water_on_cu111

3/9 tests collected (6 deselected) in 0.40s
"""
    assert node_ids_from_collect_output(text) == [
        "tests/test_bayesian.py::test_bayesian_two_generations_on_defect_surface",
        "tests/test_integration_mlip_pipeline.py::test_mlip_pipeline[ethene_ru]",
        "tests/test_integration_water_cu_slab.py::test_run_adsorption_water_on_cu111",
    ]


def test_node_ids_from_collect_output_ignores_blank_and_summary():
    assert node_ids_from_collect_output("\nno tests collected\n") == []


def test_gpu_runner_collects_marker_and_does_not_hardcode_nodes():
    script = _SCRIPT.read_text()
    assert "--collect-only" in script
    assert 'MARKER="gpu_smoke"' in script
    assert 'MARKER="gpu"' in script
    assert "node_ids_from_collect_output" in script
    assert "METALSURFER_MP_SPAWN=1" in script
    assert "METALSURFER_CLEAR_GPU_PYTHON:-0" in script
    assert "test_mlip_pipeline[ethene_ru]" not in script
    assert "test_run_saturation_screening_h2_ni111_real_gpu" not in script
    assert "FAILED_NODES" in script
    assert "set +e" in script
    subprocess.run(["bash", "-n", str(_SCRIPT)], check=True)


def test_kaggle_gpu_runner_template_parses_and_hardens_mlip_install(tmp_path):
    import ast
    import json

    template_path = _ROOT / ".github" / "scripts" / "kaggle_gpu_runner.template.py"
    source = template_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(template_path))
    assert '"pytest"' in source
    assert '"only-if-needed"' in source
    assert "_assert_mlip_stack(py)" in source

    rendered = source
    replacements = {
        '"__GPU_MODE__"': json.dumps("smoke"),
        '"__EXAMPLE_SHARD__"': json.dumps("all"),
        '"__PYTEST_MARKER__"': json.dumps("gpu_smoke"),
        '"__HF_TOKEN__"': json.dumps("hf_test"),
    }
    for placeholder, value in replacements.items():
        assert rendered.count(placeholder) == 1
        rendered = rendered.replace(placeholder, value, 1)
    ast.parse(rendered, filename="kaggle_gpu_runner.py")

    ns: dict[str, object] = {}
    exec(compile(rendered, "kaggle_gpu_runner.py", "exec"), ns)
    assert ns["PYTEST_MARKER"] == "gpu_smoke"

    streamed: list[list[str]] = []
    ns["WORKDIR"] = tmp_path
    for fn_name in (
        "_log_kaggle_inputs",
        "_fetch_repo",
        "run",
        "_install_numpy",
        "_install_torch_stack",
        "_install_metalsurfer_mlip",
        "_shadow_broken_system_pkg_resources",
        "_assert_numpy_version",
        "_assert_cuda_usable",
        "_assert_mlip_stack",
    ):
        ns[fn_name] = lambda *_a, **_k: None
    ns["_resolve_python"] = lambda: ["python"]
    ns["_run_streaming"] = lambda cmd, _env: (streamed.append(list(cmd)), (0, []))[1]
    assert ns["main"]() == 0
    assert len(streamed) == 1
    cmd = streamed[0]
    m_idx = cmd.index("-m")
    # First "-m" is "pytest"; second "-m" is the marker override.
    marker_idx = cmd.index("-m", m_idx + 1)
    assert cmd[marker_idx + 1] == "gpu_smoke"


# ---------------------------------------------------------------------------
# Kaggle kernel poller, redaction, and auth guards
# ---------------------------------------------------------------------------

_SCRIPTS = _ROOT / ".github" / "scripts"


def _load_ci_script(name: str):
    import importlib.util
    import sys

    inserted = str(_SCRIPTS) not in sys.path
    if inserted:
        sys.path.insert(0, str(_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if inserted and str(_SCRIPTS) in sys.path:
            sys.path.remove(str(_SCRIPTS))


_KAGGLE_RUN = _load_ci_script("kaggle_run_kernel")
_COMPLETE = 'metalsurfergpuci-full has status "KernelWorkerStatus.COMPLETE"'
_RUNNING = 'metalsurfergpuci-full has status "KernelWorkerStatus.RUNNING"'


def test_push_quota_error_is_rejected() -> None:
    output = "Kernel push error: Maximum batch GPU session count of 2 reached.\n"
    assert _KAGGLE_RUN.push_was_rejected(output)
    assert not _KAGGLE_RUN.push_was_rejected("Kernel version 42 pushed.\n")


def test_immediate_terminal_status_waits_until_grace_expires() -> None:
    for status in (
        _COMPLETE,
        'slug has status "KernelWorkerStatus.ERROR"',
        'slug has status "KernelWorkerStatus.CANCELLED"',
    ):
        assert _KAGGLE_RUN.advance_kernel_wait(
            status,
            saw_active=False,
            stale_elapsed=0,
            fetch_seconds=15,
            stale_complete_seconds=300,
        ) == (None, False, 15)


def test_complete_without_an_active_poll_becomes_stale() -> None:
    assert _KAGGLE_RUN.advance_kernel_wait(
        _COMPLETE,
        saw_active=False,
        stale_elapsed=285,
        fetch_seconds=15,
        stale_complete_seconds=300,
    ) == ("stale", False, 300)


def test_complete_after_running_is_the_new_kernel() -> None:
    running, saw_active, stale_elapsed = _KAGGLE_RUN.advance_kernel_wait(
        _RUNNING, saw_active=False, stale_elapsed=30, fetch_seconds=15
    )
    assert (running, saw_active, stale_elapsed) == (None, True, 0)
    assert _KAGGLE_RUN.advance_kernel_wait(
        _COMPLETE, saw_active=saw_active, stale_elapsed=stale_elapsed, fetch_seconds=15
    ) == ("complete", True, 0)


def test_kernel_error_and_cancel_stop_the_wait() -> None:
    assert (
        _KAGGLE_RUN.advance_kernel_wait(
            'slug has status "KernelWorkerStatus.ERROR"',
            saw_active=True,
            stale_elapsed=0,
            fetch_seconds=15,
        )[0]
        == "error"
    )
    assert (
        _KAGGLE_RUN.advance_kernel_wait(
            'slug has status "KernelWorkerStatus.CANCELLED"',
            saw_active=True,
            stale_elapsed=0,
            fetch_seconds=15,
        )[0]
        == "cancel"
    )


def test_wait_for_kernel_retries_transient_http_500_status_errors(monkeypatch) -> None:
    polls = iter(
        [
            subprocess.CompletedProcess(["kaggle"], 0, stdout=_RUNNING, stderr=""),
            subprocess.CompletedProcess(
                ["kaggle"],
                1,
                stdout="",
                stderr="500 Server Error: Internal Server Error for url: GetKernelSessionStatus",
            ),
            subprocess.CompletedProcess(["kaggle"], 0, stdout=_COMPLETE, stderr=""),
        ]
    )
    monkeypatch.setattr(_KAGGLE_RUN, "run_cmd", lambda *_a, **_k: next(polls))
    monkeypatch.setattr(_KAGGLE_RUN.time, "sleep", lambda _s: None)
    assert (
        _KAGGLE_RUN.wait_for_kernel("metalsurfergpuci-examples", fetch_seconds=1)
        == "complete"
    )


def test_wait_for_kernel_stops_after_repeated_poll_failures(monkeypatch) -> None:
    failed = subprocess.CompletedProcess(
        ["kaggle"], 1, stdout="", stderr="500 Server Error: Internal Server Error"
    )
    calls = 0

    def _always_fail(*_a, **_k):
        nonlocal calls
        calls += 1
        return failed

    monkeypatch.setattr(_KAGGLE_RUN, "run_cmd", _always_fail)
    monkeypatch.setattr(_KAGGLE_RUN.time, "sleep", lambda _s: None)
    assert (
        _KAGGLE_RUN.wait_for_kernel(
            "metalsurfergpuci-examples", fetch_seconds=1, max_poll_failures=3
        )
        == "error"
    )
    assert calls == 3


def test_kaggle_status_timeout_redaction_and_auth_guards(monkeypatch) -> None:
    import pytest

    running = (
        'metalsurfergpuci-error-cancel-complete has status "KernelWorkerStatus.RUNNING"'
    )
    assert _KAGGLE_RUN.advance_kernel_wait(
        running, saw_active=False, stale_elapsed=0, fetch_seconds=15
    ) == (None, True, 0)

    clock = iter([0.0, 100.0])
    monkeypatch.setattr(_KAGGLE_RUN.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(_KAGGLE_RUN.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        _KAGGLE_RUN,
        "run_cmd",
        lambda *_a, **_k: subprocess.CompletedProcess(
            ["kaggle"], 0, stdout=_RUNNING, stderr=""
        ),
    )
    assert (
        _KAGGLE_RUN.wait_for_kernel(
            "metalsurfergpuci-examples", fetch_seconds=1, timeout_seconds=50
        )
        == "timeout"
    )

    common = _load_ci_script("kaggle_log_common")
    redacted = common.redact_text(
        'huggingface cache loaded tokenizer=fast hf_secret-12 {"key": "legacy-k"}'
    )
    assert "tokenizer=fast" in redacted
    assert "hf_secret-12" not in redacted
    assert "legacy-k" not in redacted
    monkeypatch.setattr(
        common.subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess(
            ["kaggle"], 1, stdout="KGAT_abc123", stderr="hf_xyz987"
        ),
    )
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        common.run_cmd(["kaggle"], check=True)
    assert "KGAT_abc123" not in (exc_info.value.output or "")
    assert "hf_xyz987" not in (exc_info.value.stderr or "")

    auth = _load_ci_script("setup_kaggle_auth")
    for raw_json in ('{"key": "legacy-secret"}', '{"username": null, "key": "secret"}'):
        with pytest.raises(SystemExit, match="(?i)username"):
            auth.parse_secret(raw_json)

    # Stale kernel status must not download or dump the previous run's log.
    runner_tmpl = _load_ci_script("kaggle_gpu_runner.template")
    assert not runner_tmpl._is_unexpected_oom_line(
        "tests/test_optimization.py::test_cuda_out_of_memory_backoff PASSED [ 12%]"
    )
    assert runner_tmpl._is_unexpected_oom_line(
        "torch.OutOfMemoryError: CUDA out of memory."
    )

    # Truncated JSON array / JSONL logs preserve the parsed prefix.
    assert (
        common.parse_kaggle_log('[{"data": "line1\\n"}, {"data": "trunc') == "line1\n"
    )
    assert common.parse_kaggle_log('{"data": "line1\\n"}\n{"data": "trunc') == "line1\n"


def test_wait_for_kernel_whitespace_stdout_falls_back_to_stderr(monkeypatch) -> None:
    polls = iter(
        [
            subprocess.CompletedProcess(["kaggle"], 0, stdout="\n", stderr=_RUNNING),
            subprocess.CompletedProcess(["kaggle"], 0, stdout="\n", stderr=_COMPLETE),
        ]
    )
    monkeypatch.setattr(_KAGGLE_RUN, "run_cmd", lambda *_a, **_k: next(polls))
    monkeypatch.setattr(_KAGGLE_RUN.time, "sleep", lambda _s: None)
    assert (
        _KAGGLE_RUN.wait_for_kernel("metalsurfergpuci-smoke", fetch_seconds=1)
        == "complete"
    )


def test_kaggle_main_skips_log_download_when_never_active(monkeypatch) -> None:
    import sys

    fake_code = _SCRIPTS / "kaggle_gpu_runner.template.py"
    monkeypatch.setattr(
        _KAGGLE_RUN,
        "write_kernel_metadata",
        lambda **_k: ("owner/slug", "Kernel version 1 pushed."),
    )
    monkeypatch.setattr(
        sys, "argv", ["kaggle_run_kernel.py", "--code-file", str(fake_code)]
    )
    for outcome in ("stale", "timeout", "error"):
        dump_calls: list[str] = []

        def _fake_wait(*_a, active_state=None, _outcome=outcome, **_k):
            if active_state is not None:
                active_state.append(False)
            return _outcome

        monkeypatch.setattr(_KAGGLE_RUN, "wait_for_kernel", _fake_wait)
        monkeypatch.setattr(
            _KAGGLE_RUN,
            "download_and_dump_kernel_logs",
            lambda *_a, _calls=dump_calls, **_k: _calls.append("called") or ("", []),
        )
        assert _KAGGLE_RUN.main() == 1
        assert dump_calls == []
