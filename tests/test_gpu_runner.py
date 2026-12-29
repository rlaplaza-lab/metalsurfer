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


def test_gpu_runner_executes_collected_nodes_and_reports_failures(tmp_path: Path):
    """run_gpu_tests.sh collects dynamically, isolates nodes, and continues past failures."""
    import os
    import sys

    subprocess.run(["bash", "-n", str(_SCRIPT)], check=True)

    log_file = tmp_path / "calls.log"
    fake_py = tmp_path / "python3"
    fake_py.write_text(
        f"""#!{sys.executable}
import os, subprocess, sys
args = sys.argv[1:]
if args[:1] == ["-c"]:
    raise SystemExit(subprocess.call([sys.executable, *args]))
with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
    fh.write(f"{{os.environ.get('METALSURFER_MP_SPAWN')}} | {{' '.join(args)}}\\n")
if "--collect-only" in args:
    print("tests/test_fake.py::test_pass")
    print("tests/test_fake.py::test_fail")
    print("2/2 tests collected in 0.01s")
    raise SystemExit(0)
if "tests/test_fake.py::test_fail" in args and os.environ.get("FAKE_FAIL") == "1":
    raise SystemExit(1)
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    env_pass = {
        **os.environ,
        "METALSURFER_GPU_MODE": "smoke",
        "METALSURFER_CLEAR_GPU_PYTHON": "0",
        "FAKE_FAIL": "0",
    }
    proc_ok = subprocess.run(
        ["bash", str(_SCRIPT), str(fake_py)],
        env=env_pass,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "Collected 2 GPU test(s) for -m gpu_smoke" in proc_ok.stdout
    calls = log_file.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3
    assert all(line.startswith("1 | ") for line in calls)
    assert "--collect-only" in calls[0] and "-m gpu_smoke" in calls[0]
    assert "tests/test_fake.py::test_pass" in calls[1]
    assert "tests/test_fake.py::test_fail" in calls[2]

    log_file.unlink()
    env_fail = {
        **os.environ,
        "METALSURFER_GPU_MODE": "full",
        "METALSURFER_CLEAR_GPU_PYTHON": "0",
        "FAKE_FAIL": "1",
    }
    proc_fail = subprocess.run(
        ["bash", str(_SCRIPT), str(fake_py)],
        env=env_fail,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 1
    assert "NODE PASSED: tests/test_fake.py::test_pass" in proc_fail.stdout
    assert "NODE FAILED: tests/test_fake.py::test_fail (exit 1)" in proc_fail.stdout
    assert "FAIL  tests/test_fake.py::test_fail" in proc_fail.stdout


def test_kaggle_runner_resolves_auto_extracted_archive_subdir(tmp_path: Path):
    """_resolve_dataset_dir finds Kaggle's <owner>/<slug>/metalsurfer-src/ layout."""
    import importlib.util

    template = _ROOT / ".github" / "scripts" / "kaggle_gpu_runner.template.py"
    spec = importlib.util.spec_from_file_location("kaggle_runner_tpl_test", template)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    extracted = (
        tmp_path
        / "datasets"
        / mod.DATASET_OWNER
        / mod.DATASET_SLUG
        / mod.SOURCE_ARCHIVE_STEM
    )
    extracted.mkdir(parents=True)
    (extracted / "pyproject.toml").write_text("[project]\nname='metalsurfer'\n")
    assert mod._resolve_dataset_dir(require_archive=True, input_root=tmp_path) is None
    assert (
        mod._resolve_dataset_dir(require_archive=False, input_root=tmp_path)
        == extracted
    )
