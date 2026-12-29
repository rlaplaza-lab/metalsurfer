#!/usr/bin/env python3
"""Verify pip dependency resolution for core and ``[mlip]`` installations.

Runs ``pip install --dry-run --ignore-installed --report`` against either a
built wheel in ``--wheel-dir`` or a source directory (``--target``), asserting
that:

1. ``metalsurfer`` resolves to the exact project version (no backtracking).
2. Every direct core and ``[mlip]`` requirement from ``pyproject.toml`` is
   present in the resolved plan and satisfies its PEP 440 specifier.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

_KEY_SUMMARY_PKGS = (
    "metalsurfer",
    "torch",
    "torch-sim-atomistic",
    "fairchem-core",
    "fairchem-data-oc",
    "numpy",
    "rdkit",
    "ase",
    "scipy",
    "scikit-learn",
    "spglib",
    "pandas",
    "setuptools",
)


def _read_expected_version(repo_root: Path) -> str:
    text = (repo_root / "src" / "metalsurfer" / "_version.py").read_text(
        encoding="utf-8"
    )
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise RuntimeError("Could not parse __version__ from _version.py")
    return match.group(1)


def _load_pyproject(repo_root: Path) -> dict:
    return tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))


def _resolve_wheel(wheel_dir: Path, expected_version: str) -> Path:
    wheels = sorted(wheel_dir.glob(f"metalsurfer-{expected_version}-*.whl"))
    if len(wheels) != 1:
        found = [w.name for w in sorted(wheel_dir.glob("*.whl"))]
        raise RuntimeError(
            f"Expected exactly 1 wheel for metalsurfer=={expected_version} in "
            f"{wheel_dir}, found: {found}"
        )
    return wheels[0].resolve()


def _spec_for_target(
    *,
    target: Path,
    is_wheel: bool,
    extra: str | None,
) -> str:
    if is_wheel:
        uri = target.as_uri()
        if extra:
            return f"metalsurfer[{extra}] @ {uri}"
        return f"metalsurfer @ {uri}"
    if extra:
        return f"{target}[{extra}]"
    return str(target)


def _dry_run_resolve(
    spec: str,
    *,
    python_exe: str,
    extra_index_url: str | None = None,
) -> dict[str, str]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        report_path = Path(handle.name)
    try:
        cmd = [
            python_exe,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--ignore-installed",
            "--no-input",
            "--quiet",
            "--report",
            str(report_path),
        ]
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])
        cmd.append(spec)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"pip dry-run resolution failed for {spec!r} (rc={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
    finally:
        report_path.unlink(missing_ok=True)

    resolved: dict[str, str] = {}
    for entry in report.get("install", []):
        meta = entry.get("metadata", {})
        name = meta.get("name")
        version = meta.get("version")
        if name and version:
            resolved[canonicalize_name(str(name))] = str(version)
    return resolved


def verify_resolution(
    resolved: dict[str, str],
    *,
    expected_version: str,
    requirements: list[str],
    label: str,
) -> None:
    """Assert resolved versions include exact metalsurfer version and all reqs."""
    got_ms = resolved.get("metalsurfer")
    if got_ms != expected_version:
        raise RuntimeError(
            f"[{label}] metalsurfer resolved to {got_ms!r}, expected "
            f"{expected_version!r} (dependency backtracking or mismatch)"
        )
    for raw_req in requirements:
        req = Requirement(raw_req)
        if req.marker is not None and not req.marker.evaluate():
            continue
        pkg = canonicalize_name(req.name)
        if pkg not in resolved:
            raise RuntimeError(
                f"[{label}] direct dependency {req.name!r} missing from resolved plan"
            )
        ver = Version(resolved[pkg])
        if not req.specifier.contains(ver, prereleases=True):
            raise RuntimeError(
                f"[{label}] resolved {pkg}=={ver} does not satisfy {raw_req!r}"
            )


def _format_summary(resolved: dict[str, str], label: str) -> str:
    parts = [f"{pkg}={resolved[pkg]}" for pkg in _KEY_SUMMARY_PKGS if pkg in resolved]
    return f"[{label}] OK ({len(resolved)} packages): " + ", ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--wheel-dir",
        type=Path,
        help="Directory containing the built metalsurfer wheel (e.g. dist).",
    )
    group.add_argument(
        "--target",
        type=Path,
        help="Source directory to resolve (e.g. .).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing pyproject.toml and src/metalsurfer/_version.py.",
    )
    parser.add_argument(
        "--extra-index-url",
        default=None,
        help="Optional extra index URL forwarded to pip.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    expected_version = _read_expected_version(repo_root)
    pyproject = _load_pyproject(repo_root)
    core_reqs = list(pyproject["project"]["dependencies"])
    mlip_reqs = core_reqs + list(pyproject["project"]["optional-dependencies"]["mlip"])

    if args.wheel_dir is not None:
        target = _resolve_wheel(args.wheel_dir.resolve(), expected_version)
        is_wheel = True
    else:
        target = args.target.resolve()
        is_wheel = False

    checks = [
        ("core", None, core_reqs),
        ("mlip", "mlip", mlip_reqs),
    ]
    for label, extra, reqs in checks:
        spec = _spec_for_target(target=target, is_wheel=is_wheel, extra=extra)
        resolved = _dry_run_resolve(
            spec,
            python_exe=sys.executable,
            extra_index_url=args.extra_index_url,
        )
        verify_resolution(
            resolved,
            expected_version=expected_version,
            requirements=reqs,
            label=label,
        )
        print(_format_summary(resolved, label), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
