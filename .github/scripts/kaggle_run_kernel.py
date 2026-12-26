#!/usr/bin/env python3
"""Push a Kaggle GPU kernel, wait for completion, and report parsed logs."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from kaggle_log_common import download_and_dump_kernel_logs, run_cmd

# A newly pushed GPU kernel moves through queued/running before COMPLETE.
# Status that is already COMPLETE on the first polls is the previous run
# (a rejected push still exits 0 and leaves that status in place).
_ACTIVE_STATUS_MARKERS = ("queued", "running", "pending")
_STATUS_TOKEN_RE = re.compile(r"kernelworkerstatus\.([a-z_]+)")
_STALE_COMPLETE_SECONDS = 300
_MAX_CONSECUTIVE_POLL_FAILURES = 10
_DEFAULT_WAIT_TIMEOUT_SECONDS = 10800


def write_kernel_metadata(
    *,
    staging_dir: Path,
    slug: str,
    title: str,
    code_file: Path,
    dataset_sources: list[str],
    timeout_seconds: int,
    machine_shape: str,
) -> tuple[str, str]:
    run_cmd(["kaggle", "kernels", "init", "-p", str(staging_dir)])
    metadata_path = staging_dir / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    owner = str(metadata.get("id", slug)).split("/")[0]
    resolved_id = slug if "/" in slug else f"{owner}/{slug}"
    metadata["id"] = resolved_id
    metadata["title"] = title
    metadata["code_file"] = str(code_file.resolve())
    metadata["language"] = "python"
    metadata["kernel_type"] = "script"
    metadata["is_private"] = True
    metadata["enable_gpu"] = True
    metadata["enable_tpu"] = False
    metadata["enable_internet"] = True
    metadata["dataset_sources"] = dataset_sources
    if machine_shape:
        metadata["machine_shape"] = machine_shape
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    push_cmd = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
    if timeout_seconds > 0:
        push_cmd.extend(["--timeout", str(timeout_seconds)])
    pushed = run_cmd(push_cmd)
    return resolved_id, f"{pushed.stdout or ''}\n{pushed.stderr or ''}"


def push_was_rejected(output: str) -> bool:
    """True when the Kaggle CLI reported a push failure but exited 0."""
    return "kernel push error" in output.lower()


def _extract_status_text(status: str) -> str:
    """Extract only the status field from a Kaggle CLI status line."""
    lowered = status.lower()
    match = _STATUS_TOKEN_RE.search(lowered)
    if match is not None:
        return match.group(1)
    if "has status" in lowered:
        return lowered.split("has status", 1)[1]
    return lowered


def advance_kernel_wait(
    status: str,
    *,
    saw_active: bool,
    stale_elapsed: int,
    fetch_seconds: int,
    stale_complete_seconds: int = _STALE_COMPLETE_SECONDS,
) -> tuple[str | None, bool, int]:
    """Advance one status poll.

    Returns ``(terminal, saw_active, stale_elapsed)``. ``terminal`` is
    ``complete``, ``error``, ``cancel``, or ``stale`` when the wait should
    stop, and ``None`` while the new run has not finished.
    """
    state_text = _extract_status_text(status)
    active_now = any(marker in state_text for marker in _ACTIVE_STATUS_MARKERS)
    if active_now:
        return None, True, 0
    terminal: str | None = None
    if "error" in state_text:
        terminal = "error"
    elif "cancel" in state_text:
        terminal = "cancel"
    elif "complete" in state_text:
        terminal = "complete"
    if terminal is not None:
        if saw_active:
            return terminal, True, 0
        stale_elapsed += max(fetch_seconds, 1)
        if stale_elapsed >= stale_complete_seconds:
            return "stale", False, stale_elapsed
        return None, False, stale_elapsed
    return None, saw_active, stale_elapsed


def wait_for_kernel(
    slug: str,
    *,
    fetch_seconds: int,
    timeout_seconds: int = _DEFAULT_WAIT_TIMEOUT_SECONDS,
    max_poll_failures: int = _MAX_CONSECUTIVE_POLL_FAILURES,
    active_state: list[bool] | None = None,
) -> str:
    saw_active = False
    stale_elapsed = 0
    poll_failures = 0
    deadline = (
        time.monotonic() + float(timeout_seconds) if timeout_seconds > 0 else None
    )

    def _finish(result: str) -> str:
        if active_state is not None:
            active_state.append(saw_active)
        return result

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            print(
                f"Kaggle kernel wait timed out after {timeout_seconds}s.",
                file=sys.stderr,
            )
            return _finish("timeout")
        completed = run_cmd(["kaggle", "kernels", "status", slug], check=False)
        status = (completed.stdout or "").strip() or (completed.stderr or "").strip()
        if completed.returncode != 0:
            poll_failures += 1
            print(
                f"Transient status poll failure ({poll_failures}/{max_poll_failures}, "
                f"rc={completed.returncode})",
                file=sys.stderr,
            )
            if poll_failures >= max_poll_failures:
                return _finish("error")
            time.sleep(fetch_seconds)
            continue
        poll_failures = 0
        decision, saw_active, stale_elapsed = advance_kernel_wait(
            status,
            saw_active=saw_active,
            stale_elapsed=stale_elapsed,
            fetch_seconds=fetch_seconds,
        )
        if decision == "stale":
            print(
                "Kernel never left previous terminal status after push; "
                "refusing the previous log.",
                file=sys.stderr,
            )
            return _finish(decision)
        if decision is not None:
            return _finish(decision)
        if not saw_active and stale_elapsed > 0:
            print(
                "Kernel status is still terminal from the previous run; "
                "waiting for the new push to start."
            )
        time.sleep(fetch_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", default="metalsurfergpuci")
    parser.add_argument(
        "--slug-suffix",
        default="",
        help="Appended to --slug and --title (optional suite label)",
    )
    parser.add_argument("--title", default="MetalsurferGpuCI")
    parser.add_argument("--code-file", default=".github/scripts/kaggle_gpu_runner.py")
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--fetch-seconds", type=int, default=15)
    parser.add_argument(
        "--timeout-seconds", type=int, default=_DEFAULT_WAIT_TIMEOUT_SECONDS
    )
    parser.add_argument("--log-dir", default="/tmp/kaggle-kernel-log")
    parser.add_argument(
        "--machine-shape",
        default="NvidiaTeslaT4",
        help="Kaggle GPU type (T4 required; P100 sm_60 is incompatible with cu124 torch)",
    )
    args = parser.parse_args()

    suffix = str(args.slug_suffix or "").strip().strip("-")
    slug = f"{args.slug}-{suffix}" if suffix else args.slug
    title = f"{args.title}-{suffix}" if suffix else args.title

    code_file = Path(args.code_file)
    if not code_file.is_file():
        raise SystemExit(f"Kernel code file not found: {code_file}")

    with tempfile.TemporaryDirectory(prefix="kaggle-kernel-push-") as staging_tmp:
        staging = Path(staging_tmp)
        staged_code = staging / code_file.name
        staged_code.write_text(code_file.read_text(encoding="utf-8"), encoding="utf-8")

        resolved_id, push_output = write_kernel_metadata(
            staging_dir=staging,
            slug=slug,
            title=title,
            code_file=staged_code,
            dataset_sources=args.dataset or ["rlaplaza/metalsurfercisrc"],
            timeout_seconds=args.timeout_seconds,
            machine_shape=args.machine_shape,
        )
    if push_was_rejected(push_output):
        print(
            "Kaggle kernel push was rejected; "
            "not treating a previous kernel as this run.",
            file=sys.stderr,
        )
        return 1

    active_state: list[bool] = []
    final_status = wait_for_kernel(
        resolved_id,
        fetch_seconds=args.fetch_seconds,
        timeout_seconds=args.timeout_seconds,
        active_state=active_state,
    )
    saw_active = active_state[-1] if active_state else True
    if final_status != "stale" and saw_active:
        _, log_files = download_and_dump_kernel_logs(resolved_id, Path(args.log_dir))
        if not log_files:
            print("No Kaggle kernel .log file found", file=sys.stderr)

    if final_status == "complete":
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
