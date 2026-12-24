#!/usr/bin/env python3
"""Download and print a Kaggle kernel log (NDJSON or plain text)."""

from __future__ import annotations

import sys
from pathlib import Path

from kaggle_log_common import clear_stale_logs, dump_log_files, run_cmd


def main() -> int:
    if len(sys.argv) != 3:
        print(
            f"usage: {sys.argv[0]} <kernel-slug-or-owner/slug> <output-dir>",
            file=sys.stderr,
        )
        return 2

    kernel = sys.argv[1]
    output_dir = Path(sys.argv[2])
    output_dir.mkdir(parents=True, exist_ok=True)
    clear_stale_logs(output_dir)

    completed = run_cmd(
        ["kaggle", "kernels", "output", kernel, "-p", str(output_dir)],
        check=False,
    )

    log_files = dump_log_files(output_dir)
    if completed.returncode != 0:
        return int(completed.returncode)
    if not log_files:
        print(f"No .log files under {output_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
