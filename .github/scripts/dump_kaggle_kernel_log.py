#!/usr/bin/env python3
"""Download and print a Kaggle kernel log (NDJSON or plain text)."""

from __future__ import annotations

import sys
from pathlib import Path

from kaggle_log_common import download_and_dump_kernel_logs


def main() -> int:
    if len(sys.argv) != 3:
        print(
            f"usage: {sys.argv[0]} <kernel-slug-or-owner/slug> <output-dir>",
            file=sys.stderr,
        )
        return 2

    output_dir = Path(sys.argv[2])
    completed, log_files = download_and_dump_kernel_logs(sys.argv[1], output_dir)
    if completed.returncode != 0:
        return int(completed.returncode)
    if not log_files:
        print(f"No .log files under {output_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
