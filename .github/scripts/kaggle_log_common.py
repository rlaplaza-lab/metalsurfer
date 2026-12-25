#!/usr/bin/env python3
"""Shared helpers for redacting and parsing Kaggle kernel logs.

Both kaggle_run_kernel.py and dump_kaggle_kernel_log.py consume kernel logs
that may contain secrets (Kaggle API tokens, KGAT_* auth strings, HuggingFace
``hf_`` tokens); keep the redaction/parsing logic here so the two call sites
stay in sync.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

_REDACT_PATTERNS = (
    re.compile(r"KGAT_[A-Za-z0-9_-]+"),
    re.compile(r"(?i)(api[_-]?token|access[_-]?token|kaggle[_-]?key)\s*[:=]\s*\S+"),
    re.compile(r'(?i)"key"\s*:\s*"[^"]+"'),
    # HuggingFace user access tokens (hf_...) and common env dumps.
    re.compile(r"hf_[A-Za-z0-9_-]+"),
    re.compile(
        r"(?i)(hf[_-]?token|hugging[_-]?face(?:[_-]?hub)?[_-]?token)"
        r"\s*[:=]\s*\S+"
    ),
)


def redact_text(text: str) -> str:
    redacted = text
    for pattern in _REDACT_PATTERNS:
        redacted = pattern.sub("***", redacted)
    return redacted


def parse_kaggle_log(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    entries: list[dict] = []
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            entries = [item for item in payload if isinstance(item, dict)]
        elif isinstance(payload, dict):
            entries = [payload]
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            while idx < len(text) and text[idx] in ", \n\r\t":
                idx += 1
            if idx >= len(text):
                break
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                return text
            if isinstance(obj, dict):
                entries.append(obj)
            idx = end

    if not entries:
        return text

    chunks: list[str] = []
    for entry in entries:
        data = entry.get("data")
        if isinstance(data, str):
            chunks.append(data)
    return "".join(chunks) if chunks else text


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run *cmd*, print redacted stdout/stderr, and optionally raise on failure."""
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.stdout:
        print(
            redact_text(completed.stdout),
            end="" if completed.stdout.endswith("\n") else "\n",
        )
    if completed.stderr:
        print(
            redact_text(completed.stderr),
            end="" if completed.stderr.endswith("\n") else "\n",
            file=sys.stderr,
        )
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode,
            cmd,
            output=redact_text(completed.stdout or ""),
            stderr=redact_text(completed.stderr or ""),
        )
    return completed


def clear_stale_logs(output_dir: Path) -> None:
    """Remove pre-existing ``*.log`` files under *output_dir* before downloading."""
    for old in output_dir.rglob("*.log"):
        old.unlink(missing_ok=True)


def dump_log_files(output_dir: Path) -> list[Path]:
    """Find ``*.log`` files under *output_dir*, print redacted groups, and return them."""
    log_files = sorted(output_dir.rglob("*.log"))
    for log_path in log_files:
        print(f"::group::Kaggle kernel log ({log_path.name})")
        print(
            redact_text(
                parse_kaggle_log(log_path.read_text(encoding="utf-8", errors="replace"))
            )
        )
        print("::endgroup::")
    return log_files


def download_and_dump_kernel_logs(
    slug: str, output_dir: Path
) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    """Download Kaggle kernel outputs into *output_dir* and print redacted ``*.log`` files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clear_stale_logs(output_dir)
    completed = run_cmd(
        ["kaggle", "kernels", "output", slug, "-p", str(output_dir)], check=False
    )
    return completed, dump_log_files(output_dir)
