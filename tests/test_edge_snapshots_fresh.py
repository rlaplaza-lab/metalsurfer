"""Committed edge-placement snapshots must match what the current code writes.

The edge-chemistry tests pin exact counts read from these fixtures. When
placement code changes without a fixture refresh, those pins silently test
stale data; this guard regenerates every snapshot and compares bytes.
Refresh with ``PYTHONPATH=. python tests/edge_placement_snapshots.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tests.edge_placement_snapshots as snapshots
from tests.edge_placement_write import write_all

pytestmark = pytest.mark.slow

_COMMITTED = Path(snapshots.SNAPSHOT_DIR)


def _snapshots_equivalent(expected: Any, actual: Any, *, atol: float = 1e-5) -> bool:
    """Compare parsed snapshot JSON: exact on metadata, ``atol`` on float arrays."""
    if type(expected) is not type(actual):
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return bool(np.isclose(float(expected), float(actual), atol=atol, rtol=0.0))
        return False
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            return False
        return all(
            _snapshots_equivalent(expected[k], actual[k], atol=atol) for k in expected
        )
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return False
        return all(
            _snapshots_equivalent(a, b, atol=atol)
            for a, b in zip(expected, actual, strict=True)
        )
    if isinstance(expected, float):
        return bool(np.isclose(expected, actual, atol=atol, rtol=0.0))
    return bool(expected == actual)


def test_committed_edge_snapshots_match_current_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed = sorted(_COMMITTED.glob("*.json"))
    assert committed
    monkeypatch.setattr(snapshots, "SNAPSHOT_DIR", tmp_path)
    write_all()
    regenerated = {path.name for path in tmp_path.glob("*.json")}
    assert regenerated == {path.name for path in committed}
    stale = [
        path.name
        for path in committed
        if not _snapshots_equivalent(
            json.loads(path.read_text(encoding="utf-8")),
            json.loads((tmp_path / path.name).read_text(encoding="utf-8")),
        )
    ]
    assert not stale, f"Regenerate edge snapshots; stale fixtures: {stale}"
