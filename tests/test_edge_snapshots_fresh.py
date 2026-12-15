"""Committed edge-placement snapshots must match what the current code writes.

The edge-chemistry tests pin exact counts read from these fixtures. When
placement code changes without a fixture refresh, those pins silently test
stale data; this guard regenerates every snapshot and compares bytes.
Refresh with ``PYTHONPATH=. python tests/edge_placement_snapshots.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import tests.edge_placement_snapshots as snapshots
from tests.edge_placement_write import write_all

pytestmark = pytest.mark.slow

_COMMITTED = Path(snapshots.SNAPSHOT_DIR)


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
        if (tmp_path / path.name).read_bytes() != path.read_bytes()
    ]
    assert not stale, f"Regenerate edge snapshots; stale fixtures: {stale}"
