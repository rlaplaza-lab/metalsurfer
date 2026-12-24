"""Unit tests for the one-shot placement fill helpers."""

import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.workflow.placement_fill import (
    _clamp_target_to_capacity,
    _pool_request_count,
)

from .conftest import make_slab, make_water


@pytest.mark.parametrize(
    "n_target, oversample_max, capacity, expected",
    [
        (0, 6.0, None, 0),
        (10, 1.0, None, 10),
        (10, 4.0, None, 40),
        (10, 6.0, 25, 25),
        (10, 6.0, 100, 60),
        (10, 6.0, 0, 0),
    ],
)
def test_pool_request_count(n_target, oversample_max, capacity, expected):
    assert _pool_request_count(n_target, oversample_max, capacity=capacity) == expected


def test_clamp_target_to_capacity_disabled_passthrough():
    slab = make_slab(nx=1, ny=1)
    config = AdsorptionConfig(
        placement_fill_clamp_to_capacity=False,
    )
    assert (
        _clamp_target_to_capacity(
            n_target=10_000,
            conformers=[],
            slab_for_sites=slab,
            config=config,
            smiles="O",
            site_context=None,
            slab_atoms=slab,
            material_type="slab",
        )
        == 10_000
    )


def test_clamp_target_to_capacity_caps_at_enumerable_capacity(monkeypatch, caplog):
    import logging

    from metalsurfer.workflow import placement_fill as fill_mod

    slab = make_slab()
    water = make_water()
    monkeypatch.setattr(
        fill_mod,
        "estimate_placement_spec_capacity",
        lambda conformers, *a, **k: len(conformers) * 21,
    )
    kwargs = dict(
        conformers=[water, water],
        slab_for_sites=slab,
        config=AdsorptionConfig(),
        smiles="O",
        site_context=None,
        slab_atoms=slab,
    )
    with caplog.at_level(logging.WARNING):
        assert (
            _clamp_target_to_capacity(n_target=10_000, **kwargs, material_type="slab")
            == 42
        )
    assert any("clamped from" in r.message for r in caplog.records)
    assert _clamp_target_to_capacity(n_target=42, **kwargs, material_type="slab") == 42
    # Precomputed capacity skips a second estimate.
    assert (
        _clamp_target_to_capacity(
            n_target=10_000, capacity=7, **kwargs, material_type="slab"
        )
        == 7
    )


@pytest.mark.parametrize(
    (
        "capacity",
        "estimated_capacity",
        "clamp_enabled",
        "expected_len",
        "expect_estimated",
        "expected_attempts",
    ),
    [
        pytest.param(7, None, True, 7, False, 1, id="supplied_capacity_skips_estimate"),
        pytest.param(None, 3, True, 3, True, 1, id="missing_capacity_estimates"),
        pytest.param(7, None, False, 10, False, 1, id="disabled_clamping_ignores_cap"),
        pytest.param(0, None, True, 0, False, 0, id="supplied_zero_empty"),
        pytest.param(-1, None, True, 0, False, 0, id="supplied_negative_empty"),
        pytest.param(None, 0, True, 0, True, 0, id="estimated_zero_empty"),
        pytest.param(None, -1, True, 0, True, 0, id="estimated_negative_empty"),
    ],
)
def test_materialize_specs_capacity_clamping(
    monkeypatch,
    capacity,
    estimated_capacity,
    clamp_enabled,
    expected_len,
    expect_estimated,
    expected_attempts,
):
    from metalsurfer.workflow import placement_fill as fill_mod

    slab = make_slab()
    water = make_water()
    estimate_calls: list[int] = []
    materialize_calls: list[int] = []

    def _estimate(*_args, **_kwargs):
        estimate_calls.append(1)
        if not expect_estimated:
            raise AssertionError("capacity should not have been estimated")
        return estimated_capacity

    def _materialize(*, specs, **_kwargs):
        if expected_attempts == 0:
            raise AssertionError("materialization should not have run")
        materialize_calls.append(len(specs))
        count = len(specs)
        return ([water.copy() for _ in range(count)], list(range(count)), [], [])

    monkeypatch.setattr(fill_mod, "estimate_placement_spec_capacity", _estimate)
    monkeypatch.setattr(fill_mod, "_materialize_spec_placements", _materialize)

    result = fill_mod.materialize_specs(
        specs=[object() for _ in range(10)],
        n_target=10,
        conformers=[water],
        slab_atoms=slab,
        calculator=None,
        config=AdsorptionConfig(placement_fill_clamp_to_capacity=clamp_enabled),
        smiles="O",
        site_context=None,
        capacity=capacity,
        material_type="slab",
    )

    assert estimate_calls == ([1] if expect_estimated else [])
    assert len(materialize_calls) == expected_attempts
    assert len(result.combined) == expected_len
    assert result.placement_ids == list(range(expected_len))
    assert result.descriptors == []
    assert result.failures == []
    assert result.n_attempts == expected_attempts
