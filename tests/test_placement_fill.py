"""Unit tests for :mod:`metalsurfer.workflow.placement_fill`."""

from collections.abc import Callable
from typing import Any

import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.models import PlacementSpec
from metalsurfer.placement.site_context import SiteContext
from metalsurfer.placement.site_types import Site
from metalsurfer.workflow import placement_fill as fill_mod
from metalsurfer.workflow.placement_fill import (
    _clamp_target_to_capacity,
    _pool_request_count,
)
from metalsurfer.workflow.shared import PlacementFailureEvent

from .conftest import (
    make_placement_descriptor,
    make_placement_spec,
    make_slab,
    make_water,
)
from .placement._helpers import _make_site

_SpecFilter = Callable[[PlacementSpec], bool] | None
_SpecFactory = Callable[[int, _SpecFilter], list[PlacementSpec]]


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


# ---------------------------------------------------------------------------
# Fill oversampling, retry, chunking, and logging helpers & tests
# ---------------------------------------------------------------------------


def _filter_specs(
    specs: list[PlacementSpec], filter_spec: _SpecFilter
) -> list[PlacementSpec]:
    if filter_spec is None:
        return specs
    return [s for s in specs if filter_spec(s)]


def _atop_specs(n_desired: int, filter_spec: _SpecFilter) -> list[PlacementSpec]:
    return _filter_specs(
        [make_placement_spec(i) for i in range(n_desired)], filter_spec
    )


def _enumerate_from(make_specs: _SpecFactory) -> Callable[..., list[PlacementSpec]]:
    def fake_enumerate(
        conformers,
        slab_for_sites,
        config,
        smiles,
        n_desired,
        filter_spec=None,
        site_context=None,
        seed=None,
        full_slab=None,
        conformer_energies=None,
        grid_info=None,
        *,
        material_type="slab",
    ):
        del conformer_energies, grid_info, material_type
        return make_specs(n_desired, filter_spec)

    return fake_enumerate


def _patch_fill(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enumerate_fn: Callable[..., list[PlacementSpec]] | None = None,
    materialize_fn: Callable[..., tuple] | None = None,
) -> None:
    if enumerate_fn is not None:
        monkeypatch.setattr(fill_mod, "enumerate_placement_specs", enumerate_fn)
    if materialize_fn is not None:
        monkeypatch.setattr(fill_mod, "_materialize_spec_placements", materialize_fn)


def _materialize_all_succeed() -> Callable[..., tuple]:
    def fake_materialize(**kwargs: Any) -> tuple:
        combined, ids, descs = [], [], []
        for spec in kwargs["specs"]:
            combined.append(Atoms("H"))
            ids.append(spec.placement_index)
            descs.append(make_placement_descriptor(placement_id=spec.placement_index))
        return combined, ids, descs, []

    return fake_materialize


def _materialize_all_fail(reason: str = "too_close") -> Callable[..., tuple]:
    def fake_materialize(**kwargs: Any) -> tuple:
        return (
            [],
            [],
            [],
            [
                PlacementFailureEvent(
                    placement_id=spec.placement_index,
                    stage="generation",
                    reason=reason,
                    descriptor=None,
                )
                for spec in kwargs["specs"]
            ],
        )

    return fake_materialize


def _materialize_every_other() -> Callable[..., tuple]:
    succeed = _materialize_all_succeed()

    def fake_materialize(**kwargs: Any) -> tuple:
        specs = kwargs["specs"]
        keep = [s for i, s in enumerate(specs) if i % 2 == 0]
        fail = [s for i, s in enumerate(specs) if i % 2 == 1]
        combined, ids, descs, _ = succeed(specs=keep)
        _, _, _, failures = _materialize_all_fail()(specs=fail)
        return combined, ids, descs, failures

    return fake_materialize


def _test_site(
    x: float,
    indices: tuple[int, ...],
    fingerprint: tuple,
    *,
    site_type: str = "atop",
) -> Site:
    return _make_site(
        [x, 0.0, 5.0],
        site_type=site_type,
        source="test",
        slab_indices=indices,
        env_fingerprint=fingerprint,
    )


def _run_fill(config: AdsorptionConfig, *, slab: Atoms | None = None):
    slab_atoms = make_slab() if slab is None else slab
    return fill_mod.fill_materialized_placements(
        conformers=[make_water()],
        slab_for_sites=slab_atoms,
        config=config,
        smiles="O",
        site_context=None,
        slab_atoms=slab_atoms,
        calculator=None,
        material_type="slab",
    )


def _run_two_round_fill(
    monkeypatch: pytest.MonkeyPatch,
    ctx: SiteContext,
    rounds: list[list[PlacementSpec]],
    *,
    reason: str,
    n_conformers: int = 1,
):
    seen: list[list[PlacementSpec]] = []
    round_id = {"n": 0}

    def make_specs(n_desired, filter_spec):
        round_id["n"] += 1
        filtered = _filter_specs(list(rounds[round_id["n"] - 1]), filter_spec)
        seen.append(filtered)
        return filtered[:n_desired]

    def fake_materialize(**kwargs):
        specs = kwargs["specs"]
        if round_id["n"] == 1:
            return _materialize_all_fail(reason)(specs=specs)
        return _materialize_all_succeed()(specs=specs)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=fake_materialize,
    )
    slab = make_slab()
    result = fill_mod.fill_materialized_placements(
        conformers=[make_water() for _ in range(n_conformers)],
        slab_for_sites=slab,
        config=AdsorptionConfig(
            num_placements=1,
            placement_retry_enabled=True,
            placement_retry_oversample_max=2.0,
            seed=0,
            placement_fill_clamp_to_capacity=False,
        ),
        smiles="O",
        site_context=ctx,
        slab_atoms=slab,
        calculator=None,
        material_type="slab",
    )
    return result, seen


def test_fill_oversamples_to_meet_num_placements(monkeypatch):
    """50% materialization yield still fills n_target via one-shot oversampling."""
    requested: list[int] = []

    def make_specs(n_desired, filter_spec):
        requested.append(n_desired)
        return _atop_specs(n_desired, filter_spec)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=_materialize_every_other(),
    )
    result = _run_fill(
        AdsorptionConfig(
            num_placements=4,
            placement_retry_enabled=False,
            placement_retry_oversample_max=4.0,
            seed=0,
        )
    )
    assert len(result.combined) == 4
    assert requested[0] >= 4
    assert result.n_attempts == 1


def test_fill_diversity_retry(monkeypatch):
    """Short first pass triggers one failed-key retry with fresh indices."""
    from metalsurfer.workflow.placement_fill import placement_spec_key

    seen_keys: list[set[tuple]] = []
    attempt_indices: list[list[int]] = []
    round_id = {"n": 0}

    def make_specs(n_desired, filter_spec):
        base = 1000 * round_id["n"]
        round_id["n"] += 1
        specs = [make_placement_spec(i, site_index=base + i) for i in range(n_desired)]
        filtered = _filter_specs(specs, filter_spec)
        seen_keys.append({placement_spec_key(s) for s in filtered})
        return filtered

    def fake_materialize(**kwargs):
        specs = kwargs["specs"]
        attempt_indices.append([s.placement_index for s in specs])
        if any(int(s.site_index) < 1000 for s in specs):
            return _materialize_all_fail()(specs=specs)
        return _materialize_all_succeed()(specs=specs)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=fake_materialize,
    )
    result = _run_fill(
        AdsorptionConfig(
            num_placements=4,
            placement_retry_enabled=True,
            placement_retry_oversample_max=2.0,
            seed=0,
        )
    )
    assert len(result.combined) == 4
    assert result.n_attempts == 2
    assert seen_keys[0].isdisjoint(seen_keys[1])
    flat = [i for batch in attempt_indices for i in batch]
    assert len(flat) == len(set(flat))


def test_fill_retry_keeps_same_fingerprint_on_too_close(monkeypatch):
    """too_close bans the exact spec, not sibling sites that share a fingerprint."""
    shared_fp = (("Ru",), (0,), 1)
    other_fp = (("Ru", "Ru"), (0, 0), 1)
    ctx = SiteContext(
        sites=[
            _test_site(0.0, (0,), shared_fp),
            _test_site(1.0, (1,), shared_fp),
            _test_site(2.0, (0, 1), other_fp, site_type="bridge"),
        ],
        use_sites=True,
        source="test",
    )
    result, seen = _run_two_round_fill(
        monkeypatch,
        ctx,
        [
            [make_placement_spec(0, site_index=0)],
            [
                make_placement_spec(0, site_index=1),
                make_placement_spec(1, site_index=2),
            ],
        ],
        reason="too_close",
    )
    assert len(result.combined) == 1
    assert result.n_attempts == 2
    seen_sites = [[s.site_index for s in batch] for batch in seen]
    assert seen_sites[0] == [0]
    assert 1 in seen_sites[1] and 2 in seen_sites[1]


def test_fill_retry_bans_pose_family_after_too_close(monkeypatch):
    """too_close bans same-height z fractions; a higher fraction may redraw."""
    ctx = SiteContext(
        sites=[
            _test_site(0.0, (0,), (("Ru",), (0,), 1)),
            _test_site(2.0, (1,), (("Ru",), (0,), 1)),
        ],
        use_sites=True,
        source="test",
    )
    result, seen = _run_two_round_fill(
        monkeypatch,
        ctx,
        [
            [make_placement_spec(0, site_index=0, z_fraction=0.3)],
            [
                make_placement_spec(0, site_index=0, z_fraction=0.1),
                make_placement_spec(0, site_index=0, z_fraction=0.3),
                make_placement_spec(0, site_index=0, z_fraction=0.7),
                make_placement_spec(0, site_index=1, z_fraction=0.5),
            ],
        ],
        reason="too_close",
    )
    assert len(result.combined) == 1
    assert result.n_attempts == 2
    seen_specs = [
        [
            (int(s.conformer_index), int(s.site_index), float(s.z_fraction))
            for s in batch
        ]
        for batch in seen
    ]
    assert (0, 0, 0.3) in seen_specs[0]
    assert (0, 0, 0.1) not in seen_specs[1]
    assert (0, 0, 0.3) not in seen_specs[1]
    assert (0, 0, 0.7) in seen_specs[1]
    assert (0, 1, 0.5) in seen_specs[1]


def test_fill_retry_bans_azimuth_family_after_insufficient_contact(monkeypatch):
    """insufficient_contact bans one azimuth; a sibling azimuth may redraw."""
    ctx = SiteContext(
        sites=[_test_site(0.0, (0,), (("Ru",), (0,), 1))],
        use_sites=True,
        source="test",
    )
    result, seen = _run_two_round_fill(
        monkeypatch,
        ctx,
        [
            [make_placement_spec(0, site_index=0, azimuth_deg=0.0, z_fraction=0.5)],
            [
                make_placement_spec(0, site_index=0, azimuth_deg=0.0, z_fraction=0.5),
                make_placement_spec(0, site_index=0, azimuth_deg=90.0, z_fraction=0.5),
            ],
        ],
        reason="insufficient_contact_atoms",
    )
    assert len(result.combined) == 1
    assert result.n_attempts == 2
    seen_azimuths = [[float(s.azimuth_deg) for s in batch] for batch in seen]
    assert seen_azimuths[0] == [0.0]
    assert 0.0 not in seen_azimuths[1] and 90.0 in seen_azimuths[1]


def test_fill_retry_bans_site_on_adsorbate_overlap(monkeypatch):
    """adsorbate_overlap bans (conformer, site) on retry, not every conformer."""
    shared_fp = (("Ru",), (0,), 1)
    ctx = SiteContext(
        sites=[
            _test_site(0.0, (0,), shared_fp),
            _test_site(1.0, (1,), shared_fp),
        ],
        use_sites=True,
        source="test",
    )
    result, seen = _run_two_round_fill(
        monkeypatch,
        ctx,
        [
            [make_placement_spec(0, site_index=0)],
            [
                make_placement_spec(0, site_index=0),
                make_placement_spec(1, site_index=0, conformer_index=1),
                make_placement_spec(2, site_index=1, conformer_index=0),
            ],
        ],
        reason="adsorbate_overlap",
        n_conformers=2,
    )
    assert len(result.combined) == 1
    assert result.n_attempts == 2
    seen_pairs = [[(s.conformer_index, s.site_index) for s in batch] for batch in seen]
    assert seen_pairs[0] == [(0, 0)]
    assert (0, 0) not in seen_pairs[1]
    assert (1, 0) in seen_pairs[1] and (0, 1) in seen_pairs[1]


def test_fill_chunked_stops_early(monkeypatch):
    """Chunked materialize does not process the oversampled tail once full."""
    materialized_counts: list[int] = []

    def fake_materialize(**kwargs):
        specs = kwargs["specs"]
        materialized_counts.append(len(specs))
        return _materialize_all_succeed()(specs=specs)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(_atop_specs),
        materialize_fn=fake_materialize,
    )
    result = _run_fill(
        AdsorptionConfig(
            num_placements=2,
            placement_retry_enabled=False,
            placement_retry_oversample_max=6.0,
            seed=0,
            placement_fill_clamp_to_capacity=False,
        )
    )
    assert len(result.combined) == 2
    assert result.n_attempts == 1
    assert materialized_counts == [2]


def test_fill_failure_sets_are_per_call(monkeypatch):
    """Two fill calls with a shared catalog do not leak failed-spec bans."""
    ctx = SiteContext(
        sites=[
            _test_site(0.0, (0,), (("Ru",), (0,), 1)),
            _test_site(1.0, (1,), (("Ru",), (0,), 1)),
        ],
        use_sites=True,
        source="test",
    )
    seen: list[list[int]] = []
    call_n = {"n": 0}

    def make_specs(n_desired, filter_spec):
        call_n["n"] += 1
        filtered = _filter_specs(
            [
                make_placement_spec(0, site_index=0),
                make_placement_spec(1, site_index=1),
            ],
            filter_spec,
        )
        seen.append([s.site_index for s in filtered])
        return filtered[:n_desired]

    def fake_materialize(**kwargs):
        specs = kwargs["specs"]
        if call_n["n"] <= 1:
            return _materialize_all_fail("too_close")(specs=specs)
        return _materialize_all_succeed()(specs=specs)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=fake_materialize,
    )
    slab = make_slab()
    cfg = AdsorptionConfig(
        num_placements=1,
        placement_retry_enabled=False,
        placement_retry_oversample_max=1.0,
        seed=0,
        placement_fill_clamp_to_capacity=False,
    )
    first = fill_mod.fill_materialized_placements(
        conformers=[make_water()],
        slab_for_sites=slab,
        config=cfg,
        smiles="O",
        site_context=ctx,
        slab_atoms=slab,
        calculator=None,
        material_type="slab",
    )
    assert first.combined == []
    second = fill_mod.fill_materialized_placements(
        conformers=[make_water()],
        slab_for_sites=slab,
        config=cfg,
        smiles="O",
        site_context=ctx,
        slab_atoms=slab,
        calculator=None,
        material_type="slab",
    )
    assert len(second.combined) == 1
    assert 0 in seen[1]


def test_fill_empty_enumeration(monkeypatch):
    calls = {"n": 0}

    def make_specs(_n_desired, _filter_spec):
        calls["n"] += 1
        return []

    _patch_fill(monkeypatch, enumerate_fn=_enumerate_from(make_specs))
    result = _run_fill(AdsorptionConfig(num_placements=5, seed=0))
    assert result.combined == []
    assert calls["n"] == 1
    assert result.n_attempts == 0


def test_materialize_specs_trims_to_target(monkeypatch):
    monkeypatch.setattr(
        fill_mod, "_materialize_spec_placements", _materialize_all_succeed()
    )
    result = fill_mod.materialize_specs(
        specs=[make_placement_spec(i) for i in range(6)],
        n_target=4,
        conformers=[make_water()],
        slab_atoms=make_slab(),
        calculator=None,
        config=AdsorptionConfig(placement_fill_clamp_to_capacity=False),
        smiles="O",
        site_context=None,
        material_type="slab",
    )
    assert len(result.combined) == 4
    assert result.placement_ids == [0, 1, 2, 3]
    assert result.n_attempts == 1


def test_fill_logs_site_sample_once(monkeypatch, caplog) -> None:
    """One INFO line per draw, including when a diversity retry enumerates again."""
    import logging

    monkeypatch.setattr(
        fill_mod, "estimate_placement_spec_capacity", lambda *a, **k: 100
    )
    calls = {"n": 0}

    def _enumerate_two_waves(
        conformers,
        slab_for_sites,
        config,
        smiles,
        n_desired,
        filter_spec=None,
        site_context=None,
        seed=None,
        full_slab=None,
        conformer_energies=None,
        grid_info=None,
        *,
        material_type="slab",
    ):
        del conformer_energies, grid_info, material_type
        calls["n"] += 1
        origin = 0 if calls["n"] == 1 else 100
        specs = [
            make_placement_spec(i, site_index=origin + i) for i in range(n_desired)
        ]
        return _filter_specs(specs, filter_spec)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_two_waves,
        materialize_fn=_materialize_all_fail(),
    )
    with caplog.at_level(logging.INFO):
        result = _run_fill(
            AdsorptionConfig(
                num_placements=4,
                placement_retry_enabled=True,
                placement_fill_clamp_to_capacity=False,
                seed=0,
            )
        )
    assert calls["n"] == 2
    assert result.n_attempts == 2
    messages = [
        record.message
        for record in caplog.records
        if record.name == "metalsurfer.placement.generators"
        and record.message.startswith("Site sample:")
    ]
    assert len(messages) == 1
    assert messages[0].startswith("Site sample: 4 placements, ")
    assert " sites" in messages[0]
