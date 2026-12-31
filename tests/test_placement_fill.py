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
    make_h2,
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
    config = AdsorptionConfig(
        placement_fill_clamp_to_capacity=False,
    )
    assert (
        _clamp_target_to_capacity(
            n_target=10_000,
            config=config,
            material_type="slab",
            capacity=None,
        )
        == 10_000
    )


def test_clamp_target_to_capacity_caps_at_enumerable_capacity(caplog):
    import logging

    cfg = AdsorptionConfig()
    with caplog.at_level(logging.WARNING):
        assert (
            _clamp_target_to_capacity(
                n_target=10_000, config=cfg, material_type="slab", capacity=42
            )
            == 42
        )
    assert any("clamped from" in r.message for r in caplog.records)
    assert (
        _clamp_target_to_capacity(
            n_target=42, config=cfg, material_type="slab", capacity=42
        )
        == 42
    )
    assert (
        _clamp_target_to_capacity(
            n_target=10_000, config=cfg, material_type="slab", capacity=7
        )
        == 7
    )
    with pytest.raises(ValueError, match="capacity must be precomputed"):
        _clamp_target_to_capacity(
            n_target=10, config=cfg, material_type="slab", capacity=None
        )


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
            descs.append(
                make_placement_descriptor(
                    placement_id=spec.placement_index, site_index=spec.site_index
                )
            )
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


def _materialize_after_failures(
    should_fail: Callable[[list[PlacementSpec]], bool],
    *,
    reason: str = "too_close",
    on_specs: Callable[[list[PlacementSpec]], None] | None = None,
) -> Callable[..., tuple]:
    fail = _materialize_all_fail(reason)
    succeed = _materialize_all_succeed()

    def fake_materialize(**kwargs: Any) -> tuple:
        specs = kwargs["specs"]
        if on_specs is not None:
            on_specs(specs)
        return fail(specs=specs) if should_fail(specs) else succeed(specs=specs)

    return fake_materialize


def _unclamped_config(**overrides: Any) -> AdsorptionConfig:
    return AdsorptionConfig(
        placement_fill_clamp_to_capacity=False,
        **overrides,
    )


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


def _run_fill(
    config: AdsorptionConfig,
    *,
    slab: Atoms | None = None,
    conformers: list[Atoms] | None = None,
    smiles: str = "O",
    site_context: SiteContext | None = None,
    material_type: str = "slab",
):
    slab_atoms = make_slab() if slab is None else slab
    return fill_mod.fill_materialized_placements(
        conformers=[make_water()] if conformers is None else conformers,
        slab_for_sites=slab_atoms,
        config=config,
        smiles=smiles,
        site_context=site_context,
        slab_atoms=slab_atoms,
        calculator=None,
        material_type=material_type,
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

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=_materialize_after_failures(
            lambda _specs: round_id["n"] == 1,
            reason=reason,
        ),
    )
    result = _run_fill(
        _unclamped_config(
            num_placements=1,
            placement_retry_enabled=True,
            placement_retry_oversample_max=2.0,
            seed=0,
        ),
        conformers=[make_water() for _ in range(n_conformers)],
        site_context=ctx,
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

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=_materialize_after_failures(
            lambda specs: any(int(s.site_index) < 1000 for s in specs),
            on_specs=lambda specs: attempt_indices.append(
                [s.placement_index for s in specs]
            ),
        ),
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


_SHARED_FP = (("Ru",), (0,), 1)
_BRIDGE_FP = (("Ru", "Ru"), (0, 0), 1)


@pytest.mark.parametrize(
    (
        "sites",
        "round1",
        "round2",
        "reason",
        "n_conformers",
        "extract",
        "expected_r1",
        "expected_kept",
        "expected_dropped",
    ),
    [
        pytest.param(
            [
                _test_site(0.0, (0,), _SHARED_FP),
                _test_site(1.0, (1,), _SHARED_FP),
                _test_site(2.0, (0, 1), _BRIDGE_FP, site_type="bridge"),
            ],
            [make_placement_spec(0, site_index=0)],
            [
                make_placement_spec(0, site_index=1),
                make_placement_spec(1, site_index=2),
            ],
            "too_close",
            1,
            lambda s: int(s.site_index),
            [0],
            [1, 2],
            [],
            id="keeps_same_fingerprint_on_too_close",
        ),
        pytest.param(
            [_test_site(0.0, (0,), _SHARED_FP), _test_site(2.0, (1,), _SHARED_FP)],
            [make_placement_spec(0, site_index=0, z_fraction=0.3)],
            [
                make_placement_spec(0, site_index=0, z_fraction=0.1),
                make_placement_spec(0, site_index=0, z_fraction=0.3),
                make_placement_spec(0, site_index=0, z_fraction=0.7),
                make_placement_spec(0, site_index=1, z_fraction=0.5),
            ],
            "too_close",
            1,
            lambda s: (int(s.conformer_index), int(s.site_index), float(s.z_fraction)),
            [(0, 0, 0.3)],
            [(0, 0, 0.7), (0, 1, 0.5)],
            [(0, 0, 0.1), (0, 0, 0.3)],
            id="bans_pose_family_after_too_close",
        ),
        pytest.param(
            [_test_site(0.0, (0,), _SHARED_FP)],
            [make_placement_spec(0, site_index=0, azimuth_deg=0.0, z_fraction=0.5)],
            [
                make_placement_spec(0, site_index=0, azimuth_deg=0.0, z_fraction=0.5),
                make_placement_spec(0, site_index=0, azimuth_deg=90.0, z_fraction=0.5),
            ],
            "insufficient_contact_atoms",
            1,
            lambda s: float(s.azimuth_deg),
            [0.0],
            [90.0],
            [0.0],
            id="bans_azimuth_family_after_insufficient_contact",
        ),
        pytest.param(
            [_test_site(0.0, (0,), _SHARED_FP), _test_site(1.0, (1,), _SHARED_FP)],
            [make_placement_spec(0, site_index=0)],
            [
                make_placement_spec(0, site_index=0),
                make_placement_spec(1, site_index=0, conformer_index=1),
                make_placement_spec(2, site_index=1, conformer_index=0),
            ],
            "adsorbate_overlap",
            2,
            lambda s: (int(s.conformer_index), int(s.site_index)),
            [(0, 0)],
            [(1, 0), (0, 1)],
            [(0, 0)],
            id="bans_site_on_adsorbate_overlap",
        ),
    ],
)
def test_fill_retry_ban_policies(
    monkeypatch,
    sites,
    round1,
    round2,
    reason,
    n_conformers,
    extract,
    expected_r1,
    expected_kept,
    expected_dropped,
):
    ctx = SiteContext(sites=sites, use_sites=True, source="test")
    result, seen = _run_two_round_fill(
        monkeypatch,
        ctx,
        [round1, round2],
        reason=reason,
        n_conformers=n_conformers,
    )
    assert len(result.combined) == 1
    assert result.n_attempts == 2
    r1_vals = [extract(s) for s in seen[0]]
    r2_vals = [extract(s) for s in seen[1]]
    assert r1_vals == expected_r1
    for item in expected_kept:
        assert item in r2_vals
    for item in expected_dropped:
        assert item not in r2_vals


def test_fill_chunked_stops_early(monkeypatch):
    """Chunked materialize does not process the oversampled tail once full."""
    materialized_counts: list[int] = []

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(_atop_specs),
        materialize_fn=_materialize_after_failures(
            lambda _specs: False,
            on_specs=lambda specs: materialized_counts.append(len(specs)),
        ),
    )
    result = _run_fill(
        _unclamped_config(
            num_placements=2,
            placement_retry_enabled=False,
            placement_retry_oversample_max=6.0,
            seed=0,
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

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=_materialize_after_failures(
            lambda _specs: call_n["n"] <= 1,
            reason="too_close",
        ),
    )
    slab = make_slab()
    cfg = _unclamped_config(
        num_placements=1,
        placement_retry_enabled=False,
        placement_retry_oversample_max=1.0,
        seed=0,
    )
    first = _run_fill(cfg, slab=slab, site_context=ctx)
    assert first.combined == []
    second = _run_fill(cfg, slab=slab, site_context=ctx)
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


def test_fill_computes_grid_info_and_capacity_once(monkeypatch):
    """Estimate + enumerate share one _spec_grid_info and one capacity probe."""
    slab = make_slab()
    water = make_water()
    grid_calls = 0
    cap_calls = 0
    real_grid = fill_mod._spec_grid_info

    def _counting_grid(*args, **kwargs):
        nonlocal grid_calls
        grid_calls += 1
        return real_grid(*args, **kwargs)

    def _counting_cap(*_args, **_kwargs):
        nonlocal cap_calls
        cap_calls += 1
        return 2

    monkeypatch.setattr(fill_mod, "_spec_grid_info", _counting_grid)
    monkeypatch.setattr(fill_mod, "estimate_placement_spec_capacity", _counting_cap)
    monkeypatch.setattr(
        fill_mod, "_materialize_spec_placements", _materialize_all_succeed()
    )

    result = _run_fill(
        AdsorptionConfig(num_placements=10, placement_retry_enabled=False),
        slab=slab,
        conformers=[water],
    )
    assert grid_calls == 1
    assert cap_calls == 1
    assert len(result.combined) == 2
    assert result.n_attempts == 1


def test_fill_logs_site_sample_once(monkeypatch, caplog) -> None:
    """One INFO line per draw, including when a diversity retry enumerates again."""
    import logging

    monkeypatch.setattr(
        fill_mod, "estimate_placement_spec_capacity", lambda *a, **k: 100
    )
    calls = {"n": 0}

    def make_specs(n_desired, filter_spec):
        calls["n"] += 1
        origin = 0 if calls["n"] == 1 else 100
        specs = [
            make_placement_spec(i, site_index=origin + i) for i in range(n_desired)
        ]
        return _filter_specs(specs, filter_spec)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=_materialize_all_fail(),
    )
    with caplog.at_level(logging.INFO):
        result = _run_fill(
            _unclamped_config(
                num_placements=4,
                placement_retry_enabled=True,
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


def test_retry_bans_adsorbate_overlap_requires_repeated_failures_before_site_ban():
    """Single adsorbate_overlap does not ban other orientations/azimuths at the same site."""
    bans = fill_mod._RetryBans()
    s0 = make_placement_spec(0, site_index=0, conformer_index=0, azimuth_deg=0.0)
    s1 = make_placement_spec(1, site_index=0, conformer_index=0, azimuth_deg=90.0)
    s2 = make_placement_spec(2, site_index=0, conformer_index=0, azimuth_deg=180.0)
    s3 = make_placement_spec(
        3,
        site_index=0,
        conformer_index=0,
        orientation_type="vertical",
        azimuth_deg=270.0,
    )
    other_conf = make_placement_spec(
        4, site_index=0, conformer_index=1, azimuth_deg=0.0
    )
    other_site = make_placement_spec(
        5, site_index=1, conformer_index=0, azimuth_deg=0.0
    )

    # First overlap bans that pose/same-height key, NOT other orientations/azimuths.
    bans.record(s0, "adsorbate_overlap")
    assert not bans.allows(s0)
    assert bans.allows(s1)
    assert bans.allows(s3)

    # Second overlap still allows remaining orientations; accepting resets counter.
    bans.record(s1, "adsorbate_overlap")
    assert bans.allows(s2)
    bans.record_accepted(s2)
    assert bans.overlap_counts.get((0, 0), 0) == 0

    # Three consecutive overlaps ban (conformer=0, site=0) for all untried poses,
    # while leaving other conformers and other sites allowed.
    bans.record(
        make_placement_spec(10, site_index=0, conformer_index=0, azimuth_deg=30.0),
        "adsorbate_overlap",
    )
    bans.record(
        make_placement_spec(11, site_index=0, conformer_index=0, azimuth_deg=60.0),
        "adsorbate_overlap",
    )
    bans.record(
        make_placement_spec(12, site_index=0, conformer_index=0, azimuth_deg=120.0),
        "adsorbate_overlap",
    )
    assert (0, 0) in bans.crowded_conformer_sites
    assert not bans.allows(s3)
    assert bans.allows(other_conf)
    assert bans.allows(other_site)


def test_retry_bans_record_accepted_bans_wall_same_height_siblings():
    """Accepting a wall contact-shell spec excludes same-height contact siblings on retry."""
    bans = fill_mod._RetryBans(site_is_void=lambda idx: idx == 1)
    accepted_wall = make_placement_spec(
        0, site_index=0, conformer_index=0, z_fraction=0.25, azimuth_deg=0.0
    )
    contact_sibling = make_placement_spec(
        1, site_index=0, conformer_index=0, z_fraction=0.0, azimuth_deg=0.0
    )
    higher_shell = make_placement_spec(
        2, site_index=0, conformer_index=0, z_fraction=0.8, azimuth_deg=0.0
    )
    bans.record_accepted(accepted_wall)
    assert not bans.allows(accepted_wall)
    assert not bans.allows(contact_sibling)
    assert bans.allows(higher_shell)

    # On void sites, distinct z_fractions stay distinct.
    accepted_void = make_placement_spec(
        3, site_index=1, conformer_index=0, z_fraction=0.25, azimuth_deg=0.0
    )
    other_void_z = make_placement_spec(
        4, site_index=1, conformer_index=0, z_fraction=0.0, azimuth_deg=0.0
    )
    bans.record_accepted(accepted_void)
    assert not bans.allows(accepted_void)
    assert bans.allows(other_void_z)


def test_fill_collapses_degenerate_void_siblings_and_dedupes_dissociative_heights(
    monkeypatch,
):
    """#18/#19: degenerate void families and collapsed dissociative heights emit once."""
    from metalsurfer.placement.pose.height import _height_interval_family_key

    # 1. #18: When pose_cache marks a void family degenerate (com_lo == com_nominal == com_hi),
    # chunk materialization emits at most one pose and bans remaining z_fraction siblings.
    void_site = _make_site(
        [5.0, 5.0, 5.0],
        site_type="pore",
        source="voronoi",
        slab_indices=(0,),
        material_type="porous",
        kind="void",
        clearance=1.2,
    )
    ctx_void = SiteContext(sites=[void_site], use_sites=True, source="voronoi")
    void_specs = [
        make_placement_spec(i, site_index=0, site_type="pore", z_fraction=zf)
        for i, zf in enumerate((0.1, 0.3, 0.5, 0.7, 0.9))
    ]
    mat_calls: list[list[float]] = []

    def fake_materialize_void(**kwargs):
        specs = kwargs["specs"]
        pose_cache = kwargs["pose_cache"]
        mat_calls.append([float(s.z_fraction) for s in specs])
        for s in specs:
            pose_cache.degenerate_families.add(_height_interval_family_key(s))
        return _materialize_all_succeed()(specs=specs)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(
            lambda n_desired, filter_spec: _filter_specs(void_specs, filter_spec)[
                :n_desired
            ]
        ),
        materialize_fn=fake_materialize_void,
    )
    slab = make_slab()
    res_void = _run_fill(
        _unclamped_config(
            num_placements=5,
            placement_retry_enabled=True,
            placement_retry_oversample_max=1.0,
            placement_distance_recovery=True,
        ),
        slab=slab,
        site_context=ctx_void,
        material_type="porous",
    )
    assert len(res_void.combined) == 1
    # Retry round must not re-attempt the remaining 4 identical degenerate siblings.
    assert len(mat_calls) == 1

    # 2. #19: Dissociative specs with collapsed z_offset (shared_standoff == contact_gap)
    # are deduplicated to one placement per (conformer_index, site_index, z_offset).
    dissoc_specs = [
        make_placement_spec(
            i,
            site_index=0,
            site_type="hollow",
            orientation_type="dissociative",
            z_fraction=zf,
        )
        for i, zf in enumerate((0.1, 0.3, 0.5, 0.7, 0.9))
    ]

    def fake_materialize_dissoc(**kwargs):
        combined, ids, descs = [], [], []
        for s in kwargs["specs"]:
            combined.append(Atoms("H2"))
            ids.append(s.placement_index)
            descs.append(
                make_placement_descriptor(
                    placement_id=s.placement_index,
                    orientation_type="dissociative",
                    site_index=s.site_index,
                    z_fraction=s.z_fraction,
                    z_offset=1.65,
                )
            )
        return combined, ids, descs, []

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(
            lambda n_desired, filter_spec: _filter_specs(dissoc_specs, filter_spec)[
                :n_desired
            ]
        ),
        materialize_fn=fake_materialize_dissoc,
    )
    res_dissoc = _run_fill(
        _unclamped_config(
            num_placements=5,
            enable_dissociative_placement=True,
            placement_retry_enabled=False,
            placement_retry_oversample_max=1.0,
        ),
        slab=slab,
        conformers=[make_h2()],
        smiles="[H][H]",
    )
    assert len(res_dissoc.combined) == 1
    assert res_dissoc.descriptors[0].z_fraction == pytest.approx(0.1)


def test_fill_contact_family_collapse_triggers_diversity_retry_backfill(monkeypatch):
    """When dedup collapses a family leaving remaining > 0 (no failed_keys, len(pool) >= target), retry backfills."""
    from metalsurfer.placement.pose.height import _height_interval_family_key

    void_sites = [
        _make_site(
            [2.0 + 3.0 * i, 5.0, 5.0],
            site_type="pore",
            source="voronoi",
            slab_indices=(i,),
            material_type="porous",
            kind="void",
            clearance=1.2,
        )
        for i in range(2)
    ]
    ctx = SiteContext(sites=void_sites, use_sites=True, source="voronoi")
    family0 = [
        make_placement_spec(i, site_index=0, site_type="pore", z_fraction=zf)
        for i, zf in enumerate((0.2, 0.5, 0.8))
    ]
    family1 = [
        make_placement_spec(10, site_index=1, site_type="pore", z_fraction=0.5),
    ]
    calls = {"n": 0}

    def make_specs(n_desired, filter_spec):
        calls["n"] += 1
        raw = family0 if calls["n"] == 1 else [*family0, *family1]
        return _filter_specs(raw, filter_spec)[:n_desired]

    succeed = _materialize_all_succeed()

    def fake_materialize(**kwargs):
        specs = kwargs["specs"]
        pose_cache = kwargs["pose_cache"]
        for s in specs:
            if int(s.site_index) == 0:
                pose_cache.degenerate_families.add(_height_interval_family_key(s))
        return succeed(specs=specs)

    _patch_fill(
        monkeypatch,
        enumerate_fn=_enumerate_from(make_specs),
        materialize_fn=fake_materialize,
    )
    result = _run_fill(
        _unclamped_config(
            num_placements=2,
            placement_retry_enabled=True,
            placement_retry_oversample_max=1.5,
            placement_distance_recovery=True,
        ),
        site_context=ctx,
        material_type="porous",
    )
    assert calls["n"] == 2
    assert result.n_attempts == 2
    assert len(result.combined) == 2
    assert [d.site_index for d in result.descriptors] == [0, 1]
