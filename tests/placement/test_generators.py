"""Placement spec enumeration and materialization."""

import logging

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.models import PlacementSpec
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.placement.generators import (
    _enumerate_covered_specs,
    _SpecGridInfo,
    enumerate_placement_specs,
    generate_placement_from_spec,
    generate_placements_from_specs,
    log_site_sample,
)
from metalsurfer.placement.geometry import occupied_neighbor_counts
from metalsurfer.placement.occupancy import bound_adsorbate_cloud
from metalsurfer.placement.site_context import SiteContext
from metalsurfer.placement.site_types import Site, with_symmetry
from metalsurfer.surface_prep import Substrate, deposit_adatoms

from ..conftest import (
    make_placement_descriptor,
    make_placement_spec,
    make_slab,
    make_water,
)
from ._helpers import _make_site, dissoc_placement_spec


def test_enumerate_specs_empty_sites_returns_empty():
    """No sites / use_sites=False must not invent site_index=-1 capacity."""
    from metalsurfer.placement.generators import estimate_placement_spec_capacity

    slab = make_slab()
    config = AdsorptionConfig(seed=0, num_placements=40)
    ctx = SiteContext(
        sites=[],
        use_sites=False,
        source="no_sites",
        raw_unclustered=[],
    )
    specs = enumerate_placement_specs(
        [make_water()],
        slab,
        config,
        "O",
        n_desired=40,
        site_context=ctx,
        material_type="slab",
    )
    assert specs == []
    capacity = estimate_placement_spec_capacity(
        [make_water()], slab, config, "O", site_context=ctx, material_type="slab"
    )
    assert capacity == 0


def test_enumerate_specs_skips_occupied_site_indices():
    from metalsurfer.placement.site_context import resolve_site_context_for_sampling

    slab = make_slab()
    config = AdsorptionConfig(seed=0, num_placements=40)
    ctx = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=True, material_type="slab"
    )
    assert ctx.use_sites and ctx.sites
    blocked = 0
    site = ctx.sites[blocked]
    water = make_water().copy()
    # Place clearly inside min_initial_distance (equality at the threshold is kept).
    water.set_positions(water.get_positions() + site.xyz + np.array([0.0, 0.0, 0.5]))
    full = slab.copy() + water
    specs = enumerate_placement_specs(
        [make_water()],
        slab,
        config,
        "O",
        n_desired=40,
        site_context=ctx,
        full_slab=full,
        material_type="slab",
    )
    assert specs
    # No spec may target the blocked site (-1 is the "no site" sentinel, which
    # would also silently bypass the block if emitted here).
    assert all(int(s.site_index) != blocked for s in specs)
    assert all(int(s.site_index) >= 0 for s in specs)


@pytest.mark.parametrize("workers", [1, 4])
def test_generate_placements_from_specs_preserves_order(monkeypatch, workers):
    """Serial and threaded paths return successes/failures in input order."""

    from metalsurfer.placement import generators as gen_mod
    from metalsurfer.workflow.shared import _materialize_spec_placements

    def fake_generate(spec, *args, **kwargs):
        if spec.placement_index % 2 == 1:
            return None, "too_close"
        desc = make_placement_descriptor(placement_id=spec.placement_index)
        return (Atoms("H"), desc), None

    monkeypatch.setattr(
        gen_mod, "generate_placement_from_spec_with_reason", fake_generate
    )

    specs = [make_placement_spec(i) for i in range(6)]
    slab = make_slab()
    config = AdsorptionConfig(
        num_placements=6,
        placement_materialize_workers=workers,
    )
    combined, ids, _descs, failures = _materialize_spec_placements(
        specs=specs,
        conformers=[make_water()],
        slab_atoms=slab,
        calculator=None,
        config=config,
        smiles="O",
        site_context=None,
        material_type="slab",
    )
    assert ids == [0, 2, 4]
    assert [f.placement_id for f in failures] == [1, 3, 5]
    assert len(combined) == 3


def _patch_materialize_mocks(monkeypatch, *, generate_fn=None, pose_cache=None):
    from metalsurfer.placement import generators as gen_mod

    sentinel = object() if pose_cache is None else pose_cache
    build_calls: list[tuple] = []
    generate_calls: list[tuple] = []

    def fake_build_pose_cache(*args, **kwargs):
        build_calls.append((args, kwargs))
        return sentinel

    def fake_generate(spec, *args, **kwargs):
        generate_calls.append((spec, args, kwargs))
        if generate_fn is not None:
            return generate_fn(spec, *args, **kwargs)
        return (
            Atoms("H"),
            make_placement_descriptor(placement_id=spec.placement_index),
        ), None

    monkeypatch.setattr(gen_mod, "build_pose_batch_cache", fake_build_pose_cache)
    monkeypatch.setattr(
        gen_mod, "generate_placement_from_spec_with_reason", fake_generate
    )
    return sentinel, build_calls, generate_calls


@pytest.mark.parametrize("workers", [1, 4])
def test_generate_placements_from_specs_all_cached_skips_pose_cache(
    monkeypatch, workers
):
    specs = [make_placement_spec(0), make_placement_spec(0)]
    cached_adsorbate = Atoms("H")
    descriptor = make_placement_descriptor(placement_id=0)
    cache = {0: (cached_adsorbate, descriptor)}
    _, build_calls, generate_calls = _patch_materialize_mocks(monkeypatch)

    config = AdsorptionConfig(placement_materialize_workers=workers)
    results = generate_placements_from_specs(
        specs,
        [make_water()],
        make_slab(),
        config,
        materialization_cache=cache,
        material_type="slab",
    )

    assert build_calls == []
    assert generate_calls == []
    assert len(results) == 2
    for result, reason in results:
        assert reason is None
        assert result is not None
        adsorbate, returned_descriptor = result
        assert adsorbate is not cached_adsorbate
        assert returned_descriptor is descriptor


def test_generate_placements_from_specs_builds_pose_cache_once_for_misses(
    monkeypatch,
):
    specs = [make_placement_spec(index) for index in range(4)]
    slab = make_slab()
    site_slab = make_slab(nx=1, ny=1, n_layers=1)
    conformers = [make_water()]
    config = AdsorptionConfig(placement_materialize_workers=4)
    hit_adsorbate = Atoms("H")
    hit_descriptor = make_placement_descriptor(placement_id=3)
    cache = {
        0: (hit_adsorbate, make_placement_descriptor(placement_id=0)),
        2: None,
        3: (hit_adsorbate.copy(), hit_descriptor),
    }

    def _custom_generate(spec, *_args, **_kwargs):
        if spec.placement_index == 1:
            return None, "too_close"
        if spec.placement_index == 2:
            return None, "invalid_site_index"
        return (
            Atoms("H"),
            make_placement_descriptor(placement_id=spec.placement_index),
        ), None

    pose_cache, build_calls, generate_calls = _patch_materialize_mocks(
        monkeypatch, generate_fn=_custom_generate
    )

    results = generate_placements_from_specs(
        specs,
        conformers,
        slab,
        config,
        slab_for_sites=site_slab,
        materialization_cache=cache,
        material_type="slab",
    )

    assert len(build_calls) == 1
    assert build_calls[0][0][0] is site_slab
    assert build_calls[0][0][1] is conformers
    assert {spec.placement_index for spec, _, _ in generate_calls} == {1, 2}
    for _spec, args, kwargs in generate_calls:
        assert args[1] is slab
        assert kwargs.get("slab_for_sites") is site_slab
        assert kwargs.get("pose_cache") is pose_cache
    assert [reason for _result, reason in results] == [
        None,
        "too_close",
        "invalid_site_index",
        None,
    ]
    assert results[0][0][0] is not hit_adsorbate
    assert results[0][0][1] is cache[0][1]
    assert results[3][0][1] is hit_descriptor


def test_generate_placements_from_specs_without_cache_builds_pose_cache(monkeypatch):
    specs = [make_placement_spec(0)]
    slab = make_slab()
    conformers = [make_water()]
    config = AdsorptionConfig()

    for materialization_cache in (None, {}):
        pose_cache, build_calls, generate_calls = _patch_materialize_mocks(monkeypatch)

        results = generate_placements_from_specs(
            specs,
            conformers,
            slab,
            config,
            materialization_cache=materialization_cache,
            material_type="slab",
        )

        assert len(build_calls) == 1
        assert build_calls[0][0][0] is slab
        assert build_calls[0][0][1] is conformers
        assert generate_calls[0][2]["pose_cache"] is pose_cache
        assert results[0][0] is not None
        assert results[0][1] is None


def test_generate_placements_from_specs_empty_skips_cache_and_pose_cache(
    monkeypatch,
):
    from metalsurfer.placement import generators as gen_mod

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("empty specs must return before cache work")

    monkeypatch.setattr(gen_mod, "build_pose_batch_cache", fail_if_called)
    monkeypatch.setattr(
        gen_mod, "generate_placement_from_spec_with_reason", fail_if_called
    )

    assert (
        generate_placements_from_specs(
            [],
            [make_water()],
            make_slab(),
            AdsorptionConfig(),
            materialization_cache={},
            material_type="slab",
        )
        == []
    )


def test_deposit_adatoms_then_generate_placement_from_spec(tmp_path):
    slab = Substrate(make_slab(nx=4, ny=4, n_layers=3), material_type="slab")
    decorated = deposit_adatoms(
        slab,
        "Sn",
        coverage_fraction=0.15,
        seed=7,
        relaxation_mode="none",
        results_dir=str(tmp_path),
        config=AdsorptionConfig(),
    )
    config = AdsorptionConfig(num_placements=8)
    result = create_conformers_from_smiles(
        "O", config=AdsorptionConfig(num_conformers=1)
    )
    assert result is not None
    conformers, _ = result

    specs = enumerate_placement_specs(
        conformers,
        decorated.atoms,
        config,
        "O",
        n_desired=4,
        material_type="slab",
    )
    assert specs
    placed = generate_placement_from_spec(
        specs[0], conformers, decorated.atoms, config, material_type="slab"
    )
    assert placed is not None
    adsorbate, _descriptor = placed
    assert len(adsorbate) == 3
    assert len(decorated.atoms) > len(slab.atoms)


def test_boltzmann_weighting_proportional_deterministic_and_uniform_fallback():
    """Boltzmann conformer weighting is deterministic, favors low-E, and falls back to uniform without energies."""
    from collections import Counter

    from metalsurfer.placement.policy import resolve_conformer_weights

    assert (
        resolve_conformer_weights(
            n_conformers=3,
            conformer_energies=None,
            conformer_weighting="boltzmann",
            boltzmann_temperature=300.0,
        )
        is None
    )
    slab = make_slab()
    conformers = [make_water() for _ in range(4)]
    energies = [0.0, 0.01, 0.02, 0.03]

    def _specs(n: int, *, conformer_energies, **kw):
        cfg = AdsorptionConfig(seed=0, num_conformers=4, num_placements=n, **kw)
        return enumerate_placement_specs(
            conformers,
            slab,
            cfg,
            "O",
            n_desired=n,
            conformer_energies=conformer_energies,
            material_type="slab",
        )

    uni = Counter(
        s.conformer_index
        for s in _specs(120, conformer_energies=energies, conformer_weighting="uniform")
    )
    boltz = Counter(
        s.conformer_index
        for s in _specs(
            120,
            conformer_energies=energies,
            conformer_weighting="boltzmann",
            boltzmann_temperature=300.0,
        )
    )
    boltz_again = Counter(
        s.conformer_index
        for s in _specs(
            120,
            conformer_energies=energies,
            conformer_weighting="boltzmann",
            boltzmann_temperature=300.0,
        )
    )
    assert boltz == boltz_again
    assert boltz[0] >= uni[0] and boltz[0] > boltz[3]
    assert all(boltz[c] >= 1 for c in range(4))
    assert _specs(
        36, conformer_energies=None, conformer_weighting="boltzmann"
    ) == _specs(36, conformer_energies=None, conformer_weighting="uniform")


def test_boltzmann_weights_helper():
    """Unit checks for the Boltzmann weight resolver and largest-remainder interleave."""
    from metalsurfer.placement.policy import (
        _boltzmann_weights,
        _weighted_conformer_order,
    )

    # Finite, spread energies -> decreasing weights, low E highest.
    w = _boltzmann_weights([0.0, 0.05, 0.1], 300.0)
    assert w is not None
    assert w[0] > w[1] > w[2] > 0.0

    # Degenerate (all equal) -> uniform fallback (None).
    assert _boltzmann_weights([0.0, 0.0, 0.0], 300.0) is None
    # Single finite entry -> None (needs >= 2).
    assert _boltzmann_weights([0.0], 300.0) is None
    # Non-positive temperature -> None.
    assert _boltzmann_weights([0.0, 0.1], 0.0) is None
    # Non-finite energies get weight 0 (not dropped), finite still weighted.
    w2 = _boltzmann_weights([float("nan"), 0.0, 0.2], 300.0)
    assert w2 is not None and w2[0] == 0.0 and w2[1] > w2[2] > 0.0

    # Largest-remainder interleave: prefix histograms stay proportional.
    specs = [make_placement_spec(0, conformer_index=ci) for ci in (list(range(3)) * 10)]
    from collections import Counter

    ordered = _weighted_conformer_order(specs, [1.0, 0.5, 0.0], 13)
    # Conformer 2 has weight 0 -> never selected; counts sum to limit (13).
    assert Counter(s.conformer_index for s in ordered) == {0: 9, 1: 4}


def test_occupied_neighbor_counts_reach_the_next_lattice_shell():
    """A line graph counts the neighbor and the next-nearest, not a farther site."""
    positions = {index: np.array([float(index), 0.0, 0.0]) for index in range(5)}
    cell = np.diag([40.0, 40.0, 40.0])
    counts = occupied_neighbor_counts(positions, {0}, cell, [False, False, False])
    assert counts[1] == 1
    assert counts[2] == 1
    assert counts[3] == 0
    assert counts[0] == 0


def test_occupied_neighbor_counts_ignore_bridges_between_hollows():
    """Two hollow steps stay a hollow shell, and 0.0001 Å does not split it.

    Bridges sitting between hollows are a different binding mode. They can
    mark a bridge as an edge, and they do not add to the hollow count.
    """
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([1.0, 0.0, 0.0]),
        2: np.array([2.0, 0.0, 0.0]),
        3: np.array([3.0, 0.0, 0.0]),
        4: np.array([4.0, 0.0, 0.0]),
    }
    site_types = {0: "hollow", 1: "bridge", 2: "hollow", 3: "bridge", 4: "hollow"}
    cell = np.diag([40.0, 40.0, 40.0])
    pbc = [False, False, False]
    counts = occupied_neighbor_counts(positions, {0}, cell, pbc, site_types=site_types)
    assert counts[0] == 0
    assert counts[2] == 1
    assert counts[4] == 1
    assert counts[1] == 1
    assert counts[3] == 0

    jittered = {index: xyz.copy() for index, xyz in positions.items()}
    jittered[2] = jittered[2] + np.array([1e-4, 0.0, 0.0])
    moved = occupied_neighbor_counts(jittered, {0}, cell, pbc, site_types=site_types)
    assert moved == counts


def test_covered_short_draw_keeps_both_hollows_and_an_edge():
    """Eight slots cover both tied hollows and one positive-count site once."""
    sites = [
        _make_site((0.0, 0.0, 0.0), site_type="atop"),
        _make_site((1.0, 0.0, 0.0), site_type="bridge"),
        _make_site((2.0, 0.0, 0.0), site_type="hollow"),
        _make_site((3.0, 0.0, 0.0), site_type="hollow"),
        _make_site((4.0, 0.0, 0.0), site_type="atop"),
    ]
    info = _sample_grid(
        use_sites=True,
        unique_sites=sites,
        site_indices=[0, 1, 2, 3, 4],
        clearances=np.array([5.0, 5.0, 5.0, 5.0, 1.0]),
        occupied_neighbor_counts={0: 0, 1: 0, 2: 0, 3: 0, 4: 1},
        n_clustered=len(sites),
    )
    specs = _enumerate_covered_specs(
        info,
        n_desired=8,
        parallel_fraction=0.0,
        filter_spec=None,
        seed=7,
        conformer_energies=None,
        conformer_weighting="uniform",
        boltzmann_temperature=300.0,
        n_conformers=1,
    )
    assert len(specs) == 8
    assert {spec.site_index for spec in specs if spec.site_type == "hollow"} == {2, 3}
    assert any(spec.site_index == 4 for spec in specs)
    identities = [
        (
            spec.site_index,
            spec.conformer_index,
            spec.orientation_type,
            spec.tilt_deg,
            spec.azimuth_deg,
            spec.azimuth_in_plane_deg,
            round(float(spec.z_fraction), 5),
        )
        for spec in specs
    ]
    assert len(identities) == len(set(identities))


def test_floating_chain_does_not_occupy_the_surface():
    """Atoms outside the metal-bond cutoff leave every site open."""
    slab = make_slab()
    top = float(np.max(np.asarray(slab.positions)[:, 2]))
    radii = tabulated_radii(["O", "C", "C"], kind="covalent")
    positions = np.array(
        [
            [0.0, 0.0, top + 6.0],
            [1.2, 0.0, top + 8.0],
            [1.2, 0.0, top + 10.0],
        ]
    )
    kept_pos, kept_radii = bound_adsorbate_cloud(
        positions,
        radii,
        slab,
        cell=np.asarray(slab.cell),
        pbc=list(slab.pbc),
        connectivity_multiplier=1.3,
    )
    assert len(kept_pos) == 0
    assert len(kept_radii) == 0


def test_upright_tail_does_not_thicken_the_footprint():
    """The bound head is kept. A carbon two bonds above it is not."""
    slab = make_slab()
    positions_slab = np.asarray(slab.positions)
    anchor_index = int(np.argmax(positions_slab[:, 2]))
    anchor = positions_slab[anchor_index]
    oxygen_radius = float(tabulated_radii(["O"], kind="covalent")[0])
    carbon_radius = float(tabulated_radii(["C"], kind="covalent")[0])
    metal_radius = float(
        tabulated_radii([slab.get_chemical_symbols()[anchor_index]], kind="covalent")[0]
    )
    oxygen = anchor + np.array([0.0, 0.0, 1.05 * (oxygen_radius + metal_radius)])
    carbon = anchor + np.array([0.4, 0.0, 2.5 * (carbon_radius + metal_radius)])
    kept_pos, _kept_radii = bound_adsorbate_cloud(
        np.vstack([oxygen, carbon]),
        np.array([oxygen_radius, carbon_radius]),
        slab,
        cell=np.asarray(slab.cell),
        pbc=list(slab.pbc),
        connectivity_multiplier=1.3,
    )
    assert len(kept_pos) == 1
    assert np.allclose(kept_pos[0], oxygen)


def test_enumerate_modes_share_bare_slab_prefix():
    """Normal, sequential, and n-tuple draws match on a fixed site catalog."""
    from metalsurfer.placement.site_context import resolve_site_context_for_sampling

    slab = make_slab()
    conformers = [make_water()]
    n_desired = 24
    seed = 7
    # Share one clustered catalog so n-tuple symmetry rebuild cannot fork the draw.
    site_context = resolve_site_context_for_sampling(
        slab,
        AdsorptionConfig(
            seed=seed,
            num_placements=n_desired,
            saturation_molecules_per_step=2,
        ),
        symmetry_broken=True,
        material_type="slab",
    )

    def _draw(**overrides: object) -> list[PlacementSpec]:
        config = AdsorptionConfig(
            seed=seed,
            num_placements=n_desired,
            **overrides,
        )
        return enumerate_placement_specs(
            conformers,
            slab,
            config,
            "O",
            n_desired=n_desired,
            site_context=site_context,
            material_type="slab",
        )

    normal = _draw()
    sequential = _draw(saturation_max_steps=2)
    ntuplet = _draw(saturation_molecules_per_step=2, saturation_max_steps=1)
    assert normal

    def _key(specs: list[PlacementSpec]) -> list[tuple]:
        return [
            (
                s.site_index,
                round(float(s.z_fraction), 5),
                float(s.azimuth_deg),
                s.tilt_deg,
            )
            for s in specs
        ]

    assert _key(normal) == _key(sequential) == _key(ntuplet)


def _sample_grid(**overrides: object) -> _SpecGridInfo:
    base: dict[str, object] = {
        "is_dissociative": False,
        "unique_sites": [],
        "use_sites": False,
        "site_indices": [],
        "shape": "round",
        "symbols": ["O"],
        "n_binders": 1,
        "flat_aromatic": False,
        "n_hollow_pairs": 0,
        "site_source": "no_sites",
        "n_clustered": 0,
    }
    base.update(overrides)
    return _SpecGridInfo(**base)


def _orbit(site_type: str, multiplicity: int) -> Site:
    return with_symmetry(
        _make_site((0.0, 0.0, 0.0), site_type=site_type),
        symmetry_multiplicity=multiplicity,
        symmetry_equivalent_sites=(),
    )


def _log_lines(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [
        record.message
        for record in caplog.records
        if record.name == "metalsurfer.placement.generators" and record.levelno == level
    ]


def test_log_site_sample_omits_percent_when_no_sites(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.placement.generators"):
        log_site_sample(_sample_grid(), 0)
    assert _log_lines(caplog, logging.INFO) == ["Site sample: 0 placements, 0 sites"]
    assert _log_lines(caplog, logging.DEBUG) == [
        "Site catalog (no_sites): 0 open, 0 catalog"
    ]


def test_log_site_sample_dissociative_pairs(caplog) -> None:
    specs = [
        dissoc_placement_spec(placement_index=i, site_index=i % 12) for i in range(8)
    ]
    info = _sample_grid(
        is_dissociative=True,
        n_hollow_pairs=12,
        site_source="clustered",
        n_clustered=12,
    )
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.placement.generators"):
        log_site_sample(info, 8, specs=specs)
    assert _log_lines(caplog, logging.INFO) == [
        "Site sample: 8 placements, 12 hollow pairs (67%)"
    ]
    assert _log_lines(caplog, logging.DEBUG) == [
        "Site catalog (clustered): 12 hollow pairs, hollow 12 (sampled 8)"
    ]


def test_log_site_sample_symmetry_reduced_breakdown(caplog) -> None:
    sites = [
        *[_orbit("hollow", 4) for _ in range(4)],
        *[_orbit("bridge", 2) for _ in range(5)],
        *[_orbit("atop", 2) for _ in range(3)],
    ]
    specs = [
        *[make_placement_spec(i, site_type="hollow") for i in range(6)],
        *[make_placement_spec(i, site_type="bridge") for i in range(6, 12)],
        *[make_placement_spec(i, site_type="atop") for i in range(12, 16)],
    ]
    info = _sample_grid(
        unique_sites=sites,
        use_sites=True,
        site_indices=list(range(len(sites))),
        site_source="symmetry_aware",
        n_clustered=32,
    )
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.placement.generators"):
        log_site_sample(info, 16, specs=specs)
    assert _log_lines(caplog, logging.INFO) == [
        "Site sample: 16 placements, 12 sites (133%)"
    ]
    assert _log_lines(caplog, logging.DEBUG) == [
        "Site catalog (symmetry_aware): 12 open, 12 catalog, "
        "12 orbits (multiplicity 32, clustered 32), "
        "hollow 4 (sampled 6), bridge 5 (sampled 6), atop 3 (sampled 4)"
    ]


def test_log_site_sample_open_subset_and_catalog_only(caplog) -> None:
    sites = [
        *[_make_site((float(i), 0.0, 0.0), site_type="hollow") for i in range(20)],
        *[_make_site((float(i), 1.0, 0.0), site_type="bridge") for i in range(18)],
        *[_make_site((float(i), 2.0, 0.0), site_type="atop") for i in range(10)],
    ]
    info = _sample_grid(
        unique_sites=sites,
        use_sites=True,
        site_indices=list(range(31)),
        site_source="clustered_under_coverage",
        n_clustered=48,
    )
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.placement.generators"):
        log_site_sample(info, 16)
    assert _log_lines(caplog, logging.INFO) == [
        "Site sample: 16 placements, 31 sites (52%)"
    ]
    assert _log_lines(caplog, logging.DEBUG) == [
        "Site catalog (clustered_under_coverage): 31 open, 48 catalog, "
        "hollow 20, bridge 11"
    ]


def test_enumerate_placement_specs_non_positive_and_void_contact_z_fraction():
    """n_desired <= 0 returns [] and opening void contact poses use z_fraction=0.5."""
    from metalsurfer.placement.generators import _upright_contact_spec

    slab = make_slab()
    water = make_water()
    cfg = AdsorptionConfig(seed=0)
    assert (
        enumerate_placement_specs([water], slab, cfg, "O", 0, material_type="slab")
        == []
    )
    assert (
        enumerate_placement_specs([water], slab, cfg, "O", -3, material_type="slab")
        == []
    )

    pore_site = _make_site((1.0, 1.0, 5.0), site_type="pore")
    info = _sample_grid(
        unique_sites=[pore_site],
        use_sites=True,
        site_indices=[0],
        site_source="voronoi",
        n_clustered=1,
    )
    spec = _upright_contact_spec(info, 0, 0)
    assert spec.z_fraction == pytest.approx(0.5)


def test_resolve_materialize_workers_joblib_semantics():
    from metalsurfer.placement.generators import resolve_materialize_workers

    assert resolve_materialize_workers(1, cpu_count=8) == 1
    assert resolve_materialize_workers(4, cpu_count=8) == 4
    assert resolve_materialize_workers(-1, cpu_count=8) == 8
    assert resolve_materialize_workers(-2, cpu_count=8) == 7
    assert resolve_materialize_workers(-2, cpu_count=1) == 1
    assert resolve_materialize_workers(4, n_tasks=2, cpu_count=8) == 2
    with pytest.raises(ValueError, match="n_jobs"):
        resolve_materialize_workers(0, cpu_count=8)


def test_placement_workers_inherit_global_n_jobs(monkeypatch):
    """placement_materialize_workers=None must inherit the global n_jobs knob."""
    from metalsurfer.placement import generators as gen_mod

    seen_n_jobs: list[int] = []
    orig_parallel_map = gen_mod.parallel_map

    def _spy_parallel_map(fn, items, *, n_jobs, **kwargs):
        seen_n_jobs.append(int(n_jobs))
        return orig_parallel_map(fn, items, n_jobs=n_jobs, **kwargs)

    monkeypatch.setattr(gen_mod, "parallel_map", _spy_parallel_map)

    slab = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 1.8]])
    slab.set_cell([8.0, 8.0, 20.0])
    slab.set_pbc([True, True, False])
    adsorbate = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    specs = [make_placement_spec(i) for i in range(2)]
    for i, spec in enumerate(specs):
        spec.placement_index = i
    results_a = gen_mod.generate_placements_from_specs(
        specs,
        [adsorbate],
        slab,
        AdsorptionConfig(n_jobs=3, placement_materialize_workers=None),
        material_type="slab",
    )
    results_b = gen_mod.generate_placements_from_specs(
        specs,
        [adsorbate],
        slab,
        AdsorptionConfig(n_jobs=3, placement_materialize_workers=1),
        material_type="slab",
    )
    assert seen_n_jobs == [3, 1]
    assert len(results_a) == len(results_b) == 2
    for (res_a, _), (res_b, _) in zip(results_a, results_b, strict=True):
        assert res_a is not None and res_b is not None
        assert np.allclose(res_a[0].get_positions(), res_b[0].get_positions())


def test_cap_ranked_site_indices_reallocates_unused_wall_reserve():
    """When fewer wall sites exist than the wall reserve, unused slots go to void sites."""
    from metalsurfer.placement.generators import _cap_ranked_site_indices

    # 1 wall site + 15 void sites, cap=10 -> must return all 10 sites (1 wall + 9 void).
    sites = [_make_site((0.0, 0.0, 0.0), site_type="atop", kind="wall")] + [
        _make_site((float(i + 1), 0.0, 0.0), site_type="pore", kind="void")
        for i in range(15)
    ]
    capped = _cap_ranked_site_indices(sites, list(range(len(sites))), cap=10)
    assert len(capped) == 10
    assert capped[0] == 0
    assert len([i for i in capped if sites[i].kind == "void"]) == 9


def test_generate_placements_from_specs_empty_conformers_skips_site_enumeration(
    monkeypatch,
):
    """Empty conformers return early without triggering site enumeration."""
    from metalsurfer.placement import generators as gen_mod

    def _boom(*_args, **_kwargs):
        raise AssertionError("site enumeration must not run when conformers is empty")

    monkeypatch.setattr(gen_mod, "_resolve_site_context_for_conformers", _boom)
    slab = make_slab()
    specs = [make_placement_spec(i, site_index=0) for i in range(3)]
    out = gen_mod.generate_placements_from_specs(
        specs, [], slab, AdsorptionConfig(), material_type="slab"
    )
    assert out == [(None, "no_conformers")] * 3


def test_spec_grid_info_disables_use_sites_when_void_filter_empties_catalog(caplog):
    """When adsorbate-size void filtering empties site_indices, use_sites flips to False."""
    import logging

    from metalsurfer.placement.generators import _spec_grid_info
    from metalsurfer.placement.site_context import SiteContext

    framework = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=True,
    )
    narrow_voids = [
        _make_site(
            (2.5, 2.5, 2.5),
            site_type="pore",
            kind="void",
            clearance=0.5,
            material_type="porous",
            source="test",
        )
    ]
    ctx = SiteContext(sites=narrow_voids, use_sites=True, source="test")
    # Bulky 3D adsorbate whose cylindrical and slit minima both exceed 0.5 A.
    bulky = Atoms(
        "C6",
        positions=[
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
        ],
    )
    with caplog.at_level(logging.WARNING):
        info = _spec_grid_info(
            [bulky],
            framework,
            AdsorptionConfig(seed=0),
            None,
            site_context=ctx,
            material_type="porous",
        )
    assert not info.use_sites
    assert info.site_indices == []
    assert any(
        "Adsorbate size filtering removed all" in r.getMessage() for r in caplog.records
    )


def test_rank_site_indices_coordination_clearance_and_void_before_wall():
    """_rank_site_indices ranks void before wall, hollow < bridge < atop, then higher clearance."""
    from metalsurfer.placement.generators import _rank_site_indices

    sites = [
        _make_site((0.0, 0.0, 0.0), site_type="atop", kind="wall"),
        _make_site((1.0, 0.0, 0.0), site_type="bridge", kind="wall"),
        _make_site((2.0, 0.0, 0.0), site_type="hollow", kind="wall"),
        _make_site((3.0, 0.0, 0.0), site_type="hollow", kind="wall"),
        _make_site((4.0, 0.0, 0.0), site_type="pore", kind="void", nn_distance=2.0),
        _make_site((5.0, 0.0, 0.0), site_type="pore", kind="void", nn_distance=3.5),
    ]
    clearances = np.array([5.0, 4.0, 1.0, 3.0, np.nan, np.nan], dtype=float)
    ranked = _rank_site_indices(sites, list(range(len(sites))), clearances=clearances)
    # Voids first (wider nn_distance 5 before 4), then hollow (3 before 2), bridge (1), atop (0).
    assert ranked == [5, 4, 3, 2, 1, 0]


def test_span_ranked_clearances_extremes_front_negative_and_ties():
    """_span_ranked_clearances interleaves contact extremes, handles negatives, and preserves ties."""
    from metalsurfer.placement.generators import _span_ranked_clearances

    hollows = [
        _make_site((float(i), 0.0, 0.0), site_type="hollow", kind="wall")
        for i in range(5)
    ]
    # Mixed contacts + clash: closest contact (0.2) and farthest (4.0) lead; negative follows last.
    clearances = np.array([4.0, 2.0, 0.2, -0.3, -1.2], dtype=float)
    spanned = _span_ranked_clearances(hollows, [0, 1, 2, 3, 4], clearances)
    assert spanned[:2] == [2, 0]
    assert spanned[2] == 1
    assert spanned[3:] == [3, 4]

    # All-negative clearances: mildest clash (-0.2) and deepest (-2.0) lead.
    neg_clr = np.array([-0.2, -0.8, -2.0], dtype=float)
    assert _span_ranked_clearances(hollows[:3], [0, 1, 2], neg_clr) == [0, 2, 1]

    # Tied clearances keep input ranked order stably.
    tied = np.array([np.inf, np.inf, np.inf], dtype=float)
    assert _span_ranked_clearances(hollows[:3], [2, 0, 1], tied) == [2, 0, 1]


def test_resolve_materialize_workers_rejects_numpy_bool():
    """resolve_materialize_workers rejects numpy booleans just like Python bool."""
    from metalsurfer.placement._parallel import resolve_materialize_workers

    for bad in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="n_jobs"):
            resolve_materialize_workers(bad, cpu_count=4)  # type: ignore[arg-type]


def test_spec_grid_info_excludes_active_ligand_sites_from_occupied_ids():
    """Active ligand sites must not enter occupied_ids or inflate substrate neighbor counts."""
    from metalsurfer.placement.generators import _spec_grid_info

    bare = Atoms(
        "Cu3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        cell=np.diag([12.0, 12.0, 15.0]),
        pbc=[True, True, False],
    )
    # Pre-adsorbate O bound to Cu1 (d = 2.1 A <= 1.25 * (1.32 + 0.66) = 2.475 A).
    full = bare.copy() + Atoms("O", positions=[[2.5, 0.0, 2.1]])

    # Case 1: Only open substrate sites (Cu0, Cu2 at 2.5 A in-plane from O) + active ligand site.
    # Active ligand site sits at 0 A from O, so anchor_mask=False, yet it must NOT enter occupied_ids.
    sites_open = [
        _make_site((0.0, 0.0, 0.0), site_type="atop", slab_indices=(0,)),
        _make_site((5.0, 0.0, 0.0), site_type="atop", slab_indices=(2,)),
        _make_site((2.5, 0.0, 2.1), site_type="atop", slab_indices=(3,)),
    ]
    ctx_open = SiteContext(
        sites=sites_open,
        use_sites=True,
        source="test",
        raw_unclustered=sites_open,
        clustered_sites=sites_open,
    )
    info_open = _spec_grid_info(
        [make_water()],
        bare,
        AdsorptionConfig(seed=0, min_adsorbate_separation=1.8),
        "O",
        site_context=ctx_open,
        full_slab=full,
        material_type="slab",
    )
    assert set(info_open.site_indices) == {0, 1, 2}
    assert info_open.occupied_neighbor_counts == {0: 0, 1: 0, 2: 0}

    # Case 2: Include genuinely occupied substrate site Cu1 alongside the active ligand site.
    # Cu1 enters occupied_ids, while the active ligand site does not double-count on Cu0.
    sites_occ = [
        _make_site((0.0, 0.0, 0.0), site_type="atop", slab_indices=(0,)),
        _make_site((2.5, 0.0, 0.0), site_type="atop", slab_indices=(1,)),
        _make_site((2.5, 0.0, 2.1), site_type="atop", slab_indices=(3,)),
    ]
    ctx_occ = SiteContext(
        sites=sites_occ,
        use_sites=True,
        source="test",
        raw_unclustered=sites_occ,
        clustered_sites=sites_occ,
    )
    info_occ = _spec_grid_info(
        [make_water()],
        bare,
        AdsorptionConfig(seed=0, min_adsorbate_separation=1.8),
        "O",
        site_context=ctx_occ,
        full_slab=full,
        material_type="slab",
    )
    assert set(info_occ.site_indices) == {0, 2}
    assert info_occ.occupied_neighbor_counts is not None
    assert info_occ.occupied_neighbor_counts[0] == 1
    assert info_occ.occupied_neighbor_counts[2] == 1


def test_negative_site_index_fast_path_skips_sampling_site_context(monkeypatch):
    """Negative site_index on non-dissociative specs returns cleanly without site enumeration."""
    from metalsurfer.placement import generators as gen_mod
    from metalsurfer.placement.pose import build as pose_build_mod

    def _fail_sampling(*_args, **_kwargs):
        raise AssertionError("_sampling_site_context must not be called")

    def _fail_resolve(*_args, **_kwargs):
        raise AssertionError("_resolve_site_context_for_conformers must not be called")

    def _fail_pose_cache(*_args, **_kwargs):
        raise AssertionError("build_pose_batch_cache must not be called")

    monkeypatch.setattr(pose_build_mod, "_sampling_site_context", _fail_sampling)
    monkeypatch.setattr(gen_mod, "_resolve_site_context_for_conformers", _fail_resolve)
    monkeypatch.setattr(gen_mod, "build_pose_batch_cache", _fail_pose_cache)

    slab = make_slab()
    conformers = [make_water()]
    config = AdsorptionConfig()
    neg_spec = make_placement_spec(0, site_index=-1)

    res, reason = gen_mod.generate_placement_from_spec_with_reason(
        neg_spec, conformers, slab, config, material_type="slab"
    )
    assert res is None and reason == "invalid_site_index"

    batch = generate_placements_from_specs(
        [neg_spec], conformers, slab, config, material_type="slab"
    )
    assert batch == [(None, "invalid_site_index")]

    # Explicit empty SiteContext preserves "no_sites_found" without triggering enumeration.
    empty_ctx = SiteContext(
        sites=[], use_sites=False, source="no_sites", raw_unclustered=[]
    )
    res_empty, reason_empty = gen_mod.generate_placement_from_spec_with_reason(
        neg_spec,
        conformers,
        slab,
        config,
        site_context=empty_ctx,
        material_type="slab",
    )
    assert res_empty is None and reason_empty == "no_sites_found"


def test_cap_ranked_site_indices_non_positive_cap_returns_empty():
    from metalsurfer.placement.generators import _cap_ranked_site_indices
    from metalsurfer.placement.site_types import Site

    sites = [
        Site(
            xyz=np.array([0.0, 0.0, 1.0]),
            normal=np.array([0.0, 0.0, 1.0]),
            site_type="atop",
            slab_indices=(0,),
            material_type="porous",
            site_source="rolling_probe",
            env_fingerprint=(("Cu",), (1.0,), 1),
            kind="wall",
        ),
        Site(
            xyz=np.array([1.0, 1.0, 1.0]),
            normal=np.array([0.0, 0.0, 1.0]),
            site_type="pore",
            slab_indices=(),
            material_type="porous",
            site_source="voronoi_void",
            env_fingerprint=((), (), 1),
            kind="void",
        ),
    ]
    assert _cap_ranked_site_indices(sites, [0, 1], cap=0) == []
    assert _cap_ranked_site_indices(sites, [0, 1], cap=-2) == []
