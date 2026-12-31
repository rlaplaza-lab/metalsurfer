"""Site-context caching and surface references."""

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.ml.features import extract_descriptor_features
from metalsurfer.placement.generators import (
    _spec_grid_info,
    enumerate_placement_specs,
    estimate_placement_spec_capacity,
    generate_placement_from_spec,
    generate_placements_from_specs,
)
from metalsurfer.placement.site_context import (
    _SITE_CONTEXT_CACHE,
    _get_unique_sites_for_specs,
    resolve_site_context_for_sampling,
    site_context_for_sampling,
    skip_symmetry_for_sampling,
)
from metalsurfer.placement.site_coords import _wrapped_slab_fractional
from metalsurfer.placement.site_enumeration import _get_hollow_sites_for_adatoms

from ..conftest import (
    make_nanoparticle,
    make_placement_descriptor,
    make_slab,
    make_water,
    water_conformers,
)
from ._helpers import (
    _first_successful_placement,
    _make_site,
    _site_ordering_key,
    _tilted_make_slab,
    assert_placements_clash_free,
)


def test_site_context_cache_keys_differ_by_symmetry_broken():
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig()

    ctx_broken = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=True, material_type="slab"
    )
    ctx_intact = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    # Unique-sites (shared by sym=True) + sym=False.
    assert len(_SITE_CONTEXT_CACHE) == 2
    assert ctx_broken is not ctx_intact
    assert ctx_broken.source != "symmetry_aware"
    assert ctx_intact.source == "symmetry_aware"


_SLAB_PBC = [True, True, False]
_FULL_PBC = [True, True, True]


@pytest.mark.parametrize(
    ("pbc_a", "cfg_a", "mat_a", "pbc_b", "cfg_b", "mat_b"),
    [
        (_SLAB_PBC, {}, "nanoparticle", _FULL_PBC, {}, "nanoparticle"),
        (_SLAB_PBC, {}, "slab", _SLAB_PBC, {}, "nanoparticle"),
        (
            _SLAB_PBC,
            {"site_generator": "topology"},
            "slab",
            _FULL_PBC,
            {"site_generator": "topology"},
            "slab",
        ),
        (
            _SLAB_PBC,
            {"site_generator": "rolling_probe"},
            "slab",
            _FULL_PBC,
            {"site_generator": "rolling_probe"},
            "slab",
        ),
        (
            _SLAB_PBC,
            {"site_generator": "auto"},
            "slab",
            _SLAB_PBC,
            {"site_generator": "topology"},
            "slab",
        ),
        (
            _SLAB_PBC,
            {"site_generator": "topology"},
            "slab",
            _SLAB_PBC,
            {"site_generator": "voronoi"},
            "slab",
        ),
        *[
            (
                _SLAB_PBC,
                {"site_generator": plugin, "side_policy": "positive"},
                "slab",
                _SLAB_PBC,
                {"site_generator": plugin, "side_policy": other},
                "slab",
            )
            for plugin in ("auto", "topology", "voronoi", "rolling_probe")
            for other in ("negative", "all")
        ],
    ],
)
def test_unique_sites_cache_key_discriminators(
    pbc_a, cfg_a, mat_a, pbc_b, cfg_b, mat_b
):
    """Unique-sites cache key splits on PBC, material_type, generator, and side_policy."""
    from metalsurfer.placement.site_context import _unique_sites_cache_key

    slab_a = make_slab(nx=2, ny=2)
    slab_a.set_pbc(pbc_a)
    slab_b = slab_a.copy()
    slab_b.set_pbc(pbc_b)
    assert _unique_sites_cache_key(
        slab_a, AdsorptionConfig(**cfg_a), material_type=mat_a
    ) != _unique_sites_cache_key(slab_b, AdsorptionConfig(**cfg_b), material_type=mat_b)


def test_extract_descriptor_features_depends_only_on_absolute_geometry():
    desc = make_placement_descriptor(
        placement_id=1,
        x_abs=1.25,
        y_abs=2.5,
        z_abs=7.75,
        quat_w=0.9,
        quat_x=0.1,
        quat_y=0.2,
        quat_z=0.3,
    )
    desc.site_index = 99
    desc.surface_ref_z_abs = 0.0
    desc.z_offset = 99.0
    features = extract_descriptor_features(desc)
    assert set(features.keys()) == {
        "x",
        "y",
        "z",
        "conformer_index",
        "quat_w",
        "quat_x",
        "quat_y",
        "quat_z",
    }
    # COM uses absolute surface-frame coordinates; fractional provenance is ignored.
    assert features["x"] == pytest.approx(1.25)
    assert features["y"] == pytest.approx(2.5)
    assert features["z"] == pytest.approx(7.75)


def test_site_context_cache_key_includes_config_symmetry_and_species():
    from metalsurfer.placement.site_context import (
        _site_context_cache_key,
        _unique_sites_cache_key,
    )

    slab = make_slab()
    c1, c2 = (
        AdsorptionConfig(site_probe_radius=1.0),
        AdsorptionConfig(site_probe_radius=1.5),
    )
    k1 = _site_context_cache_key(slab, c1, material_type="slab")
    assert k1 != _site_context_cache_key(slab, c2, material_type="slab")

    tuplet = AdsorptionConfig(saturation_molecules_per_step=2)
    full = resolve_site_context_for_sampling(
        slab, tuplet, symmetry_broken=False, material_type="slab"
    )
    assert full.clustered_sites is not None and full.source != "symmetry_aware"
    assert len(full.sites) == len(full.clustered_sites)
    a = resolve_site_context_for_sampling(
        slab, c1, symmetry_broken=False, material_type="slab"
    )
    b = resolve_site_context_for_sampling(
        slab, c1, symmetry_broken=False, material_type="slab"
    )
    assert a.sites == b.sites and a.sites is not b.sites
    assert a.plugin_vertices is b.plugin_vertices

    # Same lattice geometry, different chemistry, and distinct symmetry_tolerance.
    cu, ni = make_slab(symbol="Cu"), make_slab(symbol="Ni")
    ni.set_cell(cu.get_cell(), scale_atoms=False)
    ni.set_positions(cu.get_positions())
    assert _unique_sites_cache_key(
        cu, AdsorptionConfig(), material_type="slab"
    ) != _unique_sites_cache_key(ni, AdsorptionConfig(), material_type="slab")
    assert _site_context_cache_key(
        cu,
        AdsorptionConfig(symmetry_tolerance=0.05),
        material_type="slab",
    ) != _site_context_cache_key(
        cu,
        AdsorptionConfig(symmetry_tolerance=0.01),
        material_type="slab",
    )


def test_site_context_cache_key_float_packing_no_collision():
    from metalsurfer.placement._cache_key import pack_site_config_bytes
    from metalsurfer.placement.site_context import _unique_sites_cache_key

    # Naive str concat collides for these triples; structured packing must not.
    assert f"{1.5}{20.0}{0.5}" == f"{1.52}{0.0}{0.5}"
    cfg_a = AdsorptionConfig(
        site_probe_radius=1.5,
        binding_distance_threshold=20.0,
        top_layer_tolerance=0.5,
    )
    cfg_b = AdsorptionConfig(
        site_probe_radius=1.52,
        binding_distance_threshold=2.0,
        top_layer_tolerance=0.5,
    )
    assert pack_site_config_bytes(cfg_a, "slab") != pack_site_config_bytes(
        cfg_b, "slab"
    )

    slab = make_slab()
    a = AdsorptionConfig(
        site_generator="topology",
        site_probe_radius=1.0,
        site_contact_tolerance=0.12,
        top_layer_tolerance=0.5,
    )
    b = AdsorptionConfig(
        site_generator="topology",
        site_probe_radius=1.0,
        site_contact_tolerance=0.12,
        top_layer_tolerance=0.6,
    )
    assert _unique_sites_cache_key(
        slab, a, material_type="slab"
    ) != _unique_sites_cache_key(slab, b, material_type="slab")
    # Non-topology generators ignore top_layer_tolerance so changing freeze depth
    # does not bust rolling_probe / auto site caches.
    assert _unique_sites_cache_key(
        slab, AdsorptionConfig(top_layer_tolerance=0.5), material_type="slab"
    ) == _unique_sites_cache_key(
        slab, AdsorptionConfig(top_layer_tolerance=0.9), material_type="slab"
    )

    c_auto = AdsorptionConfig(site_probe_radius=1.0, site_void_min_clearance=None)
    c = AdsorptionConfig(
        site_probe_radius=1.0,
        site_void_min_clearance=1.5,
        site_include_voids=True,
    )
    d = AdsorptionConfig(
        site_probe_radius=1.0,
        site_void_min_clearance=2.0,
        site_include_voids=True,
    )
    # None (auto) shares the 1.5 Å standalone substrate cache entry; 2.0 Å differs.
    assert _unique_sites_cache_key(
        slab, c_auto, material_type="porous"
    ) == _unique_sites_cache_key(slab, c, material_type="porous")
    assert _unique_sites_cache_key(
        slab, c, material_type="porous"
    ) != _unique_sites_cache_key(slab, d, material_type="porous")


def test_surface_reference_uses_prefix_not_symbols():
    from metalsurfer.workflow.shared import _build_surface_reference_slab

    base = make_slab(symbol="Ru")
    # Same-element adatom appended as suffix.
    decorated = base.copy()
    decorated.extend(Atoms("Ru", positions=[[1.0, 1.0, 10.0]]))
    ref = _build_surface_reference_slab(decorated, base, material_type="slab")
    assert len(ref) == len(base)
    assert len(ref) == len(decorated) - 1


def test_tilted_slab_site_xy_frac_uses_full_3d_projection():
    """Descriptor frac a/b are crystal fractions of the full COM, not [x, y, 0]."""
    slab = _tilted_make_slab()
    config = AdsorptionConfig(num_placements=20)
    spec, result = _first_successful_placement(
        water_conformers(), slab, config, "O", n_desired=20
    )
    assert spec is not None and result is not None
    _adsorbate, descriptor = result
    assert descriptor.z_abs is not None
    cell = np.asarray(slab.get_cell(), dtype=float)
    full = np.array(
        [descriptor.x_abs, descriptor.y_abs, float(descriptor.z_abs)], dtype=float
    )
    expected = _wrapped_slab_fractional(full, cell)[..., :2]
    zeroed = _wrapped_slab_fractional(
        np.array([descriptor.x_abs, descriptor.y_abs, 0.0], dtype=float), cell
    )[..., :2]
    assert not np.allclose(expected, zeroed, atol=1e-6)
    assert descriptor.site_xy_frac_a == pytest.approx(float(expected[0]), abs=1e-9)
    assert descriptor.site_xy_frac_b == pytest.approx(float(expected[1]), abs=1e-9)
    assert descriptor.placement_mode_resolved == "sites"


def _site_key(site) -> tuple:
    x, y, z, site_type, _src = _site_ordering_key(site)
    return (round(x, 6), round(y, 6), round(z, 6), site_type)


def test_hollow_sites_match_clustered_catalog_slab_and_np():
    """Adatom hollows are the hollow/pore subset of clustered unique sites."""
    for material_type, structure in (
        ("slab", make_slab(nx=3, ny=3)),
        ("nanoparticle", make_nanoparticle()),
    ):
        config = AdsorptionConfig()
        core = _get_unique_sites_for_specs(
            structure, config, material_type=material_type
        )
        assert core.clustered_sites is not None
        expected = {
            _site_key(s)
            for s in core.clustered_sites
            if s.site_type in ("hollow", "pore")
        }
        hollows = _get_hollow_sites_for_adatoms(
            structure,
            config,
            material_type=material_type,
        )
        assert {_site_key(s) for s in hollows} == expected


def test_enumerate_without_context_matches_resolved_sampling_catalog():
    """Omitting site_context must still sample the symmetry-aware catalog."""
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(seed=0)
    resolved = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert resolved.use_sites and resolved.sites
    info = _spec_grid_info(
        [make_water()], slab, config, "O", site_context=None, material_type="slab"
    )
    assert [_site_key(s) for s in info.unique_sites] == [
        _site_key(s) for s in resolved.sites
    ]


def test_shared_site_frame_across_molecules_keeps_site_index():
    """Competitive saturation: one catalog; per-pack footprint views differ."""
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(seed=0)
    shared = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert shared.use_sites and len(shared.sites) >= 2

    water_pack = [make_water(), make_water()]
    # Second "molecule": same water geometry scaled up in-plane → larger disk.
    big = make_water()
    big_pos = big.get_positions().copy()
    com = big_pos.mean(axis=0)
    big_pos = com + 3.0 * (big_pos - com)
    big.set_positions(big_pos)
    big_pack = [big, big.copy()]

    info_w = _spec_grid_info(
        water_pack, slab, config, "O", site_context=shared, material_type="slab"
    )
    info_b = _spec_grid_info(
        big_pack, slab, config, "O", site_context=shared, material_type="slab"
    )
    # Shared frame: identical site_index catalog identity.
    assert [_site_key(s) for s in info_w.unique_sites] == [
        _site_key(s) for s in shared.sites
    ]
    assert [_site_key(s) for s in info_b.unique_sites] == [
        _site_key(s) for s in shared.sites
    ]
    # Bare slab: no occupancy prune; both packs see all sites.
    assert info_w.site_indices == info_b.site_indices


def test_symmetry_aware_context_preserves_clustered_sites():
    """Sampling sites shrink under symmetry; clustered_sites stay full."""
    slab = make_slab(nx=3, ny=3)
    config = AdsorptionConfig()
    ctx = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert ctx.clustered_sites is not None
    assert ctx.source == "symmetry_aware"
    assert len(ctx.clustered_sites) > len(ctx.sites)


def test_sampling_rebuilds_catalog_when_substrate_symmetry_drops():
    """A pruned context must not supply sites after the substrate moves."""
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig()
    reduced = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert reduced.source == "symmetry_aware"
    assert reduced.clustered_sites is not None
    old_keys = [_site_key(s) for s in reduced.clustered_sites]

    moved = slab.copy()
    pos = moved.get_positions()
    top = int(np.argmax(pos[:, 2]))
    pos[top, 0] += 0.8
    # The fixture slab freezes every atom; the displacement is geometric.
    moved.set_positions(pos, apply_constraint=False)

    rebuilt = site_context_for_sampling(
        moved,
        config,
        reduced,
        symmetry_broken=True,
        material_type="slab",
    )
    fresh = resolve_site_context_for_sampling(
        moved, config, symmetry_broken=True, material_type="slab"
    )
    assert rebuilt.source != "symmetry_aware"
    assert [_site_key(s) for s in rebuilt.sites] == [_site_key(s) for s in fresh.sites]
    assert [_site_key(s) for s in rebuilt.sites] != old_keys


def test_skip_symmetry_for_sampling_when_adsorbate_suffix_present():
    slab = make_slab(nx=2, ny=2)
    covered = slab.copy() + Atoms("H", positions=[[1.0, 1.0, 8.0]])
    assert (
        skip_symmetry_for_sampling(
            symmetry_broken=False, slab_for_sites=slab, full_slab=slab
        )
        is False
    )
    assert (
        skip_symmetry_for_sampling(
            symmetry_broken=False, slab_for_sites=slab, full_slab=covered
        )
        is True
    )
    assert (
        skip_symmetry_for_sampling(
            symmetry_broken=True, slab_for_sites=slab, full_slab=slab
        )
        is True
    )


def test_occupied_surface_samples_full_lattice_and_drops_occupied_sites():
    """After adsorption, sample every clustered site except occupied vertices."""
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(seed=0)
    reduced = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert reduced.clustered_sites is not None
    assert reduced.source == "symmetry_aware"
    assert len(reduced.clustered_sites) > len(reduced.sites)

    occupied = reduced.clustered_sites[0]
    ads = Atoms("H", positions=[occupied.xyz + np.array([0.0, 0.0, 0.2])])
    full = slab.copy() + ads

    expanded = site_context_for_sampling(
        slab, config, reduced, full_slab=full, material_type="slab"
    )
    assert len(expanded.sites) >= len(reduced.clustered_sites)
    assert [_site_key(s) for s in expanded.sites[: len(reduced.clustered_sites)]] == [
        _site_key(s) for s in reduced.clustered_sites
    ]
    assert (
        site_context_for_sampling(
            slab, config, expanded, full_slab=full, material_type="slab"
        )
        is expanded
    )

    info = _spec_grid_info(
        [make_water()],
        slab,
        config,
        "O",
        site_context=reduced,
        full_slab=full,
        material_type="slab",
    )
    clustered_keys = [_site_key(s) for s in reduced.clustered_sites]
    got_keys = [_site_key(s) for s in info.unique_sites]
    assert got_keys[: len(clustered_keys)] == clustered_keys
    assert any(
        any(int(atom) >= len(slab) for atom in site.slab_indices)
        for site in info.unique_sites[len(clustered_keys) :]
    )
    kept_keys = {_site_key(info.unique_sites[i]) for i in info.site_indices}
    occupied_key = _site_key(occupied)
    assert occupied_key not in kept_keys
    reduced_keys = {_site_key(s) for s in reduced.sites}
    assert kept_keys - reduced_keys, (
        "coverage sampling must include unoccupied orbit copies "
        "that symmetry reduction dropped"
    )

    specs = enumerate_placement_specs(
        [make_water()],
        slab,
        config,
        "O",
        n_desired=32,
        site_context=reduced,
        full_slab=full,
        material_type="slab",
    )
    assert specs
    wide = [
        s
        for s in specs
        if len(reduced.sites) <= s.site_index < len(reduced.clustered_sites)
    ]
    assert wide, "enumerated specs must index into the clustered lattice"
    sampling = site_context_for_sampling(
        slab, config, reduced, full_slab=full, material_type="slab"
    )
    placed = generate_placement_from_spec(
        wide[0],
        [make_water()],
        full,
        config,
        "O",
        site_context=sampling,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert placed is not None


def test_multi_molecule_coverage_shares_pruned_clustered_catalog():
    """Competing adsorbates see the same expanded lattice minus occupied vertices."""
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(seed=0)
    reduced = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert reduced.clustered_sites is not None
    occupied = reduced.clustered_sites[0]
    full = slab.copy() + Atoms(
        "H", positions=[occupied.xyz + np.array([0.0, 0.0, 0.2])]
    )
    water = make_water()
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
    occupied_key = _site_key(occupied)
    kept = []
    for mol in (water, oh):
        info = _spec_grid_info(
            [mol],
            slab,
            config,
            None,
            site_context=reduced,
            full_slab=full,
            material_type="slab",
        )
        clustered_keys = [_site_key(s) for s in reduced.clustered_sites]
        got_keys = [_site_key(s) for s in info.unique_sites]
        assert got_keys[: len(clustered_keys)] == clustered_keys
        keys = {_site_key(info.unique_sites[i]) for i in info.site_indices}
        assert occupied_key not in keys
        kept.append(keys)
    assert kept[0] == kept[1]


def test_bo_pool_capacity_matches_clustered_catalog_under_coverage():
    """BO enumerate/materialize must use the expanded catalog, not orbit reps."""
    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(seed=0)
    reduced = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    clustered = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=True, material_type="slab"
    )
    assert reduced.clustered_sites is not None
    occupied = reduced.clustered_sites[0]
    full = slab.copy() + Atoms(
        "H", positions=[occupied.xyz + np.array([0.0, 0.0, 0.2])]
    )
    water = [make_water()]
    cap_from_reduced = estimate_placement_spec_capacity(
        water,
        slab,
        config,
        "O",
        site_context=reduced,
        full_slab=full,
        material_type="slab",
    )
    cap_from_clustered = estimate_placement_spec_capacity(
        water,
        slab,
        config,
        "O",
        site_context=clustered,
        full_slab=full,
        material_type="slab",
    )
    assert cap_from_reduced == cap_from_clustered
    cap_clean = estimate_placement_spec_capacity(
        water, slab, config, "O", site_context=reduced, material_type="slab"
    )
    assert cap_from_reduced != cap_clean

    specs = enumerate_placement_specs(
        water,
        slab,
        config,
        "O",
        n_desired=24,
        site_context=reduced,
        full_slab=full,
        material_type="slab",
    )
    assert specs
    generated = generate_placements_from_specs(
        specs,
        water,
        full,
        config,
        smiles="O",
        site_context=reduced,
        slab_for_sites=slab,
        material_type="slab",
    )
    placed = [result for result, _reason in generated if result is not None]
    assert len(placed) >= max(8, len(specs) // 2), (
        f"only {len(placed)}/{len(specs)} placements materialized under coverage"
    )
    assert_placements_clash_free(
        placed, slab, material_type="slab", label="bo_pool_under_coverage"
    )
    assert any(spec.site_index >= len(reduced.sites) for spec in specs)


def test_unique_sites_cache_hit_miss_and_plugin_vertices():
    """Cache hits return cloned lists and frozen plugin_vertices; distinct slabs miss."""
    _SITE_CONTEXT_CACHE.clear()
    slab_a = make_slab(nx=2, ny=2)
    slab_b = make_slab(nx=3, ny=3)
    config = AdsorptionConfig()
    ctx_a1 = _get_unique_sites_for_specs(slab_a, config, material_type="slab")
    assert len(_SITE_CONTEXT_CACHE) == 1
    assert ctx_a1.use_sites
    assert ctx_a1.plugin_vertices is not None
    assert ctx_a1.plugin_vertices.ndim == 2 and ctx_a1.plugin_vertices.shape[1] == 3
    assert len(ctx_a1.plugin_vertices) > 0
    assert not ctx_a1.plugin_vertices.flags.writeable
    assert ctx_a1.clustered_sites is not None and len(ctx_a1.clustered_sites) > 0

    ctx_a2 = _get_unique_sites_for_specs(slab_a, config, material_type="slab")
    assert len(_SITE_CONTEXT_CACHE) == 1
    assert ctx_a1.sites == ctx_a2.sites
    assert ctx_a1.sites is not ctx_a2.sites

    ctx_b = _get_unique_sites_for_specs(slab_b, config, material_type="slab")
    assert len(_SITE_CONTEXT_CACHE) == 2
    assert len(ctx_a1.sites) != len(ctx_b.sites)


@pytest.mark.parametrize(
    (
        "surface_type",
        "debug_write_sites",
        "presupply_context",
        "debug_sites_step",
        "expected_present",
        "expected_absent",
        "check_overlay_contents",
    ),
    [
        pytest.param(
            "debug_sites_test",
            True,
            False,
            None,
            ("sites_plugin.xyz", "sites_final.xyz"),
            (),
            True,
            id="default_overlays_written_with_contents",
        ),
        pytest.param(
            "debug_sites_step",
            True,
            False,
            3,
            ("sites_plugin_step003.xyz", "sites_final_step003.xyz"),
            ("sites_plugin.xyz",),
            False,
            id="step_suffix_written",
        ),
        pytest.param(
            "debug_sites_presupplied",
            True,
            True,
            1,
            (),
            ("sites_plugin_step001.xyz", "sites_plugin.xyz"),
            False,
            id="presupplied_context_skips_write",
        ),
        pytest.param(
            "debug_sites_off",
            False,
            False,
            None,
            (),
            ("sites_plugin.xyz", "sites_final.xyz"),
            False,
            id="disabled_writes_nothing",
        ),
    ],
)
def test_debug_write_sites_from_prepare(
    tmp_path,
    monkeypatch,
    surface_type,
    debug_write_sites,
    presupply_context,
    debug_sites_step,
    expected_present,
    expected_absent,
    check_overlay_contents,
):
    from ase.io import read

    from metalsurfer.surface_prep import Substrate
    from metalsurfer.workflow.shared import (
        ScreeningPrepareRequest,
        _prepare_molecule_screening,
    )

    from ..conftest import DummyReferenceEnergies

    _SITE_CONTEXT_CACHE.clear()
    monkeypatch.chdir(tmp_path)
    slab = make_slab(nx=4, ny=4)
    water = make_water()
    config = AdsorptionConfig(
        debug_write_sites=debug_write_sites,
        num_placements=2,
        num_conformers=1,
    )
    pre = (
        _get_unique_sites_for_specs(slab, config, material_type="slab")
        if presupply_context
        else None
    )
    ctx, failure, _ = _prepare_molecule_screening(
        ScreeningPrepareRequest(
            smiles="O",
            molecule_name="water",
            slab=Substrate(slab, material_type="slab"),
            calculator=None,
            reference_energies=DummyReferenceEnergies(
                molecule_energies={"water": -10.0},
                conformer_packs={"water": ([water], [0.0])},
            ),
            ts_model=None,
            config=config,
            skip_workload_autotune=True,
            surface_type=surface_type,
            site_context=pre,
            debug_sites_step=debug_sites_step,
        )
    )
    assert failure is None
    assert ctx is not None
    xyz_dir = tmp_path / f"results_{surface_type}" / "xyz_structures"
    for name in expected_present:
        assert (xyz_dir / name).exists()
    for name in expected_absent:
        assert not (xyz_dir / name).exists()
    if check_overlay_contents:
        assert ctx.site_context is not None
        n_sub = len(ctx.slab_for_sites)
        plugin_verts = ctx.site_context.plugin_vertices
        clustered = ctx.site_context.clustered_sites or []
        assert plugin_verts is not None
        plugin_atoms = read(str(xyz_dir / expected_present[0]))
        final_atoms = read(str(xyz_dir / expected_present[1]))
        assert len(plugin_atoms) == n_sub + len(plugin_verts)
        assert len(final_atoms) == n_sub + len(clustered)
        assert np.all(plugin_atoms.get_atomic_numbers()[n_sub:] == 0)
        assert np.all(final_atoms.get_atomic_numbers()[n_sub:] == 0)


def test_attach_ligand_sites_content_key_caches_empty_extra():
    """_LIGAND_CONTEXT_CACHE keys by content digest (not id) and caches empty extra."""
    from metalsurfer.placement.site_context import (
        _LIGAND_CONTEXT_CACHE,
        SiteContext,
        attach_ligand_sites,
    )

    slab = make_slab(nx=2, ny=2)
    full = slab.copy()
    # Buried atom inside bulk yields empty exposed ligand_local_sites.
    full.extend(Atoms("H", positions=[[0.0, 0.0, 0.0]]))
    cfg = AdsorptionConfig()
    ctx1 = resolve_site_context_for_sampling(
        slab, cfg, material_type="slab", symmetry_broken=True
    )
    ctx2 = SiteContext(
        sites=list(ctx1.sites),
        use_sites=ctx1.use_sites,
        source=ctx1.source,
        clustered_sites=list(ctx1.clustered_sites or []),
        plugin_vertices=ctx1.plugin_vertices,
        symmetry_broken=ctx1.symmetry_broken,
    )
    _LIGAND_CONTEXT_CACHE.clear()
    out1 = attach_ligand_sites(ctx1, slab, full, material_type="slab")
    assert len(_LIGAND_CONTEXT_CACHE) == 1
    out2 = attach_ligand_sites(ctx2, slab, full, material_type="slab")
    assert len(_LIGAND_CONTEXT_CACHE) == 1
    assert out1.sites == out2.sites
    assert out1.sites is not out2.sites
    assert out1.ligand_geometry_key == out2.ligand_geometry_key
    assert out1.ligand_geometry_key is not None


def test_site_context_is_frozen_and_cache_isolated():
    """SiteContext is frozen, returns cloned lists, and keys ligands by material/n_sub."""
    from dataclasses import FrozenInstanceError

    from metalsurfer.placement.site_context import attach_ligand_sites

    slab = make_slab(nx=2, ny=2)
    cfg = AdsorptionConfig()
    ctx = resolve_site_context_for_sampling(
        slab, cfg, material_type="slab", symmetry_broken=True
    )
    with pytest.raises(FrozenInstanceError, match="cannot assign"):
        ctx.source = "mutated"  # type: ignore[misc]
    n_orig = len(ctx.sites)
    ctx.sites.clear()
    fresh = resolve_site_context_for_sampling(
        slab, cfg, material_type="slab", symmetry_broken=True
    )
    assert len(fresh.sites) == n_orig

    top_z = float(slab.positions[:, 2].max())
    full = slab.copy() + Atoms("O", positions=[[1.0, 1.0, top_z + 2.0]])
    attached_slab = attach_ligand_sites(fresh, slab, full, material_type="slab")
    attached_np = attach_ligand_sites(fresh, slab, full, material_type="nanoparticle")
    assert attached_slab.ligand_geometry_key != attached_np.ligand_geometry_key

    # Mutating ctx.sites in place must produce a new _base_context_digest.
    from metalsurfer.placement.site_context import _base_context_digest

    d_before = _base_context_digest(fresh)
    fresh.sites.pop()
    assert _base_context_digest(fresh) != d_before


def test_auto_void_relax_preserves_symmetry_from_no_sites_context():
    """Pre-resolved no_sites / ligand_local contexts trigger auto-void relax and preserve symmetry."""
    from metalsurfer.placement.site_context import (
        SiteContext,
        _adsorbate_auto_void_clearance_bounds,
        _base_context_digest,
        _resolve_site_context_for_conformers,
    )
    from metalsurfer.placement.site_types import Site

    cage = Atoms(
        "C8",
        positions=[
            [x, y, z] for x in (0.0, 2.5) for y in (0.0, 2.5) for z in (0.0, 2.5)
        ],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    # Respects config.site_probe_radius instead of hardcoding DEFAULT_SITE_PROBE_RADIUS.
    b_custom = _adsorbate_auto_void_clearance_bounds(
        [h2], min_contact_ratio=0.8, probe_radius=1.8
    )
    assert b_custom[0] == pytest.approx(1.8)
    cfg_large = AdsorptionConfig(site_probe_radius=2.0, site_void_min_clearance=None)
    ctx_large, bounds_large = _resolve_site_context_for_conformers(
        cage, [h2], cfg_large, None, material_type="porous"
    )
    assert bounds_large is not None and bounds_large[0] == pytest.approx(2.0)
    assert ctx_large.source == "no_sites"

    # Default probe_radius=1.0 relaxes void_min_clearance from 1.5 -> 1.0 for H2 in 1.405 Å cage.
    cfg = AdsorptionConfig(site_probe_radius=1.0, site_void_min_clearance=None)
    empty_ctx = SiteContext(sites=[], use_sites=False, source="no_sites")
    ctx_fresh, _ = _resolve_site_context_for_conformers(
        cage, [h2], cfg, None, material_type="porous"
    )
    ctx_from_empty, _ = _resolve_site_context_for_conformers(
        cage, [h2], cfg, empty_ctx, material_type="porous"
    )
    assert ctx_from_empty.source == ctx_fresh.source == "symmetry_aware"
    assert len(ctx_from_empty.sites) == len(ctx_fresh.sites)
    assert any(s.kind == "void" for s in ctx_from_empty.sites)

    # Pre-resolved source='ligand_local' (no voids) also triggers auto-void relaxation.
    lig_only_site = Site(
        xyz=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(8,),
        material_type="porous",
        site_source="ligand_atop",
        env_fingerprint=(("O",), (0,), 0),
    )
    lig_ctx = SiteContext(sites=[lig_only_site], use_sites=True, source="ligand_local")
    ctx_from_lig, _ = _resolve_site_context_for_conformers(
        cage, [h2], cfg, lig_ctx, material_type="porous"
    )
    assert ctx_from_lig.source == "symmetry_aware"
    assert any(s.kind == "void" for s in ctx_from_lig.sites)

    # Pre-resolved source='no_sites' with symmetry_broken=True must preserve broken symmetry.
    broken_empty_ctx = SiteContext(
        sites=[], use_sites=False, source="no_sites", symmetry_broken=True
    )
    ctx_from_broken, _ = _resolve_site_context_for_conformers(
        cage, [h2], cfg, broken_empty_ctx, material_type="porous"
    )
    assert ctx_from_broken.symmetry_broken is True
    assert ctx_from_broken.source != "symmetry_aware"
    assert ctx_from_broken.clustered_sites is not None
    assert len(ctx_from_broken.sites) == len(ctx_from_broken.clustered_sites)
    assert len(ctx_from_broken.sites) > len(ctx_fresh.sites)

    # _base_context_digest distinguishes different symmetry_multiplicity on otherwise equal sites.
    s_a = Site(
        xyz=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        material_type="slab",
        site_source="rolling_probe",
        env_fingerprint=(("Cu",), (0,), 1),
        symmetry_multiplicity=2,
    )
    s_b = Site(
        xyz=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        material_type="slab",
        site_source="rolling_probe",
        env_fingerprint=(("Cu",), (0,), 1),
        symmetry_multiplicity=4,
    )
    assert _base_context_digest(
        SiteContext(sites=[s_a], use_sites=True, source="symmetry_aware")
    ) != _base_context_digest(
        SiteContext(sites=[s_b], use_sites=True, source="symmetry_aware")
    )


def test_pack_site_config_bytes_top_layer_tolerance_flag_and_digest_framing():
    """include_top_layer_tolerance is independent of append_min_adsorbate_separation; digest_site_list frames slab_indices."""
    from metalsurfer.placement._cache_key import (
        digest_site_list,
        pack_site_config_bytes,
    )

    cfg_a = AdsorptionConfig(site_generator="auto", top_layer_tolerance=0.5)
    cfg_b = AdsorptionConfig(site_generator="auto", top_layer_tolerance=0.9)
    # Without include_top_layer_tolerance, append_min_adsorbate_separation alone does NOT include top_layer_tolerance.
    assert pack_site_config_bytes(
        cfg_a, "slab", append_min_adsorbate_separation=True
    ) == pack_site_config_bytes(cfg_b, "slab", append_min_adsorbate_separation=True)
    # Explicit include_top_layer_tolerance=True distinguishes them.
    assert pack_site_config_bytes(
        cfg_a,
        "slab",
        append_min_adsorbate_separation=True,
        include_top_layer_tolerance=True,
    ) != pack_site_config_bytes(
        cfg_b,
        "slab",
        append_min_adsorbate_separation=True,
        include_top_layer_tolerance=True,
    )

    s1 = _make_site(
        [0.0, 0.0, 1.0],
        "bridge",
        "test",
        slab_indices=(1, 2),
        env_fingerprint=(("Cu", "Cu"), (0,), 1),
    )
    s2 = _make_site(
        [0.0, 0.0, 1.0],
        "atop",
        "test",
        slab_indices=(1,),
        env_fingerprint=(("Cu",), (0,), 1),
    )
    assert digest_site_list([s1], full_metadata=False, decimals=6) != digest_site_list(
        [s2], full_metadata=False, decimals=6
    )
    assert digest_site_list(None) != digest_site_list([])
