"""Dissociative (fragment) placement pathways."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial import KDTree

from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import _min_covalent_ratio_from_arrays, _pbc_for_cell
from metalsurfer.ml.features import FEATURE_NAMES, extract_descriptor_features
from metalsurfer.placement import (
    check_initial_placement_distance,
    enumerate_placement_specs,
    generate_placement_from_spec_with_reason,
    get_unified_sites,
)
from metalsurfer.placement._constants import (
    _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM,
    _DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM,
)
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.placement.dissociative import (
    _available_dissociative_pair_indices,
    _dissociative_pair_cache_key,
    _DissociativeSitePair,
    _generate_dissociative_placement_from_spec,
    _get_dissociative_site_pairs,
    _resolve_dissociative_site_entries,
)
from metalsurfer.placement.site_context import SiteContext, site_context_for_sampling

from ..conftest import (
    make_h2,
    make_nanoparticle,
    make_porous_framework,
    make_slab,
    make_water,
)
from ._helpers import _make_site, assert_evenly_spaced_heights, dissoc_placement_spec


def test_dissociative_heights_are_evenly_spaced_contact_to_vdw():
    """Fragments use the contact-to-vdW wall interval, not a hollow offset."""
    slab = make_slab()
    h2 = make_h2()
    config = AdsorptionConfig(skip_topology_check=True)
    offsets = []
    for zf in (0.5, 0.7, 0.9):
        result, reason = generate_placement_from_spec_with_reason(
            dissoc_placement_spec(z_fraction=zf),
            [h2],
            slab,
            config,
            smiles="[H][H]",
            material_type="slab",
        )
        assert result is not None, f"dissociative H2 failed at z={zf}: {reason}"
        offsets.append(float(result[1].z_offset))

    assert_evenly_spaced_heights(offsets)


def test_dissociative_site_pair_identity_eq_and_hash():
    """_DissociativeSitePair uses identity eq/hash so array fields never crash == or sets."""
    a = _DissociativeSitePair(
        xyz1=np.array([0.0, 0.0, 1.0]),
        normal1=np.array([0.0, 0.0, 1.0]),
        xyz2=np.array([2.0, 0.0, 1.0]),
        normal2=np.array([0.0, 0.0, 1.0]),
    )
    b = _DissociativeSitePair(
        xyz1=np.array([0.0, 0.0, 1.0]),
        normal1=np.array([0.0, 0.0, 1.0]),
        xyz2=np.array([2.0, 0.0, 1.0]),
        normal2=np.array([0.0, 0.0, 1.0]),
    )
    assert a == a
    assert a != b
    assert isinstance(hash(a), int)
    assert a not in [b]
    assert a in {a}
    assert len({a, b}) == 2


def test_hollow_site_pairs_found_for_slab():
    """_get_dissociative_site_pairs must find adjacent hollow pairs within adaptive bounds."""
    from ase.geometry import find_mic

    slab = make_slab()
    config = AdsorptionConfig()
    pairs = _get_dissociative_site_pairs(slab, config, material_type="slab")
    assert len(pairs) >= 8, (
        f"4×4 FCC-like slab should yield many hollow-site pairs, got {len(pairs)}"
    )
    cell = np.asarray(slab.get_cell(), dtype=float)
    # Dissociative pairs are gated on in-plane MIC distance within the adaptive
    # min/max (hollow NN × scale, clipped to floors/caps). Topology-owned hollow
    # catalogs include close fcc/hcp neighbours (~0.9 Å) that fall below the
    # min-fragment floor; surviving pairs share the next lattice mode.
    seps: list[float] = []
    for p in pairs:
        assert len(p.xyz1) == 3
        assert len(p.xyz2) == 3
        _, dists = find_mic(
            (np.asarray(p.xyz1) - np.asarray(p.xyz2)).reshape(1, 3), cell
        )
        seps.append(float(dists[0]))
    assert seps
    assert max(seps) - min(seps) < 1e-6
    assert (
        _DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM
        <= seps[0]
        <= _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM
    )


def test_porous_dissociative_places_fragment2_on_mic_image():
    """Full-3D PBC pairs place xyz2 on the MIC image, not primary site_j."""
    framework = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=True,
    )
    config = AdsorptionConfig(skip_topology_check=True)

    sites = [
        _make_site(
            xyz,
            normal=(1.0, 0.0, 0.0),
            site_type="hollow",
            slab_indices=(0,),
            material_type="porous",
            source="test",
            env_fingerprint=(("C",), (0,), 0),
        )
        for xyz in ([0.5, 5.0, 5.0], [8.5, 5.0, 5.0])
    ]
    pairs = _get_dissociative_site_pairs(
        framework,
        config,
        site_context=SiteContext(
            sites=sites, use_sites=True, source="test", clustered_sites=sites
        ),
        material_type="porous",
    )
    assert pairs
    pair = pairs[0]
    sep = float(np.linalg.norm(np.asarray(pair.xyz2) - np.asarray(pair.xyz1)))
    assert sep == pytest.approx(2.0, abs=1e-6)
    assert float(np.linalg.norm(np.asarray(pair.xyz2) - sites[1].xyz)) > 5.0


def test_dissociative_pairs_ignore_calculator_ttt_on_slabs():
    """Slab pairs and occupancy follow material PBC, not calculator [T, T, T]."""

    slab = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=[True, True, True],
    )
    config = AdsorptionConfig(
        min_adsorbate_separation=1.0,
        skip_topology_check=True,
    )

    # C sits under A. With z-periodic MIC the gap wraps to ~2.4 Å and would
    # be paired; xy-only MIC keeps the in-plane gap at 0 and rejects it.
    stacked = [
        _make_site(
            xyz,
            site_type="hollow",
            slab_indices=(0,),
            source="test",
            env_fingerprint=(("H",), (0,), 1),
        )
        for xyz in ([2.0, 2.0, 8.0], [4.0, 2.0, 8.0], [2.0, 2.0, 0.4])
    ]
    pairs = _get_dissociative_site_pairs(
        slab,
        config,
        site_context=SiteContext(
            sites=stacked, use_sites=True, source="test", clustered_sites=stacked
        ),
        material_type="slab",
    )
    in_plane = [
        float(np.hypot(*(np.asarray(p.xyz1)[:2] - np.asarray(p.xyz2)[:2])))
        for p in pairs
    ]
    assert in_plane
    assert min(in_plane) > 1.5
    assert any(abs(d - 2.0) < 0.05 for d in in_plane)

    # Adsorbate near the cell floor is the vacuum image of a high atom.
    # z-periodic MIC pulls it onto the site; slab PBC leaves it behind the plane.
    top_pairs = _get_dissociative_site_pairs(
        slab,
        config,
        site_context=SiteContext(
            sites=stacked[:2],
            use_sites=True,
            source="test",
            clustered_sites=stacked[:2],
        ),
        material_type="slab",
    )
    kept_idx = _available_dissociative_pair_indices(
        top_pairs,
        np.array([[2.0, 2.0, 0.4]]),
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=[True, True, False],
        min_separation=float(config.min_adsorbate_separation),
    )
    assert kept_idx


def test_periodic_site_pair_candidates_match_find_mic_on_wrap_cell():
    """Small PBC cells retain MIC-adjacent pairs missed by Cartesian KDTree with exact MIC distances."""
    from ase.geometry import find_mic

    from metalsurfer.placement import geometry as geom

    sites = np.array(
        [
            [0.5, 0.5, 5.0],
            [3.5, 0.5, 5.0],
            [0.5, 3.5, 5.0],
            [3.5, 3.5, 5.0],
        ],
        dtype=float,
    )
    cell = np.diag([4.0, 4.0, 20.0])
    pbc = [True, True, False]
    max_sep = 1.5

    cart = {(min(i, j), max(i, j)) for i, j in KDTree(sites).query_pairs(r=max_sep)}
    pairs = geom._pbc_pair_dists_for_points(sites, max_sep, cell, pbc)
    assert pairs, "wrap-around cell must yield MIC-adjacent pairs"
    assert (0, 1) in pairs and (0, 1) not in cart

    for (i, j), d in pairs.items():
        _, dm = find_mic((sites[i] - sites[j]).reshape(1, 3), cell, pbc=pbc)
        assert abs(float(dm[0]) - d) < 1e-9, (
            f"pair ({i},{j}) distance {d:.12f} != find_mic {float(dm[0]):.12f}"
        )
        assert d <= max_sep + 1e-12

    # No MIC-adjacent pair may be dropped.
    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            _, dm = find_mic((sites[i] - sites[j]).reshape(1, 3), cell, pbc=pbc)
            if float(dm[0]) <= max_sep:
                assert (i, j) in pairs


def test_mean_nn_separation_mic_matches_find_mic_reference():
    """Offsets + KDTree must reproduce find_mic, including the self-image trap."""
    from ase.build import fcc111
    from ase.geometry import find_mic

    from metalsurfer.placement.dissociative import _mean_nn_separation_mic

    def reference(points, cell, pbc):
        nn = []
        for i in range(len(points)):
            _, dists = find_mic(points - points[i], cell, pbc=pbc)
            dists = np.asarray(dists, dtype=float)
            dists[i] = np.inf
            nn.append(float(np.min(dists)))
        return float(np.mean(nn))

    pbc = [True, True, False]

    # Hexagonal fcc111 cell.
    slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    slab.set_pbc(pbc)
    hex_points = slab.get_positions()
    hex_cell = np.asarray(slab.get_cell(), dtype=float)
    assert (
        abs(
            _mean_nn_separation_mic(hex_points, hex_cell, pbc)
            - reference(hex_points, hex_cell, pbc)
        )
        < 1e-9
    )

    # Elongated orthorhombic cell: a naive k=2 query returns each site's own
    # image at |a| = 3 A, which is shorter than the true 10 A neighbour.
    elong_cell = np.diag([3.0, 20.0, 30.0])
    elong_points = np.array([[0.0, 0.0, 5.0], [0.0, 10.0, 5.0]], dtype=float)
    got = _mean_nn_separation_mic(elong_points, elong_cell, pbc)
    assert abs(got - reference(elong_points, elong_cell, pbc)) < 1e-9
    assert abs(got - 10.0) < 1e-9, f"self-image leaked into the mean NN: {got}"


def test_dissociative_placement_supported_for_nanoparticle():
    nanoparticle = make_nanoparticle()
    config = AdsorptionConfig(
        skip_topology_check=True,
        enable_dissociative_placement=True,
        num_placements=1,
    )
    pairs = _get_dissociative_site_pairs(
        nanoparticle, config, material_type="nanoparticle"
    )
    assert pairs, "Au₁₃ fixture must expose dissociative site pairs"
    # Pair catalog must come from wall hollow/bridge sites only (not atop/void).
    all_sites = get_unified_sites(nanoparticle, material_type="nanoparticle")
    assert {"atop", "hollow"} <= {s.site_type for s in all_sites}
    filtered = _resolve_dissociative_site_entries(
        nanoparticle,
        config,
        material_type="nanoparticle",
    )
    assert filtered
    assert all(
        s.site_type in ("hollow", "bridge") and s.kind == "wall" for s in filtered
    )
    hollow_xyz = {tuple(np.round(s.xyz, 6)) for s in filtered}
    for catalog in (pairs,):
        assert catalog
        for pair in catalog:
            assert tuple(np.round(pair.xyz1, 6)) in hollow_xyz
            assert tuple(np.round(pair.xyz2, 6)) in hollow_xyz
    h2 = make_h2()
    spec = dissoc_placement_spec()

    result, reason = generate_placement_from_spec_with_reason(
        spec,
        [h2],
        nanoparticle,
        config,
        material_type="nanoparticle",
    )
    assert result is not None, reason
    placed, descriptor = result
    assert descriptor.orientation_type == "dissociative"
    assert descriptor.site_source is not None
    assert "dissociative" in str(descriptor.site_source)
    assert descriptor.surface_ref_z_abs is not None
    hh = float(
        np.linalg.norm(
            placed.get_positions()[1] - placed.get_positions()[0],
        )
    )
    placed_pairs = _get_dissociative_site_pairs(
        nanoparticle,
        config,
        site_context=site_context_for_sampling(
            nanoparticle, config, None, material_type="nanoparticle"
        ),
        material_type="nanoparticle",
    )
    pair = placed_pairs[int(descriptor.site_index)]
    assert descriptor.site_type == pair.site_type1
    assert descriptor.site_type in ("hollow", "bridge")
    pair_sep = float(np.linalg.norm(np.asarray(pair.xyz1) - np.asarray(pair.xyz2)))
    assert hh == pytest.approx(pair_sep, abs=1e-9), (
        f"H–H separation {hh:.3f} should track pair spacing {pair_sep:.3f}"
    )
    assert hh > 1.0, "Dissociative placement should separate H atoms"
    ok, min_d, dist_reason = check_initial_placement_distance(
        placed, nanoparticle, material_type="nanoparticle"
    )
    assert ok, (min_d, dist_reason)
    # z_offset is the gap above the support plane along the shared normal.
    # A hollow that already clears laterally can have a gap well below the
    # 3D pair distance.
    assert descriptor.z_offset >= 0.0


def test_dissociative_wrap_pair_cartesian_separation_matches_mic():
    """Boundary-crossing pairs must place fragments at MIC images, not in-cell coords."""
    from ase.build import fcc111
    from ase.geometry import find_mic

    slab = fcc111("Pt", (3, 3, 3), vacuum=10.0)
    slab.set_pbc([True, True, False])
    config = AdsorptionConfig(skip_topology_check=True)
    # Public generate indexes the sampling catalog, not the adatom-hollow shortcut.
    ctx = site_context_for_sampling(slab, config, None, material_type="slab")
    pairs = _get_dissociative_site_pairs(
        slab, config, site_context=ctx, material_type="slab"
    )
    assert pairs, "Pt 3x3 must expose dissociative hollow pairs"

    cell = np.asarray(slab.get_cell(), dtype=float)
    wrap_pairs = []
    for idx, pair in enumerate(pairs):
        xyz1 = np.asarray(pair.xyz1, dtype=float)
        xyz2 = np.asarray(pair.xyz2, dtype=float)
        cart = float(np.linalg.norm(xyz2 - xyz1))
        _, mic_d = find_mic((xyz2 - xyz1).reshape(1, 3), cell, pbc=[True, True, False])
        mic = float(mic_d[0])
        # Stored coords should already realize MIC in Cartesian space.
        assert cart == pytest.approx(mic, abs=1e-9), (
            f"pair {idx}: stored Cartesian sep {cart:.3f} != MIC {mic:.3f}"
        )
        a_len = float(np.linalg.norm(cell[0]))
        if mic < 0.6 * a_len:
            wrap_pairs.append((idx, pair, mic))

    assert wrap_pairs, "expected at least one MIC wrap pair on Pt 3x3"

    h2 = make_h2()
    for idx, pair, mic_sep in wrap_pairs[:3]:
        spec = dissoc_placement_spec(site_index=idx)
        result, reason = generate_placement_from_spec_with_reason(
            spec, [h2], slab, config, material_type="slab"
        )
        assert result is not None, reason
        placed, descriptor = result
        pos = placed.get_positions()
        cart_hh = float(np.linalg.norm(pos[1] - pos[0]))
        assert cart_hh == pytest.approx(mic_sep, abs=1e-9), (
            f"placed H–H Cartesian {cart_hh:.3f} should match MIC pair {mic_sep:.3f}, "
            "not the wrapped in-cell gap"
        )
        # Centroid must sit at the midpoint of the unfolded sites laterally
        # (realized exactly); only the height carries a deliberate offset.
        mid = 0.5 * (np.asarray(pair.xyz1) + np.asarray(pair.xyz2))
        centroid = np.array(
            [descriptor.x_abs, descriptor.y_abs, descriptor.z_abs], dtype=float
        )
        assert float(np.linalg.norm(centroid[:2] - mid[:2])) < 1e-9


def test_dissociative_placement_on_slab_separates_and_clears_surface():
    """Dissociative H2 on a slab must land on a hollow pair with physical clearance."""
    from ase.geometry import find_mic

    slab = make_slab()
    config = AdsorptionConfig(skip_topology_check=True)
    ctx = site_context_for_sampling(slab, config, None, material_type="slab")
    pairs = _get_dissociative_site_pairs(
        slab, config, site_context=ctx, material_type="slab"
    )
    assert pairs, "fixture slab must expose hollow pairs for dissociative placement"
    h2 = make_h2()
    spec = dissoc_placement_spec()
    result, reason = generate_placement_from_spec_with_reason(
        spec, [h2], slab, config, material_type="slab"
    )
    assert result is not None, reason
    placed, descriptor = result
    assert descriptor.orientation_type == "dissociative"
    assert descriptor.site_type == "hollow"

    pos = placed.get_positions()
    cell = np.asarray(slab.get_cell(), dtype=float)
    _, hh_dists = find_mic((pos[1] - pos[0]).reshape(1, 3), cell)
    hh = float(hh_dists[0])
    pair = pairs[int(descriptor.site_index)]
    _, pair_dists = find_mic(
        (np.asarray(pair.xyz1) - np.asarray(pair.xyz2)).reshape(1, 3), cell
    )
    pair_sep = float(pair_dists[0])
    assert hh == pytest.approx(pair_sep, abs=1e-9), (
        f"H–H separation {hh:.3f} should track hollow-pair spacing {pair_sep:.3f}"
    )
    assert hh > 1.0

    ok, min_d, dist_reason = check_initial_placement_distance(
        placed, slab, material_type="slab"
    )
    assert ok, (min_d, dist_reason)
    # Each H must sit above a distinct hollow: same in-plane column as the site,
    # at surface_ref + z_offset (Voronoi vertices may sit above the metal).
    from metalsurfer._geom_pbc import slab_normal

    site_a = np.asarray(pair.xyz1, dtype=float)
    site_b = np.asarray(pair.xyz2, dtype=float)
    n_hat = slab_normal(cell)
    n_hat = n_hat / float(np.linalg.norm(n_hat))
    surface_ref = float(descriptor.surface_ref_z_abs)
    z_off = float(descriptor.z_offset)

    def _above_hollow(p: np.ndarray, site: np.ndarray) -> bool:
        d = p - site
        lateral = float(np.linalg.norm(d - np.dot(d, n_hat) * n_hat))
        if lateral > 0.08:
            return False
        height = float(np.dot(p, n_hat))
        return abs(height - (surface_ref + z_off)) < 1e-3

    assigned_distinct = (
        _above_hollow(pos[0], site_a) and _above_hollow(pos[1], site_b)
    ) or (_above_hollow(pos[0], site_b) and _above_hollow(pos[1], site_a))
    assert assigned_distinct, (
        "each H must map to a distinct hollow column at surface_ref + z_offset"
    )
    from metalsurfer.placement.site_coords import top_layer_mask_by_normal

    slab_pos = np.asarray(slab.get_positions(), dtype=float)
    top_pos = slab_pos[top_layer_mask_by_normal(slab_pos, cell, 0.5)]
    min_r_lat = min(
        float(np.min(find_mic(top_pos - site_pt, cell)[1]))
        for site_pt in (site_a, site_b)
    )
    assert 1.5 - 1e-6 <= float(min_d) <= 2.25, (
        f"dissociative H–surface distance should be chemisorption-like, got {min_d:.3f}"
    )
    assert float(min_d) == pytest.approx(float(np.hypot(min_r_lat, z_off)), abs=1e-5)


def test_dissociative_site_context_does_not_reenumerate(monkeypatch):
    """A provided site_context must not silently widen via get_unified_sites."""
    slab = make_slab()
    config = AdsorptionConfig(enable_dissociative_placement=True)
    ctx = SiteContext(sites=[], use_sites=True, source="test")

    def _boom(*_a, **_k):
        raise AssertionError("must not re-enumerate when site_context is provided")

    monkeypatch.setattr(
        "metalsurfer.placement.dissociative._get_clustered_sites", _boom
    )
    assert (
        _resolve_dissociative_site_entries(
            slab, config, site_context=ctx, material_type="slab"
        )
        == []
    )

    # Without site_context, slab dissociative site catalog matches site_context.clustered_sites.
    monkeypatch.undo()

    auto_ctx = site_context_for_sampling(slab, config, material_type="slab")
    with_ctx = _resolve_dissociative_site_entries(
        slab, config, site_context=auto_ctx, material_type="slab"
    )
    without_ctx = _resolve_dissociative_site_entries(
        slab, config, site_context=None, material_type="slab"
    )
    assert len(with_ctx) == len(without_ctx)
    assert {s.site_type for s in with_ctx} == {s.site_type for s in without_ctx}


def test_porous_wall_hollows_pair_when_dissociative_enabled():
    """With the flag on, wall hollows on a porous cell form pairs; pores do not."""
    from metalsurfer.placement.dissociative import _filter_hollow_pore_sites

    porous = make_porous_framework()
    config = AdsorptionConfig(
        enable_dissociative_placement=True,
        skip_topology_check=True,
    )
    wall_a = _make_site(
        [2.0, 2.0, 5.0],
        site_type="hollow",
        source="test",
        slab_indices=(0, 1, 2),
        material_type="porous",
        env_fingerprint=((), (), 0),
        nn_distance=2.5,
    )
    wall_b = _make_site(
        [4.0, 2.0, 5.0],
        site_type="hollow",
        source="test",
        slab_indices=(3, 4, 5),
        material_type="porous",
        env_fingerprint=((), (), 0),
        nn_distance=2.5,
    )
    pore_a = _make_site(
        [6.0, 6.0, 6.0],
        site_type="pore",
        source="test",
        kind="void",
        slab_indices=(),
        material_type="porous",
        env_fingerprint=((), (), 0),
        nn_distance=4.0,
    )
    pore_b = _make_site(
        [8.0, 6.0, 6.0],
        site_type="pore",
        source="test",
        kind="void",
        slab_indices=(),
        material_type="porous",
        env_fingerprint=((), (), 0),
        nn_distance=4.0,
    )
    filtered = _filter_hollow_pore_sites([wall_a, wall_b, pore_a, pore_b])
    assert filtered == [wall_a, wall_b]

    ctx = SiteContext(
        sites=[wall_a, wall_b, pore_a, pore_b],
        use_sites=True,
        source="test",
        clustered_sites=[wall_a, wall_b, pore_a, pore_b],
    )
    pairs = _get_dissociative_site_pairs(
        porous, config, site_context=ctx, material_type="porous"
    )
    assert len(pairs) >= 1

    pore_only = SiteContext(
        sites=[pore_a, pore_b],
        use_sites=True,
        source="test",
        clustered_sites=[pore_a, pore_b],
    )
    assert (
        _get_dissociative_site_pairs(
            porous, config, site_context=pore_only, material_type="porous"
        )
        == []
    )


def test_dissociative_fragment_positions_round_trip():
    """fragment_positions must match the placed dissociative geometry."""
    slab = make_slab()
    config = AdsorptionConfig(enable_dissociative_placement=True)
    h2 = make_h2()
    spec = dissoc_placement_spec()
    result, reason = generate_placement_from_spec_with_reason(
        spec, [h2], slab, config, material_type="slab"
    )
    assert result is not None, reason
    placed, descriptor = result
    assert descriptor.fragment_positions is not None
    assert "fragment_positions" not in descriptor.to_row()
    assert "initial_fragment_positions" not in descriptor.to_row()
    rich_row = descriptor.to_row(include_provenance=True)
    assert rich_row.get("initial_fragment_positions") is not None
    assert np.allclose(
        np.asarray(descriptor.fragment_positions, dtype=float),
        placed.get_positions(),
        atol=1e-8,
    )


def test_enable_dissociative_placement_without_topology_skip():
    """Placement dissociative gate uses enable_dissociative_placement alone."""
    slab = make_slab()
    h2 = make_h2()
    config = AdsorptionConfig(
        enable_dissociative_placement=True,
        skip_topology_check=False,
        num_placements=4,
        seed=0,
    )
    specs = enumerate_placement_specs(
        [h2], slab, config, "HH", n_desired=4, material_type="slab"
    )
    assert specs
    assert all(s.orientation_type == "dissociative" for s in specs)


def test_dissociative_com_features_and_record_replay():
    """Dissociative COM+quat features stay diverse; fragments survive record round-trip.

    Symmetry-equivalent hollow pairs share COM at a fixed height above the
    top layer for a given z_fraction; distinct COMs and orientations still
    produce diverse FEATURE_NAMES rows (including x/y).
    """
    slab = make_slab()
    h2 = make_h2()
    config = AdsorptionConfig(
        enable_dissociative_placement=True,
        num_placements=32,
        seed=0,
    )
    specs = enumerate_placement_specs(
        [h2], slab, config, "HH", n_desired=32, material_type="slab"
    )
    feature_rows: list[tuple[float, ...]] = []
    row_sites: list[int] = []
    by_pair: dict[int, list[tuple[float, tuple[float, ...]]]] = {}
    for spec in specs:
        result, _reason = generate_placement_from_spec_with_reason(
            spec, [h2], slab, config, material_type="slab"
        )
        if result is None:
            continue
        placed, descriptor = result
        assert descriptor.fragment_positions is not None
        feats = extract_descriptor_features(descriptor)
        assert list(feats.keys()) == FEATURE_NAMES
        assert "x" in feats and "y" in feats
        assert "fragment_positions" not in feats
        row = tuple(round(feats[name], 10) for name in FEATURE_NAMES)
        feature_rows.append(row)
        row_sites.append(int(spec.site_index))
        by_pair.setdefault(int(spec.site_index), []).append(
            (float(spec.z_fraction), row)
        )
        assert descriptor.fragment_positions is not None
        assert np.allclose(
            np.asarray(descriptor.fragment_positions, dtype=float),
            placed.get_positions(),
            atol=1e-8,
        )

    assert len(feature_rows) >= 8
    # Absolute COM features distinguish lateral sites as well as height/orientation.
    assert len(set(feature_rows)) >= 2
    # Distinct z_fraction on the same hollow pair must change COM height features.
    pair_spec = specs[0]
    z_feats: list[tuple[float, ...]] = []
    for zf in (0.15, 0.85):
        res_z, reason_z = generate_placement_from_spec_with_reason(
            replace(pair_spec, z_fraction=zf),
            [h2],
            slab,
            config,
            material_type="slab",
        )
        assert res_z is not None, reason_z
        _, desc_z = res_z
        feats_z = extract_descriptor_features(desc_z)
        z_feats.append(tuple(round(feats_z[name], 10) for name in FEATURE_NAMES))
    assert z_feats[0] != z_feats[1]


def test_dissociative_pair_cache_key_includes_site_params():
    slab = make_slab()
    base = AdsorptionConfig()
    alt = AdsorptionConfig(
        site_probe_radius=base.site_probe_radius + 0.5,
    )
    assert _dissociative_pair_cache_key(
        slab, base, material_type="slab"
    ) != _dissociative_pair_cache_key(
        slab,
        alt,
        material_type="slab",
    )


def test_dissociative_pair_cache_ignores_site_context_calls():
    """site_context catalogs must not poison the clean-slab process cache."""
    from metalsurfer.placement.dissociative import _DISSOCIATIVE_PAIR_CACHE

    slab = make_slab()
    config = AdsorptionConfig(skip_topology_check=True)

    lonely = _make_site(
        [1.0, 1.0, 6.0],
        site_type="hollow",
        source="test",
        slab_indices=(0,),
        env_fingerprint=((), (), 0),
    )
    ctx = SiteContext(
        sites=[lonely],
        use_sites=True,
        source="test",
        clustered_sites=[lonely],
    )
    empty = _get_dissociative_site_pairs(
        slab, config, site_context=ctx, material_type="slab"
    )
    assert empty == []

    full = _get_dissociative_site_pairs(slab, config, material_type="slab")
    assert full, "clean-slab path must still discover pairs after a site_context call"
    assert len(_DISSOCIATIVE_PAIR_CACHE) >= 1


def test_dissociative_pair_cache_hits_with_site_context_and_occupancy(monkeypatch):
    """Same site_context + occupancy positions must hit the process cache."""
    from metalsurfer.placement import dissociative as dissoc_mod
    from metalsurfer.placement.dissociative import _DISSOCIATIVE_PAIR_CACHE
    from metalsurfer.placement.site_context import _get_unique_sites_for_specs

    slab = make_slab()
    config = AdsorptionConfig(skip_topology_check=True)
    core = _get_unique_sites_for_specs(slab, config, material_type="slab")
    ctx = SiteContext(
        sites=core.sites,
        use_sites=True,
        source=core.source,
        clustered_sites=core.clustered_sites,
    )

    first = _get_dissociative_site_pairs(
        slab,
        config,
        site_context=ctx,
        material_type="slab",
    )
    n_cached = len(_DISSOCIATIVE_PAIR_CACHE)
    assert n_cached >= 1

    calls = {"n": 0}
    orig = dissoc_mod._build_filtered_site_pairs

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(dissoc_mod, "_build_filtered_site_pairs", _counting)
    second = _get_dissociative_site_pairs(
        slab,
        config,
        site_context=ctx,
        material_type="slab",
    )
    assert calls["n"] == 0
    assert len(second) == len(first)

    # Different adsorbate symbols miss the cache and rebuild pairs.
    _get_dissociative_site_pairs(
        slab,
        config,
        site_context=ctx,
        material_type="slab",
        adsorbate_symbols=["O", "O"],
    )
    assert calls["n"] == 1
    assert len(_DISSOCIATIVE_PAIR_CACHE) > n_cached


def test_dissociative_uses_clustered_not_raw_near_duplicates():
    """Near-duplicate raw hollows must not inflate the dissociative catalog."""
    from metalsurfer.placement.site_context import _get_unique_sites_for_specs

    slab = make_slab(nx=3, ny=3)
    config = AdsorptionConfig(skip_topology_check=True)
    core = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert core.clustered_sites
    hollows = [s for s in core.clustered_sites if s.site_type in ("hollow", "pore")]
    assert len(hollows) >= 2
    base = hollows[0]
    twin = _make_site(
        np.asarray(base.xyz, dtype=float) + np.array([0.02, 0.0, 0.0]),
        site_type=base.site_type,
        source=base.site_source,
        normal=np.asarray(base.normal, dtype=float).copy(),
        slab_indices=base.slab_indices,
        material_type=base.material_type,
        env_fingerprint=base.env_fingerprint,
    )
    inflated_raw = list(core.clustered_sites or []) + [twin]
    n_clustered = len(
        _resolve_dissociative_site_entries(
            slab,
            config,
            site_context=core,
            material_type="slab",
        )
    )
    # SiteContext with clustered_sites uses the clustered list, not inflated sites.
    ctx_with_clustered = SiteContext(
        sites=inflated_raw,
        use_sites=True,
        source=core.source,
        clustered_sites=core.clustered_sites,
    )
    n_from_ctx = len(
        _resolve_dissociative_site_entries(
            slab,
            config,
            site_context=ctx_with_clustered,
            material_type="slab",
        )
    )
    assert n_from_ctx == n_clustered


def test_dissociative_rejects_opposite_face_and_ligand_sites():
    """Opposite-face pairs and ligand sites are excluded; zero-cell NP does not crash."""
    from metalsurfer.placement.dissociative import (
        _filter_hollow_pore_sites,
        _place_dissociative_two_sites_with_reason,
    )

    np_atoms = Atoms(
        "Pt4", positions=[[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0], [2.7, 2.7, 0]]
    )
    s_top = _make_site(
        [1.35, 1.35, 0.0],
        site_type="hollow",
        source="test",
        slab_indices=(0, 1, 2),
        material_type="nanoparticle",
        env_fingerprint=((), (), 0),
    )
    s_bot = _make_site(
        [1.35, 1.35, -1.5],
        site_type="hollow",
        source="test",
        normal=(0.0, 0.0, -1.0),
        slab_indices=(0, 1, 2),
        material_type="nanoparticle",
        env_fingerprint=((), (), 0),
    )
    s_lig = _make_site(
        [2.0, 2.0, 1.0],
        site_type="bridge",
        source="ligand_bridge",
        slab_indices=(0, 4),
        material_type="nanoparticle",
        env_fingerprint=((), (), 0),
    )
    assert _filter_hollow_pore_sites([s_top, s_lig], n_substrate=4) == [s_top]
    ctx = SiteContext(
        sites=[s_top, s_bot],
        use_sites=True,
        source="test",
        clustered_sites=[s_top, s_bot],
    )
    assert (
        _get_dissociative_site_pairs(
            np_atoms, AdsorptionConfig(), site_context=ctx, material_type="nanoparticle"
        )
        == []
    )

    s_top2 = _make_site(
        [3.35, 1.35, 0.0],
        site_type="hollow",
        source="test",
        slab_indices=(1, 2, 3),
        material_type="nanoparticle",
        env_fingerprint=((), (), 0),
    )
    spec = dissoc_placement_spec(conformer_index=2)
    placed, fail_reason = _place_dissociative_two_sites_with_reason(
        make_h2(),
        [s_top, s_top2],
        config=AdsorptionConfig(),
        material_type="nanoparticle",
        spec=spec,
        height_override=2.0,
        slab=np_atoms,
        slab_for_sites=None,
        shared_normal=np.array([0.0, 0.0, 1.0]),
        plane_heights=(0.0, 0.0),
    )
    assert fail_reason is None and placed is not None
    _, desc = placed
    assert desc.site_xy_frac_a is None and desc.site_xy_frac_b is None
    assert desc.conformer_index == 2


def test_dissociative_sparse_np_cap_rejects_opposite_face_pair():
    """Sparse NP with opposite-face hollows 12 Å apart must not pair across the NP."""
    sparse_np = Atoms(
        "Au4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 12.0],
            [2.5, 0.0, 0.0],
            [2.5, 0.0, 12.0],
        ],
        pbc=False,
    )
    h1 = _make_site(
        [1.25, 0.0, 0.0],
        normal=(0.0, 0.0, -1.0),
        slab_indices=(0, 2),
        material_type="nanoparticle",
        source="test",
        env_fingerprint=((), (), 0),
    )
    h2 = _make_site(
        [1.25, 0.0, 12.0],
        normal=(0.0, 0.0, 1.0),
        slab_indices=(1, 3),
        material_type="nanoparticle",
        source="test",
        env_fingerprint=((), (), 0),
    )
    assert (
        _get_dissociative_site_pairs(
            sparse_np,
            AdsorptionConfig(enable_dissociative_placement=True),
            material_type="nanoparticle",
            site_context=SiteContext(
                sites=[h1, h2],
                use_sites=True,
                source="test",
                clustered_sites=[h1, h2],
            ),
        )
        == []
    )


@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        ("non_diatomic", "not_dissociable_diatomic"),
        ("heteronuclear", "not_dissociable_diatomic"),
        ("close_pair", "fragments_too_close"),
        ("empty_sites", "no_hollow_site_pairs"),
        ("oob_index", "invalid_site_index"),
    ],
)
def test_dissociative_failure_reasons(case, expected_reason):
    """Explicit failure reasons cover input validation, empty pairs, OOB index, and close fragments."""
    slab = make_slab(nx=3, ny=3)
    config = AdsorptionConfig(enable_dissociative_placement=True)
    spec = dissoc_placement_spec()
    ads = make_h2()
    site_context = None
    pairs = None

    if case == "non_diatomic":
        ads = make_water()
    elif case == "heteronuclear":
        ads = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]])
    elif case == "close_pair":
        real_pair = _get_dissociative_site_pairs(slab, config, material_type="slab")[0]
        pairs = [
            _DissociativeSitePair(
                xyz1=real_pair.xyz1,
                normal1=real_pair.normal1,
                xyz2=np.asarray(real_pair.xyz1, dtype=float)
                + np.array([0.35, 0.0, 0.0]),
                normal2=real_pair.normal1,
                indices1=real_pair.indices1,
                indices2=real_pair.indices1,
            )
        ]
    elif case == "empty_sites":
        site_context = SiteContext(
            sites=[], use_sites=True, source="test", clustered_sites=[]
        )
    elif case == "oob_index":
        spec = dissoc_placement_spec(site_index=999)

    placed, reason = _generate_dissociative_placement_from_spec(
        ads,
        spec,
        slab,
        config,
        site_context=site_context,
        pairs=pairs,
        material_type="slab",
    )
    assert placed is None
    assert reason == expected_reason


def test_dissociative_covered_slab_excludes_occupied_hollows_and_stays_clash_free():
    """Covered-slab dissociation excludes occupied hollows and places clash-free fragments."""
    from ase.geometry import find_mic

    slab = make_slab(nx=4, ny=4)
    config = AdsorptionConfig(
        enable_dissociative_placement=True,
        min_adsorbate_separation=1.5,
        seed=0,
    )
    bare_pairs = _get_dissociative_site_pairs(
        slab, config, material_type="slab", adsorbate_symbols=["H", "H"]
    )
    assert len(bare_pairs) >= 4

    # Occupy the first hollow with a bound O pre-adsorbate directly above it.
    blocked_xyz = np.asarray(bare_pairs[0].xyz1, dtype=float)
    z_top = float(np.max(slab.get_positions()[:, 2]))
    pre_pos = np.array([[blocked_xyz[0], blocked_xyz[1], z_top + 1.8]], dtype=float)
    pre_ads = Atoms("O", positions=pre_pos)
    covered = slab.copy() + pre_ads
    covered.set_cell(slab.get_cell())
    covered.set_pbc(slab.get_pbc())

    cell = np.asarray(slab.get_cell(), dtype=float)
    open_indices = _available_dissociative_pair_indices(
        bare_pairs,
        pre_pos,
        cell=cell,
        pbc=[True, True, False],
        min_separation=config.min_adsorbate_separation,
    )
    covered_pairs = [bare_pairs[i] for i in open_indices]
    assert covered_pairs
    assert len(covered_pairs) < len(bare_pairs)
    assert 0 not in open_indices
    for pair in covered_pairs:
        for pt in (pair.xyz1, pair.xyz2):
            _, d_mic = find_mic(
                (np.asarray(pt) - pre_pos[0]).reshape(1, 3),
                cell,
                pbc=[True, True, False],
            )
            # In-plane MIC separation from occupied hollow must exceed min_adsorbate_separation.
            delta_xy = find_mic(
                (np.asarray(pt) - pre_pos[0]).reshape(1, 3),
                cell,
                pbc=[True, True, False],
            )[0][0, :2]
            assert (
                float(np.linalg.norm(delta_xy))
                >= config.min_adsorbate_separation - 1e-6
            )
            assert float(d_mic[0]) > 1.0

    placed, reason = generate_placement_from_spec_with_reason(
        dissoc_placement_spec(site_index=open_indices[0]),
        [make_h2()],
        covered,
        config,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert placed is not None, reason
    ads_atoms, _desc = placed
    ok, min_d, dist_reason = check_initial_placement_distance(
        ads_atoms, slab, material_type="slab"
    )
    assert ok, (min_d, dist_reason)
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    assert _min_covalent_ratio_from_arrays(
        np.asarray(ads_atoms.positions, dtype=float),
        tabulated_radii(ads_atoms.get_chemical_symbols(), kind="covalent"),
        np.asarray(pre_ads.positions, dtype=float),
        tabulated_radii(pre_ads.get_chemical_symbols(), kind="covalent"),
        cell=cell_arr,
        pbc=_pbc_for_cell("slab", cell_arr),
    ) > float(config.connectivity_multiplier)


def test_dissociative_stepped_slab_does_not_pair_across_large_step():
    """Two hollows separated vertically by dz=5.0 Å (d_xy=2.0 Å) must not pair under 3D MIC."""
    stepped = Atoms(
        "Ru3",
        positions=[[2.0, 2.0, 3.0], [4.5, 2.0, 3.0], [4.0, 2.0, 8.0]],
        cell=np.diag([10.0, 10.0, 20.0]),
        pbc=[True, True, False],
    )
    config = AdsorptionConfig(enable_dissociative_placement=True)
    h_low_a = _make_site([2.0, 2.0, 3.0], slab_indices=(0,), source="test")
    h_low_b = _make_site([4.5, 2.0, 3.0], slab_indices=(1,), source="test")
    h_high = _make_site([4.0, 2.0, 8.0], slab_indices=(2,), source="test")

    # Only the two step-separated hollows (d_xy=2.0, dz=5.0 -> 3D d=5.385 Å): no pair.
    assert (
        _get_dissociative_site_pairs(
            stepped,
            config,
            site_context=SiteContext(
                sites=[h_low_a, h_high],
                use_sites=True,
                source="test",
                clustered_sites=[h_low_a, h_high],
            ),
            material_type="slab",
        )
        == []
    )
    # With a same-terrace partner present (d_xy=2.5 Å), only the same-terrace pair forms.
    pairs = _get_dissociative_site_pairs(
        stepped,
        config,
        site_context=SiteContext(
            sites=[h_low_a, h_low_b, h_high],
            use_sites=True,
            source="test",
            clustered_sites=[h_low_a, h_low_b, h_high],
        ),
        material_type="slab",
    )
    assert len(pairs) == 1
    assert abs(float(pairs[0].xyz1[2] - pairs[0].xyz2[2])) < 1e-9


def test_dissociative_pair_readonly_arrays_pbc_cache_key_and_occupancy_scale_invariance():
    """Pair arrays are read-only, cache key includes PBC, and occupancy preserves pairing window."""
    pair = _DissociativeSitePair(
        xyz1=np.array([0.0, 0.0, 1.0]),
        normal1=np.array([0.0, 0.0, 1.0]),
        xyz2=np.array([2.5, 0.0, 1.0]),
        normal2=np.array([0.0, 0.0, 1.0]),
    )
    for field in (pair.xyz1, pair.normal1, pair.xyz2, pair.normal2):
        assert not field.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            field[0] = 99.0

    # Cache key distinguishes PBC flags on identical geometry.
    slab_a = make_slab(nx=2, ny=2)
    slab_b = slab_a.copy()
    slab_b.set_pbc([True, True, True])
    cfg = AdsorptionConfig(enable_dissociative_placement=True)
    assert _dissociative_pair_cache_key(
        slab_a, cfg, material_type="slab"
    ) != _dissociative_pair_cache_key(slab_b, cfg, material_type="slab")

    # Blocking intermediate hollows must not widen mean_nn_sep to pair distant hollows.
    row_slab = Atoms(
        "Cu5",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [7.5, 0.0, 0.0],
            [10.0, 0.0, 0.0],
        ],
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[True, True, False],
    )
    hollows = [
        _make_site([x, 0.0, 0.0], site_type="hollow", slab_indices=(i,), source="test")
        for i, x in enumerate((0.0, 2.5, 5.0, 7.5, 10.0))
    ]
    # Occupy the middle three hollows (2.5, 5.0, 7.5): remaining (0.0, 10.0) are 10 A apart
    # and must NOT pair even though their post-occupancy separation is 10 A.
    occ = np.array([[2.5, 0.0, 0.2], [5.0, 0.0, 0.2], [7.5, 0.0, 0.2]])
    base_pairs = _get_dissociative_site_pairs(
        row_slab,
        cfg,
        site_context=SiteContext(
            sites=hollows, use_sites=True, source="test", clustered_sites=hollows
        ),
        material_type="slab",
    )
    avail = _available_dissociative_pair_indices(
        base_pairs,
        occ,
        cell=np.asarray(row_slab.get_cell(), dtype=float),
        pbc=[True, True, False],
        min_separation=float(cfg.min_adsorbate_separation),
    )
    assert avail == []


def test_dissociative_preserves_adsorbate_info_arrays_and_clamps_contact_pad(
    monkeypatch,
):
    """Dissociative placement preserves adsorbate info/arrays and clamps z_offset <= max_allowed_gap."""
    from metalsurfer.placement import dissociative as dissoc_mod
    from metalsurfer.placement._constants import _CONTACT_CLEARANCE_PAD_ANGSTROM
    from metalsurfer.placement.pose.context import _HeightInterval

    slab = make_slab()
    h2 = make_h2()
    h2.info["charge"] = 1
    h2.info["spin"] = 2
    h2.set_initial_magnetic_moments([0.5, -0.5])
    h2.set_initial_charges([0.1, -0.1])
    config = AdsorptionConfig(skip_topology_check=True)
    result, reason = generate_placement_from_spec_with_reason(
        dissoc_placement_spec(z_fraction=0.5),
        [h2],
        slab,
        config,
        smiles="[H][H]",
        material_type="slab",
    )
    assert result is not None, reason
    placed, _desc = result
    assert placed.info["charge"] == 1
    assert placed.info["spin"] == 2
    np.testing.assert_allclose(placed.get_initial_magnetic_moments(), [0.5, -0.5])
    np.testing.assert_allclose(placed.get_initial_charges(), [0.1, -0.1])

    # When site A's contact_gap exceeds site B's upper_gap by < pad, z_offset must clamp
    # to <= max_allowed_gap instead of exceeding site B's upper_gap.
    pairs = _get_dissociative_site_pairs(slab, config, material_type="slab")
    assert pairs
    pair = pairs[0]
    plane_h = float(slab.positions[:, 2].max())
    tight_upper = 2.0
    slightly_over = tight_upper + 0.5 * _CONTACT_CLEARANCE_PAD_ANGSTROM
    intervals = iter(
        [
            _HeightInterval(
                com_lo=plane_h + slightly_over,
                com_nominal=plane_h + slightly_over,
                com_hi=plane_h + 3.0,
            ),
            _HeightInterval(
                com_lo=plane_h + 1.5,
                com_nominal=plane_h + 1.5,
                com_hi=plane_h + tight_upper,
            ),
        ]
    )
    monkeypatch.setattr(
        dissoc_mod, "_feasible_height_interval", lambda *a, **kw: next(intervals)
    )
    monkeypatch.setattr(dissoc_mod, "_height_above_supports", lambda *a, **kw: plane_h)
    res_tight, reason_tight = _generate_dissociative_placement_from_spec(
        h2,
        dissoc_placement_spec(site_index=0, z_fraction=0.5),
        slab,
        config,
        material_type="slab",
        pairs=[pair],
    )
    assert res_tight is not None, reason_tight
    assert float(res_tight[1].z_offset) <= tight_upper + 1e-12


def test_dissociative_separation_window_heavy_diatomic_does_not_collapse():
    """Heavy diatomics (e.g. I2 with high connectivity_multiplier) keep a usable pairing span."""
    from metalsurfer.placement._constants import (
        _DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM,
        _DISSOCIATIVE_PAIR_WINDOW_SPAN_ANGSTROM,
    )
    from metalsurfer.placement.dissociative import _dissociative_separation_window

    cfg = AdsorptionConfig(
        enable_dissociative_placement=True,
        connectivity_multiplier=1.9,
    )
    hollows = [
        _make_site(
            [0.0, 0.0, 0.0], site_type="hollow", slab_indices=(0,), source="test"
        ),
        _make_site(
            [5.6, 0.0, 0.0], site_type="hollow", slab_indices=(1,), source="test"
        ),
    ]
    cell = np.diag([16.0, 16.0, 20.0])

    for pbc in ([True, True, False], [False, False, False]):
        min_sep, max_sep = _dissociative_separation_window(
            hollows,
            mean_top_radius=1.32,
            cell_arr=cell,
            pbc=pbc,
            config=cfg,
            adsorbate_symbols=["I", "I"],
        )
        assert min_sep > _DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM
        assert max_sep - min_sep == pytest.approx(
            _DISSOCIATIVE_PAIR_WINDOW_SPAN_ANGSTROM, abs=1e-9
        )

    # End-to-end pair computation finds the 5.6 A hollow pair for I2.
    wide_slab = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [5.6, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    pairs = _get_dissociative_site_pairs(
        wide_slab,
        cfg,
        site_context=SiteContext(
            sites=hollows, use_sites=True, source="test", clustered_sites=hollows
        ),
        material_type="slab",
        adsorbate_symbols=["I", "I"],
    )
    assert len(pairs) == 1


def test_dissociative_bridge_pair_preserves_bridge_site_type():
    """Bridge-only dissociative site pairs record site_type='bridge' instead of 'hollow'."""
    slab = make_slab(nx=3, ny=3)
    top_z = float(slab.positions[:, 2].max())
    bridges = [
        _make_site(
            [1.28, 0.74, top_z],
            site_type="bridge",
            slab_indices=(0, 1),
            source="test",
        ),
        _make_site(
            [3.84, 0.74, top_z],
            site_type="bridge",
            slab_indices=(1, 2),
            source="test",
        ),
    ]
    cfg = AdsorptionConfig(
        skip_topology_check=True,
        enable_dissociative_placement=True,
    )
    pairs = _get_dissociative_site_pairs(
        slab,
        cfg,
        site_context=SiteContext(
            sites=bridges, use_sites=True, source="test", clustered_sites=bridges
        ),
        material_type="slab",
        adsorbate_symbols=["H", "H"],
    )
    assert len(pairs) == 1
    assert pairs[0].site_type1 == "bridge"
    assert pairs[0].site_type2 == "bridge"

    res, reason = _generate_dissociative_placement_from_spec(
        make_h2(),
        dissoc_placement_spec(site_index=0, z_fraction=0.5),
        slab,
        cfg,
        material_type="slab",
        pairs=pairs,
    )
    assert res is not None, reason
    _placed, descriptor = res
    assert descriptor.site_type == "bridge"

    from metalsurfer.placement.dissociative import _dissociative_separation_window

    d_min, d_max = _dissociative_separation_window(
        [],
        1.2,
        np.asarray(slab.get_cell(), dtype=float),
        list(slab.get_pbc()),
        AdsorptionConfig(min_initial_distance=5.0),
        adsorbate_symbols=None,
    )
    assert d_max >= d_min

    # Dissociative spec.site_index indexes unfiltered bare-substrate pairs even under
    # wall occupancy (overhead blocker removes pair 0; opposite-face atom does not).
    from metalsurfer.placement.dissociative import _available_dissociative_pair_indices

    bare = make_slab(nx=4, ny=4, n_layers=3)
    all_pairs = _get_dissociative_site_pairs(
        bare, cfg, material_type="slab", adsorbate_symbols=["H", "H"]
    )
    assert len(all_pairs) >= 4
    blocker_xyz = all_pairs[0].xyz1 + np.array([0.0, 0.0, 2.1])
    avail = _available_dissociative_pair_indices(
        all_pairs,
        blocker_xyz,
        cell=np.asarray(bare.get_cell(), dtype=float),
        pbc=list(bare.get_pbc()),
        min_separation=2.0,
    )
    assert 0 not in avail and len(avail) < len(all_pairs)
    # Opposite-face adsorbate > 2.0 A behind the support plane must not block front-face pairs
    # even when raw 3D Euclidean distance (2.5 A) is below min_separation (3.0 A).
    behind_xyz = all_pairs[0].xyz1 - np.array([0.0, 0.0, 2.5])
    assert 0 in _available_dissociative_pair_indices(
        all_pairs,
        behind_xyz,
        cell=np.asarray(bare.get_cell(), dtype=float),
        pbc=list(bare.get_pbc()),
        min_separation=3.0,
    )

    occ_slab = bare.copy() + Atoms("O", positions=[blocker_xyz])
    specs = enumerate_placement_specs(
        [make_h2()],
        bare,
        cfg,
        "[H][H]",
        n_desired=2,
        full_slab=occ_slab,
        material_type="slab",
    )
    assert specs and all(s.site_index in avail for s in specs)
    s0 = specs[0]
    res_mat, err = _generate_dissociative_placement_from_spec(
        make_h2(),
        s0,
        occ_slab,
        cfg,
        slab_for_sites=bare,
        material_type="slab",
        pairs=None,
    )
    assert res_mat is not None, err
    assert res_mat[1].site_index == s0.site_index
    placed_xy = res_mat[0].get_positions()[:, :2]
    expected_pair = all_pairs[s0.site_index]
    expected_xy = np.vstack([expected_pair.xyz1[:2], expected_pair.xyz2[:2]])
    np.testing.assert_allclose(placed_xy, expected_xy, atol=1e-4)

    # Cover _site_outward_normal fallbacks (NP COM, porous MIC supports, slab_normal) & error guards.
    from metalsurfer.placement.dissociative import _site_outward_normal
    from metalsurfer.placement.site_types import Site

    ref_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    zero_site = Site(
        xyz=np.array([0.0, 0.0, 3.0]),
        normal=np.zeros(3),
        site_type="hollow",
        slab_indices=(0, 1, 2),
        material_type="nanoparticle",
        site_source="test",
        env_fingerprint=((), (), 0),
        kind="void",
    )
    n_np = _site_outward_normal(
        zero_site.xyz,
        zero_site,
        reference_positions=ref_pos,
        material_type="nanoparticle",
        slab_normal=np.array([0.0, 0.0, 1.0]),
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[False, False, False],
    )
    assert float(n_np[2]) > 0.5
    n_por = _site_outward_normal(
        zero_site.xyz,
        zero_site,
        reference_positions=ref_pos,
        material_type="porous",
        slab_normal=np.array([0.0, 0.0, 1.0]),
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[True, True, True],
    )
    assert float(n_por[2]) > 0.5
    n_fb = _site_outward_normal(
        np.zeros(3),
        zero_site,
        reference_positions=np.zeros((0, 3)),
        material_type="slab",
        slab_normal=np.array([0.0, 0.0, 1.0]),
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[True, True, False],
    )
    np.testing.assert_allclose(n_fb, [0.0, 0.0, 1.0])

    assert _generate_dissociative_placement_from_spec(
        make_h2(), s0, bare, cfg, material_type="bogus"
    ) == (None, "dissociative_not_supported_for_bogus")
    assert _generate_dissociative_placement_from_spec(
        make_water(), s0, bare, cfg, material_type="slab"
    ) == (None, "not_dissociable_diatomic")
    assert _generate_dissociative_placement_from_spec(
        make_h2(),
        dissoc_placement_spec(site_index=999),
        bare,
        cfg,
        material_type="slab",
        pairs=all_pairs,
    ) == (None, "invalid_site_index")


def test_close_packed_slab_dissociative_pairs_include_same_sublattice_hollows():
    """Close-packed Ru(0001) hollow pairing includes both fcc-hcp and fcc-fcc/hcp-hcp shells."""
    from ase.build import hcp0001

    ru = hcp0001("Ru", size=(4, 4, 3), vacuum=10.0)
    ru.set_pbc([True, True, False])
    cfg = AdsorptionConfig(enable_dissociative_placement=True)
    pairs = _get_dissociative_site_pairs(
        ru, cfg, material_type="slab", adsorbate_symbols=["H", "H"]
    )
    dists = {round(float(np.linalg.norm(p.xyz2 - p.xyz1)), 3) for p in pairs}
    # fcc-hcp (~1.559 Å, 2 shared Ru) and fcc-fcc/hcp-hcp (~2.700 Å, 1 shared Ru),
    # excluding the 3rd-neighbor shell (~3.118 Å).
    assert any(abs(d - 1.559) < 0.05 for d in dists)
    assert any(abs(d - 2.700) < 0.05 for d in dists)
    assert all(d < 3.0 for d in dists)
    assert all(p.site_type1 == "hollow" and p.site_type2 == "hollow" for p in pairs)


@pytest.mark.parametrize("include_vdw", [True, False])
def test_dissociative_covered_vdw_scratch_caching_and_forwarding(
    monkeypatch, include_vdw
):
    """#29/#36/#77: dissociative descriptors populate slab_indices and avoid redundant vdW tabulation."""
    from metalsurfer.placement import cutoffs as cutoffs_mod
    from metalsurfer.placement import dissociative as dissoc_mod
    from metalsurfer.placement.pose import checks as checks_mod

    bare = make_slab()
    z_top = float(np.max(bare.positions[:, 2]))
    covered = bare + Atoms("O", positions=[[0.0, 0.0, z_top + 2.2]])
    cfg = AdsorptionConfig(
        enable_dissociative_placement=True,
        reject_vdw_overlaps=True,
        vdw_overlap_scale=0.85,
    )
    pairs = _get_dissociative_site_pairs(
        bare, cfg, material_type="slab", adsorbate_symbols=["H", "H"]
    )
    assert pairs
    scratch = checks_mod._build_slab_distance_scratch(
        covered, len(bare), "slab", include_vdw=include_vdw
    )
    if include_vdw:
        assert scratch.slab_vdw_r is not None and scratch.pre_ads_vdw_r is not None
    else:
        assert scratch.slab_vdw_r is None and scratch.pre_ads_vdw_r is None

    real_tabulated = cutoffs_mod.tabulated_radii
    slab_vdw_recomputes = 0
    checks_vdw_calls: list[int] = []

    def _spy_cutoffs_tabulated(symbols, *, kind):
        nonlocal slab_vdw_recomputes
        if kind == "vdw" and len(symbols) == len(covered):
            slab_vdw_recomputes += 1
        return real_tabulated(symbols, kind=kind)

    def _spy_checks_tabulated(symbols, *, kind):
        if kind == "vdw":
            checks_vdw_calls.append(len(symbols))
        return real_tabulated(symbols, kind=kind)

    real_validate = dissoc_mod._validate_posed_adsorbate
    forwarded_scratches = []

    def _spy_validate(*args, **kwargs):
        forwarded_scratches.append(kwargs.get("slab_scratch"))
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(cutoffs_mod, "tabulated_radii", _spy_cutoffs_tabulated)
    monkeypatch.setattr(
        "metalsurfer.placement.pose.height.tabulated_radii", _spy_cutoffs_tabulated
    )
    monkeypatch.setattr(checks_mod, "tabulated_radii", _spy_checks_tabulated)
    monkeypatch.setattr(dissoc_mod, "_validate_posed_adsorbate", _spy_validate)

    placed = None
    chosen_pair = None
    for idx, pair in enumerate(pairs):
        checks_vdw_calls.clear()
        forwarded_scratches.clear()
        res, _ = _generate_dissociative_placement_from_spec(
            make_h2(),
            dissoc_placement_spec(site_index=idx),
            covered,
            cfg,
            slab_for_sites=bare,
            slab_scratch=scratch,
            material_type="slab",
            pairs=pairs,
        )
        if res is not None:
            placed = res
            chosen_pair = pair
            break

    assert placed is not None and chosen_pair is not None
    _, desc = placed
    expected_indices = tuple(
        dict.fromkeys((*chosen_pair.indices1, *chosen_pair.indices2))
    )
    assert desc.slab_indices == expected_indices
    assert len(forwarded_scratches) == 1
    fwd = forwarded_scratches[0]
    assert (
        fwd is not None and fwd.slab_vdw_r is not None and fwd.pre_ads_vdw_r is not None
    )
    if include_vdw:
        assert slab_vdw_recomputes == 0
        assert checks_vdw_calls == []
    else:
        assert checks_vdw_calls == [len(bare), len(covered) - len(bare)]
