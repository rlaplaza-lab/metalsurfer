"""Dissociative (fragment) placement pathways."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial import KDTree

from metalsurfer.config import AdsorptionConfig
from metalsurfer.ml.features import FEATURE_NAMES, extract_features
from metalsurfer.ml.schema import PlacementRecord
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
from metalsurfer.placement.dissociative import (
    _compute_dissociative_site_pairs,
    _dissociative_pair_cache_key,
    _get_dissociative_site_pairs,
    _resolve_dissociative_site_entries,
)
from metalsurfer.placement.site_context import site_context_for_sampling
from metalsurfer.placement.site_types import Site

from ..conftest import (
    make_h2,
    make_nanoparticle,
    make_porous_framework,
    make_slab,
)
from ._helpers import _make_site, dissoc_placement_spec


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

    step = offsets[1] - offsets[0]
    assert step == pytest.approx(offsets[2] - offsets[1], abs=1e-6)
    assert step > 0.3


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
    pairs = _compute_dissociative_site_pairs(
        framework,
        config,
        pre_resolved_sites=sites,
        material_type="porous",
    )
    assert pairs
    pair = pairs[0]
    sep = float(np.linalg.norm(np.asarray(pair.xyz2) - np.asarray(pair.xyz1)))
    assert sep == pytest.approx(2.0, abs=1e-6)
    assert float(np.linalg.norm(np.asarray(pair.xyz2) - sites[1].xyz)) > 5.0


def test_dissociative_pairs_ignore_calculator_ttt_on_slabs():
    """Slab pairs and occupancy follow material PBC, not calculator [T, T, T]."""
    from ase import Atoms

    from metalsurfer.placement.dissociative import _compute_dissociative_site_pairs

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
    pairs = _compute_dissociative_site_pairs(
        slab, config, pre_resolved_sites=stacked, material_type="slab"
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
    kept = _compute_dissociative_site_pairs(
        slab,
        config,
        existing_adsorbate_positions=np.array([[2.0, 2.0, 0.4]]),
        pre_resolved_sites=stacked[:2],
        material_type="slab",
    )
    assert kept


def test_hollow_site_pairs_include_pbc_adjacent_on_small_cell():
    """Small PBC cells must retain MIC-adjacent pairs missed by Cartesian KDTree."""
    from ase.geometry import find_mic

    from metalsurfer.placement.dissociative import _periodic_site_pair_candidates

    # 2x2 top-layer-like points near cell corners.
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
    # Cartesian nearest within cell is ~3 A; MIC wrap between (0.5,0.5) and (3.5,0.5) is 1 A.
    cart = set()

    for i, j in KDTree(sites).query_pairs(r=1.5):
        cart.add((min(i, j), max(i, j)))
    periodic = _periodic_site_pair_candidates(sites, cell, pbc, max_sep=1.5)
    assert (0, 1) in periodic  # wrap across a
    assert (0, 1) not in cart
    _, d = find_mic((sites[0] - sites[1]).reshape(1, 3), cell, pbc=pbc)
    assert float(d[0]) <= 1.5


def test_periodic_site_pair_distances_match_find_mic_on_wrap_cell():
    """Distances returned alongside the pairs must be the true MIC distances."""
    from ase.geometry import find_mic

    from metalsurfer.placement.dissociative import _periodic_site_pair_candidates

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

    pairs = _periodic_site_pair_candidates(sites, cell, pbc, max_sep=max_sep)
    assert pairs, "wrap-around cell must yield MIC-adjacent pairs"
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
    hollow_sites = [
        s
        for s in get_unified_sites(nanoparticle, material_type="nanoparticle")
        if s.site_type in ("hollow", "bridge") and s.kind == "wall"
    ]
    assert hollow_sites, "NP fixture must expose hollow/bridge sites"
    hollow_xyz = {tuple(np.round(s.xyz, 6)) for s in hollow_sites}
    for pair in pairs:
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
    assert descriptor.site_type == "hollow"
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


def test_np_dissociative_pairs_ignore_atop_in_mixed_catalog():
    """A mixed raw catalog must not produce atop sites or atop pairs."""
    nanoparticle = make_nanoparticle()
    config = AdsorptionConfig(
        enable_dissociative_placement=True,
        skip_topology_check=True,
    )
    all_sites = get_unified_sites(nanoparticle, material_type="nanoparticle")
    types = {s.site_type for s in all_sites}
    assert "atop" in types
    assert "hollow" in types

    cell = np.asarray(nanoparticle.get_cell(), dtype=float)
    filtered = _resolve_dissociative_site_entries(
        nanoparticle,
        config,
        raw_sites=all_sites,
        cell_arr=cell,
        material_type="nanoparticle",
    )
    assert filtered
    assert all(
        s.site_type in ("hollow", "bridge") and s.kind == "wall" for s in filtered
    )
    assert all(s.site_type != "atop" for s in filtered)

    pairs = _get_dissociative_site_pairs(
        nanoparticle, config, raw_sites=all_sites, material_type="nanoparticle"
    )
    assert pairs, "hollow subset must still yield dissociative pairs"
    hollow_xyz = {tuple(np.round(s.xyz, 6)) for s in filtered}
    for pair in pairs:
        assert tuple(np.round(pair.xyz1, 6)) in hollow_xyz
        assert tuple(np.round(pair.xyz2, 6)) in hollow_xyz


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
    from metalsurfer.placement.site_coords import _slab_normal

    site_a = np.asarray(pair.xyz1, dtype=float)
    site_b = np.asarray(pair.xyz2, dtype=float)
    n_hat = _slab_normal(cell)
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
    from metalsurfer.placement.site_context import SiteContext

    slab = make_slab()
    config = AdsorptionConfig(enable_dissociative_placement=True)
    cell = np.asarray(slab.get_cell(), dtype=float)
    ctx = SiteContext(sites=[], use_sites=True, source="test")

    def _boom(*_a, **_k):
        raise AssertionError("must not re-enumerate when site_context is provided")

    monkeypatch.setattr(
        "metalsurfer.placement.dissociative._get_clustered_sites", _boom
    )
    assert (
        _resolve_dissociative_site_entries(
            slab, config, site_context=ctx, cell_arr=cell, material_type="slab"
        )
        == []
    )

    # Without site_context, slab dissociative site catalog matches site_context.clustered_sites.
    monkeypatch.undo()
    from metalsurfer.placement.site_context import site_context_for_sampling

    auto_ctx = site_context_for_sampling(slab, config, material_type="slab")
    with_ctx = _resolve_dissociative_site_entries(
        slab, config, site_context=auto_ctx, cell_arr=cell, material_type="slab"
    )
    without_ctx = _resolve_dissociative_site_entries(
        slab, config, site_context=None, cell_arr=cell, material_type="slab"
    )
    assert len(with_ctx) == len(without_ctx)
    assert {s.site_type for s in with_ctx} == {s.site_type for s in without_ctx}


def test_porous_wall_hollows_pair_when_dissociative_enabled():
    """With the flag on, wall hollows on a porous cell form pairs; pores do not."""
    from metalsurfer.placement.dissociative import _filter_hollow_pore_sites
    from metalsurfer.placement.site_context import SiteContext

    porous = make_porous_framework()
    config = AdsorptionConfig(
        enable_dissociative_placement=True,
        skip_topology_check=True,
    )
    wall_a = Site(
        xyz=np.array([2.0, 2.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        kind="wall",
        slab_indices=(0, 1, 2),
        material_type="porous",
        site_source="test",
        env_fingerprint=((), (), 0),
        nn_distance=2.5,
    )
    wall_b = Site(
        xyz=np.array([4.0, 2.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        kind="wall",
        slab_indices=(3, 4, 5),
        material_type="porous",
        site_source="test",
        env_fingerprint=((), (), 0),
        nn_distance=2.5,
    )
    pore_a = Site(
        xyz=np.array([6.0, 6.0, 6.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        kind="void",
        slab_indices=(),
        material_type="porous",
        site_source="test",
        env_fingerprint=((), (), 0),
        nn_distance=4.0,
    )
    pore_b = Site(
        xyz=np.array([8.0, 6.0, 6.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        kind="void",
        slab_indices=(),
        material_type="porous",
        site_source="test",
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
        record = PlacementRecord.from_descriptor(
            descriptor,
            molecule="H2",
            smiles="[H][H]",
            material_type="slab",
        )
        assert record.descriptor.fragment_positions == descriptor.fragment_positions
        feats = extract_features(record)
        assert list(feats.keys()) == FEATURE_NAMES
        assert "x" in feats and "y" in feats
        assert "fragment_positions" not in feats
        row = tuple(round(feats[name], 10) for name in FEATURE_NAMES)
        feature_rows.append(row)
        row_sites.append(int(spec.site_index))
        by_pair.setdefault(int(spec.site_index), []).append(
            (float(spec.z_fraction), row)
        )

        flat = record.to_flat_dict(include_provenance=True)
        assert flat.get("initial_fragment_positions") is not None
        restored = PlacementRecord.from_flat_dict(flat)
        assert (
            restored.descriptor.fragment_positions
            == record.descriptor.fragment_positions
        )
        replay_desc = restored.to_placement_descriptor()
        assert replay_desc.fragment_positions == descriptor.fragment_positions
        assert np.allclose(
            np.asarray(replay_desc.fragment_positions, dtype=float),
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
        rec_z = PlacementRecord.from_descriptor(
            desc_z, molecule="H2", smiles="[H][H]", material_type="slab"
        )
        feats_z = extract_features(rec_z)
        z_feats.append(tuple(round(feats_z[name], 10) for name in FEATURE_NAMES))
    assert z_feats[0] != z_feats[1]


def test_fcc_catalog_has_atop_bridge_hollow():
    slab = make_slab(nx=4, ny=4, n_layers=3)
    sites = get_unified_sites(slab, material_type="slab")
    types = {s.site_type for s in sites}
    assert {"atop", "bridge", "hollow"} <= types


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
    from metalsurfer.placement.site_context import SiteContext

    slab = make_slab()
    config = AdsorptionConfig(skip_topology_check=True)

    lonely = Site(
        xyz=np.array([1.0, 1.0, 6.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        slab_indices=(0,),
        material_type="slab",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    ctx = SiteContext(
        sites=[lonely],
        use_sites=True,
        source="test",
        raw_unclustered=[lonely],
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
    from metalsurfer.placement.site_context import (
        SiteContext,
        _get_unique_sites_for_specs,
    )

    slab = make_slab()
    config = AdsorptionConfig(skip_topology_check=True)
    core = _get_unique_sites_for_specs(slab, config, material_type="slab")
    ctx = SiteContext(
        sites=core.sites,
        use_sites=True,
        source=core.source,
        raw_unclustered=core.raw_unclustered,
        clustered_sites=core.clustered_sites,
    )
    occ = np.array([[0.5, 0.5, 8.0]], dtype=float)

    first = _get_dissociative_site_pairs(
        slab,
        config,
        existing_adsorbate_positions=occ,
        site_context=ctx,
        material_type="slab",
    )
    n_cached = len(_DISSOCIATIVE_PAIR_CACHE)
    assert n_cached >= 1

    calls = {"n": 0}
    orig = dissoc_mod._compute_dissociative_site_pairs

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(dissoc_mod, "_compute_dissociative_site_pairs", _counting)
    second = _get_dissociative_site_pairs(
        slab,
        config,
        existing_adsorbate_positions=occ,
        site_context=ctx,
        material_type="slab",
    )
    assert calls["n"] == 0
    assert len(second) == len(first)

    other_occ = np.array([[5.0, 5.0, 8.0]], dtype=float)
    _get_dissociative_site_pairs(
        slab,
        config,
        existing_adsorbate_positions=other_occ,
        site_context=ctx,
        material_type="slab",
    )
    assert calls["n"] == 1
    assert len(_DISSOCIATIVE_PAIR_CACHE) > n_cached


def test_dissociative_uses_clustered_not_raw_near_duplicates():
    """Near-duplicate raw hollows must not inflate the dissociative catalog."""
    from metalsurfer.placement.site_context import (
        SiteContext,
        _get_unique_sites_for_specs,
    )

    slab = make_slab(nx=3, ny=3)
    config = AdsorptionConfig(skip_topology_check=True)
    core = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert core.clustered_sites
    hollows = [s for s in core.clustered_sites if s.site_type in ("hollow", "pore")]
    assert len(hollows) >= 2
    base = hollows[0]
    twin = Site(
        xyz=np.asarray(base.xyz, dtype=float) + np.array([0.02, 0.0, 0.0]),
        normal=np.asarray(base.normal, dtype=float).copy(),
        site_type=base.site_type,
        slab_indices=base.slab_indices,
        material_type=base.material_type,
        site_source=base.site_source,
        env_fingerprint=base.env_fingerprint,
    )
    inflated_raw = list(core.raw_unclustered or []) + [twin]
    cell = np.asarray(slab.get_cell(), dtype=float)
    n_clustered = len(
        _resolve_dissociative_site_entries(
            slab,
            config,
            site_context=core,
            cell_arr=cell,
            material_type="slab",
        )
    )
    # Explicit raw list clusters near-duplicates before the hollow filter.
    n_raw = len(
        _resolve_dissociative_site_entries(
            slab,
            config,
            raw_sites=inflated_raw,
            cell_arr=cell,
            material_type="slab",
        )
    )
    assert n_raw == n_clustered
    # Hand-built context with only raw_unclustered still clusters, not sampling sites.
    n_legacy = len(
        _resolve_dissociative_site_entries(
            slab,
            config,
            site_context=SiteContext(
                sites=core.sites,
                use_sites=True,
                source=core.source,
                raw_unclustered=inflated_raw,
            ),
            cell_arr=cell,
            material_type="slab",
        )
    )
    assert n_legacy == n_clustered


def test_dissociative_rejects_opposite_face_and_ligand_sites():
    """Opposite-face pairs and ligand sites are excluded; zero-cell NP does not crash."""
    from metalsurfer.models import PlacementSpec
    from metalsurfer.placement.dissociative import (
        _filter_hollow_pore_sites,
        _place_dissociative_two_sites_with_reason,
    )
    from metalsurfer.placement.site_context import SiteContext

    np_atoms = Atoms(
        "Pt4", positions=[[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0], [2.7, 2.7, 0]]
    )
    s_top = Site(
        xyz=np.array([1.35, 1.35, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        kind="wall",
        slab_indices=(0, 1, 2),
        material_type="nanoparticle",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    s_bot = Site(
        xyz=np.array([1.35, 1.35, -1.5]),
        normal=np.array([0.0, 0.0, -1.0]),
        site_type="hollow",
        kind="wall",
        slab_indices=(0, 1, 2),
        material_type="nanoparticle",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    s_lig = Site(
        xyz=np.array([2.0, 2.0, 1.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="bridge",
        kind="wall",
        slab_indices=(0, 4),
        material_type="nanoparticle",
        site_source="ligand_bridge",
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

    s_top2 = Site(
        xyz=np.array([3.35, 1.35, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        kind="wall",
        slab_indices=(1, 2, 3),
        material_type="nanoparticle",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    spec = PlacementSpec(
        conformer_index=2,
        orientation_type="dissociative",
        face_flip=False,
        en_atom_index=None,
        site_index=0,
        site_type="hollow",
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    placed, fail_reason = _place_dissociative_two_sites_with_reason(
        make_h2(),
        [s_top, s_top2],
        config=AdsorptionConfig(),
        material_type="nanoparticle",
        spec=spec,
        height_override=2.0,
        slab=np_atoms,
        slab_for_sites=None,
    )
    assert fail_reason is None and placed is not None
    _, desc = placed
    assert desc.site_xy_frac_a is None and desc.site_xy_frac_b is None
    assert desc.conformer_index == 2


def test_dissociative_pose_cache_isolation_and_sparse_np_cap():
    """pose_cache skips covered slabs and sparse NPs cap max_adjacent_sep."""
    from metalsurfer.models import PlacementSpec
    from metalsurfer.placement.dissociative import (
        _compute_dissociative_site_pairs,
        _generate_dissociative_placement_from_spec,
    )
    from metalsurfer.placement.pose.context import _PoseBatchCache

    slab = make_slab(nx=2, ny=2)
    cache = _PoseBatchCache()
    cov_a = slab.copy() + Atoms(
        "O", positions=[[1.0, 1.0, float(slab.positions[:, 2].max()) + 2.0]]
    )
    spec = PlacementSpec(
        0, "dissociative", False, None, 0, "hollow", 0.0, 0.0, 0.0, 0.5, 0
    )
    _generate_dissociative_placement_from_spec(
        make_h2(),
        spec,
        cov_a,
        AdsorptionConfig(enable_dissociative_placement=True),
        slab_for_sites=slab,
        material_type="slab",
    )
    # _PoseBatchCache no longer carries a dead dissociative_pairs attribute.
    assert not hasattr(cache, "dissociative_pairs")

    # Sparse NP with opposite-face hollows 12 A apart must not pair across the NP.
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
    h1 = Site(
        np.array([1.25, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        "hollow",
        (0, 2),
        "nanoparticle",
        "test",
        ((), (), 0),
    )
    h2 = Site(
        np.array([1.25, 0.0, 12.0]),
        np.array([0.0, 0.0, 1.0]),
        "hollow",
        (1, 3),
        "nanoparticle",
        "test",
        ((), (), 0),
    )
    assert (
        _compute_dissociative_site_pairs(
            sparse_np,
            AdsorptionConfig(enable_dissociative_placement=True),
            material_type="nanoparticle",
            pre_resolved_sites=[h1, h2],
        )
        == []
    )
