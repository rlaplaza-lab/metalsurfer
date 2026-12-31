"""Occupancy-aware packing and recovery."""

from collections.abc import Sequence

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.filters import (
    _OCCUPANCY_SIGMA_SHELL_SCALE,
    _min_covalent_ratio_from_arrays,
    _pbc_for_cell,
    occupancy_sigma_scale,
)
from metalsurfer.placement import (
    check_initial_placement_distance,
    get_unified_sites,
    material_aware_pbc,
)
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.placement.dissociative import _get_dissociative_site_pairs
from metalsurfer.placement.generators import _site_band_key, _spec_grid_info
from metalsurfer.placement.occupancy import (
    _footprint_clearances_from_mic,
    _sites_clearance_and_anchor_mask,
    bound_existing_adsorbate_cloud,
    incoming_inplane_radius,
)
from metalsurfer.placement.pose import _finalize_placement
from metalsurfer.placement.pose.checks import _validate_posed_adsorbate
from metalsurfer.placement.pose.context import _PlacementContext
from metalsurfer.placement.site_context import (
    _get_unique_sites_for_specs,
    resolve_site_context_for_sampling,
)
from metalsurfer.placement.site_types import Site
from metalsurfer.workflow.composite import (
    _append_to_packed_tuplet,
    _make_packing_context,
)

from ..conftest import (
    make_h2,
    make_placement_descriptor,
    make_placement_spec,
    make_screening_result,
    make_slab,
    make_water,
    water_conformers,
)
from ._helpers import (
    MATERIAL_CASES,
    _generate_placements,
    _identity_round_pose,
    _make_site,
    dissoc_placement_spec,
)


def _site_footprint_clearances(
    sites: Sequence[Site],
    existing_positions: np.ndarray | None,
    existing_radii: np.ndarray | None,
    *,
    cell: np.ndarray,
    pbc: list[bool],
    incoming_radius: float,
) -> np.ndarray:
    """Per-site lateral footprint clearance for occupancy ranking tests."""
    n = len(sites)
    if n == 0:
        return np.zeros(0, dtype=float)
    if (
        existing_positions is None
        or np.asarray(existing_positions).size == 0
        or existing_radii is None
        or float(incoming_radius) <= 0.0
    ):
        return np.full(n, np.inf, dtype=float)
    _anchor_mask, _min_dists, mic_vecs = _sites_clearance_and_anchor_mask(
        sites,
        existing_positions,
        cell=cell,
        pbc=pbc,
        min_separation=0.0,
        need_mic_vecs=True,
    )
    return _footprint_clearances_from_mic(
        sites, mic_vecs, existing_radii, incoming_radius
    )


def test_estimate_complexity_shrinks_under_coverage():
    from metalsurfer.placement.generators import estimate_placement_spec_capacity

    slab = make_slab()
    config = AdsorptionConfig(seed=0)
    ctx = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=True, material_type="slab"
    )
    clean = estimate_placement_spec_capacity(
        [make_water()], slab, config, "O", site_context=ctx, material_type="slab"
    )
    # Block all substrate sites by placing a dense adsorbate layer over atop and
    # hollow sites; exposed ligand atoms remain active, so the estimate shrinks
    # without falling to zero.
    cover_sites = [s for s in ctx.sites if s.site_type in ("atop", "hollow")]
    ads_pos = np.vstack([s.xyz + np.array([0.0, 0.0, 1.8]) for s in cover_sites])
    ads = Atoms(["H"] * len(ads_pos), positions=ads_pos)
    full = slab.copy() + ads
    covered = estimate_placement_spec_capacity(
        [make_water()],
        slab,
        config,
        "O",
        site_context=ctx,
        full_slab=full,
        material_type="slab",
    )
    assert covered < clean
    # Substrate anchors under the cloud are pruned. Exposed ligand atoms keep
    # their own atop and bridge sites, so the estimate does not fall to zero.
    info = _spec_grid_info(
        [make_water()],
        slab,
        config,
        "O",
        site_context=ctx,
        full_slab=full,
        material_type="slab",
    )
    assert info.site_indices
    assert all(
        any(int(atom) >= len(slab) for atom in info.unique_sites[idx].slab_indices)
        for idx in info.site_indices
    )


def test_occupancy_pruning_uses_min_adsorbate_separation_not_min_initial_distance():
    """Site pruning must honour min_adsorbate_separation when defaults diverge."""
    from metalsurfer.placement.generators import estimate_placement_spec_capacity

    slab = make_slab()
    ctx = resolve_site_context_for_sampling(
        slab, AdsorptionConfig(seed=0), symmetry_broken=True, material_type="slab"
    )
    assert ctx.use_sites and ctx.sites
    site = ctx.sites[0]
    # Place an adsorbate atom ~2 A from the catalog anchor.
    ads = Atoms("H", positions=[site.xyz + np.array([2.0, 0.0, 0.0])])
    full = slab.copy() + ads

    loose = AdsorptionConfig(
        seed=0,
        min_initial_distance=1.5,
        min_adsorbate_separation=1.5,
    )
    strict = AdsorptionConfig(
        seed=0,
        min_initial_distance=1.5,
        min_adsorbate_separation=3.0,
    )
    score_loose = estimate_placement_spec_capacity(
        [make_water()],
        slab,
        loose,
        "O",
        site_context=ctx,
        full_slab=full,
        material_type="slab",
    )
    score_strict = estimate_placement_spec_capacity(
        [make_water()],
        slab,
        strict,
        "O",
        site_context=ctx,
        full_slab=full,
        material_type="slab",
    )
    assert score_strict < score_loose


def _atop_site_z(xyz, idx):
    """Synthetic atop site with outward normal +z for occupancy unit tests."""
    return _make_site(
        xyz,
        site_type="atop",
        source="topology",
        slab_indices=(idx,),
        env_fingerprint=((), (), 0),
    )


def _filter_sites(sites, existing, *, cell, pbc, min_separation):
    if existing is None:
        return list(sites)
    mask, _, _ = _sites_clearance_and_anchor_mask(
        sites, existing, cell=cell, pbc=pbc, min_separation=min_separation
    )
    return [s for s, keep in zip(sites, mask, strict=True) if keep]


def test_footprint_ranks_without_pruning():
    """Vertex gate keeps both sites; footprint clearance ranks the far one higher."""
    near, far = _atop_site_z([0.0, 0.0, 0.0], 0), _atop_site_z([10.0, 0.0, 0.0], 1)
    existing = np.array([[2.2, 0.0, 0.0]], dtype=float)
    existing_radii = np.array([0.7], dtype=float)
    cell = np.eye(3) * 30.0
    pbc = [False, False, False]
    assert (
        len(
            _filter_sites([near, far], existing, cell=cell, pbc=pbc, min_separation=1.5)
        )
        == 2
    )
    clearances = _site_footprint_clearances(
        [near, far],
        existing,
        existing_radii,
        cell=cell,
        pbc=pbc,
        incoming_radius=2.0,
    )
    assert clearances[1] > clearances[0]
    # Negative clearance does not prune: vertex gate still returns both sites.
    assert clearances[0] < 0.0


@pytest.mark.parametrize(
    ("existing_coords", "expected_avail", "expected_clearance"),
    [
        ([[0.0, 0.0, -5.0]], [0], float("inf")),
        ([[0.0, 0.0, 2.0]], [], -2.0),
        ([[0.0, 0.0, -5.0], [8.0, 0.0, 2.0]], [0], 6.0),
        ([[1.0, 0.0, -0.5]], [], -1.0),
    ],
    ids=[
        "far_behind_ignored",
        "same_face_prunes",
        "mixed_far_behind_ignored",
        "slightly_behind_counts",
    ],
)
def test_occupancy_normal_depth_window(
    existing_coords, expected_avail, expected_clearance
):
    """Occupancy ignores atoms >2 Å behind the site while counting front & near-behind."""
    site = _atop_site_z([0.0, 0.0, 0.0], 0)
    existing = np.array(existing_coords, dtype=float)
    existing_radii = np.ones(len(existing), dtype=float)
    cell = np.eye(3) * 30.0
    pbc = [False, False, False]
    assert len(
        _filter_sites([site], existing, cell=cell, pbc=pbc, min_separation=1.5)
    ) == len(expected_avail)
    clearances = _site_footprint_clearances(
        [site], existing, existing_radii, cell=cell, pbc=pbc, incoming_radius=1.0
    )
    if np.isposinf(expected_clearance):
        assert np.isposinf(clearances[0])
    else:
        assert clearances[0] == pytest.approx(expected_clearance)


def test_negative_footprint_clearance_ranks_without_dropping_site():
    """Disk overlap keeps a covered anchor and still samples it early."""
    slab = make_slab()
    config = AdsorptionConfig(
        seed=0,
        min_adsorbate_separation=1.5,
        occupancy_use_footprint=True,
        occupancy_footprint_scale=1.0,
    )
    ctx = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=True, material_type="slab"
    )
    assert ctx.use_sites and ctx.sites
    near = ctx.sites[0]
    normal = np.asarray(near.normal, dtype=float)
    tangent = np.array([1.0, 0.0, 0.0], dtype=float)
    tangent = tangent - float(np.dot(tangent, normal)) * normal
    if float(np.linalg.norm(tangent)) < 1e-8:
        tangent = np.array([0.0, 1.0, 0.0], dtype=float)
        tangent = tangent - float(np.dot(tangent, normal)) * normal
    tangent = tangent / np.linalg.norm(tangent)
    ads = Atoms("O", positions=[near.xyz + 2.0 * tangent + 0.4 * normal])
    full = slab.copy() + ads

    bulky = make_water()
    pos = bulky.get_positions().copy()
    com = pos.mean(axis=0)
    bulky.set_positions(com + 2.0 * (pos - com))

    info = _spec_grid_info(
        [bulky],
        slab,
        config,
        "O",
        site_context=ctx,
        full_slab=full,
        material_type="slab",
    )
    assert not hasattr(info, "allows_conformer_site")
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = [True, True, False]
    existing_pos, existing_radii = bound_existing_adsorbate_cloud(
        slab, full, cell=cell, pbc=pbc, connectivity_multiplier=1.3
    )
    clearances = _site_footprint_clearances(
        ctx.sites,
        existing_pos,
        existing_radii,
        cell=cell,
        pbc=pbc,
        incoming_radius=incoming_inplane_radius(bulky, footprint_scale=1.0),
    )
    near_i = 0
    assert near_i in info.site_indices
    assert clearances[near_i] < 0.0
    near_band = _site_band_key(ctx.sites[near_i])
    band = [i for i in info.site_indices if _site_band_key(ctx.sites[i]) == near_band]
    band_clear = [float(clearances[i]) for i in band]
    assert near_i in band
    open_clear = [value for value in band_clear if value >= 0.0]
    if open_clear:
        assert band_clear[0] == max(open_clear)
        assert band[0] != near_i
    else:
        assert band_clear[0] == max(band_clear)


def test_incoming_inplane_radius_drops_thickness_axis():
    from scipy.spatial.transform import Rotation

    # Flat molecule in xy: radius ~1.0 with scale 1.0.
    flat = Atoms(
        "CCC",
        positions=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    )
    r = incoming_inplane_radius(flat, footprint_scale=1.0)
    assert 0.9 < r < 1.1

    # Rigidly rotated linear molecule (H2) has exact 0.0 in-plane radius (not ~1e-16 noise).
    rot = Rotation.from_euler("xyz", [27.0, 53.0, 81.0], degrees=True).as_matrix()
    linear = Atoms(
        "H2", positions=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]) @ rot.T
    )
    assert incoming_inplane_radius(linear, footprint_scale=1.0) == 0.0


def test_overlap_recovery_rescues_lateral_clash():
    slab = make_slab()
    z_top = float(np.max(slab.get_positions()[:, 2]))
    pre = Atoms("O", positions=[[2.0, 2.0, z_top + 2.2]])
    full = slab.copy() + pre
    water = make_water().copy()
    # Canonical-ish centered water; finalize will translate via pose abs coords.
    water.set_positions(water.get_positions() - np.mean(water.get_positions(), axis=0))
    config = AdsorptionConfig(
        placement_distance_recovery=True,
        placement_x_range=(-2.0, 2.0),
        placement_y_range=(-2.0, 2.0),
        seed=1,
    )
    pose = _identity_round_pose(
        x_abs=2.0,
        y_abs=2.0,
        z_fraction=0.5,
        z_abs=z_top + 2.2,
    )
    ctx = _PlacementContext(
        pose=pose,
        site=None,
        mat_type="slab",
        surface_ref=z_top,
        source="test",
        use_sites=False,
        rotated_pos=water.get_positions().copy(),
        normal=np.array([0.0, 0.0, 1.0]),
    )
    result, reason = _finalize_placement(
        ctx,
        water,
        full,
        config,
        slab_for_sites=slab,
        allow_distance_recovery=True,
    )
    assert reason is None, f"seeded lateral clash should recover, got {reason}"
    assert result is not None
    adsorbate_ok, descriptor = result
    assert (
        abs(float(descriptor.x_abs) - 2.0) > 1e-3
        or abs(float(descriptor.y_abs) - 2.0) > 1e-3
    ), "overlap recovery should nudge XY away from the clash"
    gate_ok, min_d, gate_reason = check_initial_placement_distance(
        adsorbate_ok, slab, material_type="slab"
    )
    assert gate_ok, (min_d, gate_reason)


def test_clearance_aware_height_raises_protruding_pose():
    """Pairwise contact-solve clears the gate for a tilted protruding chain."""
    from metalsurfer.placement.geometry import (
        _binding_atom_candidates,
        check_initial_placement_distance,
    )
    from metalsurfer.placement.pose import _pose_from_spec

    slab = make_slab()
    config = AdsorptionConfig(num_placements=1, seed=0)
    # Elongated chain; binder-aligned orientation uses O as contact atom.
    chain = Atoms(
        "OCC",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.8, 0.0, 0.0]],
    )
    chain.center()
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert ctx_sites.use_sites and ctx_sites.sites
    spec = make_placement_spec(
        site_type=str(ctx_sites.sites[0].site_type),
        tilt_deg=45.0,
    )
    ctx, pose_fail = _pose_from_spec(
        chain, spec, slab, config, "OCC", site_context=ctx_sites, material_type="slab"
    )
    assert pose_fail is None
    assert ctx is not None
    assert ctx.site is not None
    symbols = list(chain.get_chemical_symbols())
    binders = _binding_atom_candidates(symbols)
    assert binders and binders[0] == 0  # oxygen binder
    n_hat = np.asarray(ctx.normal, dtype=float)
    n_hat = n_hat / np.linalg.norm(n_hat)
    heights = np.asarray(ctx.rotated_pos, dtype=float) @ n_hat
    contact_idx = int(min(binders, key=lambda i: float(heights[i])))
    assert contact_idx == 0
    ads = chain.copy()
    ads.set_positions(
        ctx.rotated_pos
        + np.array([ctx.pose.x_abs, ctx.pose.y_abs, ctx.pose.z_abs], dtype=float)
    )
    ok, _dist, reason = check_initial_placement_distance(
        ads,
        slab,
        min_distance=config.min_initial_distance,
        min_contact_ratio=config.min_contact_ratio,
        material_type="slab",
    )
    assert ok, reason
    # Protruding C atoms sit above the binder along the site normal.
    atom_heights = ads.get_positions() @ n_hat
    assert float(atom_heights[contact_idx]) == pytest.approx(
        float(np.min(atom_heights)), abs=1e-6
    )
    assert float(np.max(atom_heights)) > float(atom_heights[contact_idx]) + 0.2


def test_place_dissociative_two_sites_matches_spec_path():
    from metalsurfer.placement.dissociative import (
        _generate_dissociative_placement_from_spec,
        _place_dissociative_two_sites_with_reason,
    )

    slab = make_slab()
    h2 = make_h2()
    config = AdsorptionConfig(enable_dissociative_placement=True, seed=0)
    pairs = _get_dissociative_site_pairs(
        slab, config, slab_for_sites=slab, material_type="slab"
    )
    assert len(pairs) >= 1
    spec = dissoc_placement_spec()
    via_diss, reason = _generate_dissociative_placement_from_spec(
        h2,
        spec,
        slab,
        config,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert reason is None and via_diss is not None
    placed_a, desc_a = via_diss

    pair = pairs[0]
    site_a = _make_site(
        pair.xyz1,
        normal=pair.normal1,
        slab_indices=(),
        source="dissociative_hollow_pair",
        env_fingerprint=((), (), 0),
    )
    site_b = _make_site(
        pair.xyz2,
        normal=pair.normal2,
        slab_indices=(),
        source="dissociative_hollow_pair",
        env_fingerprint=((), (), 0),
    )
    from metalsurfer.placement import geometry as geom

    shared_n = geom.unit_normal(pair.normal1 + pair.normal2)
    plane_h1 = float(np.dot(site_a.xyz, shared_n))
    plane_h2 = float(np.dot(site_b.xyz, shared_n))
    via_place, place_reason = _place_dissociative_two_sites_with_reason(
        h2,
        [site_a, site_b],
        config=config,
        spec=spec,
        height_override=float(desc_a.z_offset),
        slab=slab,
        slab_for_sites=slab,
        material_type="slab",
        shared_normal=shared_n,
        plane_heights=(plane_h1, plane_h2),
    )
    assert place_reason is None and via_place is not None
    placed_b, _desc_b = via_place
    # Both code paths must realize the identical placement bit-for-bit.
    assert np.allclose(placed_a.get_positions(), placed_b.get_positions(), atol=1e-10)
    assert desc_a.fragment_positions is not None


def test_packing_yield_improves_with_occupancy_prune():
    """In-plane occupancy under coverage drops near-site capacity vs bare slab."""
    slab = make_slab()
    config = AdsorptionConfig(seed=0, min_adsorbate_separation=1.5)
    ctx = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=True, material_type="slab"
    )
    site = ctx.sites[0]
    pre = Atoms(
        "O", positions=[np.asarray(site.xyz, dtype=float) + np.array([0.0, 0.0, 0.4])]
    )
    full = slab.copy() + pre
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = [True, True, False]
    existing_pos, existing_radii = bound_existing_adsorbate_cloud(
        slab, full, cell=cell, pbc=pbc, connectivity_multiplier=1.3
    )
    bare = _filter_sites(ctx.sites, None, cell=cell, pbc=pbc, min_separation=1.5)
    covered_sites = _filter_sites(
        ctx.sites, existing_pos, cell=cell, pbc=pbc, min_separation=1.5
    )
    covered = [
        i
        for i, s in enumerate(ctx.sites)
        if any(np.allclose(s.xyz, cs.xyz) for cs in covered_sites)
    ]
    assert len(covered) < len(bare)
    occupied_idx = next(
        i for i, s in enumerate(ctx.sites) if np.allclose(s.xyz, site.xyz)
    )
    assert occupied_idx not in covered
    # Footprint ranking still scores the occupied anchor worse than survivors.
    clearances = _site_footprint_clearances(
        ctx.sites,
        existing_pos,
        existing_radii,
        cell=cell,
        pbc=pbc,
        incoming_radius=incoming_inplane_radius(make_water(), footprint_scale=0.85),
    )
    assert float(np.max(clearances[covered])) > float(clearances[occupied_idx])


@pytest.mark.parametrize(
    "plugin",
    ["auto", "rolling_probe", "topology"],
)
def test_inplane_occupancy_rejects_overhead_adsorbate(plugin):
    """Adsorbate above an unlifted anchor along the site normal still occupies it."""

    slab = make_slab()
    sites = get_unified_sites(
        slab, material_type="slab", site_generator=plugin, n_jobs=1
    )
    site = next(s for s in sites if s.slab_indices)
    n_hat = np.asarray(site.normal, dtype=float)
    n_hat = n_hat / float(np.linalg.norm(n_hat))
    # Contact-height adsorbate along the site normal: 3D distance is ~2 Å, so a
    # 3D gate would miss it; in-plane MIC must still reject the column.
    existing = np.asarray(site.xyz, dtype=float) + 2.0 * n_hat
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = [True, True, False]
    covered_sites = _filter_sites(
        sites, existing.reshape(1, 3), cell=cell, pbc=pbc, min_separation=1.5
    )
    assert not any(np.allclose(s.xyz, site.xyz) for s in covered_sites)
    # Laterally far site stays available.
    far = next(
        (
            s
            for s in sites
            if float(
                np.linalg.norm(
                    (s.xyz - site.xyz) - np.dot(s.xyz - site.xyz, n_hat) * n_hat
                )
            )
            > 3.0
        ),
        None,
    )
    assert far is not None
    assert any(np.allclose(s.xyz, far.xyz) for s in covered_sites)


def test_filter_sites_by_occupancy_mic_wrap():
    """Occupancy prune must use MIC so a near-boundary adsorbate blocks the wrapped site."""
    from metalsurfer.placement._material import material_aware_pbc

    slab = make_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    # Site just inside +a; existing adsorbate just outside via wrap (near a=0).
    near_hi = _make_site([cell[0, 0] - 0.3, 5.0, 6.0])
    far = _make_site([5.0, 5.0, 6.0])
    existing = np.array([[0.2, 5.0, 6.0]])
    kept = _filter_sites(
        [near_hi, far],
        existing,
        cell=cell,
        pbc=material_aware_pbc("slab"),
        min_separation=1.0,
    )
    assert len(kept) == 1 and np.allclose(kept[0].xyz, far.xyz)
    # Empty existing -> unchanged.
    assert (
        len(
            _filter_sites(
                [near_hi, far],
                np.empty((0, 3)),
                cell=cell,
                pbc=material_aware_pbc("slab"),
                min_separation=1.0,
            )
        )
        == 2
    )


# ---------------------------------------------------------------------------
# Rec 2a — occupancy packing / blocked-site exclusion across material types.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("material_type, factory", MATERIAL_CASES)
def test_occupancy_filter_excludes_near_adsorbate_each_material(material_type, factory):
    """A site near an existing adsorbate is blocked; a free site is kept (per material)."""
    structure = factory()
    cell = np.asarray(structure.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)
    site = _make_site([2.0, 2.0, 5.0], material_type=material_type)
    far = _make_site([8.0, 8.0, 5.0], material_type=material_type)
    existing = np.array([[2.05, 2.05, 5.0]])
    kept = _filter_sites(
        [site, far],
        existing,
        cell=cell,
        pbc=pbc,
        min_separation=2.0,
    )
    assert len(kept) == 1 and np.allclose(kept[0].xyz, far.xyz)
    unchanged = _filter_sites(
        [site, far],
        np.empty((0, 3)),
        cell=cell,
        pbc=pbc,
        min_separation=2.0,
    )
    assert len(unchanged) == 2


@pytest.mark.parametrize("material_type, factory", MATERIAL_CASES)
def test_initial_placement_distance_packs_free_rejects_blocked_each_material(
    material_type, factory
):
    """A real generated placement passes the gate; an overlapping one is blocked."""
    structure = factory()
    config = AdsorptionConfig(seed=0)
    accepted = False
    for _spec, adsorbate, _desc in _generate_placements(
        water_conformers(),
        structure,
        config,
        smiles="O",
        n_desired=8,
        material_type=material_type,
    ):
        ok_free, _, _ = check_initial_placement_distance(
            adsorbate, structure, material_type=material_type
        )
        if ok_free:
            accepted = True
            break
    assert accepted, "expected at least one gate-accepted generated placement"

    blocked = make_water().copy()
    bpos = blocked.get_positions().copy()
    bpos += structure.get_positions()[0]
    blocked.set_positions(bpos)
    blocked.set_cell(structure.get_cell())
    blocked.set_pbc(structure.get_pbc())
    ok_blocked, _, reason_blocked = check_initial_placement_distance(
        blocked, structure, material_type=material_type
    )
    assert not ok_blocked
    assert reason_blocked == "too_close"


# ---------------------------------------------------------------------------
# adsorbates_mutually_disconnected: n-tuplet pairwise adsorbate clearance
# ---------------------------------------------------------------------------


def _water_suffix_at(x_shift: float) -> Atoms:
    """Adsorbate-only water fragment shifted along x (cell-sized slab context)."""
    mol = make_water()
    pos = mol.get_positions().copy()
    pos[:, 0] += x_shift
    mol.set_positions(pos)
    return mol


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("slab_waters_separated", True),
        ("slab_waters_overlapping", False),
        ("slab_water_and_far_o", True),
        ("slab_hh_outside_cutoff", True),
        ("slab_hh_inside_cutoff", False),
        ("slab_hh_pbc_wrap_clash", False),
        ("np_cc_bonded", False),
        ("np_hh_outside_cutoff", True),
    ],
)
def test_adsorbates_mutually_disconnected(case, expected):
    """Pairwise adsorbate connectivity gate across slab PBC and nanoparticle geometries."""
    from ase.data import atomic_numbers, covalent_radii

    slab = make_slab()
    slab_cell = np.asarray(slab.get_cell(), dtype=float)
    r_h = float(covalent_radii[atomic_numbers["H"]])
    r_c = float(covalent_radii[atomic_numbers["C"]])
    hh_cutoff = 1.3 * (2.0 * r_h)

    if case == "slab_waters_separated":
        a, b, cell, mat = (
            _water_suffix_at(3.0),
            _water_suffix_at(7.0),
            slab_cell,
            "slab",
        )
    elif case == "slab_waters_overlapping":
        a, b, cell, mat = (
            _water_suffix_at(5.0),
            _water_suffix_at(5.2),
            slab_cell,
            "slab",
        )
    elif case == "slab_water_and_far_o":
        w = make_water().copy()
        w.positions += np.array(
            [5.0, 5.0, float(np.max(slab.get_positions()[:, 2])) + 2.0]
        )
        a, b, cell, mat = w, Atoms("O", positions=[[0.0, 0.0, 5.0]]), slab_cell, "slab"
    elif case == "slab_hh_outside_cutoff":
        a = Atoms("H", positions=[[10.0, 5.4, 5.7]])
        b = Atoms("H", positions=[[10.0 + hh_cutoff + 0.05, 5.4, 5.7]])
        cell, mat = slab_cell, "slab"
    elif case == "slab_hh_inside_cutoff":
        a = Atoms("H", positions=[[10.0, 5.4, 5.7]])
        b = Atoms("H", positions=[[10.0 + hh_cutoff - 0.05, 5.4, 5.7]])
        cell, mat = slab_cell, "slab"
    elif case == "slab_hh_pbc_wrap_clash":
        a = Atoms("H", positions=[[slab_cell[0, 0] - 0.2, 5.4, 5.7]])
        b = Atoms("H", positions=[[0.2, 5.4, 5.7]])
        cell, mat = slab_cell, "slab"
    elif case == "np_cc_bonded":
        sep = 1.7
        assert sep < 1.3 * (2.0 * r_c)
        a = Atoms("C", positions=[[0.0, 0.0, 0.0]])
        b = Atoms("C", positions=[[sep, 0.0, 0.0]])
        cell, mat = np.eye(3) * 20.0, "nanoparticle"
    else:
        sep = hh_cutoff + 0.05
        assert sep < 1.5
        a = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        b = Atoms("H", positions=[[sep, 0.0, 0.0]])
        cell, mat = np.eye(3) * 20.0, "nanoparticle"

    ratio = _min_covalent_ratio_from_arrays(
        np.asarray(a.positions, dtype=float),
        tabulated_radii(a.get_chemical_symbols(), kind="covalent"),
        np.asarray(b.positions, dtype=float),
        tabulated_radii(b.get_chemical_symbols(), kind="covalent"),
        cell=cell,
        pbc=_pbc_for_cell(mat, cell),
    )
    assert (ratio > 1.3) is expected


def _monoatomic_pair(
    symbol: str,
    separation: float,
    *,
    cell: np.ndarray,
) -> tuple[Atoms, Atoms]:
    a = Atoms(symbol, positions=[[0.0, 0.0, 0.0]], cell=cell)
    b = Atoms(symbol, positions=[[float(separation), 0.0, 0.0]], cell=cell)
    return a, b


@pytest.mark.parametrize("symbol", ["H", "C"])
@pytest.mark.parametrize("multiplier", [1.3, 1.1])
def test_interadsorbate_clearance_lockstep_with_clash_cutoff(symbol, multiplier):
    """Clash bit and sigma shell share one covalent-sum ratio vs multiplier."""
    cell = np.eye(3) * 20.0
    pbc = _pbc_for_cell("nanoparticle", cell)
    rad = tabulated_radii([symbol], kind="covalent")
    r = float(rad[0])
    cutoff = float(multiplier) * (2.0 * r)
    shell = float(_OCCUPANCY_SIGMA_SHELL_SCALE)

    def _clearance(a_atoms: Atoms, b_atoms: Atoms) -> tuple[float, bool, float]:
        ratio = _min_covalent_ratio_from_arrays(
            np.asarray(a_atoms.positions, dtype=float),
            rad,
            np.asarray(b_atoms.positions, dtype=float),
            rad,
            cell=cell,
            pbc=pbc,
        )
        return ratio, ratio > multiplier, occupancy_sigma_scale(ratio, multiplier)

    a, b_at = _monoatomic_pair(symbol, cutoff, cell=cell)
    ratio, disconnected, sigma = _clearance(a, b_at)
    assert ratio == pytest.approx(multiplier)
    assert disconnected is False
    assert sigma == pytest.approx(shell)

    a, b_out = _monoatomic_pair(symbol, cutoff + 0.05, cell=cell)
    ratio, disconnected, sigma = _clearance(a, b_out)
    assert disconnected is True
    assert 1.0 < sigma < shell

    a, b_far = _monoatomic_pair(symbol, shell * cutoff, cell=cell)
    ratio, disconnected, sigma = _clearance(a, b_far)
    assert disconnected is True
    assert ratio == pytest.approx(shell * multiplier)
    assert sigma == pytest.approx(1.0)


def _h_above_slab(slab: Atoms, *, x: float, z_offset: float = 2.0) -> Atoms:
    z_top = float(np.max(slab.get_positions()[:, 2]))
    return Atoms("H", positions=[[float(x), 5.4, z_top + float(z_offset)]])


def test_pose_validation_and_pack_agree_with_clearance_helper():
    """Pose validation and n-tuplet packing match the shared clash decision."""
    slab = make_slab()
    multiplier = 1.3
    cutoff = multiplier * (2.0 * float(tabulated_radii(["H"], kind="covalent")[0]))
    x0 = 5.0
    prior = _h_above_slab(slab, x=x0)
    clash_ads = _h_above_slab(slab, x=x0 + cutoff)
    shell_ads = _h_above_slab(slab, x=x0 + cutoff + 0.05)
    covered = slab + prior
    config = AdsorptionConfig(
        min_initial_distance=0.5,
        connectivity_multiplier=multiplier,
        placement_clash_descent=False,
    )
    assert (
        _validate_posed_adsorbate(
            clash_ads, covered, config, slab_for_sites=slab, material_type="slab"
        )
        == "adsorbate_overlap"
    )
    assert (
        _validate_posed_adsorbate(
            shell_ads, covered, config, slab_for_sites=slab, material_type="slab"
        )
        != "adsorbate_overlap"
    )
    # Default min_initial_distance=1.5 Å acts as a universal floor on pre-adsorbates too (#16).
    default_floor_cfg = AdsorptionConfig(
        connectivity_multiplier=multiplier,
        placement_clash_descent=False,
    )
    assert (
        _validate_posed_adsorbate(
            shell_ads,
            covered,
            default_floor_cfg,
            slab_for_sites=slab,
            material_type="slab",
        )
        == "adsorbate_overlap"
    )

    def _h_winner(x: float, pid: int):
        combined = slab + _h_above_slab(slab, x=x)
        combined.set_cell(slab.get_cell())
        combined.set_pbc(slab.get_pbc())
        return make_screening_result(
            molecule="H",
            placement_id=pid,
            energy_adsorption=-1.0,
            atoms=combined,
            slab_size=len(slab),
            placement_descriptor=make_placement_descriptor(placement_id=pid),
        )

    pack_ctx = _make_packing_context(slab, config, material_type="slab")
    assert (
        _append_to_packed_tuplet(
            [_h_winner(x0, 0)], _h_winner(x0 + cutoff, 1), pack_ctx
        )
        is None
    )
    appended = _append_to_packed_tuplet(
        [_h_winner(x0, 0)], _h_winner(x0 + cutoff + 0.05, 1), pack_ctx
    )
    assert appended is not None
    assert appended.placement_id == 1


def test_porous_wall_overhead_cone_and_void_3d_distance() -> None:
    """Opposite pore wall across a 6 Å cavity is not falsely blocked along +normal."""
    cell = np.diag([20.0, 20.0, 20.0])
    pbc = [True, True, True]
    wall_bottom = _make_site(
        [5.0, 5.0, 2.0],
        site_type="atop",
        slab_indices=(0,),
        material_type="porous",
        source="test",
        env_fingerprint=(("Si",), (), 0),
    )
    wall_opposite = _make_site(
        [5.0, 5.0, 10.0],
        site_type="atop",
        normal=(0.0, 0.0, -1.0),
        slab_indices=(1,),
        material_type="porous",
        source="test",
        env_fingerprint=(("Si",), (), 0),
    )
    void_center = _make_site(
        [5.0, 5.0, 6.0],
        site_type="pore",
        slab_indices=(),
        material_type="porous",
        source="test",
        env_fingerprint=((), (), 0),
        kind="void",
    )
    # Adsorbate placed near bottom wall at z = 3.5 (1.5 Å above bottom, 6.5 Å from top).
    cloud = np.array([[5.0, 5.0, 3.5]], dtype=float)
    sites_test = [wall_bottom, wall_opposite, void_center]
    mask, dists, lat = _sites_clearance_and_anchor_mask(
        sites_test,
        cloud,
        cell=cell,
        pbc=pbc,
        min_separation=2.0,
        need_mic_vecs=True,
    )
    # Bottom wall is blocked (within overhead cone, lateral == 0); opposite wall is open!
    assert not bool(mask[0])
    assert bool(mask[1])
    assert float(dists[2]) == pytest.approx(2.5, abs=1e-9)
    assert lat.shape == (3, 1)
    fp = _footprint_clearances_from_mic(
        sites_test, lat, np.array([0.7], dtype=float), incoming_radius=1.0
    )
    assert float(fp[1]) > 1.0


def test_bound_existing_adsorbate_cloud_retains_physisorbed_slab_guest():
    from metalsurfer.placement.occupancy import bound_existing_adsorbate_cloud

    slab = make_slab(nx=2, ny=2)
    top_idx = int(np.argmax(slab.positions[:, 2]))
    phys_pos = np.array(
        [
            [
                slab.positions[top_idx, 0],
                slab.positions[top_idx, 1],
                float(slab.positions[top_idx, 2]) + 3.2,
            ]
        ],
        dtype=float,
    )
    full = slab + Atoms("C", positions=phys_pos)
    kept_pos, kept_r = bound_existing_adsorbate_cloud(
        slab,
        full,
        cell=np.asarray(slab.cell),
        pbc=list(slab.pbc),
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert kept_pos is not None and len(kept_pos) == 1
    assert kept_r is not None and len(kept_r) == 1


def test_bound_existing_adsorbate_cloud_keeps_flat_chemisorbed_aromatic_ring():
    """Flat-lying aromatic carbons attached to a chemisorbed head stay in the occupancy cloud."""
    from metalsurfer.placement.occupancy import bound_existing_adsorbate_cloud

    slab = make_slab(nx=3, ny=3)
    top_idx = int(np.argmax(slab.positions[:, 2]))
    anchor = slab.positions[top_idx]
    # Chemisorbed O head (~2.0 A above Cu), covalently bonded to flat-lying ring C
    # atoms (~3.0 A above Cu, inside phys_cut), plus a far upright tail C (~5.3 A).
    o_head = anchor + np.array([0.0, 0.0, 2.0])
    c_ring1 = o_head + np.array([1.2, 0.0, 1.0])
    c_ring2 = c_ring1 + np.array([1.3, 0.0, 0.0])
    c_tail = c_ring2 + np.array([0.0, 0.0, 2.3])
    pos = np.vstack([o_head, c_ring1, c_ring2, c_tail])
    full = slab + Atoms("OCCC", positions=pos)
    kept_pos, kept_r = bound_existing_adsorbate_cloud(
        slab,
        full,
        cell=np.asarray(slab.cell),
        pbc=list(slab.pbc),
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert kept_pos is not None and len(kept_pos) == 3
    assert kept_r is not None and len(kept_r) == 3
    np.testing.assert_allclose(kept_pos, np.vstack([o_head, c_ring1, c_ring2]))


def test_normalize_existing_positions_shape_guards():
    """_normalize_existing_positions rejects bad shapes including 1D length != 3."""
    from metalsurfer.placement.occupancy import _normalize_existing_positions

    single = _normalize_existing_positions(np.array([1.0, 2.0, 3.0]))
    assert single.shape == (1, 3)
    np.testing.assert_allclose(single, [[1.0, 2.0, 3.0]])

    for bad in (np.zeros((2, 2)), np.zeros((1, 2, 3)), np.zeros((2,))):
        with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
            _normalize_existing_positions(bad)
