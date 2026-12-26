"""Material-aware PBC and per-material site generation/typing."""

import math

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import (
    calculate_min_distance,
    check_initial_placement_distance,
    enumerate_placement_specs,
    generate_placement_from_spec,
    get_unified_sites,
    material_aware_pbc,
)
from metalsurfer.placement._material import (
    MATERIAL_PBC,
    calculator_pbc_for_atoms,
    material_type_for_placement,
)
from metalsurfer.placement.pose import (
    _finalize_placement,
    generate_placement_from_pose,
)
from metalsurfer.placement.pose.context import _PlacementContext
from metalsurfer.placement.pose.height import _resolve_surface_ref
from metalsurfer.placement.pose.recovery import _recover_distance_failure
from metalsurfer.placement.site_context import (
    SiteContext,
    site_context_for_sampling,
)
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
)

from ..conftest import (
    make_nanoparticle,
    make_placement_spec,
    make_porous_framework,
    make_slab,
    make_water,
    water_conformers,
)
from ._helpers import (
    _LOCAL_SITE_MATERIAL_PARAMS,
    _assert_replay_matches,
    _generate_placements,
    _identity_round_pose,
    _make_site,
)


@pytest.mark.parametrize(
    ("site_material", "expected"),
    [
        (None, "slab"),
        ("porous", "porous"),
        ("nanoparticle", "nanoparticle"),
        ("crystal", ValueError),
    ],
    ids=["no_site", "porous", "nanoparticle", "invalid"],
)
def test_material_type_for_placement(site_material, expected):
    site = (
        None
        if site_material is None
        else _make_site([0.0, 0.0, 1.0], site_type="atop", material_type=site_material)
    )
    if expected is ValueError:
        with pytest.raises(ValueError, match="material_type"):
            material_type_for_placement(site, when_no_site="slab")
    else:
        assert material_type_for_placement(site, when_no_site="slab") == expected


@pytest.mark.parametrize(
    ("material_type", "expected"),
    [
        ("slab", [True, True, False]),
        ("nanoparticle", [False, False, False]),
        ("porous", [True, True, True]),
        ("bulk", ValueError),
        ("crystal", ValueError),
    ],
)
def test_material_aware_pbc(material_type, expected):
    if expected is ValueError:
        with pytest.raises(ValueError, match="material_type"):
            material_aware_pbc(material_type)
    else:
        assert isinstance(MATERIAL_PBC[material_type], tuple)
        assert material_aware_pbc(material_type) == expected


@pytest.mark.parametrize(
    ("symbol", "cell", "pbc", "expected"),
    [
        ("Cu", [5, 5, 20], [True, True, False], [True, True, True]),
        ("Cu", [5, 5, 20], True, [True, True, True]),
        ("Pt", [20, 20, 20], False, [False, False, False]),
    ],
    ids=["slab", "porous", "cluster"],
)
def test_calculator_pbc_for_atoms(symbol, cell, pbc, expected):
    atoms = Atoms(symbol, positions=[[0, 0, 0]], cell=cell, pbc=pbc)
    assert calculator_pbc_for_atoms(atoms) == expected


def test_prepare_atoms_for_calculator_maps_slab_pbc():
    from metalsurfer.workflow.shared import _prepare_atoms_for_calculator

    atoms = Atoms("Cu", positions=[[0, 0, 0]], cell=[5, 5, 20], pbc=[True, True, False])
    _prepare_atoms_for_calculator(atoms, label="test slab")
    assert list(atoms.get_pbc()) == [True, True, True]


def test_slab_placements_are_above_surface_reference():
    slab = make_slab()
    config = AdsorptionConfig(num_placements=50)
    results = _generate_placements(
        water_conformers(), slab, config, smiles="O", n_desired=50
    )
    assert len(results) >= 50
    visited_sites = {spec.site_index for spec, _, _ in results}
    assert len(visited_sites) >= 2, (
        f"slab: expected multi-site coverage, got {sorted(visited_sites)}"
    )
    for _, adsorbate, descriptor in results:
        assert descriptor.surface_ref_z_abs is not None
        assert descriptor.z_abs is not None
        assert descriptor.z_abs >= descriptor.surface_ref_z_abs
        assert descriptor.orientation_type == "round"
        ok, dist, reason = check_initial_placement_distance(
            adsorbate, slab, material_type="slab"
        )
        assert ok, reason
        # z_offset is COM height above surface_ref; min pair distance is 3D and
        # can exceed the normal COM height when contact is lateral (bridge).
        # Flyaways still have dist ≫ contact scale.
        assert dist <= max(float(descriptor.z_offset) + 1.5, 3.0)


@pytest.mark.parametrize(
    "material_type,factory,num_placements,n_desired",
    _LOCAL_SITE_MATERIAL_PARAMS,
)
def test_local_site_material_enumeration_generation_and_reproducibility(
    material_type, factory, num_placements, n_desired
):
    structure = factory()
    config = AdsorptionConfig(
        num_placements=num_placements,
        reject_vdw_overlaps=True,
    )
    conformers = water_conformers()
    results = _generate_placements(
        conformers,
        structure,
        config,
        smiles="O",
        n_desired=n_desired,
        material_type=material_type,
    )
    # Pores lead each round-robin pass, then a hollow. This framework cannot
    # clear those hollows, so about half of a 12-pose draw is rejected.
    min_ok = (
        5 if material_type == "porous" else max(10, int(math.ceil(0.7 * n_desired)))
    )
    assert len(results) >= min_ok, (
        f"{material_type}: expected >= {min_ok}/{n_desired} successes, got {len(results)}"
    )
    visited_sites = {spec.site_index for spec, _, _ in results}
    assert len(visited_sites) >= 2, (
        f"{material_type}: expected multi-site coverage, got {sorted(visited_sites)}"
    )
    for _spec, adsorbate_i, desc in results:
        ok, dist, reason = check_initial_placement_distance(
            adsorbate_i,
            structure,
            reject_vdw_overlaps=True,
            material_type=material_type,
        )
        assert ok, f"{material_type} placement failed contact gate: {reason}"
        if material_type == "porous":
            # Porous keeps a fractional window (no contact-solve); min framework
            # distance is not COM-along-normal, so use an absolute flyaway cap.
            assert dist <= 4.0, (
                f"porous adsorbate–framework distance out of band: {dist:.3f}"
            )
        else:
            # Contact-solved: contact-atom min distance stays near COM height.
            assert dist <= float(desc.z_offset) + 0.5, (
                f"{material_type} adsorbate–surface distance out of band: "
                f"dist={dist:.3f} z_offset={desc.z_offset:.3f}"
            )
        ok, _, reason = check_initial_placement_distance(
            adsorbate_i,
            structure,
            reject_vdw_overlaps=True,
            vdw_overlap_scale=1.0,
            material_type=material_type,
        )
        assert ok, f"{material_type} placement has VDW clashes: {reason}"
        assert desc.surface_ref_z_abs is not None and np.isfinite(
            desc.surface_ref_z_abs
        )
        assert desc.z_abs is not None and np.isfinite(desc.z_abs)
        assert desc.orientation_type == "round"

    spec, adsorbate, descriptor = results[0]
    _assert_replay_matches(
        "spec",
        adsorbate,
        descriptor,
        spec,
        conformers,
        structure,
        config,
        material_type=material_type,
    )
    _assert_replay_matches(
        "pose",
        adsorbate,
        descriptor,
        spec,
        conformers,
        structure,
        config,
        material_type=material_type,
    )


@pytest.mark.parametrize(
    "material_type,factory,num_placements,n_desired",
    _LOCAL_SITE_MATERIAL_PARAMS,
)
def test_local_site_material_placement_center_matches_site_geometry(
    material_type, factory, num_placements, n_desired
):
    structure = factory()
    config = AdsorptionConfig(
        num_placements=num_placements,
        # Recovery can laterally nudge abs coords away from pure site+offset.
        placement_distance_recovery=False,
    )
    conformers = water_conformers()
    # Match production sampling catalog (clustered ± symmetry), not unique-only.
    site_ctx = site_context_for_sampling(
        structure, config, None, material_type=material_type
    )
    unique_sites, use_sites = site_ctx.sites, site_ctx.use_sites
    assert use_sites and len(unique_sites) > 0

    specs = enumerate_placement_specs(
        conformers,
        structure,
        config,
        "O",
        n_desired=n_desired,
        material_type=material_type,
    )
    n_matched = 0
    for spec in specs:
        result = generate_placement_from_spec(
            spec,
            conformers,
            structure,
            config,
            smiles="O",
            material_type=material_type,
        )
        if result is None or spec.site_index < 0:
            continue
        _, descriptor = result
        site = unique_sites[spec.site_index]
        n_hat = np.asarray(site.normal, dtype=float)
        n_hat = n_hat / float(np.linalg.norm(n_hat))
        surface_ref, is_local = _resolve_surface_ref(site, structure, material_type)
        assert is_local
        base = np.asarray(site.xyz, dtype=float)
        if material_type == "nanoparticle":
            # Absolute height above coordinating metals; site supplies lateral pos.
            target_h = float(surface_ref) + float(descriptor.z_offset)
            expected = base + (target_h - float(np.dot(base, n_hat))) * n_hat
            if site.slab_indices:
                metal_h = float(
                    np.max(structure.get_positions()[list(site.slab_indices)] @ n_hat)
                )
                assert surface_ref == pytest.approx(metal_h, abs=1e-9)
        else:
            expected = base + float(descriptor.z_offset) * n_hat
            assert surface_ref == pytest.approx(float(np.dot(base, n_hat)), abs=1e-9)
        got = np.array(
            [descriptor.x_abs, descriptor.y_abs, descriptor.z_abs], dtype=float
        )
        np.testing.assert_allclose(got, expected, atol=1e-9)

        assert descriptor.surface_ref_z_abs == pytest.approx(surface_ref, abs=1e-9)
        assert float(np.dot(got, n_hat)) == pytest.approx(
            float(descriptor.surface_ref_z_abs) + float(descriptor.z_offset),
            abs=1e-9,
        )
        n_matched += 1

    assert n_matched >= min(5, max(1, n_desired // 2)), (
        f"Expected multiple successful {material_type} site-based placements, "
        f"got {n_matched}"
    )


def test_porous_clustered_sites_prefer_pores_first():
    """Open pore sites are ordered ahead of wall-adjacent sites after clustering."""
    porous = make_porous_framework()
    raw = get_unified_sites(porous, material_type="porous")
    sites = _cluster_equivalent_sites(
        raw, np.asarray(porous.get_cell(), dtype=float), tolerance=0.05
    )
    pore_indices = [i for i, s in enumerate(sites) if s.site_type == "pore"]
    assert pore_indices, "SiO₂ porous fixture must expose pore-classified sites"
    non_pore_indices = [i for i, s in enumerate(sites) if s.site_type != "pore"]
    assert non_pore_indices
    assert max(pore_indices) < min(non_pore_indices)
    # Within pores, larger free-volume (nn_distance) comes first.
    pore_nns = [
        float(s.nn_distance) if s.nn_distance is not None else -1.0
        for s in sites
        if s.site_type == "pore"
    ]
    assert pore_nns == sorted(pore_nns, reverse=True)


@pytest.mark.parametrize(
    "material_type,fail_reason,expect_raise",
    [
        ("nanoparticle", "too_close", True),
        ("nanoparticle", "too_far", False),
        ("porous", "too_close", False),
        ("porous", "too_far", True),
    ],
)
def test_local_site_distance_recovery_height_direction(
    material_type, fail_reason, expect_raise, monkeypatch
):
    """Wall-near raises on too_close / lowers on too_far; pores invert that."""
    structure = (
        make_nanoparticle()
        if material_type == "nanoparticle"
        else make_porous_framework()
    )
    water = make_water()
    pos = water.get_positions().copy()
    pos -= pos.mean(axis=0)
    sites = get_unified_sites(structure, material_type=material_type)
    if material_type == "porous":
        site = next(s for s in sites if s.site_type == "pore")
    else:
        site = sites[0]
    n_hat = np.asarray(site.normal, dtype=float)
    n_hat = n_hat / float(np.linalg.norm(n_hat))
    surface_ref, _ = _resolve_surface_ref(site, structure, material_type)
    zf0 = 0.4
    center = np.asarray(site.xyz, dtype=float) + 2.0 * n_hat
    pose = _identity_round_pose(
        x_abs=float(center[0]),
        y_abs=float(center[1]),
        z_abs=float(center[2]),
        z_fraction=zf0,
        site_type=site.site_type,
    )
    ctx = _PlacementContext(
        pose=pose,
        site=site,
        mat_type=material_type,
        surface_ref=float(surface_ref),
        source="test",
        use_sites=True,
        rotated_pos=pos,
        z_base_lo=0.5,
        z_base_hi=3.5,
        normal=n_hat,
        # Interval around the posed COM so recovery can move either way and
        # z_fraction round-trips the nudged height.
        com_lo=float(np.dot(center, n_hat)) - 1.5,
        com_nominal=float(np.dot(center, n_hat)),
        com_hi=float(np.dot(center, n_hat)) + 1.5,
    )

    # Inject a measured violation so direction is tested without relying on
    # accidental geometry at the site.
    if fail_reason == "too_close":
        monkeypatch.setattr(
            "metalsurfer.placement.pose.recovery._contact_penetration_detail",
            lambda *a, **k: (0.5, 1.0, 1.0),
        )
        max_initial = None
    else:
        monkeypatch.setattr(
            "metalsurfer.placement.pose.recovery._contact_penetration_detail",
            lambda *a, **k: (5.0, 0.0, 1.0),
        )
        max_initial = 3.0
    monkeypatch.setattr(
        "metalsurfer.placement.pose.recovery._validate_posed_adsorbate",
        lambda *args, **kwargs: None,
    )
    config = AdsorptionConfig(
        placement_distance_recovery=True,
        placement_clash_descent=False,
        placement_x_range=(0.0, 0.0),
        placement_y_range=(0.0, 0.0),
        max_initial_distance=max_initial,
    )
    new_ctx, reason = _recover_distance_failure(
        ctx, water.copy(), structure, config, fail_reason
    )
    assert reason is None
    zf_final = float(new_ctx.pose.z_fraction)
    assert abs(zf_final - zf0) > 1e-6
    if expect_raise:
        assert zf_final > zf0
    else:
        assert zf_final < zf0
    new_center = np.array(
        [new_ctx.pose.x_abs, new_ctx.pose.y_abs, new_ctx.pose.z_abs], dtype=float
    )
    delta_along_n = float(np.dot(new_center - center, n_hat))
    if expect_raise:
        assert delta_along_n > 0.0
    else:
        assert delta_along_n < 0.0


def test_resolve_surface_ref_uses_local_supports_not_lifted_vertex():
    """Local support planes win over lifted site vertices across materials; empty supports fall back."""
    from metalsurfer.placement.pose.height import _framework_plane_height

    # Stepped slab: lower-terrace support at z=2.7, higher terrace at z=5.4.
    positions = [
        [ix * 2.7, iy * 2.7, z]
        for ix in range(3)
        for iy in range(3)
        for z in (0.0, 2.7)
    ] + [[ix * 2.7, 0.0, 5.4] for ix in range(3)]
    stepped = Atoms(
        symbols=["Ru"] * len(positions),
        positions=positions,
        cell=[8.1, 8.1, 20.0],
        pbc=[True, True, True],
    )
    assert float(stepped.positions[1][2]) == pytest.approx(2.7)
    site_low = _make_site([0.0, 0.0, 3.5], slab_indices=(1,))
    ref_low, is_local = _resolve_surface_ref(site_low, stepped, "slab")
    assert is_local is True
    assert ref_low == pytest.approx(2.7, abs=1e-9)
    assert ref_low < float(site_low.xyz[2]) - 0.5

    # Nanoparticle with lifted rolling_probe vertex: support max wins over site.xyz.
    np_pos = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.7, 0.0], [1.0, 0.6, 1.5]],
        dtype=float,
    )
    cluster = Atoms("Pt4", positions=np_pos, cell=[8.0, 8.0, 8.0], pbc=False)
    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    np_site = _make_site(
        [1.0, 0.6, 3.0],
        source="rolling_probe",
        normal=n_hat,
        slab_indices=(0, 1, 2),
        material_type="nanoparticle",
    )
    fw = _framework_plane_height(np_site, np_pos, n_hat, reduce="max")
    assert fw == pytest.approx(0.0, abs=1e-9)
    ref_np, is_local_np = _resolve_surface_ref(np_site, cluster, "nanoparticle")
    assert is_local_np and ref_np == pytest.approx(fw, abs=1e-9)
    assert ref_np < float(np_site.xyz[2]) - 1.0

    # Empty supports (void/pore): fall back to the site vertex projection.
    pore = _make_site(
        [1.0, 0.6, 3.0],
        site_type="pore",
        source="voronoi",
        normal=n_hat,
        slab_indices=(),
        material_type="porous",
    )
    ref_pore, _ = _resolve_surface_ref(pore, cluster, "porous")
    assert ref_pore == pytest.approx(float(np.dot(pore.xyz, n_hat)), abs=1e-9)


def test_generate_placement_from_pose_respects_slab_for_sites():
    """Pose replay must use bare-substrate surface_ref under saturation coverage."""
    slab = make_slab()
    slab_top = float(np.max(slab.get_positions()[:, 2]))
    existing = Atoms("O", positions=[[5.0, 5.0, slab_top + 8.0]])
    covered = slab + existing
    covered.set_cell(slab.get_cell())
    covered.set_pbc(slab.get_pbc())

    site = _make_site([5.0, 5.0, slab_top], site_type="atop", slab_indices=(0,))
    site_context = SiteContext(sites=[site], use_sites=True, source="test")
    config = AdsorptionConfig()
    adsorbate = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    pose = _identity_round_pose(
        x_abs=5.0, y_abs=5.0, z_fraction=0.5, z_abs=slab_top + 2.5
    )
    result = generate_placement_from_pose(
        pose,
        [adsorbate],
        covered,
        config,
        site_context=site_context,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert result is not None
    _, descriptor = result
    # Local site frame: support-plane height of the coordinating atom, not the
    # global slab top (pre-adsorbates on the covered slab are irrelevant).
    support_h = float(slab.get_positions()[0, 2])
    assert descriptor.surface_ref_z_abs == pytest.approx(support_h)


def test_saturation_placement_height_uses_reference_slab():
    """Saturation placement should not anchor new molecules above old adsorbates."""
    slab = make_slab()
    slab_top = float(np.max(slab.get_positions()[:, 2]))
    top_index = int(np.argmax(slab.get_positions()[:, 2]))
    site_xy = slab.get_positions()[top_index, :2]
    site_context = SiteContext(
        sites=[
            _make_site(
                [site_xy[0], site_xy[1], slab_top],
                site_type="atop",
                slab_indices=(top_index,),
            )
        ],
        use_sites=True,
        source="test",
    )
    existing_adsorbate_top = slab_top + 10.0
    existing_adsorbate = Atoms(
        "C",
        positions=[
            [slab.cell[0, 0] / 2.0, slab.cell[1, 1] / 2.0, existing_adsorbate_top]
        ],
    )
    full_slab = slab + existing_adsorbate
    full_slab.set_cell(slab.get_cell())
    full_slab.set_pbc(slab.get_pbc())

    config = AdsorptionConfig(device="cpu")
    adsorbate = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    spec = make_placement_spec()

    reference_result = generate_placement_from_spec(
        spec,
        [adsorbate],
        full_slab,
        config,
        site_context=site_context,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert reference_result is not None
    _, reference_descriptor = reference_result
    assert reference_descriptor.surface_ref_z_abs == pytest.approx(slab_top)
    assert reference_descriptor.z_abs == pytest.approx(
        slab_top + reference_descriptor.z_offset
    )

    # Local site frame: support indices still resolve to substrate atoms even
    # when the covered slab is passed without slab_for_sites (global max z is
    # no longer used for surface_ref).
    full_slab_result = generate_placement_from_spec(
        spec,
        [adsorbate],
        full_slab,
        config,
        site_context=site_context,
        material_type="slab",
    )
    assert full_slab_result is not None
    _, full_slab_descriptor = full_slab_result
    assert full_slab_descriptor.surface_ref_z_abs == pytest.approx(slab_top)


def test_saturation_placement_without_site_context_uses_reference_slab():
    """Without an explicit site_context, sites are enumerated from slab_for_sites."""
    slab = make_slab()
    slab_top = float(np.max(slab.get_positions()[:, 2]))
    existing_adsorbate_top = slab_top + 10.0
    existing_adsorbate = Atoms(
        "C",
        positions=[
            [slab.cell[0, 0] / 2.0, slab.cell[1, 1] / 2.0, existing_adsorbate_top]
        ],
    )
    full_slab = slab + existing_adsorbate
    full_slab.set_cell(slab.get_cell())
    full_slab.set_pbc(slab.get_pbc())

    config = AdsorptionConfig(device="cpu")
    adsorbate = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    spec = make_placement_spec()

    result = generate_placement_from_spec(
        spec,
        [adsorbate],
        full_slab,
        config,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert result is not None
    _, descriptor = result
    assert descriptor.surface_ref_z_abs == pytest.approx(slab_top)


def test_distance_recovery_rescues_too_close_placement():
    """Height recovery should accept a placement that starts too close."""
    slab = make_slab()
    water = make_water()
    pos = water.get_positions().copy()
    pos -= pos.mean(axis=0)
    surface_z = float(np.max(slab.get_positions()[:, 2]))
    pose = _identity_round_pose(
        x_abs=5.0, y_abs=5.0, z_fraction=0.0, z_abs=surface_z + 0.35
    )
    ctx = _PlacementContext(
        pose=pose,
        site=None,
        mat_type="slab",
        surface_ref=surface_z,
        source="test",
        use_sites=False,
        rotated_pos=pos,
        z_base_lo=0.5,
        z_base_hi=3.5,
        normal=np.array([0.0, 0.0, 1.0]),
    )

    fail, reason = _finalize_placement(
        ctx,
        water.copy(),
        slab,
        AdsorptionConfig(placement_distance_recovery=False),
        allow_distance_recovery=True,
    )
    assert fail is None
    assert reason == "too_close"

    ok, ok_reason = _finalize_placement(
        ctx,
        water.copy(),
        slab,
        AdsorptionConfig(placement_distance_recovery=True),
        allow_distance_recovery=True,
    )
    assert ok is not None, ok_reason
    adsorbate_ok, descriptor = ok
    # Height nudge raises z_fraction; clash-only rescue may keep z_fraction at 0.
    assert descriptor.z_abs is not None
    assert float(descriptor.z_abs) > surface_z + 0.35
    gate_ok, min_d, gate_reason = check_initial_placement_distance(
        adsorbate_ok, slab, material_type="slab"
    )
    assert gate_ok, (min_d, gate_reason)


def test_distance_recovery_height_only_when_xy_disabled():
    """Zero XY ranges still allow height recovery without lateral drift."""
    slab = make_slab()
    water = make_water()
    pos = water.get_positions().copy()
    pos -= pos.mean(axis=0)
    surface_z = float(np.max(slab.get_positions()[:, 2]))
    pose = _identity_round_pose(
        x_abs=5.0, y_abs=5.0, z_fraction=0.0, z_abs=surface_z + 0.35
    )
    ctx = _PlacementContext(
        pose=pose,
        site=None,
        mat_type="slab",
        surface_ref=surface_z,
        source="test",
        use_sites=False,
        rotated_pos=pos,
        z_base_lo=0.5,
        z_base_hi=3.5,
        normal=np.array([0.0, 0.0, 1.0]),
    )
    config = AdsorptionConfig(
        placement_distance_recovery=True,
        placement_clash_descent=True,
        placement_x_range=(0.0, 0.0),
        placement_y_range=(0.0, 0.0),
    )
    result, reason = _finalize_placement(
        ctx, water.copy(), slab, config, allow_distance_recovery=True
    )
    assert result is not None, reason
    adsorbate_ok, descriptor = result
    assert descriptor.x_abs == pytest.approx(5.0, abs=1e-9)
    assert descriptor.y_abs == pytest.approx(5.0, abs=1e-9)
    assert float(descriptor.z_abs) > surface_z + 0.35
    gate_ok, min_d, gate_reason = check_initial_placement_distance(
        adsorbate_ok, slab, material_type="slab"
    )
    assert gate_ok, (min_d, gate_reason)


# ---------------------------------------------------------------------------
# Rec 2d / 2e — material-aware MIC path + non-auto porous site classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "material_type, factory",
    [("nanoparticle", make_nanoparticle), ("porous", make_porous_framework)],
)
def test_material_aware_distance_checks_pbc(material_type, factory):
    """calculate_min_distance honours the material PBC (off for NP, full for porous)."""
    structure = factory()
    cell = np.asarray(structure.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)
    p1 = np.array([[0.5, 0.5, 5.0]])
    p2 = np.array([[cell[0, 0] - 0.5, cell[1, 1] - 0.5, 5.0]])
    d = calculate_min_distance(p1, p2, cell=cell, use_pbc=True, pbc=pbc)
    euclidean = float(np.linalg.norm(p2[0] - p1[0]))
    if material_type == "nanoparticle":
        # No PBC: Euclidean distance across the large cell (no MIC wrap).
        assert d == pytest.approx(euclidean, abs=1e-6)
    else:
        # Fully periodic, orthogonal cell: opposite-face points offset by 1 Å
        # along a and b are MIC-adjacent at exactly sqrt(2) Å.
        assert d == pytest.approx(float(np.sqrt(2.0)), abs=1e-9)
