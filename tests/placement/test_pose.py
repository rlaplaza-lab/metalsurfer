"""Pose finalization, replay, and validation."""

import numpy as np
import pytest
from ase import Atoms

from metalsurfer._geom_pbc import (
    cart_to_frac,
    slab_normal,
    slab_outward_normal,
    slab_plane_projectors,
)
from metalsurfer.config import AdsorptionConfig
from metalsurfer.ml.features import (
    FEATURE_NAMES,
    extract_features,
    placement_pose_from_features,
)
from metalsurfer.ml.schema import PlacementRecord
from metalsurfer.models import PlacementPose, PlacementSpec
from metalsurfer.placement import (
    enumerate_placement_specs,
    generate_placement_from_spec,
    generate_placement_from_spec_with_reason,
)
from metalsurfer.placement._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _FRAME_REF_ALIGNMENT_DOT_THRESHOLD,
)
from metalsurfer.placement._material import material_aware_pbc
from metalsurfer.placement.geometry import (
    calculate_contact_quality,
    check_initial_contact_quality,
)
from metalsurfer.placement.pose import (
    _pose_from_spec,
    _PoseBatchCache,
    generate_placement_from_pose,
)
from metalsurfer.placement.pose.checks import _validate_posed_adsorbate
from metalsurfer.placement.pose.context import _HeightInterval, _PlacementContext
from metalsurfer.placement.pose.height import (
    _allowed_clearances,
    _com_height_from_z_fraction,
    _contact_frame,
    _contact_shell_indices,
    _feasible_height_interval,
    _height_interval_family_key,
    _wall_cleared_bounds_from_frame,
    _z_fraction_from_com_height,
)
from metalsurfer.placement.pose.recovery import _apply_lateral_offset
from metalsurfer.placement.site_context import (
    _get_unique_sites_for_specs,
)
from metalsurfer.placement.site_types import Site
from metalsurfer.surface_prep import apply_surface_constraints

from ..conftest import (
    adsorption_config_factory,
    make_ethanol,
    make_porous_framework,
    make_slab,
    make_water,
    place_adsorbate_above_slab,
    water_conformers,
)
from ._helpers import (
    _assert_replay_matches,
    _first_successful_placement,
    _make_site,
    _tilted_make_slab,
)


def _pairwise_contact_com_height(
    rotated_pos,
    symbols,
    *,
    site_xyz,
    place_normal,
    slab_positions,
    slab_symbols,
    cell,
    pbc,
    config,
    clearance=None,
):
    """Test helper mirroring production contact height via frame + clearances."""
    frame = _contact_frame(
        rotated_pos,
        site_xyz=site_xyz,
        place_normal=place_normal,
        slab_positions=slab_positions,
        cell=cell,
        pbc=pbc,
    )
    if frame.empty:
        return frame.base_h
    allowed = _allowed_clearances(symbols, slab_symbols, config, clearance)
    bounds = _wall_cleared_bounds_from_frame(frame, allowed)
    assert bounds is not None
    return bounds[0]


def test_validate_initial_placement_geometry_with_strict_config():
    """check_initial_contact_quality should accept good contact under strict config."""
    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=2.0, y_shift=2.0
    )

    # max_closest_approach: max allowed closest-approach distance
    config = AdsorptionConfig(
        strict_initial_placement=True,
        min_contact_atoms=1,
        max_closest_approach=3.0,
        contact_covalent_scale=1.35,
    )
    assert config.max_closest_approach == 3.0

    ok, reason = check_initial_contact_quality(
        water,
        slab,
        strict_initial_placement=config.strict_initial_placement,
        require_multiple_contact=config.require_multiple_contact,
        max_closest_approach=float(config.max_closest_approach),
        min_contact_atoms=int(config.min_contact_atoms),
        contact_covalent_scale=config.contact_covalent_scale,
        material_type="slab",
    )
    assert ok, f"Should pass strict validation with good contact: {reason}"
    assert reason == "placement_geometry_valid"


def test_validate_initial_placement_geometry_rejects_poor_contact():
    """check_initial_contact_quality should reject poor contact placements."""
    slab = make_slab()
    water = make_water().copy()

    # Place water far away
    pos = water.get_positions()
    pos[:, 2] += float(np.max(slab.get_positions()[:, 2])) + 5.0
    water.set_positions(pos)
    water.set_cell(slab.get_cell())
    water.set_pbc(slab.get_pbc())

    config = AdsorptionConfig(
        strict_initial_placement=True,
        max_closest_approach=3.0,
        contact_covalent_scale=1.35,
        min_contact_atoms=3,  # Require 3 contacting atoms
    )

    ok, reason = check_initial_contact_quality(
        water,
        slab,
        strict_initial_placement=config.strict_initial_placement,
        require_multiple_contact=config.require_multiple_contact,
        max_closest_approach=float(config.max_closest_approach),
        min_contact_atoms=int(config.min_contact_atoms),
        contact_covalent_scale=config.contact_covalent_scale,
        material_type="slab",
    )
    assert not ok, "Should reject placement with poor contact"
    assert reason in {
        "contact_distance_too_large",
        "insufficient_contact_atoms",
    }


def test_require_multiple_contact_rejects_single_contact():
    """A monoatomic adsorbate can have at most one contacting atom → reject."""
    slab = make_slab()
    mono = Atoms("He", positions=[[2.0, 2.0, 0.0]])
    pos = mono.get_positions().copy()
    pos[:, 2] += float(np.max(slab.get_positions()[:, 2])) + 2.0
    mono.set_positions(pos)
    mono.set_cell(slab.get_cell())
    mono.set_pbc(slab.get_pbc())

    ok, reason = check_initial_contact_quality(
        mono,
        slab,
        strict_initial_placement=False,
        require_multiple_contact=True,
        max_closest_approach=3.5,
        min_contact_atoms=1,
        contact_covalent_scale=1.35,
        material_type="slab",
    )
    assert not ok
    assert reason == "insufficient_contact_atoms"


def test_require_multiple_contact_accepts_multi_atom_contact():
    """Water placed for multi-atom contact should pass require_multiple_contact."""
    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.0, x_shift=2.0, y_shift=2.0
    )

    metrics = calculate_contact_quality(
        water, slab, contact_covalent_scale=1.35, material_type="slab"
    )
    assert int(metrics["num_contacting_atoms"]) >= 2, metrics

    ok, reason = check_initial_contact_quality(
        water,
        slab,
        strict_initial_placement=False,
        require_multiple_contact=True,
        max_closest_approach=3.5,
        min_contact_atoms=1,
        contact_covalent_scale=1.35,
        material_type="slab",
    )
    assert ok, reason
    assert reason == "placement_geometry_valid"


def test_saturation_finalize_rejects_adsorbate_overlap():
    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=2.0, y_shift=2.0
    )
    covered = slab + water

    # New adsorbate coincident with pre-adsorbed water → adsorbate_overlap.
    clash = water.copy()
    config = AdsorptionConfig()
    reason = _validate_posed_adsorbate(
        clash, covered, config, slab_for_sites=slab, material_type="slab"
    )
    assert reason == "adsorbate_overlap"

    # Far from prior adsorbate but above substrate → not adsorbate_overlap.
    far = water.copy()
    far_pos = far.get_positions().copy()
    far_pos[:, 0] += 6.0
    far_pos[:, 1] += 6.0
    far.set_positions(far_pos)
    reason_far = _validate_posed_adsorbate(
        far, covered, config, slab_for_sites=slab, material_type="slab"
    )
    assert reason_far != "adsorbate_overlap"


def test_validate_posed_adsorbate_uses_material_pbc():
    """Disconnect check uses material-aware PBC and the substrate cell under coverage."""
    slab = make_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=0.2, y_shift=0.2
    )
    # Place a second water across the +a periodic boundary (~0.4 A MIC overlap, far in Cartesian).
    shifted = water.copy()
    shifted.positions[:, 0] += float(cell[0, 0]) - 0.4
    covered = slab + water
    config = AdsorptionConfig()
    assert (
        _validate_posed_adsorbate(
            shifted, covered, config, slab_for_sites=slab, material_type="slab"
        )
        == "adsorbate_overlap"
    )
    assert (
        _validate_posed_adsorbate(
            shifted, covered, config, slab_for_sites=slab, material_type="nanoparticle"
        )
        != "adsorbate_overlap"
    )


def test_strict_initial_placement_e2e_reason():
    slab = make_slab()
    config = AdsorptionConfig(
        num_conformers=1,
        num_placements=12,
        seed=1,
        strict_initial_placement=True,
        min_initial_distance=0.3,
        contact_covalent_scale=1.35,
        max_closest_approach=0.5,
        min_contact_atoms=1,
    )
    conformers = [make_water()]
    specs = enumerate_placement_specs(
        conformers, slab, config, "O", 12, seed=1, material_type="slab"
    )
    reasons = set()
    for spec in specs:
        _result, reason = generate_placement_from_spec_with_reason(
            spec, conformers, slab, config, smiles="O", material_type="slab"
        )
        if reason is not None:
            reasons.add(reason)
    assert reasons
    assert any(
        r
        in {
            "too_close",
            "too_far",
            "vdw_overlap",
            "distance_check_failed",
            "contact_distance_too_large",
            "insufficient_contact_atoms",
            "no_sites_found",
        }
        for r in reasons
    )
    assert "initial_distance_or_site_constraints" not in reasons


@pytest.mark.parametrize("mode", ["spec", "pose"])
def test_slab_replay_reproduces_positions(mode):
    slab = make_slab()
    config = adsorption_config_factory(num_placements=10)
    conformers = water_conformers()
    spec, result = _first_successful_placement(
        conformers, slab, config, "O", n_desired=10
    )
    assert spec is not None and result is not None
    adsorbate, descriptor = result
    _assert_replay_matches(mode, adsorbate, descriptor, spec, conformers, slab, config)


def test_rotated_slab_pose_round_trip():
    slab = make_slab()
    cell = np.array(slab.get_cell(), dtype=float)
    rot = np.array(
        [[0.866, -0.5, 0.0], [0.5, 0.866, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    cell[:3] = rot @ cell[:3]
    slab.set_cell(cell)
    config = adsorption_config_factory(num_placements=20)
    spec, result = _first_successful_placement(
        water_conformers(), slab, config, "O", n_desired=20
    )
    assert spec is not None and result is not None
    adsorbate, descriptor = result
    _assert_replay_matches(
        "pose", adsorbate, descriptor, spec, water_conformers(), slab, config
    )


def test_tilted_slab_pose_round_trip():
    """Slab tilted so the surface normal is not Cartesian +z."""
    slab = _tilted_make_slab()
    config = adsorption_config_factory(num_placements=20)
    spec, result = _first_successful_placement(
        water_conformers(), slab, config, "O", n_desired=20
    )
    assert spec is not None and result is not None
    adsorbate, descriptor = result
    _assert_replay_matches(
        "pose", adsorbate, descriptor, spec, water_conformers(), slab, config
    )


def test_generate_placement_from_spec_invalid_conformer_index():
    slab = make_slab()
    config = AdsorptionConfig()
    water = make_water()
    spec = PlacementSpec(
        conformer_index=3,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=0,
        site_type="atop",
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    result, reason = generate_placement_from_spec_with_reason(
        spec, [water], slab, config, material_type="slab"
    )
    assert result is None
    assert reason == "invalid_conformer_index"


@pytest.mark.parametrize(
    "mol_factory, smiles, n_desired, extra_cfg",
    [
        (make_ethanol, "CCO", 20, {}),
        (make_water, "O", 24, {}),
    ],
)
def test_placement_specs_deterministic_across_runs(
    mol_factory, smiles, n_desired, extra_cfg
):
    """Same seed → identical specs; different seed → different enumeration."""
    slab = make_slab()
    mol = mol_factory()
    cfg_kwargs = {
        "num_placements": n_desired,
        "seed": 7,
        **extra_cfg,
    }
    specs_a = enumerate_placement_specs(
        [mol],
        slab,
        AdsorptionConfig(**cfg_kwargs),
        smiles,
        n_desired=n_desired,
        material_type="slab",
    )
    specs_b = enumerate_placement_specs(
        [mol],
        slab,
        AdsorptionConfig(**cfg_kwargs),
        smiles,
        n_desired=n_desired,
        material_type="slab",
    )
    specs_c = enumerate_placement_specs(
        [mol],
        slab,
        AdsorptionConfig(**{**{**cfg_kwargs, "seed": 99}}),
        smiles,
        n_desired=n_desired,
        material_type="slab",
    )
    assert specs_a == specs_b
    assert specs_a != specs_c


def test_molecular_ml_features_encode_absolute_pose():
    """BO features are the initial-pose replay ingredients (COM + quat + conformer).

    Distinct placements must yield distinct feature vectors, including those that
    differ only by an in-plane lattice translation.
    """
    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(num_placements=48, seed=0)
    specs = enumerate_placement_specs(
        [water], slab, config, "O", n_desired=48, material_type="slab"
    )
    feature_rows: list[tuple[float, ...]] = []
    x_abs_values: list[float] = []
    for spec in specs:
        generated = generate_placement_from_spec(
            spec, [water], slab, config, material_type="slab"
        )
        if generated is None:
            continue
        _, descriptor = generated
        assert descriptor.fragment_positions is None
        record = PlacementRecord.from_descriptor(
            descriptor,
            molecule="water",
            smiles="O",
            material_type="slab",
        )
        feats = extract_features(record)
        assert list(feats.keys()) == FEATURE_NAMES
        assert "x" in feats and "y" in feats
        assert "fragment_positions" not in feats
        feature_rows.append(tuple(round(feats[name], 10) for name in FEATURE_NAMES))
        x_abs_values.append(float(descriptor.x_abs))
    assert len(FEATURE_NAMES) == 8
    assert len(feature_rows) >= 16
    assert len(set(feature_rows)) >= 16
    # Pure in-plane translations must NOT collide once x/y are features.
    translation_collisions = sum(
        1
        for i in range(len(feature_rows))
        for j in range(i + 1, len(feature_rows))
        if feature_rows[i] == feature_rows[j] and x_abs_values[i] != x_abs_values[j]
    )
    assert translation_collisions == 0


def test_feature_row_replays_molecular_placement():
    """extract_features → placement_pose_from_features → generate_placement_from_pose."""
    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(num_placements=8, seed=0)
    _spec, generated = _first_successful_placement([water], slab, config, smiles="O")
    assert generated is not None
    adsorbate, descriptor = generated
    record = PlacementRecord.from_descriptor(
        descriptor, molecule="water", smiles="O", material_type="slab"
    )
    feats = extract_features(record)
    assert list(feats.keys()) == FEATURE_NAMES
    assert len(FEATURE_NAMES) == 8
    pose = placement_pose_from_features(
        feats, placement_index=descriptor.placement_index
    )
    replay = generate_placement_from_pose(
        pose, [water], slab, config, material_type="slab"
    )
    assert replay is not None
    replayed, _ = replay
    np.testing.assert_allclose(
        adsorbate.get_positions(), replayed.get_positions(), atol=1e-10
    )


def test_invalid_site_index_reason_distinct_from_no_sites():
    slab = make_slab()
    config = AdsorptionConfig(num_placements=1)
    ctx = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert ctx.use_sites and len(ctx.sites) > 0
    bad = PlacementSpec(
        conformer_index=0,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=len(ctx.sites) + 10,
        site_type="atop",
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    _result, reason = generate_placement_from_spec_with_reason(
        bad,
        water_conformers(),
        slab,
        config,
        smiles="O",
        site_context=ctx,
        material_type="slab",
    )
    assert _result is None
    assert reason == "invalid_site_index"


def test_validate_posed_adsorbate_single_mic_with_strict(monkeypatch):
    import metalsurfer.placement.geometry as geom_mod

    calls = {"n": 0}
    orig = geom_mod._mol_slab_pairwise_distances

    def _counted(mol_pos, slab_pos, cell, pbc):
        calls["n"] += 1
        return orig(mol_pos, slab_pos, cell, pbc)

    monkeypatch.setattr(geom_mod, "_mol_slab_pairwise_distances", _counted)

    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=2.0, y_shift=2.0
    )
    config = AdsorptionConfig(
        strict_initial_placement=True,
        min_initial_distance=0.3,
        contact_covalent_scale=1.35,
        max_closest_approach=0.5,
    )
    _validate_posed_adsorbate(water, slab, config, material_type="slab")
    # Distance gate and contact-quality gate must share ONE MIC matrix.
    assert calls["n"] == 1


def test_validate_posed_adsorbate_scratch_equivalence():
    from metalsurfer.placement.pose.checks import _build_slab_distance_scratch

    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=2.0, y_shift=2.0
    )
    config = AdsorptionConfig()
    reason_no_scratch = _validate_posed_adsorbate(
        water, slab, config, material_type="slab"
    )
    scratch = _build_slab_distance_scratch(slab, None, "slab")
    reason_scratch = _validate_posed_adsorbate(
        water, slab, config, slab_scratch=scratch, material_type="slab"
    )
    assert reason_no_scratch == reason_scratch
    assert reason_no_scratch is None


def test_check_initial_placement_distance_reuses_slab_scratch():
    """4.4: passing a slab scratch (with precomputed covalent radii) must agree
    with the no-scratch path and avoid re-slicing the ASE object."""
    from metalsurfer.placement import geometry as geom
    from metalsurfer.placement.pose.checks import _build_slab_distance_scratch

    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=2.0, y_shift=2.0
    )
    config = AdsorptionConfig()

    scratch = _build_slab_distance_scratch(slab, None, "slab")
    assert scratch.slab_cov_r is not None

    base = geom.check_initial_placement_distance(
        water,
        slab,
        min_distance=config.min_initial_distance,
        min_contact_ratio=config.min_contact_ratio,
        material_type="slab",
    )
    with_scratch = geom.check_initial_placement_distance(
        water,
        slab,
        min_distance=config.min_initial_distance,
        min_contact_ratio=config.min_contact_ratio,
        slab_scratch=scratch,
        material_type="slab",
    )
    assert base == with_scratch


def test_resolve_surface_ref_no_site_nanoparticle_uses_radial_com(caplog):
    """1.4: nanoparticle replay with no site uses the COM radial distance.

    Cartesian z-max is arbitrary for a radially symmetric cluster and must not
    be used as the z-offset reference.
    """
    import logging

    from metalsurfer.placement.pose.height import _resolve_surface_ref

    # Anisotropic cluster offset from the origin so Cartesian z-max differs from
    # the radial distance from the centre of mass.
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=float,
    )
    slab = Atoms("Cu4", positions=positions)

    with caplog.at_level(logging.DEBUG, logger="metalsurfer.placement.pose"):
        ref, is_local = _resolve_surface_ref(None, slab, "nanoparticle")

    com = positions.mean(axis=0)
    expected = float(np.max(np.linalg.norm(positions - com, axis=1)))
    assert ref == pytest.approx(expected)
    # Local-radius mode must differ clearly from the plain max-z fallback.
    assert abs(ref - float(np.max(positions[:, 2]))) > 0.5
    assert is_local is False
    assert "without a site" in caplog.text


def test_apply_lateral_offset_near_x_normal_stays_finite():
    """A normal nearly aligned with +x still produces a finite in-plane offset."""
    n_hat = np.array([0.92, 0.0, np.sqrt(1.0 - 0.92**2)], dtype=float)
    assert (
        abs(float(np.dot(n_hat, [1.0, 0.0, 0.0]))) < _FRAME_REF_ALIGNMENT_DOT_THRESHOLD
    )

    pose = PlacementPose(
        conformer_index=0,
        site_index=0,
        site_type=None,
        placement_index=0,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=0.0,
        y_abs=0.0,
        z_fraction=0.5,
        z_abs=0.0,
    )
    ctx = _PlacementContext(
        pose=pose,
        site=None,
        mat_type="nanoparticle",
        surface_ref=0.0,
        source="test",
        use_sites=False,
        rotated_pos=np.zeros((1, 3)),
        normal=n_hat,
    )
    slab = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    shifted = _apply_lateral_offset(
        np.array([0.0, 0.0, 0.0], dtype=float),
        dx=0.5,
        dy=0.25,
        ctx=ctx,
        slab=slab,
    )
    assert np.isfinite(shifted).all()
    assert float(np.linalg.norm(shifted)) > 0.1


def test_lateral_offset_on_triclinic_slab_preserves_slab_normal_height():
    """Lateral wrap is an a/b lattice image and keeps height along a×b."""
    cell = np.array(
        [[5.0, 0.0, 0.0], [4.5, 1.5, 0.0], [0.5, 0.5, 8.0]],
        dtype=float,
    )
    n_hat = slab_normal(cell)
    center = np.array([0.5, 1.5, -2.0], dtype=float)
    pose = PlacementPose(
        conformer_index=0,
        site_index=0,
        site_type="atop",
        placement_index=0,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=float(center[0]),
        y_abs=float(center[1]),
        z_fraction=0.5,
        z_abs=float(center[2]),
    )
    ctx = _PlacementContext(
        pose=pose,
        site=None,
        mat_type="slab",
        surface_ref=0.0,
        source="test",
        use_sites=False,
        rotated_pos=np.zeros((1, 3)),
        normal=n_hat,
    )
    slab = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=[True, True, False])
    wrapped = _apply_lateral_offset(center, dx=0.0, dy=0.0, ctx=ctx, slab=slab)
    delta_frac = cart_to_frac(center - wrapped, cell)
    assert np.allclose(delta_frac, np.rint(delta_frac), atol=1e-8)
    assert float(delta_frac[2]) == pytest.approx(0.0, abs=1e-8)
    assert float(np.dot(wrapped, n_hat)) == pytest.approx(float(np.dot(center, n_hat)))

    pinv_ab_T, _ = slab_plane_projectors(cell)
    frac2 = np.mod(center @ pinv_ab_T, 1.0)
    pinv_point = frac2 @ cell[:2]
    pinv_point = pinv_point + float(np.dot(center - pinv_point, n_hat)) * n_hat
    assert not np.allclose(wrapped, pinv_point, atol=1e-4)


def test_water_en_down_contact_atom_is_oxygen():
    """EN-down water places O at/above the pairwise contact gate (zf=0.5)."""
    from metalsurfer.placement.geometry import (
        _binding_atom_candidates,
        min_pair_clearance_angstrom,
    )
    from metalsurfer.placement.pose import _pose_from_spec
    from metalsurfer.placement.pose.height import _height_above_supports

    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(seed=0)
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert ctx_sites.use_sites and ctx_sites.sites
    # Prefer an atop site when available.
    site_index = next(
        (i for i, s in enumerate(ctx_sites.sites) if s.site_type == "atop"),
        0,
    )
    site = ctx_sites.sites[site_index]
    symbols = list(water.get_chemical_symbols())
    o_idx = symbols.index("O")
    binders = _binding_atom_candidates(symbols)
    assert binders and binders[0] == o_idx
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="EN-down",
        face_flip=False,
        en_atom_index=0 if len(binders) > 1 else None,
        site_index=site_index,
        site_type=str(site.site_type),
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    ctx, fail = _pose_from_spec(
        water, spec, slab, config, "O", site_context=ctx_sites, material_type="slab"
    )
    assert fail is None and ctx is not None
    contact_idx = binders[int(spec.en_atom_index or 0)]
    assert contact_idx == o_idx
    n_hat = np.asarray(ctx.normal, dtype=float)
    surface_symbol = (
        slab.get_chemical_symbols()[int(site.slab_indices[0])]
        if site.slab_indices
        else None
    )
    gate = min_pair_clearance_angstrom(
        "O",
        surface_symbol,
        min_distance=float(config.min_initial_distance),
        min_contact_ratio=float(config.min_contact_ratio),
        reject_vdw_overlaps=bool(config.reject_vdw_overlaps),
        vdw_overlap_scale=float(config.vdw_overlap_scale),
    )
    contact_ref = _height_above_supports(
        site,
        slab.get_positions(),
        n_hat,
        reduce="max",
        fallback=float(ctx.surface_ref),
    )
    atom_h = (
        ctx.rotated_pos + np.array([ctx.pose.x_abs, ctx.pose.y_abs, ctx.pose.z_abs])
    ) @ n_hat
    # Oxygen clears the pairwise gate; H must not dig below O.
    assert float(atom_h[o_idx]) >= contact_ref + gate - 0.05
    h_idxs = [i for i, s in enumerate(symbols) if s == "H"]
    for hi in h_idxs:
        assert float(atom_h[hi]) >= float(atom_h[o_idx]) - 0.5


def test_pairwise_contact_raises_com_when_non_binder_is_closest():
    """Tilted molecule: pairwise 1D raises COM so a low H clears the gate."""
    from metalsurfer.placement.geometry import check_initial_placement_distance
    from metalsurfer.placement.pose import _pose_from_spec

    slab = make_slab()
    # Linear-ish OH with H sticking below O along -z before orientation.
    mol = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -0.96]])
    mol.center()
    config = AdsorptionConfig(seed=0)
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    site_index = next(
        (i for i, s in enumerate(ctx_sites.sites) if s.site_type == "atop"),
        0,
    )
    site = ctx_sites.sites[site_index]
    o_idx = 0
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="EN-down",
        face_flip=False,
        en_atom_index=o_idx,
        site_index=site_index,
        site_type=str(site.site_type),
        tilt_deg=45.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    ctx, fail = _pose_from_spec(
        mol, spec, slab, config, "O", site_context=ctx_sites, material_type="slab"
    )
    assert fail is None and ctx is not None
    ads = mol.copy()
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


def test_void_clashing_interval_stays_inside_window(monkeypatch):
    """A gate nothing can meet collapses the void interval to one height."""
    monkeypatch.setattr(
        "metalsurfer.placement.geometry.min_pair_clearance_angstrom",
        lambda *_args, **_kwargs: 1.0e6,
    )
    site = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        kind="void",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("C",), (0,), 0),
    )
    interval = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["H"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[0.0, 0.0, 5.0], [1.5, 0.0, 5.0]], dtype=float),
        slab_symbols=["C", "C"],
        cell=np.eye(3) * 20.0,
        pbc=[True, True, True],
        config=AdsorptionConfig(seed=0),
    )
    assert interval is not None
    assert interval.com_lo == pytest.approx(interval.com_nominal)
    assert interval.com_hi == pytest.approx(interval.com_nominal)


def test_void_clear_centre_stays_at_centre(monkeypatch):
    """A void centre that already clears keeps nominal at the void vertex."""
    monkeypatch.setattr(
        "metalsurfer.placement.geometry.min_pair_clearance_angstrom",
        lambda *_args, **_kwargs: 0.5,
    )
    site = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        kind="void",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("C",), (0,), 0),
    )
    # Framework atoms far from the void centre along the normal.
    interval = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["H"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=float),
        slab_symbols=["C", "C"],
        cell=np.eye(3) * 20.0,
        pbc=[True, True, True],
        config=AdsorptionConfig(seed=0),
    )
    assert interval is not None
    assert interval.com_nominal == pytest.approx(5.0, abs=1e-9)
    assert interval.com_lo <= interval.com_nominal
    assert interval.com_hi >= interval.com_nominal


def test_void_z_step_matches_wall_step_when_the_centre_is_clear():
    """A clear pore's 0.2 z step equals the wall step from 0.5 to 0.7."""
    config = AdsorptionConfig(seed=0)
    cell = np.eye(3) * 30.0
    slab_pos = np.array([[0.0, 0.0, 0.0]], dtype=float)
    shared = dict(
        rotated_pos=np.zeros((1, 3), dtype=float),
        symbols=["H"],
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["C"],
        cell=cell,
        pbc=[False, False, False],
        config=config,
    )
    wall = Site(
        xyz=np.array([0.0, 0.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        kind="wall",
        slab_indices=(0,),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("C",), (0,), 0),
    )
    void = Site(
        xyz=np.array([0.0, 0.0, 8.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        kind="void",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("C",), (0,), 0),
    )
    wall_iv = _feasible_height_interval(**shared, site=wall)
    void_iv = _feasible_height_interval(**shared, site=void)
    assert wall_iv is not None and void_iv is not None

    def _step(interval) -> float:
        h50 = _com_height_from_z_fraction(
            0.5, interval.com_lo, interval.com_nominal, interval.com_hi
        )
        h70 = _com_height_from_z_fraction(
            0.7, interval.com_lo, interval.com_nominal, interval.com_hi
        )
        return h70 - h50

    wall_step = _step(wall_iv)
    assert wall_step > 0.3
    assert _step(void_iv) == pytest.approx(wall_step, abs=1e-6)
    h10 = _com_height_from_z_fraction(
        0.1, void_iv.com_lo, void_iv.com_nominal, void_iv.com_hi
    )
    h30 = _com_height_from_z_fraction(
        0.3, void_iv.com_lo, void_iv.com_nominal, void_iv.com_hi
    )
    assert h30 - h10 == pytest.approx(wall_step, abs=1e-6)


def test_z_fraction_com_height_round_trip():
    """Inverse then forward recovers COM height within 1e-9."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        lo = float(rng.uniform(-2.0, 2.0))
        hi = lo + float(rng.uniform(0.0, 3.0))
        nominal = float(rng.uniform(lo, hi)) if hi > lo else lo
        zf = float(rng.uniform(0.0, 1.0))
        h = _com_height_from_z_fraction(zf, lo, nominal, hi)
        zf2 = _z_fraction_from_com_height(h, lo, nominal, hi)
        h2 = _com_height_from_z_fraction(zf2, lo, nominal, hi)
        assert h2 == pytest.approx(h, abs=1e-9)


def test_z_fraction_from_com_height_point_interval():
    assert _z_fraction_from_com_height(1.0, 1.0, 1.0, 1.0) == 0.5


def test_analytic_height_recovery_z_fraction_replays_nudged_com(monkeypatch):
    """Recovered z_fraction maps back to the clamped COM height."""
    from metalsurfer.placement.pose import recovery as recovery_mod
    from metalsurfer.placement.pose.recovery import _analytic_height_recovery

    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    origin = np.array([1.0, 2.0, 5.0], dtype=float)
    com_lo, com_nominal, com_hi = 4.5, 5.0, 6.0
    pose = PlacementPose(
        conformer_index=0,
        site_index=0,
        site_type="atop",
        placement_index=0,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=float(origin[0]),
        y_abs=float(origin[1]),
        z_abs=float(origin[2]),
        z_fraction=0.5,
    )
    ctx = _PlacementContext(
        pose=pose,
        site=Site(
            xyz=np.array([1.0, 2.0, 4.0]),
            normal=n_hat,
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("Ru",), (0,), 1),
        ),
        mat_type="slab",
        surface_ref=4.0,
        source="test",
        use_sites=True,
        rotated_pos=np.zeros((1, 3)),
        normal=n_hat,
        z_base_lo=0.5,
        z_base_hi=2.0,
        com_lo=com_lo,
        com_nominal=com_nominal,
        com_hi=com_hi,
    )
    slab = Atoms("H", positions=[[1.0, 2.0, 4.0]], cell=[10, 10, 10], pbc=True)
    ads = Atoms("H", positions=[origin.copy()])

    class _Cfg:
        min_initial_distance = 1.0
        min_contact_ratio = 1.0
        reject_vdw_overlaps = False
        vdw_overlap_scale = 1.0
        max_initial_distance = None
        strict_initial_placement = False
        max_closest_approach = 2.0

    monkeypatch.setattr(
        recovery_mod, "_contact_penetration_detail", lambda *_a, **_k: (0.5, 0.3, -1.0)
    )
    out = _analytic_height_recovery(
        ctx,
        ads,
        slab,
        _Cfg(),  # type: ignore[arg-type]
        "too_close",
        slab_for_sites=slab,
        slab_scratch=None,
    )
    assert out is not None
    center, new_zf = out
    expected_h = min(
        com_hi,
        max(com_lo, float(origin[2]) + 0.3 + _CONTACT_CLEARANCE_PAD_ANGSTROM),
    )
    assert float(center[2]) == pytest.approx(expected_h, abs=1e-9)
    replay_h = _com_height_from_z_fraction(new_zf, com_lo, com_nominal, com_hi)
    assert replay_h == pytest.approx(expected_h, abs=1e-9)


def test_z_fraction_offsets_com_around_pairwise_contact():
    """z_fraction ≤ 0.5 clips to contact; values above explore the upper window."""
    from metalsurfer.placement.pose import _pose_from_spec

    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(seed=0)
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    site_index = next(
        (i for i, s in enumerate(ctx_sites.sites) if s.site_type == "atop"),
        0,
    )
    site = ctx_sites.sites[site_index]
    o_idx = list(water.get_chemical_symbols()).index("O")
    heights = []
    for zf in (0.1, 0.5, 0.9):
        spec = PlacementSpec(
            conformer_index=0,
            orientation_type="EN-down",
            face_flip=False,
            en_atom_index=o_idx,
            site_index=site_index,
            site_type=str(site.site_type),
            tilt_deg=0.0,
            azimuth_deg=0.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=zf,
            placement_index=0,
        )
        ctx, fail = _pose_from_spec(
            water, spec, slab, config, "O", site_context=ctx_sites, material_type="slab"
        )
        assert fail is None and ctx is not None
        n_hat = np.asarray(ctx.normal, dtype=float)
        com = np.array([ctx.pose.x_abs, ctx.pose.y_abs, ctx.pose.z_abs], dtype=float)
        heights.append(float(np.dot(com, n_hat)))
    # Wall-near lower bound is the contact solve: low z_fraction clips to it.
    assert heights[0] == pytest.approx(heights[1], abs=1e-9)
    assert heights[2] > heights[1]


@pytest.mark.parametrize(
    "source",
    [
        "topology_hollow",
        "voronoi_void",
        "rolling_probe",
    ],
)
def test_contact_height_uses_support_atoms_not_lifted_site_vertex(source):
    """Catalog xyz is the support-plane anchor; contact ignores bogus lift."""
    from metalsurfer.placement.geometry import min_pair_clearance_angstrom
    from metalsurfer.placement.pose import _pose_from_spec
    from metalsurfer.placement.pose.height import (
        _framework_plane_height,
        _height_above_supports,
        _resolve_surface_ref,
    )
    from metalsurfer.placement.site_types import Site

    # Two-height top layer (bridging O above metal).
    a = 2.7
    positions = []
    symbols = []
    for ix in range(3):
        for iy in range(3):
            positions.append([ix * a, iy * a, 0.0])
            symbols.append("Ti")
            positions.append([ix * a + 0.5 * a, iy * a + 0.5 * a, 1.2])
            symbols.append("O")
    slab = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[3 * a, 3 * a, 20.0],
        pbc=[True, True, False],
    )
    slab = apply_surface_constraints(slab, material_type="slab")
    config = AdsorptionConfig(
        seed=0,
        # Include both Ti and O in the top-layer window.
        top_layer_tolerance=1.5,
    )
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert ctx_sites.use_sites and ctx_sites.sites
    site_index = next(
        (i for i, s in enumerate(ctx_sites.sites) if s.slab_indices),
        0,
    )
    site = ctx_sites.sites[site_index]
    assert site.slab_indices
    water = make_water()
    o_idx = list(water.get_chemical_symbols()).index("O")
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="EN-down",
        face_flip=False,
        en_atom_index=o_idx,
        site_index=site_index,
        site_type=str(site.site_type),
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    ctx, fail = _pose_from_spec(
        water, spec, slab, config, "O", site_context=ctx_sites, material_type="slab"
    )
    assert fail is None and ctx is not None
    n_hat = np.asarray(ctx.normal, dtype=float)
    pos = np.asarray(slab.get_positions(), dtype=float)
    support_h = _height_above_supports(
        site,
        pos,
        n_hat,
        reduce="max",
        fallback=float(ctx.surface_ref),
    )
    # Catalog identity is the support-plane anchor (plugin lift is probe-only).
    site_h = float(np.dot(np.asarray(site.xyz, dtype=float), n_hat))
    assert site_h == pytest.approx(support_h, abs=1e-6)
    # Local surface_ref and contact share the framework plane (never a lift).
    assert float(ctx.surface_ref) == pytest.approx(support_h, abs=1e-9)
    surface_symbol = slab.get_chemical_symbols()[int(site.slab_indices[0])]
    gate = min_pair_clearance_angstrom(
        "O",
        surface_symbol,
        min_distance=float(config.min_initial_distance),
        min_contact_ratio=float(config.min_contact_ratio),
        reject_vdw_overlaps=bool(config.reject_vdw_overlaps),
        vdw_overlap_scale=float(config.vdw_overlap_scale),
    )
    atom_h = (
        ctx.rotated_pos + np.array([ctx.pose.x_abs, ctx.pose.y_abs, ctx.pose.z_abs])
    ) @ n_hat
    # Contact clears the pairwise gate above the support plane.
    assert float(atom_h[o_idx]) >= support_h + gate - 1e-9

    lifted = Site(
        xyz=np.asarray(site.xyz, dtype=float) + 2.0 * n_hat,
        normal=np.asarray(site.normal, dtype=float),
        site_type=site.site_type,
        slab_indices=tuple(site.slab_indices),
        material_type="slab",
        site_source=source,
        env_fingerprint=site.env_fingerprint,
    )
    fw = _framework_plane_height(lifted, pos, n_hat, reduce="max")
    ref, local = _resolve_surface_ref(
        lifted,
        slab,
        "slab",
    )
    assert local
    assert fw == pytest.approx(support_h, abs=1e-9)
    assert ref == pytest.approx(support_h, abs=1e-9)
    assert _height_above_supports(
        lifted,
        pos,
        n_hat,
        reduce="max",
        fallback=ref,
    ) == pytest.approx(support_h, abs=1e-9)


def test_framework_plane_height_uses_mic_supports_on_porous_wall():
    """Primary-cell support height must not pick the far periodic image."""
    from metalsurfer.placement.pose.height import _framework_plane_height
    from metalsurfer.placement.site_types import Site

    cell = np.diag([10.0, 10.0, 10.0])
    positions = np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]], dtype=float)
    n_hat = np.array([1.0, 0.0, 0.0], dtype=float)
    site = Site(
        xyz=np.array([0.05, 5.0, 5.0], dtype=float),
        normal=n_hat,
        site_type="bridge",
        slab_indices=(0, 1),
        material_type="porous",
        site_source="test",
        env_fingerprint=(("C", "C"), (0, 0), 0),
    )
    mic_h = _framework_plane_height(
        site, positions, n_hat, reduce="max", cell=cell, pbc=[True, True, True]
    )
    assert float(np.max(positions @ n_hat)) == pytest.approx(9.5, abs=1e-9)
    assert mic_h == pytest.approx(0.5, abs=1e-9)


def test_pose_rebuilds_catalog_when_coverage_drops_symmetry():
    """Orbit-copy indices place under coverage without a manual catalog expand."""
    from metalsurfer.placement.site_context import resolve_site_context_for_sampling

    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig(seed=0)
    reduced = resolve_site_context_for_sampling(
        slab, config, symmetry_broken=False, material_type="slab"
    )
    assert reduced.clustered_sites is not None
    assert reduced.source == "symmetry_aware"
    assert len(reduced.clustered_sites) > len(reduced.sites)
    ads = Atoms(
        "H",
        positions=[reduced.clustered_sites[0].xyz + np.array([0.0, 0.0, 0.2])],
    )
    full = slab.copy() + ads
    wide_index = len(reduced.sites)  # valid only on the clustered catalog
    assert wide_index < len(reduced.clustered_sites)
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=wide_index,
        site_type="atop",
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    placed, reason = generate_placement_from_spec_with_reason(
        spec,
        [make_water()],
        full,
        config,
        smiles="O",
        site_context=reduced,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert reason is None
    assert placed is not None
    # Pose anchors on the clustered catalog entry (valid only after expand).
    _, descriptor = placed
    wide_xyz = np.asarray(reduced.clustered_sites[wide_index].xyz, dtype=float)
    assert float(descriptor.x_abs) == pytest.approx(float(wide_xyz[0]), abs=1e-9)
    assert float(descriptor.y_abs) == pytest.approx(float(wide_xyz[1]), abs=1e-9)


def _shell_vs_full_nominal(
    *,
    slab: Atoms,
    site,
    rotated_pos: np.ndarray,
    symbols: list[str],
    config: AdsorptionConfig,
) -> tuple[float, float]:
    positions = slab.get_positions()
    slab_syms = list(slab.get_chemical_symbols())
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc("slab")
    shell_idx = _contact_shell_indices(
        site.xyz,
        rotated_pos=rotated_pos,
        symbols=symbols,
        slab_positions=positions,
        slab_symbols=slab_syms,
        config=config,
        cell=cell,
        pbc=pbc,
        place_normal=site.normal,
    )
    shell_pos = positions[shell_idx]
    shell_syms = [slab_syms[int(i)] for i in shell_idx]
    kwargs = dict(
        rotated_pos=rotated_pos,
        symbols=symbols,
        site_xyz=site.xyz,
        place_normal=site.normal,
        cell=cell,
        pbc=pbc,
        config=config,
    )
    shell_h = _pairwise_contact_com_height(
        **kwargs, slab_positions=shell_pos, slab_symbols=shell_syms
    )
    full_h = _pairwise_contact_com_height(
        **kwargs, slab_positions=positions, slab_symbols=slab_syms
    )
    return float(shell_h), float(full_h)


def test_contact_shell_matches_full_slab_nominal():
    """Local shell contact nominal agrees with all-pairs within 1e-6 Å."""
    from ase.build import molecule

    slab = make_slab(nx=3, ny=3)
    config = AdsorptionConfig()
    ctx = _get_unique_sites_for_specs(slab, config, material_type="slab")
    site = next(s for s in ctx.sites if s.kind == "wall" and s.slab_indices)
    h2 = molecule("H2")
    h2_pos = h2.get_positions() - h2.get_center_of_mass()
    co2 = molecule("CO2")
    co2_pos = co2.get_positions() - co2.get_center_of_mass()

    for rotated, symbols in (
        (h2_pos, list(h2.get_chemical_symbols())),
        (co2_pos, list(co2.get_chemical_symbols())),
    ):
        shell_h, full_h = _shell_vs_full_nominal(
            slab=slab,
            site=site,
            rotated_pos=rotated,
            symbols=symbols,
            config=config,
        )
        assert shell_h == pytest.approx(full_h, abs=1e-6)

    porous = make_porous_framework()
    pconfig = AdsorptionConfig()
    pctx = _get_unique_sites_for_specs(porous, pconfig, material_type="porous")
    psite = next(s for s in pctx.sites if s.kind == "wall" and s.slab_indices)
    shell_h, full_h = _shell_vs_full_nominal(
        slab=porous,
        site=psite,
        rotated_pos=h2_pos,
        symbols=list(h2.get_chemical_symbols()),
        config=pconfig,
    )
    assert shell_h == pytest.approx(full_h, abs=1e-6)


def test_shared_mic_matches_per_gate_contact_heights():
    """Covalent and van der Waals COM heights match the single-gate solves."""
    from metalsurfer.placement._constants import _WALL_SHELL_MIN_GAP_ANGSTROM
    from metalsurfer.placement.pose.height import (
        _com_hi_for_vdw_landing,
        _vdw_pair_clearance,
    )

    slab = make_slab(nx=2, ny=2)
    config = AdsorptionConfig()
    ctx = _get_unique_sites_for_specs(slab, config, material_type="slab")
    site = next(s for s in ctx.sites if s.kind == "wall" and s.slab_indices)
    water = make_water()
    rotated = water.get_positions() - water.get_center_of_mass()
    symbols = list(water.get_chemical_symbols())
    positions = slab.get_positions()
    slab_syms = list(slab.get_chemical_symbols())
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc("slab")
    shell_idx = _contact_shell_indices(
        site.xyz,
        rotated_pos=rotated,
        symbols=symbols,
        slab_positions=positions,
        slab_symbols=slab_syms,
        config=config,
        cell=cell,
        pbc=pbc,
        place_normal=site.normal,
    )
    shell_pos = positions[shell_idx]
    shell_syms = [slab_syms[int(i)] for i in shell_idx]
    kwargs = dict(
        rotated_pos=rotated,
        symbols=symbols,
        site_xyz=site.xyz,
        place_normal=site.normal,
        slab_positions=shell_pos,
        slab_symbols=shell_syms,
        cell=cell,
        pbc=pbc,
        config=config,
    )
    covalent = _pairwise_contact_com_height(**kwargs)
    vdw = _pairwise_contact_com_height(**kwargs, clearance=_vdw_pair_clearance)
    interval = _feasible_height_interval(
        rotated,
        symbols,
        site=site,
        place_normal=site.normal,
        slab_positions=positions,
        slab_symbols=slab_syms,
        cell=cell,
        pbc=pbc,
        config=config,
    )
    assert interval is not None
    assert interval.com_nominal == pytest.approx(covalent, abs=1e-9)
    landing = max(float(vdw), float(covalent) + _WALL_SHELL_MIN_GAP_ANGSTROM)
    assert interval.com_hi == pytest.approx(
        _com_hi_for_vdw_landing(float(covalent), landing), abs=1e-9
    )
    assert float(vdw) > float(covalent)


def test_contact_shell_ignores_far_atoms_and_uses_near_ones():
    """An atom inside the ball is selected; one far outside is not."""
    from ase.build import molecule

    config = AdsorptionConfig()
    site_xyz = np.array([0.0, 0.0, 0.0])
    h = molecule("H")
    rotated = h.get_positions() - h.get_center_of_mass()
    symbols = ["H"]
    positions = np.array(
        [
            [0.0, 0.0, -2.0],
            [50.0, 50.0, -2.0],
        ],
        dtype=float,
    )
    slab_syms = ["Pt", "Pt"]
    idx = _contact_shell_indices(
        site_xyz,
        rotated_pos=rotated,
        symbols=symbols,
        slab_positions=positions,
        slab_symbols=slab_syms,
        config=config,
        cell=np.eye(3) * 80.0,
        pbc=[False, False, False],
        place_normal=np.array([0.0, 0.0, 1.0]),
    )
    assert 0 in set(int(i) for i in idx)
    assert 1 not in set(int(i) for i in idx)

    # Closer substrate atom raises the pairwise contact height.
    near = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, -2.5], [0.0, 0.0, -2.0]],
        cell=[40, 40, 40],
        pbc=False,
    )
    closer = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, -2.5], [0.0, 0.0, -2.0], [0.0, 0.0, -1.2]],
        cell=[40, 40, 40],
        pbc=False,
    )
    cell = np.eye(3) * 40.0
    pbc = [False, False, False]
    site = Site(
        xyz=site_xyz,
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        kind="wall",
        slab_indices=(0,),
        material_type="slab",
        site_source="test",
        env_fingerprint=((), (), 0),
    )

    def _h(slab_atoms: Atoms) -> float:
        return float(
            _pairwise_contact_com_height(
                rotated,
                symbols,
                site_xyz=site.xyz,
                place_normal=site.normal,
                slab_positions=slab_atoms.get_positions(),
                slab_symbols=list(slab_atoms.get_chemical_symbols()),
                cell=cell,
                pbc=pbc,
                config=config,
            )
        )

    assert abs(_h(closer) - _h(near)) > 1e-4


def test_height_interval_cache_bypassed_with_ligand_suffix():
    """Ligand-bearing slabs must not reuse substrate-only height intervals."""
    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(seed=0)
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    site_index = next(
        (i for i, s in enumerate(ctx_sites.sites) if s.site_type == "atop"),
        0,
    )
    site = ctx_sites.sites[site_index]
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="flat",
        face_flip=False,
        en_atom_index=None,
        site_index=site_index,
        site_type=str(site.site_type),
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    pose_cache = _PoseBatchCache()
    stale = _HeightInterval(
        com_lo=-999.0,
        com_nominal=-998.0,
        com_hi=-997.0,
        contact_fail_reason=None,
    )
    pose_cache.height_intervals[_height_interval_family_key(spec)] = stale
    grown = slab + Atoms("C", positions=[[0.0, 0.0, 8.0]])
    ctx, fail = _pose_from_spec(
        water,
        spec,
        grown,
        config,
        "O",
        site_context=ctx_sites,
        material_type="slab",
        pose_cache=pose_cache,
        slab_for_sites=slab,
    )
    assert fail is None and ctx is not None
    assert float(ctx.pose.z_abs) > float(np.max(slab.get_positions()[:, 2]))
    uncached, u_fail = _pose_from_spec(
        water,
        spec,
        grown,
        config,
        "O",
        site_context=ctx_sites,
        material_type="slab",
        slab_for_sites=slab,
    )
    assert u_fail is None and uncached is not None
    assert float(ctx.pose.z_abs) == pytest.approx(float(uncached.pose.z_abs), abs=1e-9)


def test_degenerate_site_normal_uses_slab_outward_for_orientation():
    """Degenerate site.normal must orient and lift along the same slab axis."""
    slab = make_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    cell[2] = np.array([0.5, 0.0, cell[2, 2]], dtype=float)
    slab.set_cell(cell, scale_atoms=False)
    water = make_water()
    config = AdsorptionConfig(seed=0)
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert ctx_sites.sites
    site0 = ctx_sites.sites[0]
    object.__setattr__(site0, "normal", np.zeros(3, dtype=float))
    pose_cache = _PoseBatchCache()
    n_hat = slab_outward_normal(
        slab.get_positions(), np.asarray(slab.get_cell(), dtype=float)
    )
    pose_cache.n_hat = n_hat / np.linalg.norm(n_hat)
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="flat",
        face_flip=False,
        en_atom_index=None,
        site_index=0,
        site_type=str(site0.site_type),
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    ctx, fail = _pose_from_spec(
        water,
        spec,
        slab,
        config,
        "O",
        site_context=ctx_sites,
        material_type="slab",
        pose_cache=pose_cache,
    )
    assert fail is None and ctx is not None
    assert np.allclose(ctx.normal, pose_cache.n_hat, atol=1e-6)


def test_zero_cell_np_and_nonfinite_quat_do_not_crash():
    """Zero-volume NP cells emit None xy_frac and non-finite quaternions return None."""
    from metalsurfer.placement.pose.build import _context_from_pose
    from metalsurfer.placement.pose.finalize import _optional_slab_xy_frac
    from metalsurfer.placement.pose.height import _contact_shell_indices

    assert _optional_slab_xy_frac(np.array([1.0, 2.0, 3.0]), np.zeros((3, 3))) == (
        None,
        None,
    )
    slab = make_slab()
    pose = PlacementPose(
        conformer_index=0,
        site_index=0,
        site_type="atop",
        placement_index=0,
        quat_w=float("nan"),
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=0.0,
        y_abs=0.0,
        z_fraction=0.5,
        z_abs=5.0,
    )
    assert (
        _context_from_pose(
            pose,
            np.zeros((1, 3)),
            slab,
            AdsorptionConfig(seed=0),
            None,
            material_type="slab",
        )
        is None
    )
    idx = _contact_shell_indices(
        np.zeros(3),
        rotated_pos=np.empty((0, 3)),
        symbols=[],
        slab_positions=slab.get_positions(),
        slab_symbols=slab.get_chemical_symbols(),
        config=AdsorptionConfig(seed=0),
        cell=np.zeros((3, 3)),
        pbc=[True, True, False],
        place_normal=np.array([0.0, 0.0, 1.0]),
    )
    assert idx.ndim == 1
    assert np.issubdtype(idx.dtype, np.integer)
    assert 0 < len(idx) < len(slab)


def test_vdw_overlap_recovery_and_thresholds():
    """vdw_overlap recovery uses VdW penetration and max(cov_floor, vdw) thresholds."""
    from metalsurfer.placement.cutoffs import (
        substrate_floor_thresholds,
        tabulated_radii,
    )
    from metalsurfer.placement.pose.recovery import (
        _contact_penetration_detail,
        _recovery_thresholds,
    )

    slab = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.eye(3) * 15.0,
        pbc=[True, True, False],
    )
    ads = Atoms("O", positions=[[0.0, 0.0, 2.5]])
    cfg = AdsorptionConfig(
        min_initial_distance=1.2,
        min_contact_ratio=0.8,
        reject_vdw_overlaps=True,
        vdw_overlap_scale=1.0,
    )
    _, pen_cov, _ = _contact_penetration_detail(
        ads,
        slab,
        cfg,
        material_type="slab",
        slab_scratch=None,
        slab_for_sites=None,
        normal=np.array([0.0, 0.0, 1.0]),
        use_vdw=False,
    )
    _, pen_vdw, _ = _contact_penetration_detail(
        ads,
        slab,
        cfg,
        material_type="slab",
        slab_scratch=None,
        slab_for_sites=None,
        normal=np.array([0.0, 0.0, 1.0]),
        use_vdw=True,
    )
    assert pen_cov == 0.0 and pen_vdw > 0.0

    cov_m = tabulated_radii(["O"], kind="covalent")
    cov_s = tabulated_radii(["Pt"], kind="covalent")
    vdw_s = tabulated_radii(["Pt"], kind="vdw")
    thresh = _recovery_thresholds(
        ads,
        cov_m,
        cov_s,
        n_substrate=1,
        use_vdw=False,
        config=cfg,
        fixed_sub_vdw_radii=vdw_s,
    )
    cov_floor = substrate_floor_thresholds(cov_m, cov_s, scale=0.8, absolute_floor=1.2)
    assert float(thresh[0, 0]) >= float(cov_floor[0, 0])
    assert float(thresh[0, 0]) > 2.5


def test_wall_height_stops_before_opposite_pore_wall_and_porous_occupancy_keeps_guests():
    """Wall heights stop in the open pore interval instead of jumping through Wall B."""
    from metalsurfer.placement.occupancy import bound_adsorbate_cloud

    # Two parallel walls at z=0 and z=8 in a 3D periodic cell.
    slab_pos = np.array([[5.0, 5.0, 0.0], [5.0, 5.0, 8.0]], dtype=float)
    site = Site(
        xyz=np.array([5.0, 5.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["O"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["Cu", "Cu"],
        cell=np.diag([10.0, 10.0, 16.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv is not None
    assert 1.0 < iv.com_nominal < 4.0
    assert iv.com_hi < 7.0

    # Porous occupancy retains pore-centered physisorbed guests.
    framework = Atoms(
        "Cu2", positions=slab_pos, cell=np.diag([10.0, 10.0, 16.0]), pbc=True
    )
    guest_pos = np.array([[5.0, 5.0, 4.0]], dtype=float)
    guest_r = np.array([0.66], dtype=float)
    kept_pos, kept_r = bound_adsorbate_cloud(
        guest_pos,
        guest_r,
        framework,
        cell=np.asarray(framework.cell),
        pbc=[True, True, True],
        connectivity_multiplier=1.25,
        material_type="porous",
    )
    assert len(kept_pos) == 1
    assert len(kept_r) == 1


def test_recovery_thresholds_rejects_missing_vdw_and_singleton_occupancy_counts():
    from metalsurfer.placement.cutoffs import tabulated_radii
    from metalsurfer.placement.geometry import (
        occupied_neighbor_counts,
        rotation_matrix_to_quaternion,
    )
    from metalsurfer.placement.pose.recovery import _recovery_thresholds

    ads = Atoms("O", positions=[[0.0, 0.0, 2.0]])
    cov_m = tabulated_radii(["O"], kind="covalent")
    cov_s = tabulated_radii(["Pt"], kind="covalent")
    with pytest.raises(ValueError, match="fixed_sub_vdw_radii"):
        _recovery_thresholds(
            ads,
            cov_m,
            cov_s,
            n_substrate=1,
            use_vdw=True,
            config=AdsorptionConfig(),
            fixed_sub_vdw_radii=None,
        )

    # Singleton atop site next to an occupied hollow gets cross-type count 1.
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([2.5, 0.0, 0.0]),
        2: np.array([0.8, 0.0, 0.0]),
    }
    site_types = {0: "hollow", 1: "hollow", 2: "atop"}
    counts = occupied_neighbor_counts(
        positions,
        {0},
        np.diag([10.0, 10.0, 15.0]),
        [True, True, False],
        site_types=site_types,
    )
    assert counts[2] == 1

    # Singleton atop site at 5.0 A uses non-pore median spacing (2.5 A), not inflated by 8 A pores.
    positions_pore = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([2.5, 0.0, 0.0]),
        2: np.array([5.0, 0.0, 0.0]),
        3: np.array([0.0, 0.0, 10.0]),
        4: np.array([8.0, 0.0, 10.0]),
    }
    site_types_pore = {0: "hollow", 1: "hollow", 2: "atop", 3: "pore", 4: "pore"}
    counts_pore = occupied_neighbor_counts(
        positions_pore,
        {0},
        np.diag([20.0, 20.0, 20.0]),
        [True, True, True],
        site_types=site_types_pore,
    )
    assert counts_pore[2] == 0

    # Near-180-degree rotation round-trips cleanly through quaternion conversion.
    from metalsurfer.placement.geometry import quaternion_to_rotation_matrix

    r_180 = np.diag([-1.0, -1.0, 1.0])
    q = rotation_matrix_to_quaternion(r_180)
    assert np.all(np.isfinite(q))
    assert float(np.linalg.norm(q)) == pytest.approx(1.0)
    np.testing.assert_allclose(quaternion_to_rotation_matrix(q), r_180, atol=1e-12)


def test_3d_pbc_occluded_wall_site_returns_none():
    """An occluded 3D-PBC wall site returns None instead of wrapping past L/2."""
    # Dense column of framework atoms every 1.5 A along z inside a 12 A periodic cell.
    slab_pos = np.array([[6.0, 6.0, 1.5 * k] for k in range(8)], dtype=float)
    site = Site(
        xyz=np.array([6.0, 6.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["O"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["Zr"] * len(slab_pos),
        cell=np.diag([12.0, 12.0, 12.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv is None


def test_3d_pbc_wall_does_not_tunnel_through_thin_blocking_wall():
    """An overhead wall blocking a tight gap returns None rather than jumping behind it."""
    # Support atom at z=0 and thin blocking atom at z=3.0; z in [5, 18] is wide open.
    slab_pos = np.array([[6.0, 6.0, 0.0], [6.0, 6.0, 3.0]], dtype=float)
    site = Site(
        xyz=np.array([6.0, 6.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["O"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["Zr", "Zr"],
        cell=np.diag([12.0, 12.0, 20.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv is None

    # Multi-atom upright CO (H = 1.13 A) must also return None rather than tunneling.
    co_upright = np.array([[0.0, 0.0, -0.565], [0.0, 0.0, 0.565]], dtype=float)
    iv_co = _feasible_height_interval(
        co_upright,
        ["C", "O"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["Zr", "Zr"],
        cell=np.diag([12.0, 12.0, 20.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv_co is None


def test_valid_wall_includes_floor_d_above_protruding_support():
    """Multi-atom adsorbate must not land in a pocket below protruding support atoms."""
    from metalsurfer.placement.pose.height import (
        _contact_frame,
        _wall_cleared_bounds_from_frame,
    )

    # Support plane protrudes to z = 2.0 above site_xyz (z = 0), with a blocking
    # atom at z = 2.8; upright diatom (floor_d = 0.6) has d_support = 2.6.
    rot = np.array([[0.0, 0.0, -0.6], [0.0, 0.0, 0.6]], dtype=float)
    frame = _contact_frame(
        rot,
        site_xyz=np.array([0.0, 0.0, 0.0]),
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[0.0, 0.0, 2.8]], dtype=float),
        cell=np.eye(3),
        pbc=[False, False, False],
    )
    bounds = _wall_cleared_bounds_from_frame(
        frame,
        np.full((2, 1), 1.0, dtype=float),
        support_plane_h=2.0,
    )
    assert bounds is not None
    # Lowest atom (contact_h - 0.6) must clear the protruding support plane.
    assert bounds[0] - 0.6 > 2.0

    # Plugin-lifted site.xyz (z=2.0) above support_plane_h (z=0.0) descends to
    # the support plane contact instead of clamping at site.xyz.
    lifted_frame = _contact_frame(
        np.zeros((1, 3), dtype=float),
        site_xyz=np.array([0.0, 0.0, 2.0]),
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[0.0, 0.0, 0.0]], dtype=float),
        cell=np.eye(3),
        pbc=[False, False, False],
    )
    lifted_bounds = _wall_cleared_bounds_from_frame(
        lifted_frame,
        np.full((1, 1), 1.2, dtype=float),
        support_plane_h=0.0,
    )
    assert lifted_bounds is not None
    assert lifted_bounds[0] == pytest.approx(1.2, abs=1e-4)


def test_3d_pbc_anisotropic_channel_large_upright_adsorbate():
    """Large upright adsorbate in a narrow anisotropic 3D channel solves via multi-image MIC."""
    # Narrow 8x8 A cross-section (0.5*min_spacing = 4.0 A), long 24 A pore along z.
    slab_pos = np.array([[4.0, 4.0, 0.0], [4.0, 4.0, 16.0]], dtype=float)
    site = Site(
        xyz=np.array([4.0, 4.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    # 5 A upright chain along z: lowest atom at rel_z = -2.5 -> contact COM > 4.0 A.
    rot = np.array([[0.0, 0.0, -2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], dtype=float)
    iv = _feasible_height_interval(
        rot,
        ["C", "C", "C"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["Cu", "Cu"],
        cell=np.diag([8.0, 8.0, 24.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv is not None
    assert iv.com_nominal > 4.0
    assert iv.com_hi < 13.5


def test_3d_pbc_curved_wall_grazing_neighbor_not_treated_as_ceiling():
    """A curved-wall neighbor within one contact radius of support_plane_h is not a ceiling."""
    # Support atom at z=0, grazing curved-wall neighbor at z=0.72 A and lateral=1.45 A
    # (within the 1.50 A clearance radius), and open pore up to opposite wall at z=10 A.
    slab_pos = np.array(
        [[6.0, 6.0, 0.0], [7.45, 6.0, 0.72], [6.0, 6.0, 10.0]], dtype=float
    )
    site = Site(
        xyz=np.array([6.0, 6.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["O"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["O", "O", "O"],
        cell=np.diag([12.0, 12.0, 20.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv is not None
    assert 1.4 < iv.com_nominal < 3.0
    assert iv.com_hi < 9.0


def test_principal_axis_rotation_prefers_identity_on_planar_tie():
    """Planar non-binder molecules already normal-aligned must not pick spurious spins from 1e-16 ties."""
    from metalsurfer.placement.geometry import (
        _principal_axis_rotation,
        compute_canonical_molecular_frame,
    )

    # Planar ethene with tiny 1e-7 A out-of-plane numerical jitter (as from RDKit/MLIP relax).
    raw = np.array(
        [
            [0.6679, 0.0, -9e-7],
            [-0.6679, 0.0, 9e-7],
            [1.2278, 0.9300, -5e-7],
            [1.2278, -0.9300, 5e-7],
            [-1.2278, 0.9300, 4e-7],
            [-1.2278, -0.9300, -4e-7],
        ],
        dtype=float,
    )
    syms = ["C", "C", "H", "H", "H", "H"]
    canon = compute_canonical_molecular_frame(raw, symbols=syms)
    rotated, _score, best_R = _principal_axis_rotation(
        canon, np.array([0.0, 0.0, 1.0], dtype=float)
    )
    np.testing.assert_allclose(best_R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(rotated, canon, atol=1e-12)

    # Circular angle tie-breaker: -10° beats 180° when rotated to tie at -10°.
    from metalsurfer.placement.geometry import _rotation_around_axis

    tilted = (_rotation_around_axis(np.array([1.0, 0.0, 0.0]), 10.0) @ canon.T).T
    _, _, r_back = _principal_axis_rotation(
        tilted, np.array([0.0, 0.0, 1.0], dtype=float)
    )
    # Trace of a 10° rotation is 1 + 2*cos(10°) ≈ 2.97 (far above 180° trace = -1).
    assert float(np.trace(r_back)) > 2.5

    # Relaxed-slab normal jitter (~1e-6 to 1e-3 rad) must NOT trigger spurious
    # in-plane azimuthal spins; only the tiny geodesic tilt onto normal is applied.
    for raw_n in (
        np.array([1e-6, -2e-6, 1.0], dtype=float),
        np.array([-3e-6, 1e-6, 1.0], dtype=float),
        np.array([1e-3, -1e-3, 1.0], dtype=float),
    ):
        n_hat = raw_n / float(np.linalg.norm(raw_n))
        rot_j, _, r_j = _principal_axis_rotation(canon, n_hat)
        # No azimuthal spin: C-C vector stays aligned along +x (within normal tilt).
        cc = rot_j[0] - rot_j[1]
        cc_unit = cc / float(np.linalg.norm(cc))
        assert abs(float(cc_unit[0])) > 0.9999
        assert abs(float(cc_unit[1])) < 1e-3
        # Molecular plane aligns tightly with n_hat.
        assert float(np.ptp(rot_j @ n_hat)) < 1e-5
        # Rotation stays close to identity (no 10°+ spin).
        assert float(np.trace(r_j)) > 2.999

    # Arbitrary 3D facet normal: planar molecule lies parallel to the facet.
    n_facet = np.array([0.2, 0.3, 0.9327], dtype=float)
    n_facet /= float(np.linalg.norm(n_facet))
    rot_f, _, _ = _principal_axis_rotation(canon, n_facet)
    assert float(np.ptp(rot_f @ n_facet)) < 1e-5


def test_wall_height_blocks_close_roof_and_pose_cache_helpers():
    from metalsurfer.placement.pose.context import (
        _PoseBatchCache,
        pose_cache_cell,
        pose_cache_positions,
    )

    site = Site(
        xyz=np.array([5.0, 5.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    assert (
        _feasible_height_interval(
            np.zeros((1, 3), dtype=float),
            ["C"],
            site=site,
            place_normal=np.array([0.0, 0.0, 1.0]),
            slab_positions=np.array([[5.0, 5.0, 0.0], [5.0, 5.0, 1.6]], dtype=float),
            slab_symbols=["Cu", "Cu"],
            cell=np.diag([10.0, 10.0, 16.0]),
            pbc=[True, True, True],
            config=AdsorptionConfig(),
        )
        is None
    )

    slab = Atoms("Cu", positions=[[0, 0, 0]], cell=[[4, 0, 0], [0, 4, 0], [0, 0, 20]])
    assert np.allclose(pose_cache_cell(None, slab), slab.get_cell())
    assert np.allclose(pose_cache_positions(None, slab), slab.get_positions())
    cell = np.eye(3) * 5.0
    positions = np.array([[1.0, 2.0, 3.0]])
    cache = _PoseBatchCache(cell=cell, positions=positions)
    assert pose_cache_cell(cache, slab) is cell
    assert pose_cache_positions(cache, slab) is positions

    # Strict contact with placement_distance_recovery=True must not pre-fail
    # with insufficient_contact_atoms when actual_nom > max_closest_approach.
    far_site = _make_site(
        [5.0, 5.0, 0.0], site_type="atop", slab_indices=(0,), material_type="slab"
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["O"],
        site=far_site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[5.0, 5.0, 0.0]], dtype=float),
        slab_symbols=["Cu"],
        cell=np.diag([10.0, 10.0, 20.0]),
        pbc=[True, True, False],
        config=AdsorptionConfig(
            strict_initial_placement=True,
            min_initial_distance=3.0,
            max_closest_approach=3.0,
            placement_distance_recovery=True,
        ),
    )
    assert iv is not None and iv.contact_fail_reason is None


def test_generate_placement_from_pose_rejects_invalid_inputs_and_missing_z():
    import dataclasses

    from metalsurfer.placement.pose import _finalize_placement

    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(seed=0)
    base_pose = PlacementPose(
        conformer_index=0,
        site_index=0,
        site_type="atop",
        placement_index=0,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=2.0,
        y_abs=2.0,
        z_fraction=0.5,
        z_abs=8.0,
        orientation_type="round",
    )

    assert (
        generate_placement_from_pose(base_pose, [], slab, config, material_type="slab")
        is None
    )
    for bad_pose in (
        dataclasses.replace(base_pose, conformer_index=-1),
        dataclasses.replace(base_pose, conformer_index=3),
        dataclasses.replace(base_pose, x_abs=float("nan")),
        dataclasses.replace(base_pose, y_abs=float("inf")),
        dataclasses.replace(base_pose, z_abs=None),
        dataclasses.replace(base_pose, z_abs=float("nan")),
        # Embedded inside slab -> validation rejects and returns None.
        dataclasses.replace(base_pose, z_abs=0.0),
    ):
        assert (
            generate_placement_from_pose(
                bad_pose, [water], slab, config, material_type="slab"
            )
            is None
        )

    # _finalize_placement returns ("missing_z_abs") when z_abs is None.
    ctx = _PlacementContext(
        pose=dataclasses.replace(base_pose, z_abs=None),
        rotated_pos=water.get_positions(),
        surface_ref=5.4,
        site=None,
        source="no_sites",
        use_sites=False,
        mat_type="slab",
        shape="round",
        normal=np.array([0.0, 0.0, 1.0]),
    )
    res, reason = _finalize_placement(ctx, water.copy(), slab, config)
    assert res is None and reason == "missing_z_abs"
