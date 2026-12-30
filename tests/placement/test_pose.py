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
from metalsurfer.surface_prep import apply_surface_constraints

from ..conftest import (
    make_ethanol,
    make_placement_spec,
    make_porous_framework,
    make_slab,
    make_water,
    place_adsorbate_above_slab,
    water_conformers,
)
from ._helpers import (
    _assert_replay_matches,
    _first_successful_placement,
    _identity_round_pose,
    _make_site,
    _tilted_make_slab,
)


def _make_ctx(
    pose,
    *,
    site=None,
    mat_type: str = "slab",
    surface_ref: float = 0.0,
    source: str = "test",
    use_sites: bool | None = None,
    rotated_pos=None,
    normal=(0.0, 0.0, 1.0),
    **extra,
) -> _PlacementContext:
    return _PlacementContext(
        pose=pose,
        site=site,
        mat_type=mat_type,
        surface_ref=surface_ref,
        source=source,
        use_sites=(site is not None) if use_sites is None else use_sites,
        rotated_pos=(
            np.zeros((1, 3), dtype=float)
            if rotated_pos is None
            else np.asarray(rotated_pos, dtype=float)
        ),
        normal=np.asarray(normal, dtype=float),
        **extra,
    )


def _first_atop_site(slab: Atoms, config: AdsorptionConfig):
    ctx_sites = _get_unique_sites_for_specs(slab, config, material_type="slab")
    site_index = next(
        (i for i, s in enumerate(ctx_sites.sites) if s.site_type == "atop"), 0
    )
    return ctx_sites, site_index, ctx_sites.sites[site_index]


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
    vdw_only: bool = False,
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
    allowed = _allowed_clearances(symbols, slab_symbols, config, vdw_only=vdw_only)
    bounds = _wall_cleared_bounds_from_frame(frame, allowed)
    assert bounds is not None
    return bounds[0]


@pytest.mark.parametrize(
    (
        "mol_fn",
        "z_offset",
        "xy_shift",
        "strict",
        "require_multi",
        "max_approach",
        "min_atoms",
        "cov_scale",
        "expect_ok",
        "expected_reason",
    ),
    [
        (
            make_water,
            2.2,
            2.0,
            True,
            False,
            3.0,
            1,
            1.35,
            True,
            "placement_geometry_valid",
        ),
        (
            make_water,
            5.0,
            0.0,
            True,
            False,
            3.0,
            1,
            1.1,
            False,
            "contact_distance_too_large",
        ),
        (
            make_water,
            2.0,
            0.0,
            True,
            False,
            3.0,
            3,
            1.1,
            False,
            "insufficient_contact_atoms",
        ),
        (
            lambda: Atoms("He", positions=[[0.0, 0.0, 0.0]]),
            2.0,
            2.0,
            False,
            True,
            3.5,
            1,
            1.35,
            False,
            "insufficient_contact_atoms",
        ),
        (
            make_water,
            2.0,
            2.0,
            False,
            True,
            3.5,
            1,
            1.35,
            True,
            "placement_geometry_valid",
        ),
    ],
    ids=[
        "strict_good",
        "strict_too_far",
        "strict_low_contacts",
        "multi_rejects_mono",
        "multi_accepts_water",
    ],
)
def test_initial_contact_quality_validation(
    mol_fn,
    z_offset,
    xy_shift,
    strict,
    require_multi,
    max_approach,
    min_atoms,
    cov_scale,
    expect_ok,
    expected_reason,
):
    slab = make_slab()
    ads = place_adsorbate_above_slab(
        slab, mol_fn(), z_offset=z_offset, x_shift=xy_shift, y_shift=xy_shift
    )
    if require_multi and expect_ok:
        metrics = calculate_contact_quality(
            ads, slab, contact_covalent_scale=cov_scale, material_type="slab"
        )
        assert int(metrics["num_contacting_atoms"]) >= 2, metrics
    ok, reason = check_initial_contact_quality(
        ads,
        slab,
        strict_initial_placement=strict,
        require_multiple_contact=require_multi,
        max_closest_approach=max_approach,
        min_contact_atoms=min_atoms,
        contact_covalent_scale=cov_scale,
        material_type="slab",
    )
    assert ok is expect_ok and reason == expected_reason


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
    assert "contact_distance_too_large" in reasons
    assert "initial_distance_or_site_constraints" not in reasons


def _rotated_slab() -> Atoms:
    slab = make_slab()
    cell = np.array(slab.get_cell(), dtype=float)
    c30 = float(np.sqrt(3.0) / 2.0)
    rot = np.array(
        [[c30, -0.5, 0.0], [0.5, c30, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    cell[:3] = rot @ cell[:3]
    slab.set_cell(cell)
    return slab


@pytest.mark.parametrize(
    ("slab_factory", "mode", "n_desired"),
    [
        (make_slab, "spec", 10),
        (make_slab, "pose", 10),
        (_rotated_slab, "pose", 20),
        (_tilted_make_slab, "pose", 20),
    ],
    ids=["slab-spec", "slab-pose", "rotated-pose", "tilted-pose"],
)
def test_slab_replay_reproduces_positions(slab_factory, mode, n_desired):
    slab = slab_factory()
    config = AdsorptionConfig(num_placements=n_desired)
    conformers = water_conformers()
    spec, result = _first_successful_placement(
        conformers, slab, config, "O", n_desired=n_desired
    )
    assert spec is not None and result is not None
    adsorbate, descriptor = result
    _assert_replay_matches(mode, adsorbate, descriptor, spec, conformers, slab, config)


def test_generate_placement_from_spec_invalid_conformer_index():
    slab = make_slab()
    config = AdsorptionConfig()
    water = make_water()
    spec = make_placement_spec(0, conformer_index=3, site_index=0)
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
    bad = make_placement_spec(0, site_index=len(ctx.sites) + 10)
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


def test_validate_posed_adsorbate_and_distance_check_reuse_slab_scratch():
    """Passing slab scratch agrees with no-scratch in both validation and distance check."""
    from metalsurfer.placement import geometry as geom
    from metalsurfer.placement.pose.checks import _build_slab_distance_scratch

    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.2, x_shift=2.0, y_shift=2.0
    )
    config = AdsorptionConfig()
    scratch = _build_slab_distance_scratch(slab, None, "slab")
    assert scratch.slab_cov_r is not None

    reason_no_scratch = _validate_posed_adsorbate(
        water, slab, config, material_type="slab"
    )
    reason_scratch = _validate_posed_adsorbate(
        water, slab, config, slab_scratch=scratch, material_type="slab"
    )
    assert reason_no_scratch == reason_scratch
    assert reason_no_scratch is None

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

    pose = _identity_round_pose(x_abs=0.0, y_abs=0.0, z_abs=0.0, site_type=None)
    ctx = _make_ctx(pose, mat_type="nanoparticle", normal=n_hat)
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
    pose = _identity_round_pose(
        x_abs=float(center[0]), y_abs=float(center[1]), z_abs=float(center[2])
    )
    ctx = _make_ctx(pose, normal=n_hat)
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
    from metalsurfer.placement.geometry import _binding_atom_candidates
    from metalsurfer.placement.pose.height import (
        _allowed_clearances,
        _height_above_supports,
    )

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
    spec = make_placement_spec(
        0,
        orientation_type="EN-down",
        en_atom_index=0 if len(binders) > 1 else None,
        site_index=site_index,
        site_type=str(site.site_type),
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
    gate = (
        float(_allowed_clearances(["O"], [surface_symbol], config)[0, 0])
        if surface_symbol is not None
        else float(config.min_initial_distance)
    )
    contact_ref = _height_above_supports(
        site,
        slab.get_positions(),
        n_hat,
        fallback=float(ctx.surface_ref),
    )
    atom_h = (
        ctx.rotated_pos + np.array([ctx.pose.x_abs, ctx.pose.y_abs, ctx.pose.z_abs])
    ) @ n_hat
    # Oxygen clears the pairwise gate; H must sit strictly above O.
    assert float(atom_h[o_idx]) >= contact_ref + gate - 0.05
    h_idxs = [i for i, s in enumerate(symbols) if s == "H"]
    for hi in h_idxs:
        assert float(atom_h[hi]) > float(atom_h[o_idx])


def test_pairwise_contact_raises_com_when_non_binder_is_closest():
    """Tilted molecule: pairwise 1D raises COM so a low H clears the gate."""
    from metalsurfer.placement.geometry import check_initial_placement_distance

    slab = make_slab()
    # Linear-ish OH with H sticking below O along -z before orientation.
    mol = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -0.96]])
    mol.center()
    config = AdsorptionConfig(seed=0)
    ctx_sites, site_index, site = _first_atop_site(slab, config)
    o_idx = 0
    spec = make_placement_spec(
        0,
        orientation_type="EN-down",
        en_atom_index=o_idx,
        site_index=site_index,
        site_type=str(site.site_type),
        tilt_deg=45.0,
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


@pytest.mark.parametrize(
    ("clearance", "slab_z", "collapsed"),
    [(1.0e6, 5.0, True), (0.5, 0.0, False)],
    ids=["clashing_collapses", "clear_stays_at_centre"],
)
def test_void_interval_centre_behaviour(clearance, slab_z, collapsed):
    """Void intervals collapse to nominal when clashing, or preserve vertex when clear."""
    site = _make_site(
        [0.0, 0.0, 5.0],
        site_type="pore",
        source="test",
        slab_indices=(),
        env_fingerprint=(("C",), (0,), 0),
        kind="void",
    )
    interval = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["H"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[0.0, 0.0, slab_z], [1.5, 0.0, slab_z]], dtype=float),
        slab_symbols=["C", "C"],
        cell=np.eye(3) * 20.0,
        pbc=[True, True, True],
        config=AdsorptionConfig(seed=0, min_initial_distance=clearance),
    )
    assert interval is not None
    if collapsed:
        assert interval.com_lo == pytest.approx(interval.com_nominal)
        assert interval.com_hi == pytest.approx(interval.com_nominal)
    else:
        assert interval.com_nominal == pytest.approx(5.0, abs=1e-9)
        assert interval.com_lo <= interval.com_nominal <= interval.com_hi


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
    wall = _make_site(
        [0.0, 0.0, 0.0],
        site_type="atop",
        source="test",
        env_fingerprint=(("C",), (0,), 0),
        kind="wall",
    )
    void = _make_site(
        [0.0, 0.0, 8.0],
        site_type="pore",
        source="test",
        slab_indices=(),
        env_fingerprint=(("C",), (0,), 0),
        kind="void",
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
    """Inverse then forward recovers COM height within 1e-9, including point intervals."""
    assert _z_fraction_from_com_height(1.0, 1.0, 1.0, 1.0) == 0.5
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


def test_analytic_height_recovery_z_fraction_replays_nudged_com(monkeypatch):
    """Recovered z_fraction maps back to the clamped COM height."""
    from metalsurfer.placement.pose import recovery as recovery_mod
    from metalsurfer.placement.pose.recovery import _analytic_height_recovery

    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    origin = np.array([1.0, 2.0, 5.0], dtype=float)
    com_lo, com_nominal, com_hi = 4.5, 5.0, 6.0
    pose = _identity_round_pose(
        x_abs=float(origin[0]), y_abs=float(origin[1]), z_abs=float(origin[2])
    )
    ctx = _make_ctx(
        pose,
        site=_make_site(
            [1.0, 2.0, 4.0],
            site_type="atop",
            source="test",
            normal=n_hat,
            env_fingerprint=(("Ru",), (0,), 1),
        ),
        surface_ref=4.0,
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

    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(seed=0)
    ctx_sites, site_index, site = _first_atop_site(slab, config)
    o_idx = list(water.get_chemical_symbols()).index("O")
    heights = []
    for zf in (0.1, 0.5, 0.9):
        spec = make_placement_spec(
            0,
            orientation_type="EN-down",
            en_atom_index=o_idx,
            site_index=site_index,
            site_type=str(site.site_type),
            z_fraction=zf,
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
    from metalsurfer.placement.pose.height import (
        _allowed_clearances,
        _framework_plane_height,
        _height_above_supports,
        _resolve_surface_ref,
    )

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
    spec = make_placement_spec(
        0,
        orientation_type="EN-down",
        en_atom_index=o_idx,
        site_index=site_index,
        site_type=str(site.site_type),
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
        fallback=float(ctx.surface_ref),
    )
    # Catalog identity is the support-plane anchor (plugin lift is probe-only).
    site_h = float(np.dot(np.asarray(site.xyz, dtype=float), n_hat))
    assert site_h == pytest.approx(support_h, abs=1e-6)
    # Local surface_ref and contact share the framework plane (never a lift).
    assert float(ctx.surface_ref) == pytest.approx(support_h, abs=1e-9)
    surface_symbol = slab.get_chemical_symbols()[int(site.slab_indices[0])]
    gate = float(_allowed_clearances(["O"], [surface_symbol], config)[0, 0])
    atom_h = (
        ctx.rotated_pos + np.array([ctx.pose.x_abs, ctx.pose.y_abs, ctx.pose.z_abs])
    ) @ n_hat
    # Contact clears the pairwise gate above the support plane.
    assert float(atom_h[o_idx]) >= support_h + gate - 1e-9

    lifted = _make_site(
        np.asarray(site.xyz, dtype=float) + 2.0 * n_hat,
        site_type=site.site_type,
        source=source,
        normal=site.normal,
        slab_indices=site.slab_indices,
        env_fingerprint=site.env_fingerprint,
    )
    fw = _framework_plane_height(lifted, pos, n_hat)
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
        fallback=ref,
    ) == pytest.approx(support_h, abs=1e-9)


def test_framework_plane_height_uses_mic_supports_on_porous_wall():
    """Primary-cell support height must not pick the far periodic image."""
    from metalsurfer.placement.pose.height import _framework_plane_height

    cell = np.diag([10.0, 10.0, 10.0])
    positions = np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]], dtype=float)
    n_hat = np.array([1.0, 0.0, 0.0], dtype=float)
    site = _make_site(
        [0.05, 5.0, 5.0],
        site_type="bridge",
        source="test",
        normal=n_hat,
        slab_indices=(0, 1),
        material_type="porous",
        env_fingerprint=(("C", "C"), (0, 0), 0),
    )
    mic_h = _framework_plane_height(
        site, positions, n_hat, cell=cell, pbc=[True, True, True]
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
    spec = make_placement_spec(0, site_index=wide_index)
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
    from metalsurfer.placement.pose.height import _com_hi_for_vdw_landing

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
    vdw = _pairwise_contact_com_height(**kwargs, vdw_only=True)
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
    site = _make_site(
        site_xyz,
        site_type="atop",
        source="test",
        env_fingerprint=((), (), 0),
        kind="wall",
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
    ctx_sites, site_index, site = _first_atop_site(slab, config)
    spec = make_placement_spec(
        0,
        orientation_type="parallel",
        site_index=site_index,
        site_type=str(site.site_type),
    )
    pose_cache = _PoseBatchCache()
    stale = _HeightInterval(
        com_lo=-999.0,
        com_nominal=-998.0,
        com_hi=-997.0,
        contact_fail_reason=None,
    )
    pose_cache.height_intervals.store(_height_interval_family_key(spec), stale)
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
    spec = make_placement_spec(
        0,
        orientation_type="parallel",
        site_index=0,
        site_type=str(site0.site_type),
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

    assert _optional_slab_xy_frac(np.array([1.0, 2.0, 3.0]), np.zeros((3, 3))) == (
        None,
        None,
    )
    slab = make_slab()
    pose = _identity_round_pose(x_abs=0.0, y_abs=0.0, z_abs=5.0, quat_w=float("nan"))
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
    from metalsurfer.placement.pose.checks import _config_mixed_thresholds
    from metalsurfer.placement.pose.recovery import _contact_penetration_detail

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
    vdw_m = tabulated_radii(["O"], kind="vdw")
    vdw_s = tabulated_radii(["Pt"], kind="vdw")
    thresh = _config_mixed_thresholds(
        cov_m,
        cov_s,
        n_substrate=1,
        config=cfg,
        enforce_vdw=True,
        moving_vdw_radii=vdw_m,
        fixed_vdw_radii=vdw_s,
    )
    cov_floor = substrate_floor_thresholds(cov_m, cov_s, scale=0.8, absolute_floor=1.2)
    assert float(thresh[0, 0]) >= float(cov_floor[0, 0])
    assert float(thresh[0, 0]) > 2.5


def _porous_wall_interval(
    slab_positions,
    slab_symbols: list[str],
    cell,
    *,
    site_xyz,
    rotated_pos=None,
    symbols: list[str] | None = None,
    config: AdsorptionConfig | None = None,
) -> _HeightInterval | None:
    """Compute a 3D-PBC porous wall height interval at *site_xyz* along +z."""
    site = _make_site(
        site_xyz,
        site_type="atop",
        source="test",
        slab_indices=(0,),
        material_type="porous",
        kind="wall",
    )
    rot = (
        np.zeros((1, 3), dtype=float)
        if rotated_pos is None
        else np.asarray(rotated_pos, dtype=float)
    )
    return _feasible_height_interval(
        rot,
        ["O"] if symbols is None else symbols,
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.asarray(slab_positions, dtype=float),
        slab_symbols=slab_symbols,
        cell=np.asarray(cell, dtype=float),
        pbc=[True, True, True],
        config=AdsorptionConfig() if config is None else config,
    )


def test_wall_height_stops_before_opposite_pore_wall_and_porous_occupancy_keeps_guests():
    """Wall heights stop in the open pore interval instead of jumping through Wall B."""
    from metalsurfer.placement.occupancy import bound_adsorbate_cloud

    # Two parallel walls at z=0 and z=8 in a 3D periodic cell.
    slab_pos = np.array([[5.0, 5.0, 0.0], [5.0, 5.0, 8.0]], dtype=float)
    iv = _porous_wall_interval(
        slab_pos,
        ["Cu", "Cu"],
        np.diag([10.0, 10.0, 16.0]),
        site_xyz=[5.0, 5.0, 0.0],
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
    from metalsurfer.placement.pose.checks import _config_mixed_thresholds

    cov_m = tabulated_radii(["O"], kind="covalent")
    cov_s = tabulated_radii(["Pt"], kind="covalent")
    with pytest.raises(ValueError, match="fixed_vdw_radii"):
        _config_mixed_thresholds(
            cov_m,
            cov_s,
            n_substrate=1,
            config=AdsorptionConfig(),
            enforce_vdw=True,
            moving_vdw_radii=tabulated_radii(["O"], kind="vdw"),
            fixed_vdw_radii=None,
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


@pytest.mark.parametrize(
    ("slab_pos", "slab_syms", "cell_diag", "site_xyz", "rotated_pos", "ads_syms"),
    [
        pytest.param(
            [[6.0, 6.0, 1.5 * k] for k in range(8)],
            ["Zr"] * 8,
            [12.0, 12.0, 12.0],
            [6.0, 6.0, 0.0],
            None,
            ["O"],
            id="dense_column_occluded",
        ),
        pytest.param(
            [[6.0, 6.0, 0.0], [6.0, 6.0, 3.0]],
            ["Zr", "Zr"],
            [12.0, 12.0, 20.0],
            [6.0, 6.0, 0.0],
            None,
            ["O"],
            id="thin_blocking_wall_single_atom",
        ),
        pytest.param(
            [[6.0, 6.0, 0.0], [6.0, 6.0, 3.0]],
            ["Zr", "Zr"],
            [12.0, 12.0, 20.0],
            [6.0, 6.0, 0.0],
            [[0.0, 0.0, -0.565], [0.0, 0.0, 0.565]],
            ["C", "O"],
            id="thin_blocking_wall_upright_co",
        ),
        pytest.param(
            [[5.0, 5.0, 0.0], [5.0, 5.0, 1.6]],
            ["Cu", "Cu"],
            [10.0, 10.0, 16.0],
            [5.0, 5.0, 0.0],
            None,
            ["C"],
            id="close_roof_blocks_wall",
        ),
    ],
)
def test_3d_pbc_occluded_and_blocking_walls_return_none(
    slab_pos, slab_syms, cell_diag, site_xyz, rotated_pos, ads_syms
):
    """Occluded, thin-blocking, or close-roof 3D-PBC wall sites return None."""
    iv = _porous_wall_interval(
        slab_pos,
        slab_syms,
        np.diag(cell_diag),
        site_xyz=site_xyz,
        rotated_pos=rotated_pos,
        symbols=ads_syms,
    )
    assert iv is None


def test_valid_wall_includes_floor_d_above_protruding_support():
    """Multi-atom adsorbate must not land in a pocket below protruding support atoms."""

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
    # 5 A upright chain along z: lowest atom at rel_z = -2.5 -> contact COM > 4.0 A.
    rot = np.array([[0.0, 0.0, -2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], dtype=float)
    iv = _porous_wall_interval(
        slab_pos,
        ["Cu", "Cu"],
        np.diag([8.0, 8.0, 24.0]),
        site_xyz=[4.0, 4.0, 0.0],
        rotated_pos=rot,
        symbols=["C", "C", "C"],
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
    iv = _porous_wall_interval(
        slab_pos,
        ["O", "O", "O"],
        np.diag([12.0, 12.0, 20.0]),
        site_xyz=[6.0, 6.0, 0.0],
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
    rotated, best_R = _principal_axis_rotation(
        canon, np.array([0.0, 0.0, 1.0], dtype=float)
    )
    np.testing.assert_allclose(best_R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(rotated, canon, atol=1e-12)

    # Circular angle tie-breaker: -10° beats 180° when rotated to tie at -10°.
    from metalsurfer.placement.geometry import _rotation_around_axis

    tilted = (_rotation_around_axis(np.array([1.0, 0.0, 0.0]), 10.0) @ canon.T).T
    _, r_back = _principal_axis_rotation(tilted, np.array([0.0, 0.0, 1.0], dtype=float))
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
        rot_j, r_j = _principal_axis_rotation(canon, n_hat)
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
    rot_f, _ = _principal_axis_rotation(canon, n_facet)
    assert float(np.ptp(rot_f @ n_facet)) < 1e-5


def test_pose_cache_helpers_and_strict_recovery_interval():
    from metalsurfer.placement.pose.build import build_pose_batch_cache
    from metalsurfer.placement.pose.context import (
        pose_cache_cell,
        pose_cache_positions,
    )

    slab = Atoms("Cu", positions=[[0, 0, 0]], cell=[[4, 0, 0], [0, 4, 0], [0, 0, 20]])
    assert np.allclose(pose_cache_cell(None, slab), slab.get_cell())
    assert np.allclose(pose_cache_positions(None, slab), slab.get_positions())
    cache = build_pose_batch_cache(slab, [])
    assert pose_cache_cell(cache, slab) is cache.cell
    assert pose_cache_positions(cache, slab) is cache.positions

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

    slab = make_slab()
    water = make_water()
    config = AdsorptionConfig(seed=0)
    base_pose = _identity_round_pose(x_abs=2.0, y_abs=2.0, z_abs=8.0)

    assert (
        generate_placement_from_pose(base_pose, [], slab, config, material_type="slab")
        is None
    )
    for bad_pose in (
        dataclasses.replace(base_pose, conformer_index=-1),
        dataclasses.replace(base_pose, conformer_index=3),
        dataclasses.replace(base_pose, x_abs=float("nan")),
        dataclasses.replace(base_pose, y_abs=float("inf")),
        # Embedded inside slab -> validation rejects and returns None.
        dataclasses.replace(base_pose, z_abs=0.0),
    ):
        assert (
            generate_placement_from_pose(
                bad_pose, [water], slab, config, material_type="slab"
            )
            is None
        )

    # Negative site_index replay emits consistent no_sites / global_top_layer metadata.
    global_pose = dataclasses.replace(base_pose, site_index=-1)
    replayed = generate_placement_from_pose(
        global_pose, [water], slab, config, material_type="slab"
    )
    assert replayed is not None
    _, desc = replayed
    assert desc.site_reference_frame == "global_top_layer"
    assert desc.placement_mode_resolved == "no_sites"
    assert desc.site_source == "no_sites"


def test_recover_distance_failure_vdw_overlap_and_xy_fallback():
    """vdw_overlap lifts via VdW penetration; clash_descent=False falls back to XY offsets."""
    from metalsurfer.placement.pose.recovery import _recover_distance_failure

    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    slab = Atoms(
        "Pt",
        positions=[[5.0, 5.0, 0.0]],
        cell=np.diag([10.0, 10.0, 20.0]),
        pbc=[True, True, False],
    )
    site = _make_site([5.0, 5.0, 0.0], site_type="atop", source="test", normal=n_hat)

    # 1. VdW overlap at z=2.5 (clears covalent floor ~1.6 Å, fails VdW ~3.27 Å).
    cfg_vdw = AdsorptionConfig(
        min_initial_distance=1.2,
        min_contact_ratio=0.8,
        reject_vdw_overlaps=True,
        vdw_overlap_scale=1.0,
    )
    ads_vdw = Atoms("O", positions=[[5.0, 5.0, 2.5]])
    ctx_vdw = _make_ctx(
        _identity_round_pose(x_abs=5.0, y_abs=5.0, z_abs=2.5),
        site=site,
        normal=n_hat,
        com_lo=1.6,
        com_nominal=2.5,
        com_hi=4.5,
    )
    assert (
        _validate_posed_adsorbate(ads_vdw, slab, cfg_vdw, material_type="slab")
        == "vdw_overlap"
    )
    rec_vdw, reason_vdw = _recover_distance_failure(
        ctx_vdw, ads_vdw, slab, cfg_vdw, "vdw_overlap"
    )
    assert reason_vdw is None
    assert float(rec_vdw.pose.z_abs) > 3.2

    # 2. placement_clash_descent=False falls back to _xy_recovery_offsets on lateral clash.
    covered = slab.copy() + Atoms("O", positions=[[5.2, 5.0, 2.5]])
    cfg_xy = AdsorptionConfig(
        seed=0,
        placement_clash_descent=False,
        placement_x_range=(-2.5, 2.5),
        placement_y_range=(-2.5, 2.5),
    )
    ads_xy = Atoms("O", positions=[[5.0, 5.0, 2.5]])
    ctx_xy = _make_ctx(
        _identity_round_pose(x_abs=5.0, y_abs=5.0, z_abs=2.5),
        site=site,
        normal=n_hat,
        com_lo=2.5,
        com_nominal=2.5,
        com_hi=2.5,
    )
    assert (
        _validate_posed_adsorbate(
            ads_xy, covered, cfg_xy, slab_for_sites=slab, material_type="slab"
        )
        == "adsorbate_overlap"
    )
    rec_xy, reason_xy = _recover_distance_failure(
        ctx_xy,
        ads_xy,
        covered,
        cfg_xy,
        "adsorbate_overlap",
        slab_for_sites=slab,
    )
    assert reason_xy is None
    assert np.hypot(rec_xy.pose.x_abs - 5.0, rec_xy.pose.y_abs - 5.0) > 0.5


def test_analytic_height_recovery_oblique_chord_and_porous_overhead():
    """Oblique contact_distance_too_large/too_far uses chord step; porous overhead nudges down."""
    from metalsurfer.placement.pose.recovery import _analytic_height_recovery

    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    # 1. Oblique slab atom at lateral=2.0, dz=3.0 (d = sqrt(13) ≈ 3.606 > target=2.5).
    # Simple radial step (1.106) leaves dz=1.894 -> d=2.75 > 2.5; chord step reaches dz<=1.5.
    slab = Atoms(
        "Pt",
        positions=[[7.0, 5.0, 0.0]],
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[True, True, False],
    )
    ads = Atoms("O", positions=[[5.0, 5.0, 3.0]])
    ctx = _make_ctx(
        _identity_round_pose(x_abs=5.0, y_abs=5.0, z_abs=3.0),
        site=_make_site([5.0, 5.0, 0.0], site_type="atop", source="test", normal=n_hat),
        normal=n_hat,
        com_lo=0.5,
        com_nominal=2.0,
        com_hi=4.0,
    )
    for mode, cfg in (
        (
            "contact_distance_too_large",
            AdsorptionConfig(strict_initial_placement=True, max_closest_approach=2.5),
        ),
        ("too_far", AdsorptionConfig(max_initial_distance=2.5)),
    ):
        out = _analytic_height_recovery(
            ctx, ads, slab, cfg, mode, slab_for_sites=slab, slab_scratch=None
        )
        assert out is not None
        center, _zf = out
        assert float(center[2]) < 1.5
        assert float(np.linalg.norm(center - np.array([7.0, 5.0, 0.0]))) <= 2.5

    # 2. Porous 3D-PBC overhead wall (n_dot > 0) pushes COM DOWN away from ceiling.
    porous = Atoms(
        "Cu2",
        positions=[[5.0, 5.0, 0.0], [5.0, 5.0, 5.0]],
        cell=np.diag([12.0, 12.0, 12.0]),
        pbc=[True, True, True],
    )
    ads_pore = Atoms("O", positions=[[5.0, 5.0, 4.2]])  # clashes with ceiling at z=5.0
    ctx_pore = _make_ctx(
        _identity_round_pose(x_abs=5.0, y_abs=5.0, z_abs=4.2),
        site=_make_site(
            [5.0, 5.0, 0.0],
            site_type="atop",
            source="test",
            normal=n_hat,
            material_type="porous",
        ),
        mat_type="porous",
        normal=n_hat,
        com_lo=1.5,
        com_nominal=2.5,
        com_hi=4.5,
    )
    out_pore = _analytic_height_recovery(
        ctx_pore,
        ads_pore,
        porous,
        AdsorptionConfig(),
        "too_close",
        slab_for_sites=porous,
        slab_scratch=None,
    )
    assert out_pore is not None
    center_pore, _ = out_pore
    assert float(center_pore[2]) < 4.2


def test_tilted_normal_2d_pbc_wall_interval_on_small_1x1_cu111():
    """Tilted wall normal on a 1x1 Cu(111) cell expands 2D images and stays clash-free."""
    from ase.build import fcc111

    from metalsurfer.placement.geometry import check_initial_placement_distance

    slab = fcc111("Cu", (1, 1, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    top_idx = int(np.argmax(pos[:, 2]))
    tilted_n = np.array([0.7, 0.0, 0.7], dtype=float)
    tilted_n /= float(np.linalg.norm(tilted_n))
    site = _make_site(
        pos[top_idx],
        site_type="atop",
        source="test",
        normal=tilted_n,
        slab_indices=(top_idx,),
    )
    water = make_water()
    rot = water.get_positions() - water.get_center_of_mass()
    cfg = AdsorptionConfig()
    iv = _feasible_height_interval(
        rot,
        list(water.get_chemical_symbols()),
        site=site,
        place_normal=tilted_n,
        slab_positions=pos,
        slab_symbols=list(slab.get_chemical_symbols()),
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=[True, True, False],
        config=cfg,
    )
    assert iv is not None
    base = np.asarray(site.xyz, dtype=float)
    center = base + (iv.com_nominal - float(np.dot(base, tilted_n))) * tilted_n
    posed = water.copy()
    posed.set_positions(rot + center)
    ok, _d, reason = check_initial_placement_distance(posed, slab, material_type="slab")
    assert ok, reason


def test_left_handed_slab_no_site_pose_replay():
    """Left-handed slab (det < 0) replays site=None pose above the exposed surface."""
    slab = make_slab(nx=2, ny=2)
    cell = np.asarray(slab.get_cell(), dtype=float).copy()
    cell[[0, 1]] = cell[[1, 0]]  # swap a and b -> det < 0
    assert float(np.linalg.det(cell)) < 0.0
    slab.set_cell(cell, scale_atoms=False)

    z_top = float(np.max(slab.get_positions()[:, 2]))
    pose = _identity_round_pose(x_abs=2.0, y_abs=2.0, z_abs=z_top + 2.5, site_index=-1)
    replayed = generate_placement_from_pose(
        pose, [make_water()], slab, AdsorptionConfig(seed=0), material_type="slab"
    )
    assert replayed is not None
    ads, desc = replayed
    assert desc.z_offset == pytest.approx(2.5, abs=1e-6)
    assert float(np.mean(ads.get_positions()[:, 2])) == pytest.approx(
        z_top + 2.5, abs=1e-6
    )


def test_pose_from_spec_cache_isolates_site_tangent_basis():
    """Distinct site.tangent_basis orientations must not collide in pose_cache.height_intervals."""
    from metalsurfer.placement.site_context import SiteContext

    # Two-atom slab: support at (5,5,0) and raised neighbor at (7.0,5.0,1.4) along +x.
    slab = Atoms(
        "Cu2",
        positions=[[5.0, 5.0, 0.0], [7.0, 5.0, 1.4]],
        cell=np.diag([12.0, 12.0, 20.0]),
        pbc=[True, True, False],
    )
    # Linear dimer tilted 45° along local tangent axis e1: hits neighbor when e1=+x, clears when e1=+y.
    dimer = Atoms("C2", positions=[[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]])
    tb_x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    tb_y = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
    site_x = _make_site(
        [5.0, 5.0, 0.0], site_type="atop", source="test", tangent_basis=tb_x
    )
    site_y = _make_site(
        [5.0, 5.0, 0.0], site_type="atop", source="test", tangent_basis=tb_y
    )
    cfg = AdsorptionConfig(seed=0)
    spec = make_placement_spec(
        0, orientation_type="parallel", site_index=0, site_type="atop", tilt_deg=45.0
    )
    pose_cache = _PoseBatchCache()
    ctx_x, fail_x = _pose_from_spec(
        dimer,
        spec,
        slab,
        cfg,
        "C=C",
        site_context=SiteContext(sites=[site_x], use_sites=True, source="test"),
        pose_cache=pose_cache,
        material_type="slab",
        _site_context_resolved=True,
    )
    ctx_y, fail_y = _pose_from_spec(
        dimer,
        spec,
        slab,
        cfg,
        "C=C",
        site_context=SiteContext(sites=[site_y], use_sites=True, source="test"),
        pose_cache=pose_cache,
        material_type="slab",
        _site_context_resolved=True,
    )
    assert fail_x is None and ctx_x is not None
    assert fail_y is None and ctx_y is not None
    assert len(pose_cache.height_intervals) == 2
    assert float(ctx_x.pose.z_abs) != pytest.approx(float(ctx_y.pose.z_abs), abs=1e-2)


def test_ensure_slab_scratch_rebuilds_on_len_change_and_recover_z_offset_radial():
    """Stale slab_scratch rebuilds when slab length changes; _recover_z_offset uses radial_origin."""
    from metalsurfer.placement.pose.checks import _ensure_slab_distance_scratch
    from metalsurfer.placement.pose.recovery import _recover_z_offset

    slab_a = make_slab(nx=2, ny=2, n_layers=1)
    slab_b = make_slab(nx=3, ny=2, n_layers=1)
    _, scratch_a = _ensure_slab_distance_scratch(slab_a, None, "slab", None)
    assert len(scratch_a.slab_pos) == len(slab_a)
    _, scratch_b = _ensure_slab_distance_scratch(slab_b, None, "slab", scratch_a)
    assert scratch_b is not scratch_a and len(scratch_b.slab_pos) == len(slab_b)

    # Zero-cell no-site nanoparticle: radial_origin computes radial distance minus surface_ref.
    origin = np.array([1.0, 2.0, 3.0], dtype=float)
    pose = _identity_round_pose(x_abs=1.0, y_abs=5.0, z_abs=7.0, site_index=-1)
    ctx = _make_ctx(
        pose,
        mat_type="nanoparticle",
        surface_ref=2.5,
        source="no_sites",
        z_base_lo=0.5,
        z_base_hi=3.5,
        radial_origin=origin,
    )
    # ||(1, 5, 7) - (1, 2, 3)|| = hypot(3, 4) = 5.0 -> 5.0 - 2.5 = 2.5.
    assert _recover_z_offset(ctx, 7.0) == pytest.approx(2.5, abs=1e-12)


def test_wall_cleared_bounds_no_opposite_wall_piercing_and_corrugated_wall_allowed():
    """Opposite wall blocks piercing by upright polyatomics; corrugated wall neighbors lift freely."""
    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)

    # 1. Opposite-wall piercing: slit pore at z=4.5 A, upright polyatomic rel_h=[-2.5, +2.5],
    #    work_allowed=1.5 -> upper atom cannot pierce past z=4.5 A.
    rot_tall = np.array([[0.0, 0.0, -2.5], [0.0, 0.0, 2.5]], dtype=float)
    frame_slit = _contact_frame(
        rot_tall,
        site_xyz=np.array([0.0, 0.0, 0.0]),
        place_normal=n_hat,
        slab_positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.5]], dtype=float),
        cell=np.eye(3),
        pbc=[False, False, False],
    )
    assert (
        _wall_cleared_bounds_from_frame(
            frame_slit,
            np.full((2, 2), 1.5, dtype=float),
            support_plane_h=0.0,
            max_shift=10.0,
        )
        is None
    )

    # 2. Corrugated open-metal porous wall: support at z=0, protruding adjacent linker O at
    #    (0.7, 0, 0.8), opposite wall at z=10 -> lifts above z=2.67 into free pore space.
    frame_corr = _contact_frame(
        np.zeros((1, 3), dtype=float),
        site_xyz=np.array([0.0, 0.0, 0.0]),
        place_normal=n_hat,
        slab_positions=np.array(
            [[0.0, 0.0, 0.0], [0.7, 0.0, 0.8], [0.0, 0.0, 10.0]], dtype=float
        ),
        cell=np.eye(3),
        pbc=[False, False, False],
    )
    bounds_corr = _wall_cleared_bounds_from_frame(
        frame_corr,
        np.full((1, 3), 2.0, dtype=float),
        support_plane_h=0.0,
        max_shift=12.0,
    )
    assert bounds_corr is not None
    assert bounds_corr[0] > 2.6
    assert bounds_corr[1] < 8.1

    # 3. Low overhang with a pocket strictly above d_support stays capped under the overhang.
    frame_over = _contact_frame(
        np.zeros((1, 3), dtype=float),
        site_xyz=np.array([0.0, 0.0, 0.0]),
        place_normal=n_hat,
        slab_positions=np.array([[1.5, 0.0, 1.8]], dtype=float),
        cell=np.eye(3),
        pbc=[False, False, False],
    )
    bounds_over = _wall_cleared_bounds_from_frame(
        frame_over,
        np.full((1, 1), 2.0, dtype=float),
        support_plane_h=0.0,
        max_shift=10.0,
    )
    assert bounds_over is not None
    assert 0.0 < bounds_over[0] <= bounds_over[1] < 0.5


def test_expand_pbc_contact_frame_skewed_cell_finds_reduced_image():
    """_expand_pbc_contact_frame uses reduced basis so skewed-cell images at n0=-4 are found."""
    from metalsurfer.placement.pose.height import _expand_pbc_contact_frame

    cell = np.array([[4.0, 0.0, 0.0], [14.0, 4.0, 0.0], [0.0, 0.0, 10.0]], dtype=float)
    pbc = np.array([True, True, True], dtype=bool)
    # In the reduced basis b_red = [[4,0,0], [-2,4,0], [0,0,10]], the image of
    # [0.7, -1.95, 0.0] shifted by (-4, +1, 0) in original cell (= [-2, 4, 0])
    # lies at [-1.3, 2.05, 0.0], distance sqrt(1.3^2 + 2.05^2) = 2.427 A <= 3.15 A.
    slab_pos = np.array([[0.7, -1.95, 0.0]], dtype=float)
    frame, orig_idx = _expand_pbc_contact_frame(
        np.zeros((1, 3), dtype=float),
        site_xyz=np.zeros(3, dtype=float),
        place_normal=np.array([0.0, 0.0, 1.0], dtype=float),
        slab_positions=slab_pos,
        cell=cell,
        pbc=pbc,
        reach=3.15,
    )
    assert len(orig_idx) >= 2
    target_lat = float(np.hypot(-1.3, 2.05))
    assert np.any(np.isclose(frame.lateral[0], target_lat, atol=1e-6))


def test_tilted_2d_slab_wall_bounds_caps_max_shift():
    """Tilted 2D-PBC slab expansion sets a finite upper_clear_h bounded by max_travel."""
    from ase.build import fcc111

    from metalsurfer.placement.pose.height import (
        _ContactShell,
        _pbc3d_max_travel,
        _wall_cleared_height_bounds,
    )

    slab = fcc111("Cu", (1, 1, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    top_idx = int(np.argmax(pos[:, 2]))
    tilted_n = np.array([0.7, 0.0, 0.7], dtype=float)
    tilted_n /= float(np.linalg.norm(tilted_n))
    site = _make_site(
        pos[top_idx],
        site_type="atop",
        source="test",
        normal=tilted_n,
        slab_indices=(top_idx,),
    )
    water = make_water()
    rot = water.get_positions() - water.get_center_of_mass()
    base = np.asarray(site.xyz, dtype=float)
    base_h = float(np.dot(base, tilted_n))
    shell = _ContactShell(
        rot_arr=rot,
        mol_syms=list(water.get_chemical_symbols()),
        base=base,
        base_h=base_h,
        n_hat=tilted_n,
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=[True, True, False],
        config=AdsorptionConfig(),
        pos=pos,
        symbols=list(slab.get_chemical_symbols()),
        n_sub=len(pos),
        has_pre_ads=False,
        n_sub_val=len(pos),
        margin=5.0,
        is_3d_pbc=False,
        cov_m=None,
        cov_s=None,
        vdw_m=None,
        shell_cov_r=None,
        shell_vdw_r=None,
    )
    cov_allowed = np.full((len(rot), len(pos)), 1.6, dtype=float)
    bounds = _wall_cleared_height_bounds(site, pos, shell, cov_allowed)
    assert bounds is not None
    contact_h, _vdw_h, upper_clear_h = bounds
    mol_extent = float(np.max(np.linalg.norm(rot, axis=1)))
    assert np.isfinite(upper_clear_h)
    assert contact_h <= upper_clear_h <= base_h + _pbc3d_max_travel(mol_extent, 4.0)


def test_zero_volume_cell_normal_consistent_with_and_without_pose_cache():
    """0D zero-volume nanoparticles never invert normals depending on pose_cache."""
    from metalsurfer.placement.pose.build import (
        _resolve_placement_frame,
        build_pose_batch_cache,
    )
    from metalsurfer.placement.pose.height import _resolve_surface_ref

    np_atoms = Atoms(
        "Au3",
        positions=[[0.0, 0.0, -2.0], [1.0, 0.0, -1.0], [0.0, 1.0, 0.5]],
        cell=np.zeros((3, 3), dtype=float),
        pbc=False,
    )
    cache = build_pose_batch_cache(np_atoms, [make_water()])
    np.testing.assert_allclose(cache.n_hat, [0.0, 0.0, 1.0])

    zero_n_site = _make_site(
        [0.0, 1.0, 0.5],
        site_type="atop",
        source="test",
        normal=(0.0, 0.0, 1.0),
        slab_indices=(2,),
        material_type="nanoparticle",
    )
    # Simulate a legacy/degenerate zero normal to verify the defensive fallback.
    object.__setattr__(zero_n_site, "normal", np.zeros(3, dtype=float))
    mat_c, ref_c, norm_c = _resolve_placement_frame(
        site=zero_n_site,
        reference=np_atoms,
        material_type="nanoparticle",
        pose_cache=cache,
    )
    mat_u, ref_u, norm_u = _resolve_placement_frame(
        site=zero_n_site,
        reference=np_atoms,
        material_type="nanoparticle",
        pose_cache=None,
    )
    assert mat_c == mat_u == "nanoparticle"
    assert ref_c == pytest.approx(ref_u)
    np.testing.assert_allclose(norm_c, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(norm_u, [0.0, 0.0, 1.0])

    ref_direct, is_local = _resolve_surface_ref(zero_n_site, np_atoms, "nanoparticle")
    assert is_local and ref_direct == pytest.approx(0.5)


def test_overhead_height_recovery_skips_upward_nudge_at_com_lo_and_nudges_down_on_slab_np():
    """Overhead clash at com_lo returns None (no upward push); overhanging slab/NP nudges down."""
    from metalsurfer.placement.pose.recovery import (
        _analytic_height_recovery,
        _recover_distance_failure,
    )

    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)

    # 1. Porous overhead clash when com_h == com_lo: analytic height recovery must return
    #    None (not nudge upward into the ceiling), letting clash descent recover laterally.
    porous = Atoms(
        "Cu2",
        positions=[[5.0, 5.0, 0.0], [5.0, 5.0, 4.0]],
        cell=np.diag([12.0, 12.0, 12.0]),
        pbc=[True, True, True],
    )
    ads_pore = Atoms("O", positions=[[5.7, 5.0, 3.0]])
    ctx_at_lo = _make_ctx(
        _identity_round_pose(x_abs=5.7, y_abs=5.0, z_abs=3.0),
        site=_make_site(
            [5.0, 5.0, 0.0],
            site_type="atop",
            source="test",
            normal=n_hat,
            material_type="porous",
        ),
        mat_type="porous",
        normal=n_hat,
        com_lo=3.0,
        com_nominal=3.0,
        com_hi=4.0,
    )
    assert (
        _analytic_height_recovery(
            ctx_at_lo,
            ads_pore,
            porous,
            AdsorptionConfig(),
            "too_close",
            slab_for_sites=porous,
            slab_scratch=None,
        )
        is None
    )
    rec_ctx, rec_reason = _recover_distance_failure(
        ctx_at_lo,
        ads_pore.copy(),
        porous,
        AdsorptionConfig(placement_clash_descent=True),
        "too_close",
        slab_for_sites=porous,
    )
    assert rec_reason is None
    assert np.hypot(rec_ctx.pose.x_abs - 5.0, rec_ctx.pose.y_abs - 5.0) > 0.5

    # 2. Overhanging slab and concave nanoparticle sites nudge DOWNWARD when n_dot > 0
    #    and com_h > com_lo, and return None when com_h == com_lo.
    for mat_type, pbc in (("slab", [True, True, False]), ("nanoparticle", False)):
        sub = Atoms(
            "Pt2",
            positions=[[5.0, 5.0, 0.0], [5.0, 5.0, 4.5]],
            cell=np.diag([16.0, 16.0, 16.0])
            if mat_type == "slab"
            else np.zeros((3, 3)),
            pbc=pbc,
        )
        ads = Atoms("O", positions=[[5.0, 5.0, 3.6]])
        ctx_mid = _make_ctx(
            _identity_round_pose(x_abs=5.0, y_abs=5.0, z_abs=3.6),
            site=_make_site(
                [5.0, 5.0, 0.0],
                site_type="atop",
                source="test",
                normal=n_hat,
                material_type=mat_type,
            ),
            mat_type=mat_type,
            normal=n_hat,
            com_lo=2.0,
            com_nominal=2.5,
            com_hi=4.2,
        )
        out = _analytic_height_recovery(
            ctx_mid,
            ads,
            sub,
            AdsorptionConfig(),
            "too_close",
            slab_for_sites=sub,
            slab_scratch=None,
        )
        assert out is not None
        assert float(out[0][2]) < 3.6

        ctx_lo = _make_ctx(
            _identity_round_pose(x_abs=5.0, y_abs=5.0, z_abs=3.6),
            site=ctx_mid.site,
            mat_type=mat_type,
            normal=n_hat,
            com_lo=3.6,
            com_nominal=3.6,
            com_hi=4.2,
        )
        assert (
            _analytic_height_recovery(
                ctx_lo,
                ads,
                sub,
                AdsorptionConfig(),
                "too_close",
                slab_for_sites=sub,
                slab_scratch=None,
            )
            is None
        )


def test_void_height_interval_midpoint_when_origin_blocked():
    """Blocked d=0 in a void site places com_nominal at the cleared-interval midpoint."""
    from metalsurfer.placement._constants import _Z_FRACTIONS
    from metalsurfer.placement.pose.height import (
        _com_height_from_z_fraction,
        _feasible_height_interval,
        _z_fraction_from_com_height,
    )

    cell = np.diag([16.0, 16.0, 16.0])
    n_hat = np.array([0.0, 0.0, 1.0])
    site = _make_site(
        [8.0, 8.0, 8.0],
        site_type="pore",
        kind="void",
        slab_indices=(),
        source="test",
        normal=n_hat,
        material_type="porous",
        clearance=2.0,
    )
    cfg = AdsorptionConfig()

    # Atom slightly below/above origin blocks d=0 while leaving a cleared interval strictly above/below 0.
    for blocker_z in (7.4, 8.6):
        interval = _feasible_height_interval(
            np.zeros((1, 3), dtype=float),
            ["H"],
            site=site,
            place_normal=n_hat,
            slab_positions=np.array([[8.0, 8.0, blocker_z]], dtype=float),
            slab_symbols=["C"],
            cell=cell,
            pbc=[True, True, True],
            config=cfg,
        )
        assert interval is not None
        assert interval.com_lo < interval.com_nominal < interval.com_hi
        assert interval.com_nominal == pytest.approx(
            0.5 * (interval.com_lo + interval.com_hi), abs=1e-12
        )
        heights = [
            _com_height_from_z_fraction(
                zf, interval.com_lo, interval.com_nominal, interval.com_hi
            )
            for zf in _Z_FRACTIONS
        ]
        assert all(a < b for a, b in zip(heights, heights[1:], strict=False))
        for zf, h in zip(_Z_FRACTIONS, heights, strict=True):
            assert _z_fraction_from_com_height(
                h, interval.com_lo, interval.com_nominal, interval.com_hi
            ) == pytest.approx(zf, abs=1e-12)


def test_dissociative_pose_replay_skips_and_scratch_detects_same_size_swap():
    from metalsurfer.models import PlacementPose
    from metalsurfer.placement.pose.checks import _ensure_slab_distance_scratch

    slab_a = make_slab()
    slab_b = slab_a.copy()
    slab_b.positions[:, 0] += 1.5
    cfg = AdsorptionConfig()

    dissoc_pose = PlacementPose(
        conformer_index=0,
        site_index=0,
        site_type="hollow",
        placement_index=0,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=1.0,
        y_abs=1.0,
        z_fraction=0.5,
        z_abs=5.0,
        orientation_type="dissociative",
    )
    assert (
        generate_placement_from_pose(
            dissoc_pose, [make_water()], slab_a, cfg, material_type="slab"
        )
        is None
    )

    _, scratch_a = _ensure_slab_distance_scratch(slab_a, None, "slab", None)
    _, scratch_same = _ensure_slab_distance_scratch(slab_a, None, "slab", scratch_a)
    assert scratch_same is scratch_a
    _, scratch_b = _ensure_slab_distance_scratch(slab_b, None, "slab", scratch_a)
    assert scratch_b is not scratch_a
    np.testing.assert_allclose(scratch_b.slab_pos, slab_b.get_positions())

    # Void height interval with reject_vdw_overlaps=True preserves positive gap when clear.
    void_site = _make_site(
        [0.0, 0.0, 8.0], site_type="pore", source="test", slab_indices=(), kind="void"
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["H"],
        site=void_site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=np.array([[0.0, 0.0, 0.0]], dtype=float),
        slab_symbols=["C"],
        cell=np.eye(3) * 30.0,
        pbc=[False, False, False],
        config=AdsorptionConfig(seed=0, reject_vdw_overlaps=True),
    )
    assert iv is not None and iv.com_hi > iv.com_nominal > iv.com_lo

    # Coincident/degenerate pair returns signed_n_dot=None (not -1.0) so void fallback works.
    from metalsurfer.placement.geometry import covalent_floor_contact_metrics
    from metalsurfer.placement.pose.recovery import _height_nudge_sign

    _, _, _, dot_none = covalent_floor_contact_metrics(
        np.array([[0.0]]),
        np.array([[0.0, 0.0, 5.0]]),
        np.array([[0.0, 0.0, 5.0]]),
        np.array([0.5]),
        np.array([0.5]),
        min_distance=1.0,
        min_contact_ratio=0.8,
        normal=np.array([0.0, 0.0, 1.0]),
    )
    assert dot_none is None
    void_ctx = _make_ctx(
        _identity_round_pose(x_abs=0.0, y_abs=0.0, z_abs=9.0),
        site=void_site,
        surface_ref=8.0,
        normal=np.array([0.0, 0.0, 1.0]),
    )
    assert (
        _height_nudge_sign(
            void_ctx, "too_close", np.array([0.0, 0.0, 1.0]), None, 9.0, 6.0
        )
        == -1.0
    )

    # Cover _analytic_height_recovery synthetic window (com_lo=None), too_far, and overhead com_lo skip.
    from metalsurfer.placement.pose.recovery import _analytic_height_recovery

    slab_1 = Atoms(
        "Cu", positions=[[0.0, 0.0, 0.0]], cell=[10, 10, 20], pbc=[True, True, False]
    )
    ads_far = Atoms("H", positions=[[0.0, 0.0, 6.0]])
    synth_ctx = _make_ctx(
        _identity_round_pose(x_abs=0.0, y_abs=0.0, z_abs=6.0),
        site=_make_site([0.0, 0.0, 0.0], site_type="atop", source="test"),
        surface_ref=0.0,
        normal=np.array([0.0, 0.0, 1.0]),
        z_base_lo=1.0,
        z_base_hi=6.0,
    )
    cfg_far = AdsorptionConfig(max_initial_distance=3.0)
    res_far = _analytic_height_recovery(
        synth_ctx,
        ads_far,
        slab_1,
        cfg_far,
        "too_far",
        slab_for_sites=slab_1,
        slab_scratch=None,
        penetration=(6.0, 0.0),
        signed_dot=None,
    )
    assert res_far is not None and float(res_far[0][2]) < 6.0
    res_oblique = _analytic_height_recovery(
        synth_ctx,
        ads_far,
        slab_1,
        cfg_far,
        "too_far",
        slab_for_sites=slab_1,
        slab_scratch=None,
        penetration=(6.0, 0.0),
        signed_dot=-0.8,
    )
    assert res_oblique is not None and float(res_oblique[0][2]) < 6.0
    # Overhead collision already at com_lo returns None (skips height nudge).
    assert (
        _height_nudge_sign(
            synth_ctx, "too_close", np.array([0.0, 0.0, 1.0]), 0.9, 5.0, 5.0
        )
        is None
    )


def test_pose_cache_invalidates_on_in_place_slab_mutation():
    """Mutating a slab in-place after build_pose_batch_cache must not serve stale arrays."""
    from metalsurfer.placement.pose.build import (
        _pose_cache_support_arrays,
        build_pose_batch_cache,
    )
    from metalsurfer.placement.pose.context import (
        pose_cache_cell,
        pose_cache_matches_slab,
        pose_cache_positions,
    )

    slab = make_slab(nx=2, ny=2)
    cache = build_pose_batch_cache(slab, [make_water()])
    assert pose_cache_matches_slab(cache, slab) is True
    orig_pos, orig_syms, orig_tag = _pose_cache_support_arrays(
        cache, slab, slab, has_ligand_suffix=False
    )
    assert orig_pos is cache.positions
    assert orig_syms == list(slab.get_chemical_symbols())

    # Mutate positions in-place keeping the same atom count.
    slab.positions[0, 2] += 1.25
    assert pose_cache_matches_slab(cache, slab) is False
    fresh_pos = pose_cache_positions(cache, slab)
    np.testing.assert_allclose(fresh_pos, slab.get_positions())
    new_pos, _new_syms, new_tag = _pose_cache_support_arrays(
        cache, slab, slab, has_ligand_suffix=False
    )
    np.testing.assert_allclose(new_pos, slab.get_positions())
    assert new_tag != orig_tag

    # Mutating cell also invalidates pose_cache_cell.
    slab.set_cell(np.asarray(slab.get_cell(), dtype=float) * 1.1)
    np.testing.assert_allclose(pose_cache_cell(cache, slab), slab.get_cell())


def test_insufficient_contact_atoms_defers_to_recovery_when_enabled():
    """insufficient_contact_atoms defers to recovery when enabled and nudges downward."""
    from metalsurfer.placement.pose.context import _PlacementContext
    from metalsurfer.placement.pose.recovery import _analytic_height_recovery

    slab_atoms = Atoms(
        "Cu2",
        positions=[[4.0, 4.0, 0.0], [6.5, 4.0, 0.0]],
        cell=np.diag([12.0, 12.0, 20.0]),
        pbc=[True, True, False],
    )
    site = _make_site(
        [5.25, 4.0, 0.0],
        site_type="bridge",
        slab_indices=(0, 1),
        material_type="slab",
    )
    # Tilted O2 dimer: at nominal height only the lower O is within tight
    # contact_covalent_scale, while the upper O needs a downward nudge.
    o2_rot = np.array([[-0.6, 0.0, -0.4], [0.6, 0.0, 0.4]], dtype=float)
    base_kwargs = dict(
        strict_initial_placement=True,
        require_multiple_contact=True,
        min_initial_distance=1.5,
        max_closest_approach=3.2,
        contact_covalent_scale=1.1,
    )
    cfg_no_rec = AdsorptionConfig(**base_kwargs, placement_distance_recovery=False)
    cfg_with_rec = AdsorptionConfig(**base_kwargs, placement_distance_recovery=True)
    interval_kwargs = dict(
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_atoms.get_positions(),
        slab_symbols=slab_atoms.get_chemical_symbols(),
        cell=np.asarray(slab_atoms.get_cell(), dtype=float),
        pbc=[True, True, False],
    )
    iv_no_rec = _feasible_height_interval(
        o2_rot, ["O", "O"], **interval_kwargs, config=cfg_no_rec
    )
    iv_with_rec = _feasible_height_interval(
        o2_rot, ["O", "O"], **interval_kwargs, config=cfg_with_rec
    )
    assert iv_no_rec is not None
    assert iv_no_rec.contact_fail_reason == "insufficient_contact_atoms"
    assert iv_with_rec is not None and iv_with_rec.contact_fail_reason is None

    # Analytic recovery nudges downward toward com_lo for insufficient_contact_atoms.
    pose_hi = _identity_round_pose(x_abs=5.25, y_abs=4.0, z_abs=2.6)
    o2_hi = Atoms("O2", positions=o2_rot + np.array([5.25, 4.0, 2.6]))
    ctx = _PlacementContext(
        pose=pose_hi,
        site=site,
        mat_type="slab",
        surface_ref=0.0,
        source="rolling_probe",
        use_sites=True,
        rotated_pos=o2_rot,
        normal=np.array([0.0, 0.0, 1.0]),
        com_lo=1.6,
        com_nominal=2.2,
        com_hi=3.0,
    )
    nudged = _analytic_height_recovery(
        ctx,
        o2_hi,
        slab_atoms,
        cfg_with_rec,
        "insufficient_contact_atoms",
        slab_for_sites=slab_atoms,
        slab_scratch=None,
    )
    assert nudged is not None and float(nudged[0][2]) < 2.6

    # Monoatomic adsorbate cannot satisfy require_multiple_contact -> returns None.
    he_atoms = Atoms("He", positions=[[5.25, 4.0, 2.6]])
    assert (
        _analytic_height_recovery(
            ctx,
            he_atoms,
            slab_atoms,
            cfg_with_rec,
            "insufficient_contact_atoms",
            slab_for_sites=slab_atoms,
            slab_scratch=None,
        )
        is None
    )


def test_pose_cache_height_interval_key_includes_n_substrate(monkeypatch):
    """Reusing a pose_cache with different slab_for_sites must not share height intervals."""
    from metalsurfer.models import PlacementSpec
    from metalsurfer.placement.pose import build as build_mod
    from metalsurfer.placement.pose import build_pose_batch_cache
    from metalsurfer.placement.site_context import SiteContext

    bare = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]],
        cell=[5.0, 5.0, 20.0],
        pbc=[True, True, False],
    )
    full = bare + Atoms("O", positions=[[1.25, 1.25, 2.2]])
    mol = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    site = _make_site(
        [0.0, 0.0, 0.0],
        site_type="atop",
        source="test",
        slab_indices=(0,),
        env_fingerprint=(("Cu",), (0,), 1),
    )
    site_ctx = SiteContext(sites=[site], use_sites=True, source="test")
    spec = PlacementSpec(
        conformer_index=0,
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
    cfg = AdsorptionConfig(seed=0)
    cache = build_pose_batch_cache(bare, [mol], full_slab=full)
    seen_n_sub: list[int | None] = []
    real_interval = build_mod._feasible_height_interval

    def _spy_interval(*args, **kwargs):
        seen_n_sub.append(kwargs.get("n_substrate"))
        return real_interval(*args, **kwargs)

    monkeypatch.setattr(build_mod, "_feasible_height_interval", _spy_interval)
    build_mod._pose_from_spec(
        mol,
        spec,
        full,
        cfg,
        smiles=None,
        site_context=site_ctx,
        slab_for_sites=bare,
        pose_cache=cache,
        material_type="slab",
        _site_context_resolved=True,
    )
    build_mod._pose_from_spec(
        mol,
        spec,
        full,
        cfg,
        smiles=None,
        site_context=site_ctx,
        slab_for_sites=full,
        pose_cache=cache,
        material_type="slab",
        _site_context_resolved=True,
    )
    assert seen_n_sub == [len(bare), None]


def test_wall_insufficient_contact_zero_xy_and_oblique_analytic_nudge():
    """#6/#7: wall sites do not defer without XY range; oblique insufficient_contact uses exact step."""
    from metalsurfer.placement.cutoffs import tabulated_radii
    from metalsurfer.placement.pose.recovery import _analytic_height_recovery

    slab_atoms = Atoms(
        "Cu2",
        positions=[[4.0, 4.0, 0.0], [6.5, 4.0, 0.0]],
        cell=np.diag([12.0, 12.0, 20.0]),
        pbc=[True, True, False],
    )
    site = _make_site(
        [5.25, 4.0, 0.0],
        site_type="bridge",
        slab_indices=(0, 1),
        material_type="slab",
    )
    o2_rot = np.array([[-0.6, 0.0, -0.4], [0.6, 0.0, 0.4]], dtype=float)
    cfg_zero_xy = AdsorptionConfig(
        strict_initial_placement=True,
        require_multiple_contact=True,
        min_initial_distance=1.5,
        max_closest_approach=3.2,
        contact_covalent_scale=1.1,
        placement_distance_recovery=True,
        placement_x_range=(0.0, 0.0),
        placement_y_range=(0.0, 0.0),
    )
    iv_zero_xy = _feasible_height_interval(
        o2_rot,
        ["O", "O"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_atoms.get_positions(),
        slab_symbols=slab_atoms.get_chemical_symbols(),
        cell=np.asarray(slab_atoms.get_cell(), dtype=float),
        pbc=[True, True, False],
        config=cfg_zero_xy,
    )
    assert iv_zero_xy is not None
    assert iv_zero_xy.contact_fail_reason == "insufficient_contact_atoms"

    # At com_h == com_lo, analytic height recovery short-circuits immediately.
    ctx_at_lo = _make_ctx(
        _identity_round_pose(x_abs=5.25, y_abs=4.0, z_abs=2.2),
        site=site,
        source="rolling_probe",
        rotated_pos=o2_rot,
        com_lo=2.2,
        com_nominal=2.2,
        com_hi=3.0,
    )
    o2_at_lo = Atoms("O2", positions=o2_rot + np.array([5.25, 4.0, 2.2]))
    assert (
        _analytic_height_recovery(
            ctx_at_lo,
            o2_at_lo,
            slab_atoms,
            cfg_zero_xy,
            "insufficient_contact_atoms",
            slab_for_sites=slab_atoms,
            slab_scratch=None,
        )
        is None
    )

    # Oblique contact test (#7): two O atoms, atom 0 directly above Cu at (4, 4, 0)
    # and atom 1 laterally offset by dx=1.6 A from Cu at (6.5, 4, 0).
    # One nudge must bring atom 1 strictly within contact_covalent_scale * (r_O + r_Cu).
    r_o = float(tabulated_radii(["O"], kind="covalent")[0])
    r_cu = float(tabulated_radii(["Cu"], kind="covalent")[0])
    scale = 1.25
    target = scale * (r_o + r_cu)  # ~2.475 A
    # Atom 1 at x=8.1 (dx=1.6 from Cu at 6.5), z=2.3 -> d = sqrt(1.6^2 + 2.3^2) ≈ 2.80 > 2.475.
    # Vertical-only step would be 2.80 - 2.475 = 0.325 -> z_new ≈ 1.975 -> d_new ≈ 2.54 > 2.475 (FAIL!).
    # Oblique right-triangle step brings z_new < sqrt(target^2 - 1.6^2) ≈ 1.888 -> d_new < target (PASS!).
    oblique_slab = Atoms(
        "Cu2",
        positions=[[4.0, 4.0, 0.0], [6.5, 4.0, 0.0]],
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[True, True, False],
    )
    oblique_rot = np.array([[-2.05, 0.0, 0.0], [2.05, 0.0, 0.0]], dtype=float)
    center = np.array([6.05, 4.0, 2.3], dtype=float)
    oblique_o2 = Atoms("O2", positions=oblique_rot + center)
    cfg_oblique = AdsorptionConfig(
        strict_initial_placement=True,
        require_multiple_contact=True,
        min_initial_distance=1.5,
        max_closest_approach=3.5,
        contact_covalent_scale=scale,
        placement_distance_recovery=True,
    )
    ctx_oblique = _make_ctx(
        _identity_round_pose(x_abs=center[0], y_abs=center[1], z_abs=center[2]),
        site=site,
        source="rolling_probe",
        rotated_pos=oblique_rot,
        com_lo=1.5,
        com_nominal=2.3,
        com_hi=3.5,
    )
    nudged = _analytic_height_recovery(
        ctx_oblique,
        oblique_o2,
        oblique_slab,
        cfg_oblique,
        "insufficient_contact_atoms",
        slab_for_sites=oblique_slab,
        slab_scratch=None,
    )
    assert nudged is not None
    new_center, _ = nudged
    new_pos_1 = oblique_rot[1] + new_center
    dist_1_to_cu1 = float(np.linalg.norm(new_pos_1 - np.array([6.5, 4.0, 0.0])))
    assert dist_1_to_cu1 < target


def test_pose_cache_matches_copied_full_slab_and_unified_digest_and_bounded_fifo():
    """#8/#9/#76: copied full_slab hits cache, digests match hit/miss, BoundedFifoCache handles None."""
    from metalsurfer.placement._cache_key import BoundedFifoCache
    from metalsurfer.placement.pose.build import (
        _pose_cache_support_arrays,
        build_pose_batch_cache,
    )
    from metalsurfer.placement.pose.context import pose_cache_matches_slab

    bare = make_slab()
    full = bare + Atoms("O", positions=[[1.0, 1.0, bare.positions[:, 2].max() + 2.2]])
    full_copy = full.copy()
    cache = build_pose_batch_cache(bare, [make_water()], full_slab=full)
    assert pose_cache_matches_slab(cache, full_copy, full=True) is True

    _, _, hit_tag = _pose_cache_support_arrays(
        cache, full_copy, bare, has_ligand_suffix=True
    )
    _, _, miss_tag = _pose_cache_support_arrays(
        None, full_copy, bare, has_ligand_suffix=True
    )
    assert hit_tag == miss_tag

    # BoundedFifoCache distinguishes cached None from missing key with sentinel default.
    fifo: BoundedFifoCache[int | None] = BoundedFifoCache(max_entries=2)
    sentinel = object()
    assert fifo.get("k1", sentinel) is sentinel
    fifo.store("k1", None)
    assert fifo.get("k1", sentinel) is None
    fifo.store("k2", 2)
    fifo.store("k3", 3)
    assert len(fifo) == 2
    assert fifo.get("k1", sentinel) is sentinel
    assert isinstance(cache.height_intervals, BoundedFifoCache)


def test_degenerate_void_interval_fails_fast_without_recovery():
    """#18: penetration-only void fallback sets degenerate=True and fails fast when recovery is off."""
    from metalsurfer.placement.site_context import SiteContext

    # Tight 3D-PBC cage around the void center so every shift in [-half, +half] penetrates.
    slab = Atoms(
        "Cu6",
        positions=[
            [5.0, 5.0, 3.8],
            [5.0, 5.0, 6.2],
            [3.8, 5.0, 5.0],
            [6.2, 5.0, 5.0],
            [5.0, 3.8, 5.0],
            [5.0, 6.2, 5.0],
        ],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=[True, True, True],
    )
    void_site = _make_site(
        [5.0, 5.0, 5.0],
        site_type="pore",
        source="voronoi",
        slab_indices=(0, 1, 2, 3, 4, 5),
        material_type="porous",
        kind="void",
        clearance=1.2,
    )
    mol = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    cfg_no_rec = AdsorptionConfig(
        min_initial_distance=1.8, placement_distance_recovery=False
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["O"],
        site=void_site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab.get_positions(),
        slab_symbols=slab.get_chemical_symbols(),
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=[True, True, True],
        config=cfg_no_rec,
    )
    assert iv is not None and iv.degenerate is True
    assert iv.com_lo == iv.com_nominal == iv.com_hi

    spec = make_placement_spec(site_type="pore")
    ctx_sites = SiteContext(sites=[void_site], use_sites=True, source="voronoi")
    ctx_out, reason = _pose_from_spec(
        mol,
        spec,
        slab,
        cfg_no_rec,
        smiles=None,
        site_context=ctx_sites,
        material_type="porous",
        _site_context_resolved=True,
    )
    assert ctx_out is None and reason == "infeasible_pose"


def test_pose_replay_opt_in_distance_recovery_and_clash_descent_pbc_wrap_and_empty_guard():
    """#30/#31/#32/#33: opt-in recovery rescues too-close replay; clash descent wraps aligned slab."""
    from metalsurfer.placement.pose.recovery import _try_clash_descent_recovery

    slab = Atoms(
        "Cu4",
        positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]],
        cell=np.diag([6.0, 6.0, 20.0]),
        pbc=[True, True, False],
    )
    mol = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    cfg = AdsorptionConfig(min_initial_distance=1.5, placement_distance_recovery=True)

    # Slightly too close (z=1.35 < 1.5 floor): exact replay rejects, opt-in rescues.
    too_close_pose = _identity_round_pose(
        x_abs=0.0, y_abs=0.0, z_abs=1.35, site_index=-1
    )
    assert (
        generate_placement_from_pose(
            too_close_pose, [mol], slab, cfg, material_type="slab"
        )
        is None
    )
    rescued = generate_placement_from_pose(
        too_close_pose,
        [mol],
        slab,
        cfg,
        material_type="slab",
        allow_distance_recovery=True,
    )
    assert rescued is not None
    rescued_ads, rescued_desc = rescued
    assert float(rescued_desc.z_abs) > 1.5
    assert float(rescued_ads.positions[0, 2]) == pytest.approx(
        float(rescued_desc.z_abs), abs=1e-9
    )

    # #31: Clash descent wraps aligned slab center into primary cell image.
    pre_ads = Atoms("O", positions=[[0.05, 0.05, 2.2]])
    covered = slab + pre_ads
    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    site = _make_site([0.0, 0.0, 0.0], site_type="atop", source="test", normal=n_hat)
    # Place incoming O just left of x=0 so clash descent pushes it into negative x.
    near_edge = Atoms("O", positions=[[0.0, 0.0, 2.2]])
    ctx_edge = _make_ctx(
        _identity_round_pose(x_abs=0.0, y_abs=0.0, z_abs=2.2),
        site=site,
        normal=n_hat,
        rotated_pos=np.zeros((1, 3), dtype=float),
        com_lo=1.8,
        com_nominal=2.2,
        com_hi=2.4,
    )
    cfg_wrap = AdsorptionConfig(
        min_initial_distance=1.5,
        placement_x_range=(-2.0, 0.0),
        placement_y_range=(-2.0, 0.0),
    )
    ctx_wrapped, err = _try_clash_descent_recovery(
        ctx_edge,
        near_edge,
        covered,
        cfg_wrap,
        "adsorbate_overlap",
        np.array([0.0, 0.0, 2.2], dtype=float),
        0.5,
        slab,
        None,
        None,
        n_hat,
        None,
    )
    assert err is None
    assert 0.0 <= ctx_wrapped.pose.x_abs < 6.0
    assert 0.0 <= ctx_wrapped.pose.y_abs < 6.0
    np.testing.assert_allclose(
        near_edge.get_positions().mean(axis=0),
        [ctx_wrapped.pose.x_abs, ctx_wrapped.pose.y_abs, ctx_wrapped.pose.z_abs],
        atol=1e-9,
    )

    # #32: Empty adsorbate returns ("empty_geometry") instead of raising ValueError.
    empty_ads = Atoms()
    ctx_empty = _make_ctx(
        _identity_round_pose(x_abs=0.0, y_abs=0.0, z_abs=2.2),
        site=site,
        normal=n_hat,
        rotated_pos=np.zeros((0, 3), dtype=float),
        com_lo=1.8,
        com_nominal=2.2,
        com_hi=2.4,
    )
    _, empty_reason = _try_clash_descent_recovery(
        ctx_empty,
        empty_ads,
        slab,
        cfg,
        "too_close",
        np.array([0.0, 0.0, 2.2], dtype=float),
        0.5,
        None,
        None,
        None,
        n_hat,
        None,
    )
    assert empty_reason == "empty_geometry"


def test_void_height_interval_pre_adsorbate_vdw_gap():
    """#14: On void sites with pre-adsorbates, reject_vdw_overlaps=True includes their vdW-cov gap."""
    from metalsurfer.placement._constants import _WALL_SHELL_MIN_GAP_ANGSTROM
    from metalsurfer.placement.cutoffs import tabulated_radii
    from metalsurfer.placement.pose.checks import _config_mixed_thresholds
    from metalsurfer.placement.pose.height import _void_half_width_for_wall_step

    # 1 substrate atom far from the void + 2 pre-adsorbate O atoms in the local
    # contact shell (laterally 3.5 A away so they do not clip the height window).
    slab_positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 13.5, 10.0],
            [13.5, 10.0, 10.0],
        ],
        dtype=float,
    )
    slab_symbols = ["C", "O", "O"]
    cell = np.diag([20.0, 20.0, 20.0])
    pbc = [True, True, True]
    void_site = _make_site(
        [10.0, 10.0, 10.0],
        normal=[0.0, 0.0, 1.0],
        site_type="pore",
        material_type="porous",
        source="voronoi",
        kind="void",
        clearance=3.0,
    )
    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    rot_pos = np.zeros((1, 3), dtype=float)

    cfg_no_vdw = AdsorptionConfig(reject_vdw_overlaps=False)
    cfg_vdw = AdsorptionConfig(reject_vdw_overlaps=True, vdw_overlap_scale=0.85)

    iv_no_vdw = _feasible_height_interval(
        rot_pos,
        ["O"],
        site=void_site,
        place_normal=n_hat,
        slab_positions=slab_positions,
        slab_symbols=slab_symbols,
        cell=cell,
        pbc=pbc,
        config=cfg_no_vdw,
        n_substrate=1,
    )
    iv_vdw = _feasible_height_interval(
        rot_pos,
        ["O"],
        site=void_site,
        place_normal=n_hat,
        slab_positions=slab_positions,
        slab_symbols=slab_symbols,
        cell=cell,
        pbc=pbc,
        config=cfg_vdw,
        n_substrate=1,
    )
    assert iv_no_vdw is not None and iv_vdw is not None
    half_no_vdw = 0.5 * (iv_no_vdw.com_hi - iv_no_vdw.com_lo)
    half_vdw = 0.5 * (iv_vdw.com_hi - iv_vdw.com_lo)

    # Without reject_vdw_overlaps, pre-adsorbate columns contribute 0.0 gap -> floor.
    expected_floor_half = _void_half_width_for_wall_step(_WALL_SHELL_MIN_GAP_ANGSTROM)
    assert half_no_vdw == pytest.approx(expected_floor_half, abs=1e-9)
    # With reject_vdw_overlaps=True, pre-adsorbate columns contribute their positive
    # vdW-minus-covalent gap rather than 0.0, widening the void interval half-width.
    pure_cov = _config_mixed_thresholds(
        tabulated_radii(["O"], kind="covalent"),
        tabulated_radii(["O", "O"], kind="covalent"),
        n_substrate=0,
        config=cfg_vdw,
        enforce_vdw=False,
    )
    vdw_clear = _allowed_clearances(["O"], ["O", "O"], cfg_vdw, vdw_only=True)
    expected_vdw_gap = float(np.median(vdw_clear - pure_cov))
    assert expected_vdw_gap > _WALL_SHELL_MIN_GAP_ANGSTROM
    assert half_vdw == pytest.approx(
        _void_half_width_for_wall_step(expected_vdw_gap), abs=1e-9
    )
    assert half_vdw > half_no_vdw


def test_wrap_aligned_slab_center_does_not_wrap_slightly_tilted_normal():
    """#37: Slightly tilted normal (sin~1e-3, 1-cos<1e-6) is not wrapped into shifted dot(center, n_hat)."""
    from metalsurfer.placement._constants import _FRAME_PROJECTION_TIE_EPS
    from metalsurfer.placement.pose.recovery import _wrap_aligned_slab_center

    slab = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.diag([10.0, 10.0, 20.0]),
        pbc=[True, True, False],
    )
    theta = 1e-3
    tilted_n = np.array([np.sin(theta), 0.0, np.cos(theta)], dtype=float)
    # Sanity check: dot product is within 1 - _FRAME_PROJECTION_TIE_EPS, while
    # cross-product norm sin(theta) exceeds _FRAME_PROJECTION_TIE_EPS.
    assert 1.0 - float(np.dot(tilted_n, [0.0, 0.0, 1.0])) < _FRAME_PROJECTION_TIE_EPS
    assert (
        float(np.linalg.norm(np.cross(tilted_n, [0.0, 0.0, 1.0])))
        > _FRAME_PROJECTION_TIE_EPS
    )

    center = np.array([-0.5, 2.0, 5.0], dtype=float)
    pose = _identity_round_pose(x_abs=-0.5, y_abs=2.0, z_abs=5.0)
    ctx_tilted = _make_ctx(pose, normal=tilted_n)
    out_tilted = _wrap_aligned_slab_center(center, ctx_tilted, slab, tilted_n)
    np.testing.assert_allclose(out_tilted, center, atol=1e-12)
    assert float(np.dot(out_tilted, tilted_n)) == pytest.approx(
        float(np.dot(center, tilted_n)), abs=1e-12
    )

    # Exact slab normal wraps cleanly in-plane while preserving dot(center, n_hat).
    aligned_n = np.array([0.0, 0.0, 1.0], dtype=float)
    ctx_aligned = _make_ctx(pose, normal=aligned_n)
    out_aligned = _wrap_aligned_slab_center(center, ctx_aligned, slab, aligned_n)
    np.testing.assert_allclose(out_aligned, [9.5, 2.0, 5.0], atol=1e-12)
    assert float(np.dot(out_aligned, aligned_n)) == pytest.approx(
        float(np.dot(center, aligned_n)), abs=1e-12
    )

    # #4: Tiny fitted-normal tilt (5e-7 rad <= _FRAME_PROJECTION_TIE_EPS) wraps cleanly
    # even across a 10 Å in-plane cell shift where dot-drift ~5e-6 > _GEOM_TOL_TINY.
    tiny_theta = 5e-7
    tiny_tilted_n = np.array([np.sin(tiny_theta), 0.0, np.cos(tiny_theta)], dtype=float)
    assert (
        float(np.linalg.norm(np.cross(tiny_tilted_n, [0.0, 0.0, 1.0])))
        <= _FRAME_PROJECTION_TIE_EPS
    )
    ctx_tiny = _make_ctx(pose, normal=tiny_tilted_n)
    out_tiny = _wrap_aligned_slab_center(center, ctx_tiny, slab, tiny_tilted_n)
    np.testing.assert_allclose(out_tiny, [9.5, 2.0, 5.0], atol=1e-12)


def test_build_spec_features_geometry_aware_dedups_degenerate_and_dissociative(
    monkeypatch,
):
    """#3: BO feature extraction skips duplicate collapsed height families and dissociative heights."""
    from metalsurfer.ml.bayesian.acquisition import build_spec_features_geometry_aware
    from metalsurfer.placement import generators as gen_mod
    from metalsurfer.placement.generators import generate_placements_from_specs

    slab = make_slab(nx=3, ny=3)
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    cfg = AdsorptionConfig(
        enable_dissociative_placement=True,
        max_initial_distance=2.0,
        placement_distance_recovery=False,
    )

    # Dissociative-only batches must still build a PoseBatchCache when omitted (#3).
    built_caches: list[object] = []
    orig_build = gen_mod.build_pose_batch_cache

    def _spy_build(*args, **kwargs):
        cache = orig_build(*args, **kwargs)
        built_caches.append(cache)
        return cache

    monkeypatch.setattr(gen_mod, "build_pose_batch_cache", _spy_build)
    dissoc_specs = [
        make_placement_spec(
            placement_index=i,
            conformer_index=0,
            site_index=0,
            orientation_type="dissociative",
            z_fraction=zf,
            azimuth_deg=0.0,
            tilt_deg=0.0,
        )
        for i, zf in enumerate((0.2, 0.5, 0.8))
    ]
    raw_dissoc = generate_placements_from_specs(
        dissoc_specs, [h2], slab, cfg, material_type="slab"
    )
    assert len(built_caches) == 1
    assert all(res is not None for res, _ in raw_dissoc)
    # z_fraction=0.2 and 0.5 collapse to the same contact-gap z_offset while 0.8 is distinct.
    assert raw_dissoc[0][0] is not None and raw_dissoc[1][0] is not None
    assert raw_dissoc[0][0][1].z_offset == pytest.approx(raw_dissoc[1][0][1].z_offset)
    df_dissoc, valid_dissoc = build_spec_features_geometry_aware(
        dissoc_specs, [h2], slab, cfg, material_type="slab"
    )
    assert valid_dissoc == [0, 2]
    assert len(df_dissoc) == 2

    # Non-dissociative degenerate height family: confined porous void triggers
    # interval.degenerate=True so multiple z_fractions collapse to one identical pose.
    from metalsurfer.placement.site_context import SiteContext

    cage = Atoms(
        "Cu2",
        positions=[[5.0, 5.0, 3.5], [5.0, 5.0, 6.5]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )
    void_site = _make_site(
        [5.0, 5.0, 5.0],
        normal=[0.0, 0.0, 1.0],
        site_type="pore",
        source="voronoi",
        slab_indices=(),
        material_type="porous",
        kind="void",
        clearance=1.5,
    )
    ctx_void = SiteContext(sites=[void_site], use_sites=True, source="voronoi")
    water = make_water()
    nondissoc_cfg = AdsorptionConfig(
        placement_distance_recovery=True,
        min_contact_ratio=0.8,
    )
    nondissoc_specs = [
        make_placement_spec(
            placement_index=10 + i,
            conformer_index=0,
            site_index=0,
            site_type="pore",
            orientation_type="parallel",
            z_fraction=zf,
            azimuth_deg=0.0,
            tilt_deg=0.0,
        )
        for i, zf in enumerate((0.2, 0.5, 0.8))
    ]
    df_nd, valid_nd = build_spec_features_geometry_aware(
        nondissoc_specs,
        [water],
        cage,
        nondissoc_cfg,
        material_type="porous",
        site_context=ctx_void,
    )
    assert valid_nd == [0]
    assert len(df_nd) == 1
