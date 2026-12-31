"""Unit tests for Packmol-style overlap penalty and rigid-body clash descent."""

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

import metalsurfer._logging as _ms_logging
from metalsurfer._geom_pbc import resolve_reduced_periodic_basis
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import (
    generate_placement_from_pose,
)
from metalsurfer.placement import (
    geometry as geom,
)
from metalsurfer.placement.clash import (
    _MERIT_CLEARANCE_PAD_ANGSTROM,
    _overlap_merit_and_grad,
    compose_quaternion_with_azimuth,
    resolve_rigid_clash,
    tuplet_clash_rescue_floor,
)
from metalsurfer.placement.cutoffs import (
    max_pair_gate,
    mixed_covalent_vdw_thresholds,
    pair_thresholds,
    radii_or_cached,
    radius_for_symbol,
    tabulated_radii,
)
from metalsurfer.placement.geometry import compute_surface_site_frame

from ..conftest import make_slab, make_water
from ._helpers import _identity_round_pose, make_hex_ring


def _overlap_penalty_and_pos_grad(
    moving_pos,
    moving_radii,
    fixed_pos,
    fixed_radii,
    *,
    cell,
    pbc,
    pair_scales=None,
    thresholds=None,
):
    mov = np.asarray(moving_pos, dtype=float)
    fix = np.asarray(fixed_pos, dtype=float)
    if mov.size == 0 or fix.size == 0:
        return 0.0, np.zeros_like(mov)
    r_m = np.asarray(moving_radii, dtype=float).reshape(-1)
    r_f = np.asarray(fixed_radii, dtype=float).reshape(-1)
    if r_m.shape[0] != mov.shape[0] or r_f.shape[0] != fix.shape[0]:
        raise ValueError("radii length must match positions")
    acc = (
        np.asarray(thresholds, dtype=float)
        if thresholds is not None
        else pair_thresholds(
            r_m, r_f, 1.0 if pair_scales is None else float(pair_scales)
        )
    )
    thresh = acc + _MERIT_CLEARANCE_PAD_ANGSTROM
    return _overlap_merit_and_grad(
        mov, fix, thresh * thresh, resolve_reduced_periodic_basis(cell, pbc)
    )


def _penalty_val(
    moving, r_m, fixed, r_f, *, cell, pbc, pair_scales=None, thresholds=None
) -> float:
    return _overlap_penalty_and_pos_grad(
        moving,
        r_m,
        fixed,
        r_f,
        cell=cell,
        pbc=pbc,
        pair_scales=pair_scales,
        thresholds=thresholds,
    )[0]


_DEFAULT_SITE_FRAME = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
_DEFAULT_CELL = np.eye(3) * 20.0


def _call_resolve_rigid_clash(
    adsorbate: Atoms,
    fixed_pos: np.ndarray,
    fixed_radii: np.ndarray,
    **kwargs,
) -> tuple[np.ndarray, float, bool]:
    kwargs.setdefault("origin", np.zeros(3))
    kwargs.setdefault("site_frame", _DEFAULT_SITE_FRAME)
    kwargs.setdefault("cell", _DEFAULT_CELL)
    kwargs.setdefault("pbc", [False, False, False])
    kwargs.setdefault("config", AdsorptionConfig())
    return resolve_rigid_clash(adsorbate, fixed_pos, fixed_radii, **kwargs)


def _water_clash_setup(
    dx: float = 1.2, *, placement_clash_descent: bool = False
) -> tuple[
    Atoms, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[bool], AdsorptionConfig
]:
    config = AdsorptionConfig(
        seed=0,
        placement_x_range=(-1.5, 1.5),
        placement_y_range=(-1.5, 1.5),
        min_adsorbate_separation=1.5,
        connectivity_multiplier=1.3,
        placement_clash_descent=placement_clash_descent,
    )
    water = make_water()
    pos = water.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    fixed_pos = pos + np.array([dx, 0.0, 0.0], dtype=float)
    moving = water.copy()
    moving.set_positions(pos)
    fixed_radii = tabulated_radii(list(water.get_chemical_symbols()), kind="covalent")
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    return moving, fixed_pos, fixed_radii, frame, cell, pbc, config


@pytest.mark.parametrize(
    ("moving", "r_m", "fixed_x", "pair_scales", "expect_positive"),
    [
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [0.7, 0.3], 5.0, 1.3, False),
        ([[0.0, 0.0, 0.0]], [0.7], 0.5, None, True),
        ([[0.0, 0.0, 0.0]], [0.7], 1.5, None, False),
        ([[0.0, 0.0, 0.0]], [0.7], 1.5, 1.3, True),
    ],
    ids=["clear", "overlapping", "clear_unscaled", "inflated_pair_scales"],
)
def test_overlap_penalty_clear_overlap_and_pair_scales(
    moving, r_m, fixed_x, pair_scales, expect_positive
):
    f = _penalty_val(
        np.array(moving, dtype=float),
        np.array(r_m, dtype=float),
        np.array([[fixed_x, 0.0, 0.0]], dtype=float),
        np.array([0.7], dtype=float),
        cell=np.eye(3) * 20.0,
        pbc=[False, False, False],
        pair_scales=pair_scales,
    )
    assert (f > 0.0) if expect_positive else (f == 0.0)


def test_overlap_penalty_c1_smooth_across_threshold():
    """Finite-difference of f wrt pair distance is continuous at d = r_i+r_j."""
    r_sum = 1.4
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    r_m = np.array([0.7], dtype=float)
    r_f = np.array([0.7], dtype=float)
    eps = 1e-5

    def f_at(d: float) -> float:
        return _penalty_val(
            np.array([[0.0, 0.0, 0.0]]),
            r_m,
            np.array([[d, 0.0, 0.0]]),
            r_f,
            cell=cell,
            pbc=pbc,
        )

    # Merit target is the acceptance cutoff plus 1e-4 Å, so f is zero only
    # strictly outside that padded threshold. Derivatives still vanish there.
    d0 = r_sum + _MERIT_CLEARANCE_PAD_ANGSTROM
    left = (f_at(d0) - f_at(d0 - eps)) / eps
    right = (f_at(d0 + eps) - f_at(d0)) / eps
    assert abs(left) < 1e-3
    assert abs(right) < 1e-3
    assert f_at(d0) == 0.0
    assert f_at(r_sum) > 0.0
    assert f_at(d0 - 0.1) > 0.0


def test_resolve_rigid_clash_separates_near_overlap():
    moving, fixed_pos, fixed_radii, frame, cell, pbc, config = _water_clash_setup(
        dx=1.1, placement_clash_descent=True
    )
    scale = float(config.connectivity_multiplier)
    mov_r = tabulated_radii(list(moving.get_chemical_symbols()), kind="covalent")

    new_pos, az, ok = _call_resolve_rigid_clash(
        moving,
        fixed_pos,
        fixed_radii,
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        thresholds=pair_thresholds(mov_r, fixed_radii, scale),
        moving_radii=mov_r,
    )
    assert ok
    assert isinstance(az, float)
    moving.set_positions(new_pos)
    min_d = geom.calculate_min_distance(
        new_pos, fixed_pos, cell, use_pbc=False, pbc=pbc
    )
    r_o = float(covalent_radii[atomic_numbers["O"]])
    assert min_d >= scale * 2.0 * r_o - 1e-3


def test_resolve_rigid_clash_fails_when_stacked():
    config = AdsorptionConfig(
        seed=0,
        placement_x_range=(-0.5, 0.5),
        placement_y_range=(-0.5, 0.5),
        min_adsorbate_separation=1.5,
        connectivity_multiplier=1.3,
    )
    a = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    fixed = np.array([[0.1, 0.0, 0.0]], dtype=float)
    fixed_radii = np.array([0.66], dtype=float)
    mov_r = tabulated_radii(["O"], kind="covalent")
    pos_out, az_out, ok = _call_resolve_rigid_clash(
        a,
        fixed,
        fixed_radii,
        config=config,
        thresholds=pair_thresholds(
            mov_r, fixed_radii, float(config.connectivity_multiplier)
        ),
        moving_radii=mov_r,
    )
    assert not ok
    assert isinstance(az_out, float)
    assert np.linalg.norm(pos_out[0] - fixed[0]) <= float(
        config.connectivity_multiplier
    ) * (0.66 + 0.66)


def test_resolve_rigid_clash_deterministic():
    moving, fixed, fixed_radii, frame, cell, pbc, config = _water_clash_setup(dx=1.2)
    mov_r = tabulated_radii(list(moving.get_chemical_symbols()), kind="covalent")
    kwargs = dict(
        fixed_pos=fixed,
        fixed_radii=fixed_radii,
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        thresholds=pair_thresholds(
            mov_r, fixed_radii, float(config.connectivity_multiplier)
        ),
        moving_radii=mov_r,
    )
    p1, a1, ok1 = _call_resolve_rigid_clash(moving, **kwargs)
    p2, a2, ok2 = _call_resolve_rigid_clash(moving, **kwargs)
    assert ok1 == ok2
    assert a1 == a2
    np.testing.assert_allclose(p1, p2, atol=0.0)


def test_clash_bounds_scale_with_molecule_size():
    """Bulky adsorbate gets a larger salvage box; zero XY stays disabled."""
    from metalsurfer.placement.clash import clash_bounds_for_adsorbate
    from metalsurfer.placement.occupancy import incoming_inplane_radius

    water = make_water()
    bulky = make_hex_ring(radius=1.4, symbol="C")
    r_w = incoming_inplane_radius(water, footprint_scale=1.0)
    r_b = incoming_inplane_radius(bulky, footprint_scale=1.0)
    assert r_b > r_w
    cfg = AdsorptionConfig()
    b_w = clash_bounds_for_adsorbate(water, cfg, z_window=2.0, footprint_radius=r_w)
    b_b = clash_bounds_for_adsorbate(bulky, cfg, z_window=3.5, footprint_radius=r_b)
    assert b_b[0][1] > b_w[0][1]
    assert b_b[2] > b_w[2]
    tight = AdsorptionConfig(
        placement_x_range=(-0.2, 0.2), placement_y_range=(-0.2, 0.2)
    )
    assert clash_bounds_for_adsorbate(bulky, tight, z_window=3.5, footprint_radius=r_b)[
        0
    ] == (-0.2, 0.2)
    pinned = AdsorptionConfig(
        placement_x_range=(0.0, 0.0), placement_y_range=(0.0, 0.0)
    )
    assert clash_bounds_for_adsorbate(
        water, pinned, z_window=2.0, footprint_radius=r_w
    )[0] == (0.0, 0.0)


def test_clash_bounds_uses_supplied_moving_radii_for_zero_footprint(monkeypatch):
    """Zero-footprint path must reuse moving_radii instead of recomputing."""
    from metalsurfer.placement import clash as clash_mod
    from metalsurfer.placement.clash import clash_bounds_for_adsorbate

    mono = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    cfg = AdsorptionConfig()
    supplied = np.array([1.25], dtype=float)
    calls: list[int] = []
    orig = clash_mod.tabulated_radii

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(clash_mod, "tabulated_radii", counting)
    x_range, y_range, dz = clash_bounds_for_adsorbate(
        mono,
        cfg,
        z_window=None,
        footprint_radius=0.0,
        moving_radii=supplied,
    )
    assert calls == []
    assert x_range[1] == pytest.approx(1.25)
    assert y_range[1] == pytest.approx(1.25)
    assert dz == pytest.approx(1.25)


def test_tuplet_clash_rescue_floor_scales_with_radii():
    floor_hh = tuplet_clash_rescue_floor(["H"], ["H"])
    floor_oo = tuplet_clash_rescue_floor(["O"], ["O"])
    assert floor_oo > floor_hh
    r_o = float(covalent_radii[atomic_numbers["O"]])
    assert floor_oo == pytest.approx(0.5 * 2.0 * r_o)


def test_tabulated_radii_fails_loud_on_unknown_symbol():
    with pytest.raises(ValueError, match="no positive covalent radius.*Xx"):
        tabulated_radii(["C", "Xx"], kind="covalent")


def test_vdw_hole_is_interpolated_once(caplog):
    """Fe and Ru have no ASE van der Waals radius; fill within the period."""
    radius_for_symbol.cache_clear()
    with _ms_logging._warned_once_lock:
        _ms_logging._warned_once.clear()
    with caplog.at_level(logging.WARNING):
        assert radius_for_symbol("Fe", "vdw") == pytest.approx(1.80)
        assert radius_for_symbol("Ru", "vdw") == pytest.approx(1.845)
        radius_for_symbol.cache_clear()
        assert radius_for_symbol("Fe", "vdw") == pytest.approx(1.80)
    fe_msgs = [
        rec.getMessage()
        for rec in caplog.records
        if "Fe" in rec.getMessage() and "interpolated" in rec.getMessage()
    ]
    assert len(fe_msgs) == 1


def test_equality_on_cutoff_is_not_a_successful_descent():
    """A pair sitting on m*(ri+rj) is still inside the cutoff."""
    config = AdsorptionConfig(
        seed=0,
        placement_x_range=(0.0, 0.0),
        placement_y_range=(0.0, 0.0),
        connectivity_multiplier=1.3,
    )
    r = 0.7
    scale = float(config.connectivity_multiplier)
    gap = scale * (r + r)
    moving = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    fixed = np.array([[gap, 0.0, 0.0]], dtype=float)
    pos_out, az_out, ok = _call_resolve_rigid_clash(
        moving,
        fixed,
        np.array([r]),
        config=config,
        thresholds=pair_thresholds(np.array([r]), np.array([r]), scale),
        moving_radii=np.array([r]),
        bounds=((0.0, 0.0), (0.0, 0.0), 0.0),
    )
    assert not ok
    assert az_out == 0.0
    np.testing.assert_allclose(pos_out, moving.get_positions(), atol=1e-12)


def test_substrate_floor_uses_contact_ratio_not_full_sum():
    moving = np.array([0.76])
    fixed = np.array([1.36, 0.31])
    thresh = mixed_covalent_vdw_thresholds(
        moving,
        fixed,
        n_substrate=1,
        substrate_scale=0.8,
        adsorbate_scale=1.3,
        absolute_floor=1.5,
    )
    assert thresh[0, 0] == pytest.approx(max(1.5, 0.8 * (0.76 + 1.36)))
    assert thresh[0, 1] == pytest.approx(max(1.5, 1.3 * (0.76 + 0.31)))
    thresh_low_floor = mixed_covalent_vdw_thresholds(
        moving,
        fixed,
        n_substrate=1,
        substrate_scale=0.8,
        adsorbate_scale=1.3,
        absolute_floor=1.0,
    )
    assert thresh_low_floor[0, 1] == pytest.approx(1.3 * (0.76 + 0.31))


def test_resolve_rigid_clash_final_coords_use_one_mic(monkeypatch):
    """After L-BFGS, Packmol f and max violation share one MIC on final coords."""
    import metalsurfer.placement.clash as clash_mod

    moving, fixed, fixed_radii, frame, cell, pbc, config = _water_clash_setup(dx=1.2)

    final_mic_calls = {"n": 0}
    real_combo = clash_mod._overlap_f_and_max_violation

    def counting_combo(*args, **kwargs):
        final_mic_calls["n"] += 1
        return real_combo(*args, **kwargs)

    monkeypatch.setattr(clash_mod, "_overlap_f_and_max_violation", counting_combo)

    mov_r = tabulated_radii(list(moving.get_chemical_symbols()), kind="covalent")
    _call_resolve_rigid_clash(
        moving,
        fixed,
        fixed_radii,
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        thresholds=pair_thresholds(
            mov_r, fixed_radii, float(config.connectivity_multiplier)
        ),
        moving_radii=mov_r,
    )
    # Initial check reuses the iteration-0 combined merit+gradient call, so only
    # the final coordinate verification calls _overlap_f_and_max_violation.
    assert final_mic_calls["n"] == 1


def test_clash_zero_width_bounds() -> None:
    # Zero lateral travel + zero z window resolves cleanly without crash.
    moving = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    fixed = np.array([[5.0, 0.0, 0.0]], dtype=float)
    _pos, _d_az, resolved = _call_resolve_rigid_clash(
        moving,
        fixed,
        np.array([0.7]),
        bounds=((0.0, 0.0), (0.0, 0.0), 0.0),
    )
    assert resolved


def test_compose_quaternion_with_azimuth_oblique_and_noop():
    """Left-composing an azimuth rotates around an oblique normal; near-zero is a no-op."""
    normal = np.array([1.0, 2.0, 3.0], dtype=float)
    q0 = geom.rotation_matrix_to_quaternion(
        geom._rotation_around_axis(np.array([0.0, 1.0, 0.0]), 25.0)
    )
    for tiny in (None, 0.0, 1e-12, -1e-12):
        assert compose_quaternion_with_azimuth(q0, tiny, normal) == tuple(
            float(c) for c in q0
        )

    az_deg = 37.0
    q_new = compose_quaternion_with_azimuth(q0, az_deg, normal)
    R_expected = geom._rotation_around_axis(
        normal, az_deg
    ) @ geom.quaternion_to_rotation_matrix(q0)
    np.testing.assert_allclose(
        geom.quaternion_to_rotation_matrix(np.asarray(q_new)),
        R_expected,
        atol=1e-12,
    )
    # The rotation axis itself is invariant under the left-composed azimuth.
    n_hat = normal / np.linalg.norm(normal)
    np.testing.assert_allclose(
        geom.quaternion_to_rotation_matrix(np.asarray(q_new))
        @ geom.quaternion_to_rotation_matrix(q0).T
        @ n_hat,
        n_hat,
        atol=1e-12,
    )


def test_resolve_rigid_clash_azimuth_only_and_pose_replay():
    """Pinned translation resolves a tip clash purely via azimuth and replays from pose."""
    from metalsurfer.placement.pose.context import canonical_frame_for_conformer

    slab = make_slab(nx=4, ny=4)
    z_top = float(np.max(slab.get_positions()[:, 2]))
    rod = Atoms("CCO", positions=[[-1.4, 0.0, 0.0], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    canonical_pos, _ = canonical_frame_for_conformer(rod, 0, None)
    origin = np.array([5.4, 5.4, z_top + 2.6], dtype=float)
    moving = rod.copy()
    moving.set_positions(canonical_pos + origin)

    # Place a fixed oxygen just inside the 1.3*(r_O + r_O) = 1.716 Å cutoff
    # beside the protruding O tip so a small azimuthal swing (<20° bound) clears
    # the clash while translation remains strictly pinned to 0.
    o_idx = rod.get_chemical_symbols().index("O")
    tip = canonical_pos[o_idx]
    perp = np.array([-tip[1], tip[0], 0.0], dtype=float)
    perp /= max(float(np.linalg.norm(perp)), 1e-12)
    obstacle_pos = origin + tip + 1.50 * perp
    obstacle = Atoms("O", positions=[obstacle_pos])
    covered = slab.copy() + obstacle
    covered.set_cell(slab.get_cell())
    covered.set_pbc(slab.get_pbc())

    normal = np.array([0.0, 0.0, 1.0], dtype=float)
    frame = compute_surface_site_frame(normal)
    cfg = AdsorptionConfig(seed=0, connectivity_multiplier=1.3)
    mov_r = tabulated_radii(list(moving.get_chemical_symbols()), kind="covalent")
    fix_r = tabulated_radii(["O"], kind="covalent")
    new_pos, az_delta, ok = _call_resolve_rigid_clash(
        moving,
        obstacle_pos.reshape(1, 3),
        fix_r,
        origin=origin,
        site_frame=frame,
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=[True, True, False],
        config=cfg,
        thresholds=pair_thresholds(mov_r, fix_r, float(cfg.connectivity_multiplier)),
        moving_radii=mov_r,
        bounds=((0.0, 0.0), (0.0, 0.0), 0.0),
    )
    assert ok
    assert az_delta is not None and abs(az_delta) > 1.0
    # Translation remained strictly pinned at origin.
    np.testing.assert_allclose(
        np.mean(new_pos, axis=0),
        np.mean(moving.get_positions(), axis=0),
        atol=1e-9,
    )

    q_new = compose_quaternion_with_azimuth((1.0, 0.0, 0.0, 0.0), az_delta, normal)
    base_pose = _identity_round_pose(
        x_abs=float(origin[0]),
        y_abs=float(origin[1]),
        z_abs=float(origin[2]),
        z_fraction=0.5,
    )
    from dataclasses import replace

    pose = replace(
        base_pose,
        quat_w=q_new[0],
        quat_x=q_new[1],
        quat_y=q_new[2],
        quat_z=q_new[3],
    )
    replayed = generate_placement_from_pose(
        pose,
        [rod],
        covered,
        cfg,
        slab_for_sites=slab,
        material_type="slab",
    )
    assert replayed is not None
    np.testing.assert_allclose(replayed[0].get_positions(), new_pos, atol=1e-9)


def test_resolve_rigid_clash_across_periodic_boundary():
    """Clash across a periodic cell seam resolves under MIC with pbc=[T, T, F]."""
    cell = np.diag([10.0, 10.0, 20.0])
    pbc = [True, True, False]
    moving = Atoms("O", positions=[[0.2, 5.0, 5.0]])
    fixed = np.array([[9.5, 5.0, 5.0]], dtype=float)
    r_o = tabulated_radii(["O"], kind="covalent")
    scale = 1.3
    # Euclidean separation is 9.3 Å, but MIC distance across the x seam is 0.7 Å.
    assert geom.calculate_min_distance(
        moving.get_positions(), fixed, cell, use_pbc=True, pbc=pbc
    ) == pytest.approx(0.7, abs=1e-9)

    new_pos, _az, ok = _call_resolve_rigid_clash(
        moving,
        fixed,
        r_o,
        origin=np.array([0.2, 5.0, 5.0]),
        cell=cell,
        pbc=pbc,
        config=AdsorptionConfig(
            placement_x_range=(-2.5, 2.5),
            placement_y_range=(-2.5, 2.5),
            connectivity_multiplier=scale,
        ),
        thresholds=pair_thresholds(r_o, r_o, scale),
        moving_radii=r_o,
    )
    assert ok
    mic_d = geom.calculate_min_distance(new_pos, fixed, cell, use_pbc=True, pbc=pbc)
    assert mic_d > scale * 2.0 * float(r_o[0])


@pytest.mark.parametrize(
    ("cached", "expect_cached"),
    [
        (np.array([0.99, 0.88]), True),
        (None, False),
        (np.array([0.99]), False),
        (np.array([0.99, float("nan")]), False),
        (np.array([0.99, 0.0]), False),
        (np.array([-0.5, 0.88]), False),
    ],
    ids=["valid", "none", "bad_len", "nan", "zero", "negative"],
)
def test_cutoffs_radii_or_cached_fallbacks(cached, expect_cached):
    out = radii_or_cached(["C", "O"], cached, kind="covalent")
    if expect_cached:
        np.testing.assert_allclose(out, cached)
    else:
        np.testing.assert_allclose(out, tabulated_radii(["C", "O"], kind="covalent"))


@pytest.mark.parametrize("enforce_vdw", [False, True])
def test_cutoffs_mixed_covalent_vdw_thresholds(enforce_vdw):
    mov_cov = np.array([0.76])
    fix_cov = np.array([1.36, 0.31])
    mov_vdw = np.array([1.70])
    fix_vdw = np.array([2.00, 1.20])
    out = mixed_covalent_vdw_thresholds(
        mov_cov,
        fix_cov,
        n_substrate=1,
        substrate_scale=0.8,
        adsorbate_scale=1.3,
        absolute_floor=1.5,
        enforce_vdw=enforce_vdw,
        moving_vdw_radii=mov_vdw if enforce_vdw else None,
        fixed_vdw_radii=fix_vdw if enforce_vdw else None,
        vdw_scale=0.9,
    )
    expected_sub = max(1.5, 0.8 * (0.76 + 1.36))
    expected_ads = max(1.5, 1.3 * (0.76 + 0.31))
    if enforce_vdw:
        expected_sub = max(expected_sub, 0.9 * (1.70 + 2.00))
        expected_ads = max(expected_ads, 0.9 * (1.70 + 1.20))
    assert out[0, 0] == pytest.approx(expected_sub)
    assert out[0, 1] == pytest.approx(expected_ads)

    if enforce_vdw:
        with pytest.raises(ValueError, match="moving_vdw_radii"):
            mixed_covalent_vdw_thresholds(
                mov_cov,
                fix_cov,
                n_substrate=1,
                substrate_scale=0.8,
                adsorbate_scale=1.3,
                absolute_floor=1.5,
                enforce_vdw=True,
            )


@pytest.mark.parametrize(
    ("moving_syms", "fixed_syms", "kwargs", "expected"),
    [
        ([], ["Pt"], {}, 1.5),
        (["O"], ["Pt"], {"n_substrate": 1}, max(1.5, 0.8 * (0.66 + 1.36))),
        (
            ["O"],
            ["Pt"],
            {"n_substrate": 1, "contact_covalent_scale": 1.35},
            1.35 * (0.66 + 1.36),
        ),
        (
            ["C"],
            ["Pt", "C"],
            {"n_substrate": 1},
            max(1.5, 0.8 * (0.76 + 1.36), 1.3 * (0.76 + 0.76)),
        ),
        (
            ["O"],
            ["Pt"],
            {"n_substrate": 1, "include_vdw": True, "vdw_overlap_scale": 1.0},
            radius_for_symbol("O", "vdw") + radius_for_symbol("Pt", "vdw"),
        ),
    ],
    ids=["empty", "substrate_only", "contact_scale", "mixed_ads", "with_vdw"],
)
def test_cutoffs_max_pair_gate(moving_syms, fixed_syms, kwargs, expected):
    got = max_pair_gate(
        moving_syms,
        fixed_syms,
        min_distance=1.5,
        min_contact_ratio=0.8,
        connectivity_multiplier=1.3,
        **kwargs,
    )
    assert got == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("bad_n_sub", [-1, 3])
def test_cutoffs_max_pair_gate_rejects_invalid_n_substrate(bad_n_sub):
    with pytest.raises(ValueError, match="n_substrate"):
        max_pair_gate(
            ["O"],
            ["Pt", "O"],
            min_distance=1.5,
            min_contact_ratio=0.8,
            connectivity_multiplier=1.3,
            n_substrate=bad_n_sub,
        )


def test_cutoffs_radius_for_symbol_one_sided_period_anchor_fill(caplog):
    """Actinides beyond U (Z=92) lack right-hand period-7 vdW anchors; copy U."""
    radius_for_symbol.cache_clear()
    with _ms_logging._warned_once_lock:
        _ms_logging._warned_once.clear()
    r_u = radius_for_symbol("U", "vdw")
    with caplog.at_level(logging.WARNING):
        r_pu = radius_for_symbol("Pu", "vdw")
    assert r_pu == pytest.approx(r_u)
    assert any(
        "Pu" in rec.getMessage() and "one-sided fill" in rec.getMessage()
        for rec in caplog.records
    )


def test_compose_quaternion_and_positive_scale_strict_guards():
    """compose_quaternion_with_azimuth rejects NaN & normalizes zero-delta; check_positive rejects bool/list."""
    from metalsurfer._utils import check_positive

    n = np.array([0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        compose_quaternion_with_azimuth((1.0, 0.0, 0.0, 0.0), float("nan"), n)
    np.testing.assert_allclose(
        compose_quaternion_with_azimuth((-2.0, 0.0, 0.0, 0.0), 0.0, n),
        (1.0, 0.0, 0.0, 0.0),
        atol=1e-12,
    )
    for bad_scale in (True, np.bool_(True), [1.0], np.array([1.0])):
        with pytest.raises(ValueError, match="number"):
            check_positive("scale", bad_scale)  # type: ignore[arg-type]


def test_cutoffs_vdw_bool_scale_length_mismatch_and_max_pair_gate_validation():
    """mixed_covalent_vdw_thresholds and max_pair_gate reject bool scales and mismatched lengths."""
    cov_m = np.array([0.66], dtype=float)
    cov_s = np.array([1.36, 0.66], dtype=float)
    vdw_m = np.array([1.52], dtype=float)
    vdw_f = np.array([1.75, 1.52], dtype=float)

    with pytest.raises(ValueError, match="number"):
        mixed_covalent_vdw_thresholds(
            cov_m,
            cov_s,
            n_substrate=1,
            substrate_scale=0.8,
            adsorbate_scale=1.2,
            absolute_floor=1.0,
            enforce_vdw=True,
            moving_vdw_radii=vdw_m,
            fixed_vdw_radii=vdw_f,
            vdw_scale=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="moving_vdw_radii"):
        mixed_covalent_vdw_thresholds(
            cov_m,
            cov_s,
            n_substrate=1,
            substrate_scale=0.8,
            adsorbate_scale=1.2,
            absolute_floor=1.0,
            enforce_vdw=True,
            moving_vdw_radii=np.array([1.52, 1.52]),
            fixed_vdw_radii=vdw_f,
            vdw_scale=0.8,
        )
    with pytest.raises(ValueError, match="fixed_vdw_radii"):
        mixed_covalent_vdw_thresholds(
            cov_m,
            cov_s,
            n_substrate=1,
            substrate_scale=0.8,
            adsorbate_scale=1.2,
            absolute_floor=1.0,
            enforce_vdw=True,
            moving_vdw_radii=vdw_m,
            fixed_vdw_radii=np.array([1.75]),
            vdw_scale=0.8,
        )

    for bad_kw in (
        {"min_distance": -1.0},
        {"min_distance": True},
        {"min_contact_ratio": True},
        {"connectivity_multiplier": 0.0},
        {"vdw_overlap_scale": True},
        {"contact_covalent_scale": -0.5},
    ):
        kw = {
            "min_distance": 1.5,
            "min_contact_ratio": 0.8,
            "connectivity_multiplier": 1.3,
            **bad_kw,
        }
        with pytest.raises(ValueError, match="must be"):
            max_pair_gate(["O"], ["Pt"], **kw)  # type: ignore[arg-type]


def test_resolve_rigid_clash_smooth_at_small_azimuth():
    """Removing the tiny-angle shelf keeps azimuth descent smooth from theta=0."""
    # Rigid dimer along +x with an obstacle barely overlapping the +x tip (only
    # rotation allowed: x/y/z locked to 0 so resolution requires small azimuth).
    ads = Atoms("C2", positions=[[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    fixed_pos = np.array([[1.0, 1.48, 2.0]], dtype=float)
    fixed_r = np.array([0.75], dtype=float)
    mov_r = np.array([0.75, 0.75], dtype=float)
    new_pos, az_deg, ok = _call_resolve_rigid_clash(
        ads,
        fixed_pos,
        fixed_r,
        origin=np.array([0.0, 0.0, 2.0]),
        site_frame=np.eye(3),
        bounds=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        moving_radii=mov_r,
    )
    assert ok
    assert az_deg is not None and abs(az_deg) > 0.0

    with pytest.raises(ValueError, match="fixed_radii"):
        _call_resolve_rigid_clash(
            ads,
            fixed_pos,
            np.array([0.75, 0.75]),
            origin=np.array([0.0, 0.0, 2.0]),
            site_frame=np.eye(3),
            moving_radii=mov_r,
        )
    assert float(np.linalg.norm(new_pos[1] - fixed_pos[0])) > 1.5


@pytest.mark.parametrize("reject_vdw", [False, True])
@pytest.mark.parametrize("covered", [False, True])
def test_solver_validator_lower_bound_parity(reject_vdw: bool, covered: bool):
    """_validate_posed_adsorbate lower bounds match _config_mixed_thresholds on bare and covered slabs."""
    from metalsurfer.placement.cutoffs import tabulated_radii
    from metalsurfer.placement.pose.checks import (
        _config_mixed_thresholds,
        _validate_posed_adsorbate,
    )

    cell = np.diag([20.0, 20.0, 25.0])
    bare = Atoms("Pt", positions=[[2.0, 2.0, 0.0]], cell=cell, pbc=[True, True, False])
    slab = bare + Atoms("H", positions=[[12.0, 12.0, 0.0]]) if covered else bare.copy()
    slab_for_sites = bare if covered else None
    cfg = AdsorptionConfig(
        min_initial_distance=1.5,
        min_contact_ratio=0.8,
        connectivity_multiplier=1.25,
        reject_vdw_overlaps=reject_vdw,
        vdw_overlap_scale=0.85,
    )
    mol_syms = ["H"]
    fix_syms = list(slab.get_chemical_symbols())
    thresholds = _config_mixed_thresholds(
        tabulated_radii(mol_syms, kind="covalent"),
        tabulated_radii(fix_syms, kind="covalent"),
        n_substrate=len(bare),
        config=cfg,
        enforce_vdw=reject_vdw,
        moving_vdw_radii=tabulated_radii(mol_syms, kind="vdw") if reject_vdw else None,
        fixed_vdw_radii=tabulated_radii(fix_syms, kind="vdw") if reject_vdw else None,
    )
    eps = 1e-3
    for j in range(len(slab)):
        anchor = slab.positions[j]
        thresh = float(thresholds[0, j])
        inside = Atoms("H", positions=[anchor + np.array([0.0, 0.0, thresh - eps])])
        clear = Atoms("H", positions=[anchor + np.array([0.0, 0.0, thresh + eps])])
        fail_inside = _validate_posed_adsorbate(
            inside,
            slab,
            cfg,
            slab_for_sites=slab_for_sites,
            material_type="slab",
        )
        fail_clear = _validate_posed_adsorbate(
            clear,
            slab,
            cfg,
            slab_for_sites=slab_for_sites,
            material_type="slab",
        )
        assert fail_inside is not None, (
            f"Expected rejection at d={thresh - eps:.4f} <= {thresh:.4f} "
            f"(col={j}, reject_vdw={reject_vdw}, covered={covered})"
        )
        assert fail_clear is None, (
            f"Expected acceptance at d={thresh + eps:.4f} > {thresh:.4f} "
            f"(col={j}, reject_vdw={reject_vdw}, covered={covered}), got {fail_clear}"
        )


def test_max_pair_gate_accepts_none_symbols_with_precomputed_radii():
    mov_cov = tabulated_radii(["O", "H"], kind="covalent")
    fix_cov = tabulated_radii(["Cu", "C"], kind="covalent")
    mov_vdw = tabulated_radii(["O", "H"], kind="vdw")
    fix_vdw = tabulated_radii(["Cu", "C"], kind="vdw")

    kwargs = dict(
        min_distance=1.5,
        min_contact_ratio=0.8,
        connectivity_multiplier=1.3,
        n_substrate=1,
        include_vdw=True,
        vdw_overlap_scale=0.9,
        moving_cov_radii=mov_cov,
        fixed_cov_radii=fix_cov,
        moving_vdw_radii=mov_vdw,
        fixed_vdw_radii=fix_vdw,
    )
    expected = max_pair_gate(["O", "H"], ["Cu", "C"], **kwargs)
    assert max_pair_gate(None, None, **kwargs) == pytest.approx(expected)

    with pytest.raises(ValueError, match="cannot both be None"):
        max_pair_gate(
            None,
            ["Cu"],
            min_distance=1.5,
            min_contact_ratio=0.8,
            connectivity_multiplier=1.3,
        )
    with pytest.raises(ValueError, match="cannot both be None"):
        max_pair_gate(
            None,
            None,
            min_distance=1.5,
            min_contact_ratio=0.8,
            connectivity_multiplier=1.3,
            include_vdw=True,
            moving_cov_radii=mov_cov,
            fixed_cov_radii=fix_cov,
            moving_vdw_radii=None,
            fixed_vdw_radii=fix_vdw,
        )

    # Mismatched precomputed vdw radii lengths with symbols=None.
    for bad_mov_vdw, bad_fix_vdw in (
        (np.array([1.52]), fix_vdw),
        (mov_vdw, np.array([1.40])),
    ):
        with pytest.raises(ValueError, match="vdw radii lengths"):
            max_pair_gate(
                None,
                None,
                min_distance=1.5,
                min_contact_ratio=0.8,
                connectivity_multiplier=1.3,
                include_vdw=True,
                moving_cov_radii=mov_cov,
                fixed_cov_radii=fix_cov,
                moving_vdw_radii=bad_mov_vdw,
                fixed_vdw_radii=bad_fix_vdw,
            )


def test_clash_and_cutoffs_input_validation_guards(monkeypatch):
    """Guard tests for clash_bounds_for_adsorbate, tuplet_clash_rescue_floor, resolve_rigid_clash, and radius_for_symbol."""
    from metalsurfer.placement import cutoffs as cutoffs_mod
    from metalsurfer.placement.clash import clash_bounds_for_adsorbate

    with pytest.raises(ValueError, match="non-empty adsorbate"):
        clash_bounds_for_adsorbate(Atoms(), AdsorptionConfig())

    with pytest.raises(ValueError, match="non-empty"):
        tuplet_clash_rescue_floor([], ["O"])
    with pytest.raises(ValueError, match="non-empty"):
        tuplet_clash_rescue_floor(["O"], [])

    dimer = Atoms("C2", positions=[[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0]])
    fixed_pos = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0]], dtype=float)
    fixed_r = np.array([0.7, 0.7], dtype=float)
    mov_r = np.array([0.75, 0.75], dtype=float)

    for bad_fixed_pos in (np.zeros((2, 2)), np.zeros((3,))):
        with pytest.raises(ValueError, match="fixed_pos must have shape"):
            _call_resolve_rigid_clash(dimer, bad_fixed_pos, fixed_r, moving_radii=mov_r)

    with pytest.raises(ValueError, match="moving_radii"):
        _call_resolve_rigid_clash(
            dimer, fixed_pos, fixed_r, moving_radii=np.array([0.75])
        )

    for bad_thresholds in (np.full((2,), 1.5), np.full((1, 2), 1.5)):
        with pytest.raises(ValueError, match="thresholds shape"):
            _call_resolve_rigid_clash(
                dimer,
                fixed_pos,
                fixed_r,
                thresholds=bad_thresholds,
                moving_radii=mov_r,
            )

    # All-NaN period table raises ValueError in radius_for_symbol.
    nan_table = np.full(119, np.nan, dtype=float)
    monkeypatch.setattr(cutoffs_mod, "ase_vdw_radii", nan_table)
    radius_for_symbol.cache_clear()
    try:
        with pytest.raises(ValueError, match="no in-period"):
            radius_for_symbol("Fe", "vdw")
    finally:
        radius_for_symbol.cache_clear()
