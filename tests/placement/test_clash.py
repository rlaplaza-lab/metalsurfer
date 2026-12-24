"""Unit tests for Packmol-style overlap penalty and rigid-body clash descent."""

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from metalsurfer._logging import reset_warned_once
from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement import geometry as geom
from metalsurfer.placement.clash import (
    _MERIT_CLEARANCE_PAD_ANGSTROM,
    _acceptance_thresholds,
    _overlap_merit_and_grad,
    _resolve_periodic_basis,
    atom_radii_for_symbols,
    resolve_rigid_clash,
    tuplet_clash_rescue_floor,
)
from metalsurfer.placement.cutoffs import (
    mixed_covalent_thresholds,
    radius_for_symbol,
)
from metalsurfer.placement.geometry import compute_surface_site_frame

from ..conftest import make_water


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
    acc = _acceptance_thresholds(r_m, r_f, pair_scales, thresholds)
    thresh = acc + _MERIT_CLEARANCE_PAD_ANGSTROM
    return _overlap_merit_and_grad(
        mov, fix, thresh * thresh, _resolve_periodic_basis(cell, pbc)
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


def test_overlap_penalty_zero_when_clear():
    moving = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    fixed = np.array([[5.0, 0.0, 0.0]], dtype=float)
    r_m = np.array([0.7, 0.3], dtype=float)
    r_f = np.array([0.7], dtype=float)
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    f = _penalty_val(moving, r_m, fixed, r_f, cell=cell, pbc=pbc, pair_scales=1.3)
    assert f == 0.0


def test_overlap_penalty_positive_when_overlapping():
    moving = np.array([[0.0, 0.0, 0.0]], dtype=float)
    fixed = np.array([[0.5, 0.0, 0.0]], dtype=float)
    r_m = np.array([0.7], dtype=float)
    r_f = np.array([0.7], dtype=float)
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    f = _penalty_val(moving, r_m, fixed, r_f, cell=cell, pbc=pbc)
    assert f > 0.0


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


def test_overlap_penalty_respects_pair_scales():
    """Adsorbate-scale columns inflate the clearance threshold."""
    moving = np.array([[0.0, 0.0, 0.0]], dtype=float)
    fixed = np.array([[1.5, 0.0, 0.0]], dtype=float)
    r_m = np.array([0.7], dtype=float)
    r_f = np.array([0.7], dtype=float)
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    assert _penalty_val(moving, r_m, fixed, r_f, cell=cell, pbc=pbc) == 0.0
    assert (
        _penalty_val(moving, r_m, fixed, r_f, cell=cell, pbc=pbc, pair_scales=1.3) > 0.0
    )


def test_resolve_rigid_clash_separates_near_overlap():
    config = AdsorptionConfig(
        seed=0,
        placement_x_range=(-1.5, 1.5),
        placement_y_range=(-1.5, 1.5),
        min_adsorbate_separation=1.5,
        connectivity_multiplier=1.3,
        placement_clash_descent=True,
    )
    water = make_water()
    water_pos = water.get_positions().copy()
    com = np.mean(water_pos, axis=0)
    water_pos -= com
    # Fixed water shifted +1.1 Å in x (O–O ~1.1 Å with covalent floor → clash).
    fixed_atoms = water.copy()
    fixed_atoms.set_positions(water_pos + np.array([1.1, 0.0, 0.0]))
    moving = water.copy()
    moving.set_positions(water_pos)

    fixed_pos = fixed_atoms.get_positions()
    fixed_radii = atom_radii_for_symbols(
        list(fixed_atoms.get_chemical_symbols()),
    )
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    scale = float(config.connectivity_multiplier)

    new_pos, az, ok = resolve_rigid_clash(
        moving,
        fixed_pos,
        fixed_radii,
        origin=np.zeros(3),
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        fixed_pair_scales=scale,
    )
    assert ok
    assert az is not None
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
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    _, _, ok = resolve_rigid_clash(
        a,
        fixed,
        fixed_radii,
        origin=np.zeros(3),
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        fixed_pair_scales=float(config.connectivity_multiplier),
    )
    assert not ok


def test_resolve_rigid_clash_deterministic():
    config = AdsorptionConfig(
        seed=0,
        placement_x_range=(-1.5, 1.5),
        placement_y_range=(-1.5, 1.5),
        min_adsorbate_separation=1.5,
        connectivity_multiplier=1.3,
    )
    water = make_water()
    pos = water.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    fixed = pos + np.array([1.2, 0.0, 0.0])
    moving = water.copy()
    moving.set_positions(pos)
    fixed_radii = atom_radii_for_symbols(
        list(water.get_chemical_symbols()),
    )
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]
    kwargs = dict(
        fixed_pos=fixed,
        fixed_radii=fixed_radii,
        origin=np.zeros(3),
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        fixed_pair_scales=float(config.connectivity_multiplier),
    )
    p1, a1, ok1 = resolve_rigid_clash(moving, **kwargs)
    p2, a2, ok2 = resolve_rigid_clash(moving, **kwargs)
    assert ok1 == ok2
    assert a1 == a2
    np.testing.assert_allclose(p1, p2, atol=0.0)


def test_clash_bounds_scale_with_molecule_size():
    """Bulky adsorbate gets a larger salvage box; zero XY stays disabled."""
    from metalsurfer.placement.clash import clash_bounds_for_adsorbate
    from metalsurfer.placement.occupancy import incoming_inplane_radius

    water = make_water()
    bulky = Atoms(
        "CCCCCC",
        positions=[
            [1.4 * np.cos(th), 1.4 * np.sin(th), 0.0]
            for th in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        ],
    )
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
    orig = clash_mod.atom_radii_for_symbols

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(clash_mod, "atom_radii_for_symbols", counting)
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


def test_atom_radii_for_symbols_fails_loud_on_unknown_symbol():
    with pytest.raises(ValueError, match="no positive covalent radius.*Xx"):
        atom_radii_for_symbols(["C", "Xx"])


def test_vdw_hole_is_interpolated_once(caplog):
    """Fe and Ru have no ASE van der Waals radius; fill within the period."""
    radius_for_symbol.cache_clear()
    reset_warned_once()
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
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    _, _, ok = resolve_rigid_clash(
        moving,
        fixed,
        np.array([r]),
        origin=np.zeros(3),
        site_frame=frame,
        cell=np.eye(3) * 20.0,
        pbc=[False, False, False],
        config=config,
        fixed_pair_scales=scale,
        moving_radii=np.array([r]),
        bounds=((0.0, 0.0), (0.0, 0.0), 0.0),
        rotate_azimuth=False,
    )
    assert not ok


def test_substrate_floor_uses_contact_ratio_not_full_sum():
    moving = np.array([0.76])
    fixed = np.array([1.36, 0.31])
    thresh = mixed_covalent_thresholds(
        moving,
        fixed,
        n_substrate=1,
        substrate_scale=0.8,
        adsorbate_scale=1.3,
        absolute_floor=1.5,
    )
    assert thresh[0, 0] == pytest.approx(max(1.5, 0.8 * (0.76 + 1.36)))
    assert thresh[0, 1] == pytest.approx(1.3 * (0.76 + 0.31))


def test_resolve_rigid_clash_final_coords_use_one_mic(monkeypatch):
    """After L-BFGS, Packmol f and max violation share one MIC on final coords."""
    import metalsurfer.placement.clash as clash_mod

    config = AdsorptionConfig(
        seed=0,
        placement_x_range=(-1.5, 1.5),
        placement_y_range=(-1.5, 1.5),
        min_adsorbate_separation=1.5,
        connectivity_multiplier=1.3,
    )
    water = make_water()
    pos = water.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    fixed = pos + np.array([1.2, 0.0, 0.0])
    moving = water.copy()
    moving.set_positions(pos)
    fixed_radii = atom_radii_for_symbols(
        list(water.get_chemical_symbols()),
    )
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    cell = np.eye(3) * 20.0
    pbc = [False, False, False]

    final_mic_calls = {"n": 0}
    real_combo = clash_mod._overlap_f_and_max_violation

    def counting_combo(*args, **kwargs):
        final_mic_calls["n"] += 1
        return real_combo(*args, **kwargs)

    monkeypatch.setattr(clash_mod, "_overlap_f_and_max_violation", counting_combo)

    resolve_rigid_clash(
        moving,
        fixed,
        fixed_radii,
        origin=np.zeros(3),
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        fixed_pair_scales=float(config.connectivity_multiplier),
        moving_radii=atom_radii_for_symbols(
            list(moving.get_chemical_symbols()),
        ),
    )
    # Exactly two combined f+viol evaluations: initial clear check + final coordinates.
    assert final_mic_calls["n"] == 2


def test_clash_normalize_pair_scales_and_zero_width_bounds() -> None:
    from metalsurfer.placement.clash import _normalize_pair_scales

    out_seq = _normalize_pair_scales([1.0, 1.2], 2)
    assert out_seq is not None
    np.testing.assert_allclose(out_seq, np.array([1.0, 1.2], dtype=float))
    out_0d = _normalize_pair_scales(np.array(1.15), 3)
    assert out_0d is not None
    np.testing.assert_allclose(out_0d, np.array([1.15, 1.15, 1.15], dtype=float))
    with pytest.raises(ValueError, match="positive"):
        _normalize_pair_scales([0.0, 1.0], 2)
    with pytest.raises(ValueError, match="finite|positive"):
        _normalize_pair_scales([float("nan"), 1.0], 2)

    # Zero lateral travel + zero z window + zero azimuth bound resolves cleanly without crash.
    moving = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    fixed = np.array([[5.0, 0.0, 0.0]], dtype=float)
    frame = compute_surface_site_frame(np.array([0.0, 0.0, 1.0]))
    _pos, _d_az, resolved = resolve_rigid_clash(
        moving,
        fixed,
        np.array([0.7]),
        origin=np.zeros(3),
        site_frame=frame,
        cell=np.eye(3) * 20.0,
        pbc=[False, False, False],
        config=AdsorptionConfig(),
        rotate_azimuth=False,
        bounds=((0.0, 0.0), (0.0, 0.0), 0.0),
    )
    assert resolved
