"""Geometry invariants: distances, material typing, contact quality."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule

from metalsurfer._numeric_defaults import (
    CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM,
    MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
)
from metalsurfer.placement import (
    calculate_min_distance,
    check_initial_placement_distance,
)
from metalsurfer.placement.cutoffs import (
    max_pair_gate,
    radius_for_symbol,
)
from metalsurfer.placement.geometry import (
    _binding_atom_candidates,
    _classify_molecule_shape,
    calculate_contact_quality,
    check_initial_contact_quality,
)

from ..conftest import (
    make_h2,
    make_slab,
    make_water,
    place_adsorbate_above_slab,
)
from ._helpers import make_hex_ring


@pytest.mark.parametrize(
    ("kind", "expected_shape"),
    [
        ("h2", "linear"),
        ("rod", "linear"),
        ("hex_ring", "flat"),
        ("square", "flat"),
        ("ch4", "round"),
        ("cube", "round"),
        ("rod_3d", "round"),
    ],
)
def test_classify_molecule_shape_and_boundary_ratios(kind, expected_shape):
    """Canonical geometries and ratio-boundary shapes classify as linear/flat/round."""
    from metalsurfer.placement._constants import (
        _FLAT_SHAPE_I1_I3_MAX,
        _FLAT_SHAPE_I2_I3_MIN,
        _LINEAR_SHAPE_RATIO_MAX,
    )

    if kind == "h2":
        pos = make_h2().get_positions()
    elif kind == "rod":
        pos = np.array([[float(i), 0.0, 0.0] for i in range(-10, 11)], dtype=float)
    elif kind == "hex_ring":
        pos = make_hex_ring(radius=1.4, symbol="C").get_positions()
    elif kind == "square":
        pos = np.array(
            [[x, y, 0.0] for x in (-1.0, 1.0) for y in (-1.0, 1.0)], dtype=float
        )
    elif kind == "ch4":
        pos = Atoms(
            "CH4",
            positions=[
                [0, 0, 0],
                [1.09, 1.09, 1.09],
                [-1.09, -1.09, 1.09],
                [-1.09, 1.09, -1.09],
                [1.09, -1.09, -1.09],
            ],
        ).get_positions()
    elif kind == "cube":
        pos = np.array(
            [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)],
            dtype=float,
        )
    else:
        pos = np.array(
            [
                [x, r * np.cos(a), r * np.sin(a)]
                for x in np.linspace(-5.0, 5.0, 11)
                for r, a in ((0.8, 0.0), (0.8, 2.1), (0.8, 4.2))
            ],
            dtype=float,
        )

    shape, vals, _ = _classify_molecule_shape(pos)
    assert shape == expected_shape
    if kind == "rod":
        assert vals[0] / vals[2] < _LINEAR_SHAPE_RATIO_MAX
    elif kind == "square":
        assert vals[0] / vals[2] < _FLAT_SHAPE_I1_I3_MAX
        assert vals[1] / vals[2] > _FLAT_SHAPE_I2_I3_MIN
    elif kind == "cube":
        assert vals[0] / vals[2] >= _FLAT_SHAPE_I1_I3_MAX


@pytest.mark.parametrize(
    ("symbols", "marked", "exclusive", "expected"),
    [
        (["C", "C", "H", "H"], (), False, []),
        (["C", "C", "H", "H"], [1, 3], False, [1, 3]),
        (["O", "C", "C", "N"], [0, 2], False, [0, 2, 3]),
        (["O", "C", "N"], [1], True, [1]),
        (["O", "C", "N"], [0, 2], True, [0, 2]),
        (["O", "C"], (), True, []),
        (["C", "C"], [5, -1], False, []),
        (["C", "C"], [1], False, [1]),
        (["C", "O"], (), False, [1]),
    ],
    ids=[
        "no_en_no_marked",
        "marked_only",
        "en_plus_marked_union",
        "exclusive_single",
        "exclusive_multi",
        "exclusive_empty",
        "oob_marked_dropped",
        "valid_marked",
        "empty_marked_en_unchanged",
    ],
)
def test_binding_atom_candidates(symbols, marked, exclusive, expected):
    assert _binding_atom_candidates(symbols, marked, exclusive=exclusive) == expected


def test_calculate_min_distance_mic_wraps_periodic_boundary():
    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]])
    p1 = np.array([[0.5, 0.5, 5.0]])
    p2 = np.array([[9.5, 9.5, 5.0]])
    d = calculate_min_distance(p1, p2, cell=cell, use_pbc=True, pbc=[True, True, False])
    # Minimum image of (0.5,0.5)↔(9.5,9.5) in a 10×10 cell is √(1²+1²)=√2
    assert d == pytest.approx(np.sqrt(2.0), abs=1e-9)


def test_calculate_min_distance_requires_explicit_pbc_for_periodic_cell():
    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]])
    p1 = np.array([[0.5, 0.5, 5.0]])
    p2 = np.array([[9.5, 9.5, 5.0]])
    with pytest.raises(ValueError, match="pbc must be provided"):
        calculate_min_distance(p1, p2, cell=cell, use_pbc=True)


def test_initial_placement_distance_accepts_and_rejects_expected_heights():
    slab = make_slab()

    near = place_adsorbate_above_slab(
        slab, make_water(), z_offset=0.3, x_shift=0.0, y_shift=0.0
    )
    ok_near, _, reason_near = check_initial_placement_distance(
        near, slab, material_type="slab"
    )
    assert not ok_near
    assert reason_near == "too_close"

    valid = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.4, x_shift=2.0, y_shift=2.0
    )
    ok_valid, _, reason_valid = check_initial_placement_distance(
        valid, slab, material_type="slab"
    )
    assert ok_valid
    assert reason_valid is None


def test_check_initial_placement_distance_too_far_reason():
    slab = make_slab()
    far = place_adsorbate_above_slab(
        slab, make_water(), z_offset=8.0, x_shift=0.0, y_shift=0.0
    )
    ok, _, reason = check_initial_placement_distance(
        far, slab, max_initial_distance=3.0, material_type="slab"
    )
    assert not ok
    assert reason == "too_far"


def test_min_contact_ratio_default_is_covalent_binding_boundary():
    """Default min_contact_ratio rejects covalent overlap and accepts physisorption."""
    from ase.data import atomic_numbers, covalent_radii

    from metalsurfer._numeric_defaults import MIN_CONTACT_RATIO_DEFAULT

    slab = make_slab(n_layers=1, symbol="Ru")
    # Place a single O atom directly above a Ru atom and scan the contact ratio.
    ru_pos = slab.get_positions()[0]
    r_o = float(covalent_radii[atomic_numbers["O"]])
    r_ru = float(covalent_radii[atomic_numbers["Ru"]])
    covalent_sum = r_o + r_ru
    surface_xy = ru_pos.copy()

    too_close = Atoms("O", positions=[surface_xy + np.array([0.0, 0.0, 0.0])])
    p = too_close.get_positions().copy()
    p[0, 2] = ru_pos[2] + covalent_sum * (MIN_CONTACT_RATIO_DEFAULT - 0.05)
    too_close.set_positions(p)
    too_close.set_cell(slab.get_cell())
    too_close.set_pbc(slab.get_pbc())
    ok_close, min_close, reason_close = check_initial_placement_distance(
        too_close,
        slab,
        min_contact_ratio=MIN_CONTACT_RATIO_DEFAULT,
        material_type="slab",
    )
    assert not ok_close
    assert reason_close == "too_close"
    assert min_close < covalent_sum * MIN_CONTACT_RATIO_DEFAULT

    ok_far_side = Atoms("O", positions=[surface_xy + np.array([0.0, 0.0, 0.0])])
    p_ok = ok_far_side.get_positions().copy()
    p_ok[0, 2] = ru_pos[2] + covalent_sum * (MIN_CONTACT_RATIO_DEFAULT + 0.05)
    ok_far_side.set_positions(p_ok)
    ok_far_side.set_cell(slab.get_cell())
    ok_far_side.set_pbc(slab.get_pbc())
    ok_pass, min_pass, reason_pass = check_initial_placement_distance(
        ok_far_side,
        slab,
        min_contact_ratio=MIN_CONTACT_RATIO_DEFAULT,
        material_type="slab",
    )
    assert ok_pass
    assert reason_pass is None
    assert min_pass > covalent_sum * MIN_CONTACT_RATIO_DEFAULT

    on_floor = Atoms("O", positions=[surface_xy + np.array([0.0, 0.0, 0.0])])
    p_eq = on_floor.get_positions().copy()
    p_eq[0, 2] = ru_pos[2] + max(1.5, covalent_sum * MIN_CONTACT_RATIO_DEFAULT)
    on_floor.set_positions(p_eq)
    on_floor.set_cell(slab.get_cell())
    on_floor.set_pbc(slab.get_pbc())
    ok_eq, _, reason_eq = check_initial_placement_distance(
        on_floor,
        slab,
        min_distance=1.5,
        min_contact_ratio=MIN_CONTACT_RATIO_DEFAULT,
        material_type="slab",
    )
    assert not ok_eq
    assert reason_eq == "too_close"


def test_vdw_hole_clearance_uses_interpolated_radius():
    """Fe's missing van der Waals radius is the in-period fill (1.80 Å)."""
    gate = max_pair_gate(
        ["O"],
        ["Fe"],
        min_distance=0.0,
        min_contact_ratio=0.5,
        connectivity_multiplier=1.0,
        include_vdw=True,
        vdw_overlap_scale=1.0,
    )
    assert gate == pytest.approx(radius_for_symbol("O", "vdw") + 1.80)


def test_check_initial_placement_distance_gates_every_covalent_pair():
    """A second pair can violate covalent floors while the global min clears min_distance."""
    from ase.data import atomic_numbers, covalent_radii

    # Pt slab atom + H (small) and Ge (large) adsorbate atoms.
    slab = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 0.0]],
        cell=[10.0, 10.0, 20.0],
        pbc=[True, True, False],
    )
    r_pt = float(covalent_radii[atomic_numbers["Pt"]])
    r_ge = float(covalent_radii[atomic_numbers["Ge"]])
    ratio = 0.8
    min_distance = 1.5
    # H–Pt at 1.52 Å: above flat min_distance, and above H covalent floor.
    h_z = 1.52
    # Ge–Pt at 1.70 Å: above flat min_distance but below Ge covalent floor.
    ge_z = 1.70
    assert ge_z >= min_distance
    assert ge_z < (r_ge + r_pt) * ratio

    mol = Atoms(
        "HGe",
        positions=[[0.0, 0.0, h_z], [0.0, 0.0, ge_z]],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    ok, _, reason = check_initial_placement_distance(
        mol,
        slab,
        min_distance=min_distance,
        min_contact_ratio=ratio,
        material_type="slab",
    )
    assert not ok
    assert reason == "too_close"


def test_vdw_overlap_detection_accepts_good_contact():
    """VDW overlap detection should accept placements with adequate separation."""
    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=3.5, x_shift=2.0, y_shift=2.0
    )

    ok, min_dist, reason = check_initial_placement_distance(
        water,
        slab,
        reject_vdw_overlaps=True,
        vdw_overlap_scale=1.0,
        material_type="slab",
    )
    assert ok, f"Should not detect overlaps for well-separated water: {reason}"
    assert min_dist > 3.3


def test_calculate_contact_quality_detects_good_contact():
    """calculate_contact_quality should correctly identify contact atoms."""
    slab = make_slab()
    water = place_adsorbate_above_slab(
        slab, make_water(), z_offset=2.0, x_shift=2.0, y_shift=2.0
    )

    metrics = calculate_contact_quality(
        water, slab, contact_covalent_scale=1.35, material_type="slab"
    )

    assert metrics["num_contacting_atoms"] == 2
    assert metrics["contact_distance"] == pytest.approx(2.299847821052514, abs=1e-6)
    assert metrics["contact_ratio"] == pytest.approx(1.0848338778549595, abs=1e-6)


def test_check_initial_placement_distance_empty_geometry():
    slab = make_slab()
    empty = Atoms()
    empty.set_cell(slab.get_cell())
    empty.set_pbc(slab.get_pbc())
    ok, dist, reason = check_initial_placement_distance(
        empty, slab, material_type="slab"
    )
    assert not ok
    assert dist == float("inf")
    assert reason == "empty_geometry"


def test_min_distance_floor_rejects_close_o_cu():
    """Explicit min_distance=5 Å must reject O–Cu at ~1.5 Å even if covalent ratio allows."""
    slab = make_slab(n_layers=1, symbol="Cu")
    cu = slab.get_positions()[0]
    # Within covalent-ratio acceptance but far below a 5 Å floor.
    height = 1.5
    oxygen = Atoms("O", positions=[cu + np.array([0.0, 0.0, height])])
    oxygen.set_cell(slab.get_cell())
    oxygen.set_pbc(slab.get_pbc())
    ok, dist, reason = check_initial_placement_distance(
        oxygen,
        slab,
        min_distance=5.0,
        min_contact_ratio=0.5,
        material_type="slab",
    )
    assert not ok
    assert reason == "too_close"
    assert dist == pytest.approx(height, abs=1e-9)


def test_calculate_min_distance_left_handed_cell_uses_abs_det():
    p1 = np.array([[0.1, 0.1, 0.0]])
    p2 = np.array([[9.9, 0.1, 0.0]])
    # Left-handed cell (det < 0) with the same |a|,|b| as a 10×10 slab.
    cell = np.array([[10.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, 0.0, 15.0]])
    assert float(np.linalg.det(cell)) < 0.0
    d = calculate_min_distance(p1, p2, cell=cell, use_pbc=True, pbc=[True, True, False])
    assert d == pytest.approx(0.2, abs=1e-9)


def test_strict_contact_gate_accepts_physical_heights_and_rejects_liftoff():
    """Regression: the default was 0.8 A, a *ratio* value in a distance field.

    ``contact_distance`` is an absolute interatomic distance bounded below at
    ~1.7 A by ``check_initial_placement_distance``, so the admissible window was
    empty and ``strict_initial_placement=True`` rejected every placement with
    the misleading reason ``contact_distance_too_large``.
    """
    assert CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM > (
        MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    ), "the strict-contact window must be non-empty"

    slab = fcc111("Pt", (3, 3, 3), vacuum=10.0)
    slab.set_pbc([True, True, False])
    top_z = float(slab.get_positions()[:, 2].max())
    anchor = slab.get_positions()[-1]

    def _co_at(height):
        co = molecule("CO")
        pos = co.get_positions()
        co.translate([anchor[0], anchor[1], top_z + height - pos[:, 2].min()])
        return co

    for height in (1.8, 2.0, 2.5):
        ok, reason = check_initial_contact_quality(
            _co_at(height), slab, strict_initial_placement=True, material_type="slab"
        )
        assert ok, f"physical height {height} A rejected: {reason}"

    ok_far, reason_far = check_initial_contact_quality(
        _co_at(8.0), slab, strict_initial_placement=True, material_type="slab"
    )
    assert not ok_far
    assert reason_far == "contact_distance_too_large"


# ---------------------------------------------------------------------------
# Quaternion utilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([2.0, 2.0, 0.0, 0.0], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]),
        ([-2.0, -2.0, 0.0, 0.0], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]),
        ([0.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
        ([-0.0, -0.0, -0.0, -0.0], [1.0, 0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    ],
    ids=[
        "pos_norm",
        "antipodal_canonical",
        "w_zero_lex_sign",
        "signed_zero",
        "zero_fallback",
    ],
)
def test_normalize_quaternion_canonical_and_edge_cases(raw, expected):
    from metalsurfer.placement.geometry import normalize_quaternion

    q = normalize_quaternion(np.array(raw, dtype=float))
    assert float(np.linalg.norm(q)) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(q, expected, atol=1e-15)
    assert not any(np.signbit(component) for component in q)


def test_normalize_quaternions_batch_and_validation():
    from metalsurfer.placement.geometry import (
        normalize_quaternion,
        normalize_quaternions,
    )

    with pytest.raises(ValueError, match="4 elements"):
        normalize_quaternion(np.array([1.0, 0.0, 0.0]))

    quats = np.array([[3.0, 0.0, 0.0, 0.0], [-1.0, -1.0, 0.0, 0.0]])
    out = normalize_quaternions(quats)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), np.ones(2), atol=1e-12)
    with pytest.raises(ValueError, match="shape"):
        normalize_quaternions(np.zeros((2, 3)))
    # Empty batch is a valid no-op copy.
    empty = normalize_quaternions(np.zeros((0, 4)))
    assert empty.shape == (0, 4)


def test_quaternion_rotation_matrix_known_rotations():
    from metalsurfer.placement.geometry import quaternion_to_rotation_matrix

    # Identity quaternion -> identity matrix.
    np.testing.assert_allclose(
        quaternion_to_rotation_matrix(np.array([1.0, 0.0, 0.0, 0.0])),
        np.eye(3),
        atol=1e-14,
    )
    # 180° about z flips x and y.
    R = quaternion_to_rotation_matrix(np.array([0.0, 0.0, 0.0, 1.0]))
    np.testing.assert_allclose(
        R @ np.array([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-12
    )
    # 90° about z maps x -> y; quaternion from half-angle (non-normalized input).
    R_half_pi = quaternion_to_rotation_matrix(
        np.array([np.sqrt(2.0), 0.0, 0.0, np.sqrt(2.0)])
    )
    np.testing.assert_allclose(
        R_half_pi @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12
    )


@pytest.mark.parametrize("angle_deg", [17.0, 90.0, 143.0, 270.0])
def test_matrix_to_quaternion_round_trip_preserves_rotation(angle_deg):
    """R -> q -> R must reproduce the rotation at machine precision."""
    from scipy.spatial.transform import Rotation

    from metalsurfer.placement.geometry import (
        quaternion_to_rotation_matrix,
        rotation_matrix_to_quaternion,
    )

    rng = np.random.default_rng(int(angle_deg))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = Rotation.from_rotvec(np.deg2rad(angle_deg) * axis).as_matrix()
    q = rotation_matrix_to_quaternion(R)
    assert float(q[0]) >= 0.0  # canonical sign
    R_back = quaternion_to_rotation_matrix(q)
    np.testing.assert_allclose(R_back, R, atol=1e-12)


def test_canonical_frame_3d_rotation_invariance_and_so3_site_frame() -> None:
    from scipy.spatial.transform import Rotation

    from metalsurfer.placement.geometry import (
        compute_canonical_molecular_frame,
        compute_surface_site_frame,
        normalize_quaternion,
        normalize_quaternions,
    )

    # Non-finite quaternions are rejected.
    with pytest.raises(ValueError, match="finite"):
        normalize_quaternion(np.array([1.0, float("nan"), 0.0, 0.0]))
    with pytest.raises(ValueError, match="finite"):
        normalize_quaternions(np.array([[1.0, 0.0, float("inf"), 0.0]]))

    # Asymmetric / symmetric water frame is invariant under arbitrary 3D rotations.
    water_pos = np.array(
        [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]],
        dtype=float,
    )
    syms = ["O", "H", "H"]
    ref_frame = compute_canonical_molecular_frame(water_pos, syms)
    for seed in range(5):
        R = Rotation.random(random_state=seed).as_matrix()
        rot_frame = compute_canonical_molecular_frame(water_pos @ R.T, syms)
        np.testing.assert_allclose(rot_frame, ref_frame, atol=1e-10)

    # Degenerate zero normal and parallel tangent_basis still return valid SO(3).
    for normal, tb in [
        (np.zeros(3), None),
        (np.array([0.0, 0.0, 1.0]), np.array([[0.0, 0.0, 2.0], [0.0, 1.0, 0.0]])),
        (np.array([0.0, 0.0, 1.0]), np.zeros((2, 3))),
    ]:
        F = compute_surface_site_frame(normal, tangent_basis=tb)
        np.testing.assert_allclose(F.T @ F, np.eye(3), atol=1e-12)
        assert float(np.linalg.det(F)) == pytest.approx(1.0, abs=1e-12)


def test_negative_exclude_slab_atoms_cache_keys_and_parallel_guards() -> None:

    from metalsurfer.config import AdsorptionConfig
    from metalsurfer.placement._cache_key import (
        BoundedFifoCache,
        pack_atoms_geometry_bytes,
        pack_site_config_bytes,
    )
    from metalsurfer.placement._parallel import parallel_map
    from metalsurfer.placement.geometry import check_initial_placement_distance

    slab = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], cell=[10, 10, 10])
    mol = Atoms("H", positions=[[0.0, 0.0, 2.0]])
    with pytest.raises(ValueError, match="exclude_slab_atoms"):
        check_initial_placement_distance(
            mol, slab, exclude_slab_atoms=-1, material_type="nanoparticle"
        )

    # BoundedFifoCache handles None values without mis-evicting on update.
    cache: BoundedFifoCache[int | None] = BoundedFifoCache(2)
    cache.store("a", None)
    cache.store("b", 1)
    cache.store("a", None)  # updating existing None key must not evict "b"
    assert len(cache) == 2 and cache.get("b") == 1

    # -0.0 canonicalizes identically to +0.0; side_policy splits wall-near config bytes.
    a_pos = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    a_neg = Atoms("H", positions=[[-0.0, -0.0, -0.0]])
    assert pack_atoms_geometry_bytes(a_pos) == pack_atoms_geometry_bytes(a_neg)
    c_pos = AdsorptionConfig(site_generator="rolling_probe", side_policy="positive")
    c_neg = AdsorptionConfig(site_generator="rolling_probe", side_policy="negative")
    assert pack_site_config_bytes(c_pos, "slab") != pack_site_config_bytes(
        c_neg, "slab"
    )

    assert parallel_map(lambda x: x + 1, [5], n_jobs=4) == [6]


def test_geometry_empty_and_zero_normal_guards():
    """Empty arrays and degenerate normals return safe values instead of crashing."""
    from metalsurfer._geom_pbc import inertia_principal_axes
    from metalsurfer.placement.cutoffs import tabulated_radii
    from metalsurfer.placement.geometry import (
        _principal_axis_rotation,
        calculate_min_distance,
    )

    assert calculate_min_distance(np.empty((0, 3)), np.zeros((2, 3))) == float("inf")
    eigvals, eigvecs = inertia_principal_axes(np.empty((0, 3)))
    assert np.allclose(eigvals, 0.0)
    assert np.allclose(eigvecs, np.eye(3))
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rot_pos, rot = _principal_axis_rotation(pos, np.zeros(3))
    assert np.all(np.isfinite(rot_pos)) and np.all(np.isfinite(rot))
    with pytest.raises(ValueError, match="radius kind"):
        tabulated_radii([], kind="bogus")  # type: ignore[arg-type]


def test_nearest_shell_graph_large_pbc_matches_direct():
    """KDTree shell graph for m > _MIC_NN_DIRECT_MAX_POINTS matches periodic lattice."""
    from metalsurfer.placement.geometry import _nearest_shell_graph

    cell = np.diag([12.0, 12.0, 20.0])
    pbc = [True, True, False]
    positions = {
        i * 12 + j: np.array([float(i), float(j), 5.0])
        for i in range(12)
        for j in range(12)
    }
    adj, spacing = _nearest_shell_graph(positions, cell, pbc)
    assert len(adj) == 144
    assert all(len(neigh) == 4 for neigh in adj.values())
    assert all(pytest.approx(1.0, abs=1e-6) == d for d in spacing.values())


def test_site_neighbor_table_self_exclusion_and_singleton_type():
    from metalsurfer.placement.geometry import (
        build_site_neighbor_table,
        occupied_neighbor_counts,
    )

    cell = np.diag([10.0, 10.0, 20.0])
    pbc = [True, True, False]
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([2.5, 0.0, 0.0]),
        2: np.array([1.25, 0.0, 0.0]),
    }
    types = {0: "hollow", 1: "hollow", 2: "bridge"}
    table = build_site_neighbor_table(positions, cell, pbc, types)
    assert table.count(0, {0}) == 0
    assert table.count(0, {0, 1}) == 1
    assert (
        table.count(2, {0})
        == occupied_neighbor_counts(positions, {0}, cell, pbc, site_types=types)[2]
        == 1
    )


def test_central_binder_vertical_exact_floor_dot_and_readonly_shell_cache():
    from metalsurfer.placement.geometry import (
        _nearest_shell_graph,
        _vertical_orientation_from_principal_axis,
        covalent_floor_contact_metrics,
    )

    # SO3 has central S at COM (index 0) and peripheral O binders; selecting S must
    # still orient the longest axis vertically (not flat).
    so3_pos = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.7, 1.21, 0.0], [-0.7, -1.21, 0.0]]
    )
    rot, _ = _vertical_orientation_from_principal_axis(
        so3_pos,
        np.array([0.0, 0.0, 1.0]),
        symbols=["S", "O", "O", "O"],
        en_binder_index=0,
    )
    assert float(np.ptp(rot[:, 2])) > 1.5

    # Exact-floor contact (d == allowed) with on_floor_pad=0 picks the violating pair.
    mol_pos = np.array([[0.0, 0.0, 1.51], [0.0, 0.0, 1.90]])
    slab_pos = np.array([[0.0, 0.0, 0.0]])
    dists = np.array([[1.51], [1.90]])
    clears, _, max_pen, n_dot = covalent_floor_contact_metrics(
        dists,
        mol_pos,
        slab_pos,
        mol_radii=np.array([0.31, 1.05]),
        slab_radii=np.array([0.85]),
        min_contact_ratio=1.0,
        min_distance=1.0,
        normal=np.array([0.0, 0.0, 1.0]),
    )
    assert not clears and max_pen == 0.0 and n_dot == pytest.approx(-1.0)

    # _SHELL_GRAPH_CACHE returns read-only mappings so callers cannot corrupt it.
    adj, spacing = _nearest_shell_graph(
        {0: np.zeros(3), 1: np.array([2.5, 0.0, 0.0])},
        np.diag([10.0, 10.0, 20.0]),
        [True, True, False],
    )
    with pytest.raises(TypeError, match="does not support item assignment"):
        adj[99] = frozenset()  # type: ignore[index]
    with pytest.raises(TypeError, match="does not support item assignment"):
        spacing[99] = 1.0  # type: ignore[index]

    # Coincident opposite-face sites (d=0) must not collapse lattice shell spacing.
    adj_2face, sp_2face = _nearest_shell_graph(
        {
            0: np.array([0.0, 0.0, 5.0]),
            1: np.array([0.0, 0.0, 5.0]),
            2: np.array([1.42, 0.0, 5.0]),
        },
        np.diag([10.0, 10.0, 20.0]),
        [True, True, False],
    )
    assert sp_2face[0] == pytest.approx(1.42, abs=1e-4)
    assert 2 in adj_2face[0]

    # rotation_matrix_to_quaternion rejects NaN; unit_normal handles +/-inf cleanly.
    from metalsurfer.placement.geometry import (
        rotation_matrix_to_quaternion,
        unit_normal,
    )

    bad_R = np.eye(3)
    bad_R[0, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        rotation_matrix_to_quaternion(bad_R)
    for bad_v in ([float("inf"), 0.0, 0.0], [float("-inf"), 1.0, 0.0]):
        np.testing.assert_array_equal(
            unit_normal(np.array(bad_v, dtype=float)), [0.0, 0.0, 1.0]
        )
        np.testing.assert_array_equal(
            unit_normal(np.array(bad_v, dtype=float), fallback=None), [0.0, 0.0, 0.0]
        )


def test_normalize_quaternions_overflow_safe_and_empty_orientation_guards():
    """normalize_quaternions scales by max_abs before norm; orientation helpers guard empty arrays."""
    from metalsurfer.placement.geometry import (
        _flat_orientation_from_principal_axis,
        _principal_axis_rotation,
        _surface_aligned_rotation,
        _vertical_orientation_from_principal_axis,
        normalize_quaternions,
    )

    huge = np.array([[1e200, 1e200, 0.0, 0.0], [-1e308, 0.0, 0.0, 0.0]], dtype=float)
    unit = normalize_quaternions(huge)
    assert np.all(np.isfinite(unit))
    np.testing.assert_allclose(
        unit[0], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(unit[1], [1.0, 0.0, 0.0, 0.0], atol=1e-12)

    empty = np.zeros((0, 3), dtype=float)
    n_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    for fn in (
        _flat_orientation_from_principal_axis,
        _surface_aligned_rotation,
        _vertical_orientation_from_principal_axis,
    ):
        pos_out, R_out = fn(empty, n_hat)
        assert pos_out.shape == (0, 3)
        np.testing.assert_allclose(R_out, np.eye(3), atol=1e-12)
    pos_p, R_p = _principal_axis_rotation(empty, n_hat)
    assert pos_p.shape == (0, 3)
    np.testing.assert_allclose(R_p, np.eye(3), atol=1e-12)


def test_cross_type_neighbor_graph_is_symmetric_below_kdtree_threshold():
    from metalsurfer.placement.geometry import build_site_neighbor_table

    # Type A spaced at 4.0 A, type B spaced at 1.2 A, separated by 2.0 A.
    # A's window reaches B, while B's window does not reach A -> must still be symmetric.
    cell = np.diag([40.0, 40.0, 20.0])
    pbc = [True, True, False]
    positions: dict[int, np.ndarray] = {}
    site_types: dict[int, str] = {}
    sid = 0
    for i in range(4):
        positions[sid] = np.array([i * 4.0, 0.0, 5.0])
        site_types[sid] = "hollow"
        sid += 1
    for i in range(4):
        positions[sid] = np.array([i * 1.2, 2.0, 5.0])
        site_types[sid] = "atop"
        sid += 1
    table = build_site_neighbor_table(positions, cell, pbc, site_types=site_types)
    assert table.cross_type
    for u, nbrs in table.cross_type.items():
        for v in nbrs:
            assert u in table.cross_type.get(v, frozenset())


def test_orient_from_spec_rejects_unknown_orientation_type():
    from typing import cast

    from metalsurfer.models import OrientationType
    from metalsurfer.placement.orientation import orient_from_spec

    from ..conftest import make_placement_spec

    spec = make_placement_spec(orientation_type=cast(OrientationType, "bogus"))
    with pytest.raises(ValueError, match="Unknown orientation_type"):
        orient_from_spec(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            normal=np.array([0.0, 0.0, 1.0]),
            symbols=["H", "H"],
            spec=spec,
        )


def test_build_site_neighbor_table_kdtree_and_scratch_exclude_slice():
    """Large (>128) multi-type neighbor table uses symmetric KDTree; scratch honors exclude."""
    from metalsurfer.placement.geometry import (
        _mol_slab_contact_arrays,
        build_site_neighbor_table,
    )
    from metalsurfer.placement.pose.checks import _ensure_slab_distance_scratch

    cell = np.diag([48.0, 48.0, 20.0])
    positions: dict[int, np.ndarray] = {}
    site_types: dict[int, str] = {}
    sid = 0
    for ix in range(10):
        for iy in range(10):
            positions[sid] = np.array([ix * 4.8, iy * 4.8, 5.0])
            site_types[sid] = "atop"
            sid += 1
            if (ix + iy) % 2 == 0:
                positions[sid] = np.array([ix * 4.8 + 2.4, iy * 4.8 + 2.4, 5.0])
                site_types[sid] = "hollow"
                sid += 1
    assert len(positions) > 128
    for pbc in ([True, True, False], [False, False, False]):
        table = build_site_neighbor_table(positions, cell, pbc, site_types=site_types)
        assert table.cross_type
        for u, nbrs in table.cross_type.items():
            for v in nbrs:
                assert u in table.cross_type.get(v, frozenset())

    slab = make_slab()
    extended = slab.copy() + Atoms(
        "O", positions=[[1.0, 1.0, slab.positions[:, 2].max() + 2.5]]
    )
    _, full_scratch = _ensure_slab_distance_scratch(extended, None, "slab", None)
    assert len(full_scratch.slab_pos) == len(extended)
    _, slab_pos, _, slab_syms, _, _, dists = _mol_slab_contact_arrays(
        make_water(),
        extended,
        material_type="slab",
        exclude_slab_atoms=len(slab),
        slab_scratch=full_scratch,
    )
    assert len(slab_pos) == len(slab) and len(slab_syms) == len(slab)
    assert dists.shape == (3, len(slab))


def test_mol_slab_contact_arrays_rejects_stale_scratch():
    """Mutating slab positions, cell, or species invalidates slab_scratch in _mol_slab_contact_arrays."""
    from metalsurfer.placement.geometry import (
        _mol_slab_contact_arrays,
        check_initial_placement_distance,
    )
    from metalsurfer.placement.pose.checks import _ensure_slab_distance_scratch

    slab = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=np.diag([10.0, 10.0, 20.0]),
        pbc=[True, True, False],
    )
    _, scratch = _ensure_slab_distance_scratch(
        slab, None, "slab", None, include_vdw=True
    )
    mol = Atoms("O", positions=[[0.0, 0.0, 2.2]])

    # 1. Mutated positions (same atom count & pbc): must ignore stale scratch.
    moved = slab.copy()
    moved.positions[0, 2] += 1.5
    _, slab_pos, _, _, _, _, dists = _mol_slab_contact_arrays(
        mol, moved, material_type="slab", slab_scratch=scratch
    )
    np.testing.assert_allclose(slab_pos, moved.get_positions())
    assert float(dists[0, 0]) == pytest.approx(0.7, abs=1e-9)
    ok, _, reason = check_initial_placement_distance(
        mol, moved, material_type="slab", slab_scratch=scratch
    )
    assert not ok and reason == "too_close"

    # 2. Mutated species (same positions & atom count): must ignore stale symbols/radii.
    retyped = slab.copy()
    retyped.set_chemical_symbols(["Pt", "Pt"])
    _, _, _, slab_syms, _, _, _ = _mol_slab_contact_arrays(
        mol, retyped, material_type="slab", slab_scratch=scratch
    )
    assert slab_syms == ["Pt", "Pt"]

    # 3. Mutated cell: must ignore stale cell.
    scaled = slab.copy()
    scaled.set_cell(np.diag([12.0, 12.0, 20.0]))
    _, _, _, _, cell_out, _, _ = _mol_slab_contact_arrays(
        mol, scaled, material_type="slab", slab_scratch=scratch
    )
    np.testing.assert_allclose(cell_out, scaled.get_cell())
