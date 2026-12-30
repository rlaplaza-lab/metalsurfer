"""CPU-only unit tests for internal pure-Python helpers.

These raise coverage on small helper modules and lock their behaviour so
refactors cannot silently change parsing/validation semantics.
"""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from metalsurfer._csv_coerce import (
    float_or_none,
    int_or_none,
    is_missing,
    parse_bool_strict,
    parse_float_strict,
    parse_fragment_positions,
    parse_int_strict,
)
from metalsurfer._utils import (
    cell_has_volume,
    is_finite_number,
    require_finite_float,
    require_unique_molecule_names,
    union_find_cluster,
)
from metalsurfer.result_paths import validate_safe_path_label


def test_require_unique_molecule_names_rejects_duplicates():
    with pytest.raises(ValueError, match="duplicate name 'methane'"):
        require_unique_molecule_names(["methane", "ethane", "methane"])


def test_is_finite_number_accepts_finite_numeric():
    assert is_finite_number(3) is True
    assert is_finite_number(3.0) is True
    assert is_finite_number("3.0") is True
    assert is_finite_number("-1.25e3") is True
    assert is_finite_number(np.float64(2.5)) is True
    assert is_finite_number(np.int64(7)) is True


def test_is_finite_number_rejects_non_numeric_and_non_finite():
    assert is_finite_number(None) is False
    assert is_finite_number([1, 2]) is False
    assert is_finite_number({"a": 1}) is False
    assert is_finite_number("abc") is False
    assert is_finite_number(float("inf")) is False
    assert is_finite_number(float("nan")) is False
    assert is_finite_number(object()) is False
    assert is_finite_number(np.inf) is False
    assert is_finite_number(np.nan) is False


def test_is_finite_number_rejects_bool_and_decimal_fraction():
    """bool is an int subclass; Decimal/Fraction are out of CSV/JSON scope."""
    assert is_finite_number(True) is False
    assert is_finite_number(False) is False
    assert is_finite_number(np.bool_(True)) is False
    assert is_finite_number(Decimal("1.5")) is False
    assert is_finite_number(Fraction(3, 2)) is False


def test_is_missing():
    assert is_missing(None) is True
    assert is_missing("nan") is True
    assert is_missing("NaN") is True
    assert is_missing("-NaN") is True
    assert is_missing("+nan") is True
    assert is_missing("+NaN") is True
    assert is_missing("<NA>") is True
    assert is_missing("#N/A") is True
    assert is_missing("NULL") is True
    assert is_missing("N/A") is True
    assert is_missing("None") is True
    assert is_missing("NA") is True
    assert is_missing("Na") is False
    assert is_missing(0) is False
    assert is_missing("") is True
    assert int_or_none("+nan") is None
    assert float_or_none("+NaN") is None


def test_int_or_none_parses_or_returns_none():
    assert int_or_none(None) is None
    assert int_or_none("nan") is None
    assert int_or_none("NaN") is None
    assert int_or_none("42") == 42
    assert int_or_none("42.0") == 42
    assert int_or_none(42) == 42
    assert int_or_none(2.0) == 2
    with pytest.raises(ValueError, match="expected exact integer"):
        int_or_none(3.9)
    with pytest.raises(ValueError, match="expected exact integer"):
        parse_int_strict("3.9")
    with pytest.raises(ValueError, match="must not be bool"):
        parse_int_strict(True)


def test_float_or_none_and_parse_float_strict():
    assert float_or_none(None) is None
    assert float_or_none("nan") is None
    assert float_or_none("1.25") == pytest.approx(1.25)
    assert parse_float_strict(3) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="must not be bool"):
        float_or_none(True)
    with pytest.raises(ValueError, match="must be finite"):
        float_or_none(float("inf"))
    with pytest.raises(ValueError, match="must be finite"):
        parse_float_strict("inf")


def test_parse_bool_strict_rejects_junk():
    assert parse_bool_strict(True) is True
    assert parse_bool_strict("yes") is True
    assert parse_bool_strict(0) is False
    with pytest.raises(ValueError, match="unrecognised boolean"):
        parse_bool_strict("junk")
    with pytest.raises(ValueError, match="missing boolean"):
        parse_bool_strict(None)


def test_parse_fragment_positions_covers_all_branches():
    assert parse_fragment_positions(None) is None
    assert parse_fragment_positions("nan") is None
    assert parse_fragment_positions("[[1.0, 2.0, 3.0]]") == ((1.0, 2.0, 3.0),)
    assert parse_fragment_positions([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) == (
        (1.0, 2.0, 3.0),
        (4.0, 5.0, 6.0),
    )
    with pytest.raises(
        TypeError, match="fragment_positions must be a sequence or JSON list"
    ):
        parse_fragment_positions(42)
    with pytest.raises(ValueError, match="3-element coordinate sequence"):
        parse_fragment_positions(["123"])
    with pytest.raises(ValueError, match="must not be bool"):
        parse_fragment_positions([[1.0, True, 3.0]])


def test_cell_has_volume_accepts_left_handed_cells():
    """Regression: five call sites tested ``det > 0``.

    A left-handed cell (e.g. a loaded POSCAR with a flipped axis) has a negative
    determinant but is perfectly valid and periodic. Treating it as degenerate
    silently dropped PBC from distance checks and site enumeration.
    """

    right_handed = np.diag([4.0, 4.0, 12.0])
    left_handed = right_handed.copy()
    left_handed[2, 2] = -12.0

    assert float(np.linalg.det(left_handed)) < 0.0
    assert cell_has_volume(right_handed)
    assert cell_has_volume(left_handed)
    assert not cell_has_volume(np.zeros((3, 3)))
    assert not cell_has_volume(np.diag([4.0, 4.0, 0.0]))
    assert not cell_has_volume(np.zeros((2, 2)))
    assert not cell_has_volume(np.diag([float("inf"), 1.0, 1.0]))
    assert not cell_has_volume(np.diag([float("nan"), 1.0, 1.0]))


def test_left_handed_cell_keeps_periodic_distances():
    """A left-handed cell must still use the minimum-image convention."""
    from metalsurfer.placement.geometry import calculate_min_distance

    cell = np.diag([6.0, 6.0, -20.0])
    a = np.array([[0.5, 0.5, 0.0]])
    b = np.array([[5.5, 0.5, 0.0]])  # 1.0 A away across the x boundary

    d = calculate_min_distance(a, b, cell, use_pbc=True, pbc=[True, True, False])
    assert float(d) == pytest.approx(1.0, abs=1e-6)


def test_minimum_image_cartesian_delta_batched_tie_and_ase_parity():
    """Batched MIC preserves product-order argmin ties and matches ASE find_mic."""
    from ase.geometry import find_mic

    from metalsurfer._geom_pbc import minimum_image_cartesian_delta

    # Exact half-cell along a: images at ±a/2 tie; np.argmin keeps the lowest
    # correction index among equal norms (deterministic vs ASE).
    ortho = np.diag([4.0, 4.0, 10.0])
    pbc = np.array([True, True, False])
    half = np.array([2.0, 0.0, 0.0])
    mic = minimum_image_cartesian_delta(half, ortho, pbc)
    assert float(np.linalg.norm(mic)) == pytest.approx(2.0, abs=1e-9)
    assert mic[0] == pytest.approx(2.0, abs=1e-9)

    cell = np.array(
        [[5.0, 0.0, 0.0], [4.5, 1.5, 0.0], [0.5, 0.5, 8.0]],
        dtype=float,
    )
    pbc3 = np.array([True, True, True])
    deltas = np.array(
        [
            [0.1, 0.1, 1.0] - np.array([4.8, 1.4, 1.0]),
            [1.0, 0.5, 2.0] - np.array([0.2, 1.3, 2.0]),
            [2.5, 0.0, 0.0],
        ],
        dtype=float,
    )
    batched = minimum_image_cartesian_delta(deltas, cell, pbc3)
    ase_mic, _ = find_mic(deltas, cell, pbc=pbc3.tolist())
    np.testing.assert_allclose(batched, ase_mic, atol=1e-8)

    left = np.diag([6.0, 6.0, -20.0])
    d_left = minimum_image_cartesian_delta(
        np.array([5.0, 0.0, 0.0]), left, np.array([True, True, False])
    )
    assert float(np.linalg.norm(d_left)) == pytest.approx(1.0, abs=1e-6)

    # Highly skewed 2D + tilted-c mixed-PBC cell where simple fractional rounding fails.
    tilted = np.array(
        [[4.0, 0.0, 0.0], [7.8, 2.2, 0.0], [2.5, 1.8, 15.0]],
        dtype=float,
    )
    pbc_slab = np.array([True, True, False])
    query = 2.0 * tilted[0] - 1.0 * tilted[1] + np.array([0.3, -0.2, 4.5])
    got = minimum_image_cartesian_delta(query, tilted, pbc_slab)
    ref, _ = find_mic(query.reshape(1, 3), tilted, pbc=pbc_slab.tolist())
    np.testing.assert_allclose(got, ref[0], atol=1e-8)


def test_validate_safe_path_label_and_union_find():
    assert validate_safe_path_label("Cu111_step-1") == "Cu111_step-1"
    for bad in (
        "",
        "  ",
        ".",
        "..",
        "../escape",
        "a/b",
        r"a\b",
        "bad\x00name",
        "a\x1fb",
        "a\x7fb",
        "foo\nbar",
    ):
        with pytest.raises(ValueError, match="surface_type"):
            validate_safe_path_label(bad, field_name="surface_type")

    clusters = union_find_cluster(4, [(0, 2), (2, 3)])
    assert clusters == [[0, 2, 3], [1]]


def test_require_finite_float_and_cell_has_volume_positive_only():
    assert require_finite_float("2.5", "x") == pytest.approx(2.5)
    for bad in (None, True, [1.0], {"a": 1}, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="x must be finite"):
            require_finite_float(bad, "x")
    left = np.diag([5.0, 5.0, -10.0])
    assert cell_has_volume(left) is True
    assert cell_has_volume(left, positive_only=True) is False
    assert cell_has_volume(np.diag([5.0, 5.0, 10.0]), positive_only=True) is True


def test_log_stream_encoding_and_merge_bo_step_memories_guards():
    import logging

    from metalsurfer._logging import _LogStreamToLogger
    from metalsurfer.models import BOStepMemory, merge_bo_step_memories

    stream = _LogStreamToLogger(logger=logging.getLogger("test"), level=logging.INFO)
    assert stream.encoding == "utf-8"

    m1 = BOStepMemory(
        observed_X_rows=[{"x": 0.0}],
        observed_y=[-1.0],
        best_energy=float("nan"),
        best_X_row={"x": 0.0},
    )
    m2 = BOStepMemory(
        observed_X_rows=[{"x": 1.0}],
        observed_y=[-2.0],
        best_energy=-2.0,
        best_X_row={"x": 1.0},
    )
    merged = merge_bo_step_memories([m1, m2])
    assert merged is not None
    assert merged.best_energy == pytest.approx(-2.0)
    assert merged.best_X_row == {"x": 1.0}

    bad_ages = BOStepMemory(
        observed_X_rows=[{"x": 0.0}, {"x": 1.0}],
        observed_y=[-1.0, -2.0],
        step_ages=[0],
    )
    with pytest.raises(ValueError, match="step_ages length mismatch"):
        merge_bo_step_memories([bad_ages])


def test_reciprocal_plane_spacings_2d_result_paths_and_fifo_cache():
    from metalsurfer._geom_pbc import reciprocal_plane_spacings
    from metalsurfer.result_paths import (
        FINAL_SATURATED_SLAB_XYZ,
        conformer_adsorbate_xyz_name,
        conformer_dir_name,
        conformer_poscar_relpath,
        conformer_xyz_name,
        step_placements_dirname,
    )

    basis_2d = np.array([[4.0, 0.0, 0.0], [2.0, 2.0 * np.sqrt(3.0), 0.0]])
    sp = reciprocal_plane_spacings(basis_2d)
    assert sp.shape == (2,)
    np.testing.assert_allclose(sp, 2.0 * np.sqrt(3.0))

    assert conformer_xyz_name(7) == "conformer_007.xyz"
    assert conformer_adsorbate_xyz_name(7) == "conformer_007_adsorbate.xyz"
    assert conformer_dir_name(7) == "conformer_007"
    assert conformer_poscar_relpath(7).as_posix() == "conformer_007/POSCAR"
    assert step_placements_dirname(12) == "step_012_placements"
    assert FINAL_SATURATED_SLAB_XYZ == "final_saturated_slab.xyz"


def test_messages_and_parallel_fallbacks(monkeypatch):
    import os

    from metalsurfer._messages import no_accessible_sites_message
    from metalsurfer.placement import _parallel as par

    msg_auto = no_accessible_sites_message(
        16, probe_radius=None, void_min_clearance=None, material_type="slab"
    )
    assert "No accessible sites for 16-atom structure" in msg_auto
    assert "probe_radius=auto" in msg_auto and "void_min_clearance=auto" in msg_auto

    msg_uni = no_accessible_sites_message(
        8,
        probe_radius=1.25,
        void_min_clearance=2.5,
        material_type="porous",
        unified=True,
    )
    assert "Unified site detection found no sites for 8-atom structure" in msg_uni
    assert "probe_radius=1.25" in msg_uni and "void_min_clearance=2.50" in msg_uni

    # _available_cpu_count falls back from process_cpu_count -> sched_getaffinity -> cpu_count.
    monkeypatch.setattr(os, "process_cpu_count", None, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)
    assert par._available_cpu_count() == 3

    def _raise_oserror(_pid):
        raise OSError("affinity unsupported")

    monkeypatch.setattr(os, "sched_getaffinity", _raise_oserror, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert par._available_cpu_count() == 6

    # parallel_map cancels cleanly when a worker raises in batched mode.
    def _boom(x: int) -> int:
        if x == 3:
            raise ValueError("worker boom")
        return x * 2

    with pytest.raises(ValueError, match="worker boom"):
        par.parallel_map(_boom, list(range(20)), n_jobs=2, min_tasks=2)


def test_geom_pbc_rank_drop_partial_wrap_relative_spacing_and_public_helpers():
    """Verify _geom_pbc fixes: rank-drop -> None, partial-PBC wrap, relative spacing, public helpers."""
    from metalsurfer._geom_pbc import (
        _cached_reduced_periodic_basis,
        apply_reduced_basis_mic,
        minimum_image_cartesian_delta,
        reciprocal_plane_spacings,
        resolve_reduced_periodic_basis,
        wrap_cartesian,
    )

    # 1. Zero or integer-dependent periodic row must return None (not downgrade 3D -> 2D).
    dep_cell = np.array(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [4.0, 4.0, 0.0]], dtype=float
    )
    zero_row_cell = np.array(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=float
    )
    pbc3 = np.array([True, True, True])
    assert _cached_reduced_periodic_basis(dep_cell, pbc3) is None
    assert _cached_reduced_periodic_basis(zero_row_cell, pbc3) is None
    assert resolve_reduced_periodic_basis(dep_cell, pbc3) is None

    # 2. wrap_cartesian handles partial PBC with zero/degenerate non-periodic cell vectors.
    pts = np.array([[5.5, -0.5, 7.25], [1.0, 2.0, -3.0]], dtype=float)
    wrapped_2d = wrap_cartesian(pts, zero_row_cell, [True, True, False])
    np.testing.assert_allclose(
        wrapped_2d, [[1.5, 3.5, 7.25], [1.0, 2.0, -3.0]], atol=1e-12
    )
    # 1D wire with two zero non-periodic axes.
    wire_cell = np.array(
        [[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float
    )
    wrapped_1d = wrap_cartesian(pts, wire_cell, [True, False, False])
    np.testing.assert_allclose(
        wrapped_1d, [[1.5, -0.5, 7.25], [1.0, 2.0, -3.0]], atol=1e-12
    )
    # Singular periodic subspace raises GeometryValidationError (a ValueError subclass).
    from metalsurfer.exceptions import GeometryValidationError

    with pytest.raises(GeometryValidationError, match="singular periodic"):
        wrap_cartesian(pts, np.zeros((3, 3)), [True, True, False])

    # 3. reciprocal_plane_spacings uses relative CELL_DET_EPS * max(diag_prod, 1.0)
    # and handles singular 3x3, non-finite 2D, and invalid shapes.
    nearly_collinear = np.array([[1e4, 0.0, 0.0], [1e4, 1e-6, 0.0]], dtype=float)
    sp = reciprocal_plane_spacings(nearly_collinear)
    assert np.all(np.isinf(sp))
    assert np.all(np.isinf(reciprocal_plane_spacings(np.zeros((3, 3)))))
    assert np.all(
        np.isinf(
            reciprocal_plane_spacings(np.array([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        )
    )
    assert np.all(np.isinf(reciprocal_plane_spacings(np.zeros((4, 3)))))

    # _slab_ortho_basis falls back cleanly for zero/collinear in-plane vectors.
    from metalsurfer._geom_pbc import _slab_ortho_basis

    b_zero = _slab_ortho_basis(np.zeros((3, 3)))
    assert b_zero.shape == (2, 3) and np.allclose(b_zero @ b_zero.T, np.eye(2))
    b_col = _slab_ortho_basis(
        np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [1.0, 0.0, 0.0]])
    )
    assert b_col.shape == (2, 3) and np.allclose(b_col @ b_col.T, np.eye(2))

    # 4. Public resolve_reduced_periodic_basis + apply_reduced_basis_mic match MIC.
    skew = np.array([[5.0, 0.0, 0.0], [2.5, 4.33, 0.0], [0.0, 0.0, 12.0]], dtype=float)
    assert resolve_reduced_periodic_basis(skew, [False, False, False]) is None
    basis = resolve_reduced_periodic_basis(skew, [True, True, False])
    assert basis is not None
    deltas = np.array([[4.8, 0.1, 3.0], [-4.7, 4.2, -1.5]], dtype=float)
    np.testing.assert_allclose(
        apply_reduced_basis_mic(deltas, basis),
        minimum_image_cartesian_delta(deltas, skew, [True, True, False]),
        atol=1e-12,
    )


def test_bounded_fifo_cache_evicts_oldest():
    """BoundedFifoCache enforces FIFO eviction, preserves existing keys, and clears."""
    from metalsurfer.placement._cache_key import BoundedFifoCache

    with pytest.raises(ValueError, match="max_entries must be >= 1"):
        BoundedFifoCache(0)

    cache: BoundedFifoCache[int] = BoundedFifoCache(2)
    assert len(cache) == 0
    assert cache.get("missing") is None
    assert cache.store("a", 1) == 1
    assert cache.store("b", 2) == 2
    assert len(cache) == 2
    # Accessing "a" must not refresh it (FIFO, not LRU), and re-storing keeps original.
    assert cache.get("a") == 1
    assert cache.store("a", 99) == 1
    assert cache.store("c", 3) == 3
    assert len(cache) == 2
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    cache.clear()
    assert len(cache) == 0
    assert cache.get("b") is None


def test_wrap_cartesian_tilted_slab_preserves_inplane_coords():
    """Partial-PBC wrap projects orthogonally so tilted c does not shift x/y."""
    from metalsurfer._geom_pbc import wrap_cartesian

    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.5, 0.0, 20.0]], dtype=float)
    pt = np.array([[0.1, 0.1, 15.0]], dtype=float)
    pbc = [True, True, False]
    np.testing.assert_allclose(wrap_cartesian(pt, cell, pbc), pt, atol=1e-12)
    np.testing.assert_allclose(
        wrap_cartesian(pt, cell, pbc, inv_cell=np.linalg.inv(cell)), pt, atol=1e-12
    )
    # Out-of-cell point shifts only by an integer in-plane vector, preserving z.
    out_pt = np.array([[10.1, -0.2, 15.0]], dtype=float)
    np.testing.assert_allclose(
        wrap_cartesian(out_pt, cell, pbc), [[0.1, 9.8, 15.0]], atol=1e-12
    )


def test_custom_exceptions_pickle_round_trip():
    import pickle

    from metalsurfer.exceptions import (
        DependencyMissingError,
        GeometryValidationError,
        OptimizationError,
    )

    dep = DependencyMissingError("torch", "MLIP relaxation", "pip install torch")
    dep_rt = pickle.loads(pickle.dumps(dep))
    assert type(dep_rt) is DependencyMissingError
    assert (dep_rt.dependency, dep_rt.feature, dep_rt.hint) == (
        "torch",
        "MLIP relaxation",
        "pip install torch",
    )
    assert str(dep_rt) == str(dep)

    geo = GeometryValidationError("empty slab")
    geo_rt = pickle.loads(pickle.dumps(geo))
    assert type(geo_rt) is GeometryValidationError
    assert geo_rt.reason == "empty slab"
    assert str(geo_rt) == str(geo)

    opt = OptimizationError("max steps exceeded")
    opt_rt = pickle.loads(pickle.dumps(opt))
    assert type(opt_rt) is OptimizationError
    assert opt_rt.reason == "max steps exceeded"
    assert str(opt_rt) == str(opt)


def test_result_paths_builders_and_messages():
    from pathlib import Path

    from metalsurfer import result_paths as rp
    from metalsurfer._messages import missing_required_column

    assert rp.results_dir_for("cu111") == Path("results_cu111")
    assert rp.results_dir_or_manual(None) == Path("results_manual")
    assert rp.results_dir_or_manual("pt100") == Path("results_pt100")
    root = Path("results_cu111")
    assert rp.molecule_all_xyz_dir(root, "water") == root / "xyz_structures/water_all"
    assert (
        rp.molecule_adsorbate_only_dir(root, "water")
        == root / "xyz_structures/water_adsorbate_only"
    )
    assert rp.molecule_all_vasp_dir(root, "water") == root / "vasp_inputs/water_all"
    assert (
        rp.saturation_xyz_dir(root, "co_water")
        == root / "xyz_structures/co_water_saturation"
    )
    assert (
        rp.saturation_vasp_dir(root, "co_water")
        == root / "vasp_inputs/co_water_saturation"
    )
    assert rp.conformer_xyz_name(7) == "conformer_007.xyz"
    assert rp.conformer_adsorbate_xyz_name(7) == "conformer_007_adsorbate.xyz"
    assert rp.conformer_dir_name(7) == "conformer_007"
    assert rp.conformer_poscar_relpath(7) == Path("conformer_007/POSCAR")
    assert rp.step_placements_dirname(3) == "step_003_placements"
    assert missing_required_column("energy_adsorption") == (
        "missing required column 'energy_adsorption'"
    )


def test_require_saturation_activity_and_omega_shift():
    from metalsurfer.workflow.shared import (
        require_saturation_activity,
        require_saturation_omega_shift,
    )

    assert require_saturation_activity("water", {"water": 0.25}) == pytest.approx(0.25)
    with pytest.raises(KeyError, match="missing saturation activity"):
        require_saturation_activity("co", {"water": 0.25})

    assert require_saturation_omega_shift("water", None) == pytest.approx(0.0)
    assert require_saturation_omega_shift("water", {"water": -0.3}) == pytest.approx(
        -0.3
    )
    with pytest.raises(KeyError, match="missing saturation omega shift"):
        require_saturation_omega_shift("co", {"water": -0.3})


def test_wrap_cartesian_1d_avoids_catastrophic_cancellation():
    """1-periodic wrap preserves precision for huge coordinates and oblique vectors."""
    from metalsurfer._geom_pbc import _wrap_unit_interval, wrap_cartesian

    # Axis-aligned 1D wire at huge periodic offset: exact power-of-2 lattice length
    # keeps fractional coordinate and perpendicular components exact.
    a_len = 4.0
    cell_x = np.array([[a_len, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    pt_big = np.array([[1e10 * a_len + 0.125, 1.75, -2.5]], dtype=float)
    got_big = wrap_cartesian(pt_big, cell_x, [True, False, False])
    np.testing.assert_allclose(got_big, [[0.125, 1.75, -2.5]], atol=1e-15)

    # Oblique 1D wire vector at huge periodic offset: wrapped fractional coord matches
    # _wrap_unit_interval(pt @ pinv_p) to machine precision (old pts + (w - f) @ a
    # suffered ~5e-7 cancellation error).
    a_vec = np.array([2.0, 1.5, 1.0], dtype=float)
    rows = a_vec.reshape(1, 3)
    cell_oblique = np.vstack([a_vec, np.zeros((2, 3))])
    pt_oblique = np.array(
        [[1e10 * a_vec[0] + 0.1, 1e10 * a_vec[1] + 0.2, 1e10 * a_vec[2] + 0.3]],
        dtype=float,
    )
    got_oblique = wrap_cartesian(pt_oblique, cell_oblique, [True, False, False])
    pinv_p = rows.T @ np.linalg.inv(rows @ rows.T)
    expected_f = float(_wrap_unit_interval(pt_oblique @ pinv_p)[0, 0])
    got_f = float((got_oblique @ pinv_p)[0, 0])
    assert got_f == pytest.approx(expected_f, abs=1e-14)
    assert 0.0 <= got_f < 1.0
    # Idempotence: wrapping an already-wrapped point is a no-op.
    np.testing.assert_allclose(
        wrap_cartesian(got_oblique, cell_oblique, [True, False, False]),
        got_oblique,
        atol=1e-15,
    )


def test_geom_pbc_degenerate_fallbacks_emit_warnings(caplog):
    """Degenerate or non-finite cells log warnings in _slab_ortho_basis and slab_normal."""
    import logging

    from metalsurfer._geom_pbc import _slab_ortho_basis, slab_normal

    with caplog.at_level(logging.WARNING, logger="metalsurfer._geom_pbc"):
        caplog.clear()
        basis = _slab_ortho_basis(np.zeros((3, 3)))
        assert basis.shape == (2, 3)
        assert any("_slab_ortho_basis" in r.getMessage() for r in caplog.records)

        caplog.clear()
        n_deg = slab_normal(
            np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        )
        np.testing.assert_allclose(n_deg, [0.0, 0.0, 1.0])
        assert any("slab_normal" in r.getMessage() for r in caplog.records)


def test_geom_pbc_fold_cluster_oriented_and_principal_axes():
    """Verify fold_to_reduced_basis, cluster_heights, oriented_slab_heights, and principal_axes."""
    from metalsurfer._geom_pbc import (
        _slab_dense_height_bounds,
        cluster_heights,
        fold_to_reduced_basis,
        inertia_principal_axes,
        oriented_slab_heights,
        principal_axes,
        resolve_reduced_periodic_basis,
    )

    # fold_to_reduced_basis
    cell = np.array([[4.0, 0.0, 0.0], [2.0, 3.5, 0.0], [0.0, 0.0, 15.0]])
    basis = resolve_reduced_periodic_basis(cell, [True, True, False])
    assert basis is not None
    empty = fold_to_reduced_basis(np.empty((0, 3)), basis)
    assert empty.shape == (0, 3)
    pts = np.array([[5.0, 4.0, 7.25], [-1.0, -0.5, -2.0]])
    folded = fold_to_reduced_basis(pts, basis)
    np.testing.assert_allclose(folded[:, 2], pts[:, 2], atol=1e-12)
    b_red, pinv_b, _, _ = basis
    frac_red = folded @ pinv_b
    assert np.all(frac_red >= -1e-12) and np.all(frac_red < 1.0 + 1e-12)

    # Height clustering and dense height bounds with custom layer_tol.
    assert cluster_heights(np.array([]), 0.5) == []
    h = np.array([4.0, 0.1, 2.0, 0.0, 4.1, 2.2])
    clusters = cluster_heights(h, gap_tol=0.5)
    assert [c.tolist() for c in clusters] == [[3, 1], [2, 5], [0, 4]]
    h_lo, h_hi = _slab_dense_height_bounds(
        np.array([0.0, 0.0, 1.2, 1.2, 2.5]), layer_tol=0.5
    )
    assert h_lo == pytest.approx(0.0) and h_hi == pytest.approx(1.2)
    # Larger layer_tol merges all layers so bounds span full range.
    h_lo2, h_hi2 = _slab_dense_height_bounds(
        np.array([0.0, 0.0, 1.2, 1.2, 2.5]), layer_tol=1.5
    )
    assert h_lo2 == pytest.approx(0.0) and h_hi2 == pytest.approx(2.5)

    # oriented_slab_heights
    empty_h, empty_sign = oriented_slab_heights(np.empty((0, 3)), cell)
    assert empty_h.shape == (0,) and empty_sign == 1.0
    pos = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 3.0]])
    oh, sign = oriented_slab_heights(pos, cell)
    assert sign == 1.0
    np.testing.assert_allclose(oh, [1.0, 3.0])
    oh_neg, sign_neg = oriented_slab_heights(pos, cell, face_sign=-1.0)
    assert sign_neg == -1.0
    np.testing.assert_allclose(oh_neg, [-1.0, -3.0])

    # principal_axes & inertia_principal_axes
    ev_empty, vec_empty = principal_axes(np.empty((0, 3)))
    np.testing.assert_allclose(ev_empty, 0.0)
    np.testing.assert_allclose(vec_empty, np.eye(3))
    cloud = np.array(
        [
            [3.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    s_evals, s_vecs = principal_axes(cloud)
    np.testing.assert_allclose(s_evals, [2.0, 8.0, 18.0], atol=1e-12)
    assert np.linalg.det(s_vecs) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(s_vecs.T @ s_vecs, np.eye(3), atol=1e-12)
    # Canonical signs on cols 0 and 1 (z -> y -> x > 0)
    assert s_vecs[2, 0] > 0.0 and s_vecs[1, 1] > 0.0

    i_evals, i_vecs = inertia_principal_axes(cloud)
    np.testing.assert_allclose(i_evals, [10.0, 20.0, 26.0], atol=1e-12)
    assert np.linalg.det(i_vecs) == pytest.approx(1.0, abs=1e-12)
    inertia = float(np.sum(cloud * cloud)) * np.eye(3) - cloud.T @ cloud
    np.testing.assert_allclose(inertia @ i_vecs, i_vecs * i_evals[None, :], atol=1e-12)
