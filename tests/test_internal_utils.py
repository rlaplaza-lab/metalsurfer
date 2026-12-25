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
    assert is_missing("<NA>") is True
    assert is_missing("#N/A") is True
    assert is_missing("NULL") is True
    assert is_missing("N/A") is True
    assert is_missing("None") is True
    assert is_missing(0) is False
    assert is_missing("") is True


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
    from metalsurfer._utils import cell_has_volume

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
    from metalsurfer.placement._cache_key import BoundedFifoCache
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

    cache: BoundedFifoCache[int] = BoundedFifoCache(2)
    cache.store("a", 1)
    cache.store("b", 2)
    cache.store("c", 3)
    assert cache.get("a") is None
    assert cache.get("b") == 2 and cache.get("c") == 3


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
