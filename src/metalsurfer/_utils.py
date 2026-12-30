"""Internal utilities shared across metalsurfer sub-packages."""

from collections.abc import Callable, Sequence
from math import isfinite
from numbers import Integral, Real
from typing import Any

import numpy as np

from ._numeric_defaults import CELL_DET_EPS


def require_unique_molecule_names(names: Sequence[str]) -> None:
    """Raise ``ValueError`` if *names* contains a duplicate after stripping."""
    seen: dict[str, int] = {}
    for index, name in enumerate(names):
        key = name.strip()
        if key in seen:
            raise ValueError(
                f"molecules contains duplicate name {key!r} "
                f"(first at index {seen[key]}, again at index {index})"
            )
        seen[key] = index


def require_real(name: str, value: Any) -> float:
    """Raise ``ValueError`` for non-numeric or bool values and return ``float``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def require_finite_float(value: Any, field_name: str) -> float:
    """Validate that *value* is a finite non-boolean real number."""
    fval = require_real(field_name, value)
    if not isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return fval


def is_exact_int(value: Any) -> bool:
    """Return whether *value* is a non-boolean integer (including numpy integers)."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral)


def check_bool(name: str, value: Any) -> None:
    """Validate that *value* is a boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")


def check_positive_int(name: str, value: Any) -> int:
    """Validate that *value* is a non-boolean positive integer and return ``int``."""
    if not is_exact_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def check_positive(name: str, value: Any) -> float:
    """Validate that *value* is a finite strictly positive real number."""
    fval = require_real(name, value)
    if not isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return fval


def check_non_negative(name: str, value: Any) -> float:
    """Validate that *value* is a finite non-negative real number."""
    fval = require_real(name, value)
    if not isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return fval


def check_non_negative_int(name: str, value: Any) -> int:
    """Validate that *value* is a non-boolean non-negative integer and return ``int``."""
    if not is_exact_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def check_in_range(
    name: str,
    value: Any,
    low: float,
    high: float,
    *,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> float:
    """Require *value* to be a finite real in ``[low, high]`` (bounds configurable)."""
    fval = require_real(name, value)
    low_ok = fval >= low if low_inclusive else fval > low
    high_ok = fval <= high if high_inclusive else fval < high
    if not isfinite(fval) or not low_ok or not high_ok:
        left = "[" if low_inclusive else "("
        right = "]" if high_inclusive else ")"
        raise ValueError(f"{name} must be in {left}{low}, {high}{right}, got {value!r}")
    return fval


def deduplicate_sorted_by_energy_window[T](
    items: Sequence[T],
    *,
    energy_fn: Callable[[T], float],
    energy_threshold: float,
    is_duplicate_fn: Callable[[T, T], bool],
) -> tuple[list[T], list[T]]:
    """Deduplicate energy-sorted *items* within a rolling energy window."""
    unique: list[T] = []
    unique_energies: list[float] = []
    duplicates: list[T] = []
    for item in items:
        energy = float(energy_fn(item))
        is_dup = False
        for idx in range(len(unique_energies) - 1, -1, -1):
            if energy - unique_energies[idx] >= energy_threshold:
                break
            if is_duplicate_fn(item, unique[idx]):
                is_dup = True
                break
        if not is_dup:
            unique.append(item)
            unique_energies.append(energy)
        else:
            duplicates.append(item)
    return unique, duplicates


def cell_has_volume(
    cell, *, eps: float = CELL_DET_EPS, positive_only: bool = False
) -> bool:
    """Return True when *cell* spans a non-degenerate volume.

    Uses ``abs(det)`` by default. A left-handed cell (negative determinant,
    e.g. from a loaded POSCAR with a flipped axis) is perfectly valid and
    periodic; testing ``det > 0`` silently classifies it as degenerate, which
    drops PBC from distance checks and site enumeration. Pass
    ``positive_only=True`` when a right-handed cell is specifically required
    (e.g. VASP POSCAR export). Keep every "is this cell usable?" test routed
    through here so the convention and the tolerance stay in one place.

    Parameters
    ----------
    cell
        3x3 cell matrix.
    eps
        Determinant tolerance.
    positive_only
        When True, require ``det > eps`` (right-handed positive volume).
    """
    arr = np.asarray(cell, dtype=float)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return False
    det = float(np.linalg.det(arr))
    if not isfinite(det):
        return False
    return bool(det > eps if positive_only else abs(det) > eps)


def union_find_cluster(
    n: int,
    merge_pairs: list[tuple[int, int]],
) -> list[list[int]]:
    """Cluster ``n`` elements by union-find with path compression and union-by-rank.

    Parameters
    ----------
    n
        Number of elements, indexed ``0 .. n-1``.
    merge_pairs
        Pairs of indices to merge into the same cluster.
    """
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    for a, b in merge_pairs:
        union(a, b)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())
