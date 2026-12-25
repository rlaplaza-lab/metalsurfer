"""Shared CSV cell coercion helpers for result rows."""

import json
from math import isfinite, isnan
from typing import Any

import numpy as np

from ._messages import missing_required_column
from ._utils import _SCALAR_NUMBER_TYPES

# Canonical pandas NA strings (case-preserved for pandas ``na_values=...``).
PANDAS_NA_VALUES: tuple[str, ...] = (
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
)
# Case-insensitive missing tokens after strip; empty string is always missing.
_MISSING_TOKENS: frozenset[str] = frozenset(t.lower() for t in PANDAS_NA_VALUES)
_BOOL_TRUE_TOKENS = frozenset({"true", "1", "1.0", "yes", "y", "t"})
_BOOL_FALSE_TOKENS = frozenset({"false", "0", "0.0", "no", "n", "f"})


def _normalized_cell_text(value: Any) -> str:
    return str(value).strip().lower()


def is_missing(value: Any) -> bool:
    """Check whether a CSV cell value represents a missing entry.

    Parameters
    ----------
    value
        Cell value to inspect.
    """
    if value is None:
        return True
    if isinstance(value, (bool, np.bool_, int, np.integer, list, tuple, np.ndarray)):
        return False
    if isinstance(value, (float, np.floating)):
        return bool(isnan(value))
    return _normalized_cell_text(value) in _MISSING_TOKENS


def _parse_int_nonmissing(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"integer value must not be bool, got {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not isfinite(fval) or not fval.is_integer():
            raise ValueError(f"expected exact integer, got {value!r}")
        return int(fval)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            try:
                fval = float(text)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid integer literal: {value!r}") from exc
            if not isfinite(fval) or not fval.is_integer():
                raise ValueError(f"expected exact integer, got {value!r}") from None
            return int(fval)
    raise ValueError(f"invalid integer value: {value!r}")


def parse_int_strict(value: Any) -> int:
    """Coerce a required CSV/dict cell to an exact integer, rejecting bool/fractions.

    Accepts exact ``int``, integral finite ``float`` (e.g. ``2.0`` emitted by
    pandas for nullable integer columns), and integer/integral-float strings.
    """
    if is_missing(value):
        raise ValueError(f"missing integer value: {value!r}")
    return _parse_int_nonmissing(value)


def _parse_float_nonmissing(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"float value must not be bool, got {value!r}")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError(f"invalid float value: {value!r}")
    if not isinstance(value, (str, *_SCALAR_NUMBER_TYPES)):
        raise ValueError(f"invalid float value: {value!r}")
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid float value: {value!r}") from exc
    if not isfinite(fval):
        raise ValueError(f"float value must be finite, got {value!r}")
    return fval


def parse_float_strict(value: Any) -> float:
    """Coerce a required CSV/dict cell to a finite float, rejecting bool."""
    if is_missing(value):
        raise ValueError(f"missing float value: {value!r}")
    return _parse_float_nonmissing(value)


def int_or_none(value: Any) -> int | None:
    """Coerce a CSV cell to int, returning None when missing.

    Parameters
    ----------
    value
        Cell value to coerce.
    """
    if is_missing(value):
        return None
    return _parse_int_nonmissing(value)


def float_or_none(value: Any) -> float | None:
    """Coerce a CSV cell to float, returning None when missing.

    Parameters
    ----------
    value
        Cell value to coerce.
    """
    if is_missing(value):
        return None
    return _parse_float_nonmissing(value)


def require_key(row: Any, key: str) -> Any:
    """Return a required CSV cell by key presence only (empty strings allowed).

    Parameters
    ----------
    row
        Mapping-like CSV/dict row.
    key
        Column name that must be present.
    """
    if key not in row:
        raise ValueError(missing_required_column(key))
    return row[key]


def require_row_value(row: Any, key: str) -> Any:
    """Return a required, non-missing CSV cell from *row*."""
    value = require_key(row, key)
    if is_missing(value):
        raise ValueError(missing_required_column(key))
    return value


def parse_bool_strict(value: Any) -> bool:
    """Parse a required CSV boolean cell; raise on missing or unrecognised tokens."""
    if is_missing(value):
        raise ValueError(f"missing boolean value: {value!r}")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            fval = float(value)
        except OverflowError as exc:
            raise ValueError(f"unrecognised boolean value: {value!r}") from exc
        if not isfinite(fval) or fval not in (0.0, 1.0):
            raise ValueError(f"unrecognised boolean value: {value!r}")
        return bool(int(fval))
    if not isinstance(value, str):
        raise ValueError(f"unrecognised boolean value: {value!r}")
    text = value.strip().lower()
    if text in _BOOL_TRUE_TOKENS:
        return True
    if text in _BOOL_FALSE_TOKENS:
        return False
    raise ValueError(f"unrecognised boolean value: {value!r}")


def parse_fragment_positions(
    value: Any,
) -> tuple[tuple[float, float, float], ...] | None:
    """Parse a CSV cell as a sequence of 3-D Cartesian positions.

    Parameters
    ----------
    value
        Cell value to parse (sequence or JSON string).
    """
    if is_missing(value):
        return None
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise TypeError(
            f"fragment_positions must be a sequence or JSON list, got {type(value)!r}"
        )
    parsed: list[tuple[float, float, float]] = []
    for index, point in enumerate(value):
        if not isinstance(point, (list, tuple, np.ndarray)) or len(point) != 3:
            raise ValueError(
                f"fragment_positions[{index}] must be a 3-element coordinate sequence, "
                f"got {point!r}"
            )
        parsed.append(
            (
                parse_float_strict(point[0]),
                parse_float_strict(point[1]),
                parse_float_strict(point[2]),
            )
        )
    return tuple(parsed)
