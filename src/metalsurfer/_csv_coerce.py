"""Shared CSV cell coercion helpers for result rows."""

import json
from math import isfinite
from typing import Any

import numpy as np

from ._messages import missing_required_column

# Case-insensitive missing tokens after strip; empty string is always missing.
_MISSING_TOKENS = frozenset({"", "nan", "none", "null", "n/a"})
_BOOL_TRUE_TOKENS = frozenset({"true", "1", "yes", "y", "t"})
_BOOL_FALSE_TOKENS = frozenset({"false", "0", "no", "n", "f"})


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
    return _normalized_cell_text(value) in _MISSING_TOKENS


def parse_int_strict(value: Any) -> int:
    """Coerce a required CSV/dict cell to an exact integer, rejecting bool/fractions.

    Accepts exact ``int``, integral finite ``float`` (e.g. ``2.0`` emitted by
    pandas for nullable integer columns), and integer/integral-float strings.
    """
    if is_missing(value):
        raise ValueError(f"missing integer value: {value!r}")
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
            except ValueError as exc:
                raise ValueError(f"invalid integer literal: {value!r}") from exc
            if not isfinite(fval) or not fval.is_integer():
                raise ValueError(f"expected exact integer, got {value!r}") from None
            return int(fval)
    raise ValueError(f"invalid integer value: {value!r}")


def parse_float_strict(value: Any) -> float:
    """Coerce a required CSV/dict cell to a finite float, rejecting bool."""
    if is_missing(value):
        raise ValueError(f"missing float value: {value!r}")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"float value must not be bool, got {value!r}")
    if not isinstance(value, (int, float, str, np.integer, np.floating)):
        raise ValueError(f"invalid float value: {value!r}")
    fval = float(value)
    if not isfinite(fval):
        raise ValueError(f"float value must be finite, got {value!r}")
    return fval


def int_or_none(value: Any) -> int | None:
    """Coerce a CSV cell to int, returning None when missing.

    Parameters
    ----------
    value
        Cell value to coerce.
    """
    if is_missing(value):
        return None
    return parse_int_strict(value)


def float_or_none(value: Any) -> float | None:
    """Coerce a CSV cell to float, returning None when missing.

    Parameters
    ----------
    value
        Cell value to coerce.
    """
    if is_missing(value):
        return None
    return parse_float_strict(value)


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


def parse_bool(value: Any, default: bool = False) -> bool:
    """Parse a CSV cell as a boolean.

    Parameters
    ----------
    value
        Cell value to parse.
    default
        Fallback when *value* is missing or unrecognised.
    """
    if is_missing(value):
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = _normalized_cell_text(value)
    if text in _BOOL_TRUE_TOKENS:
        return True
    if text in _BOOL_FALSE_TOKENS:
        return False
    return default


def parse_bool_strict(value: Any) -> bool:
    """Parse a required CSV boolean cell; raise on missing or unrecognised tokens."""
    if is_missing(value):
        raise ValueError(f"missing boolean value: {value!r}")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value not in (0, 1, 0.0, 1.0):
            raise ValueError(f"unrecognised boolean value: {value!r}")
        return bool(value)
    text = _normalized_cell_text(value)
    if text in _BOOL_TRUE_TOKENS:
        return True
    if text in _BOOL_FALSE_TOKENS:
        return False
    raise ValueError(f"unrecognised boolean value: {value!r}")


def _try_parse_float_pair(value: Any) -> tuple[float, float] | None:
    """Return a finite float pair when *value* parses, else ``None``."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            return None
        try:
            return parse_float_strict(value[0]), parse_float_strict(value[1])
        except ValueError:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if (text.startswith("(") and text.endswith(")")) or (
        text.startswith("[") and text.endswith("]")
    ):
        text = text[1:-1].strip()
    raw_parts = text.split(",")
    if len(raw_parts) != 2:
        return None
    p0, p1 = raw_parts[0].strip(), raw_parts[1].strip()
    if not p0 or not p1:
        return None
    try:
        return parse_float_strict(p0), parse_float_strict(p1)
    except ValueError:
        return None


def parse_float_pair_strict(value: Any) -> tuple[float, float]:
    """Parse a required CSV float pair; raise on missing or malformed cells."""
    if is_missing(value):
        raise ValueError(f"missing float pair: {value!r}")
    parsed = _try_parse_float_pair(value)
    if parsed is None:
        raise ValueError(f"malformed float pair: {value!r}")
    return parsed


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
    if not isinstance(value, (list, tuple)):
        raise TypeError(
            f"fragment_positions must be a sequence or JSON list, got {type(value)!r}"
        )
    parsed: list[tuple[float, float, float]] = []
    for index, point in enumerate(value):
        if not isinstance(point, (list, tuple)) or len(point) != 3:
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
