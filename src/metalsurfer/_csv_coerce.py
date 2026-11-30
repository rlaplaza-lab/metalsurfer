"""Shared CSV cell coercion helpers for result rows."""

import json
from typing import Any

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


def int_or_none(value: Any) -> int | None:
    """Coerce a CSV cell to int, returning None when missing.

    Parameters
    ----------
    value
        Cell value to coerce.
    """
    if is_missing(value):
        return None
    return int(value)


def float_or_none(value: Any) -> float | None:
    """Coerce a CSV cell to float, returning None when missing.

    Parameters
    ----------
    value
        Cell value to coerce.
    """
    if is_missing(value):
        return None
    return float(value)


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
    """Return a float pair when *value* parses, else ``None``."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    text = str(value).strip().strip("[]()")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def parse_float_pair(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    """Parse a CSV cell as a pair of floats.

    Parameters
    ----------
    value
        Cell value to parse.
    default
        Fallback when *value* is missing or malformed.
    """
    if is_missing(value):
        return default
    parsed = _try_parse_float_pair(value)
    return default if parsed is None else parsed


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
    return tuple((float(p[0]), float(p[1]), float(p[2])) for p in value)
