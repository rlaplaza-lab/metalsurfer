"""Shared wall-contact / same-height identity for policy and fill.

Wall ``z_fraction`` collapse and same-COM dedupe must agree between
:mod:`placement.policy` (grid sampling) and :mod:`workflow.placement_fill`
(retry bans). Keep both behind this module.
"""

from __future__ import annotations

from ..models import PlacementDescriptor, PlacementSpec
from ._constants import (
    _GRID_AXIS_KEY_DECIMALS,
    _WALL_Z_FRACTIONS,
    _Z_FRACTION_NOMINAL,
    _Z_FRACTIONS,
)
from .pose.height import _height_interval_family_key

__all__ = [
    "_check_collapsed_duplicate",
    "_height_interval_family_key",
    "_kept_z_fractions",
    "_round_grid_float",
    "_same_height_key",
]

_WALL_CONTACT_Z_KEY: float = round(float(_Z_FRACTION_NOMINAL), _GRID_AXIS_KEY_DECIMALS)


def _round_grid_float(value: float) -> float:
    return round(float(value), _GRID_AXIS_KEY_DECIMALS)


def _kept_z_fractions(
    site_type: str | None, *, is_void: bool = False
) -> tuple[float, ...]:
    """Distinct center-of-mass samples for one site.

    Void and pore sites keep the full height axis. Wall sites keep the contact
    shell and the shells above it.
    """
    if is_void or site_type == "pore":
        return _Z_FRACTIONS
    return _WALL_Z_FRACTIONS


def _same_height_key(
    spec: PlacementSpec,
    *,
    is_void: bool | None = None,
) -> tuple:
    """Identity of specs that place at the same COM.

    On wall and dissociative sites every fraction on the contact shell shares
    that height. Fractions above the contact sample, and every void fraction,
    stay distinct.
    """
    family = _height_interval_family_key(spec)
    zf = _round_grid_float(spec.z_fraction)
    void = bool(is_void) or spec.site_type == "pore"
    if void and spec.orientation_type != "dissociative":
        return (*family, zf)
    if zf <= _WALL_CONTACT_Z_KEY:
        return (*family, "contact")
    return (*family, zf)


def _check_collapsed_duplicate(
    spec: PlacementSpec | None,
    descriptor: PlacementDescriptor,
    *,
    degenerate_families: frozenset[tuple],
    seen_degenerate: set[tuple],
    seen_dissoc_heights: set[tuple[int, int, float]],
) -> str | None:
    """Return ``"degenerate"`` or ``"dissociative"`` if collapsed duplicate, else ``None``."""
    if spec is not None and degenerate_families:
        fam = _height_interval_family_key(spec)
        if fam in degenerate_families:
            if fam in seen_degenerate:
                return "degenerate"
            seen_degenerate.add(fam)
    if descriptor.orientation_type == "dissociative":
        dissoc_key = (
            int(descriptor.conformer_index),
            int(descriptor.site_index),
            _round_grid_float(descriptor.z_offset),
        )
        if dissoc_key in seen_dissoc_heights:
            return "dissociative"
        seen_dissoc_heights.add(dissoc_key)
    return None
