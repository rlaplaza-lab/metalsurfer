"""Tabulated covalent and van der Waals cutoffs.

Covalent radii answer covalent contact (bonds, adsorbate fusion, the
chemisorption crash floor, contact counting). Van der Waals radii answer
optional steric overlap. A pair is inside a cutoff when
``d <= scale * (r_i + r_j)`` and clear when ``d`` is strictly greater.

Holes in a table are filled by linear interpolation in atomic number within
the same period. The other table is never used as a substitute.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from typing import Literal

import numpy as np
from ase.data import atomic_numbers, chemical_symbols
from ase.data import covalent_radii as ase_covalent_radii
from ase.data import vdw_radii as ase_vdw_radii

from .._logging import warn_once
from .._utils import check_non_negative, check_positive

logger = logging.getLogger(__name__)

RadiusKind = Literal["covalent", "vdw"]

# Inclusive upper Z of periods 1–7.
_PERIOD_HI: tuple[int, ...] = (2, 10, 18, 36, 54, 86, 118)

__all__ = [
    "max_pair_gate",
    "mixed_covalent_thresholds",
    "mixed_covalent_vdw_thresholds",
    "pair_thresholds",
    "radius_for_symbol",
    "substrate_floor_thresholds",
    "radii_or_cached",
    "tabulated_radii",
    "within_cutoff",
]


def _labeled_table(kind: RadiusKind) -> tuple[str, np.ndarray]:
    if kind == "covalent":
        return "covalent", ase_covalent_radii
    if kind == "vdw":
        return "van der Waals", ase_vdw_radii
    raise ValueError(f"radius kind must be 'covalent' or 'vdw', got {kind!r}")


def _period_span(z: int) -> tuple[int, int]:
    lo = 1
    for hi in _PERIOD_HI:
        if z <= hi:
            return lo, hi
        lo = hi + 1
    raise ValueError(f"atomic number {z} is outside periods 1–7")


def _tabulated(table: np.ndarray, z: int) -> float | None:
    if z <= 0 or z >= len(table):
        return None
    radius = float(table[z])
    if np.isfinite(radius) and radius > 0.0:
        return radius
    return None


def _symbol(z: int) -> str:
    if 0 <= z < len(chemical_symbols):
        return str(chemical_symbols[z])
    return f"Z{z}"


@functools.cache
def radius_for_symbol(symbol: str, kind: RadiusKind) -> float:
    """Return a positive radius (Å), interpolating a same-period hole."""
    label, table = _labeled_table(kind)
    z = atomic_numbers.get(symbol)
    if z is None or int(z) <= 0:
        raise ValueError(f"no positive {label} radius for symbol(s): {symbol}")
    z_int = int(z)
    direct = _tabulated(table, z_int)
    if direct is not None:
        return direct

    lo_z, hi_z = _period_span(z_int)
    left: tuple[int, float] | None = None
    for zz in range(z_int - 1, lo_z - 1, -1):
        radius = _tabulated(table, zz)
        if radius is not None:
            left = (zz, radius)
            break
    right: tuple[int, float] | None = None
    for zz in range(z_int + 1, hi_z + 1):
        radius = _tabulated(table, zz)
        if radius is not None:
            right = (zz, radius)
            break

    if left is not None and right is not None:
        z_lo, r_lo = left
        z_hi, r_hi = right
        value = r_lo + (r_hi - r_lo) * (z_int - z_lo) / (z_hi - z_lo)
        warn_once(
            logger,
            f"radius-fill:{kind}:{symbol}:interp",
            "%s radius for %s is %.3f Å, interpolated between %s (%.3f Å) and "
            "%s (%.3f Å)",
            label,
            symbol,
            value,
            _symbol(z_lo),
            r_lo,
            _symbol(z_hi),
            r_hi,
        )
        return float(value)
    anchor = left if left is not None else right
    if anchor is not None:
        anchor_z, anchor_r = anchor
        warn_once(
            logger,
            f"radius-fill:{kind}:{symbol}:anchor",
            "%s radius for %s is %.3f Å, copied from %s (%.3f Å) "
            "(one-sided fill; no second in-period anchor)",
            label,
            symbol,
            anchor_r,
            _symbol(anchor_z),
            anchor_r,
        )
        return float(anchor_r)
    raise ValueError(
        f"no in-period {label} radius to interpolate for {symbol} (Z={z_int})"
    )


def tabulated_radii(symbols: Sequence[str], *, kind: RadiusKind) -> np.ndarray:
    """Per-symbol radii (Å). Unknown symbols raise; table holes are filled."""
    label, _table = _labeled_table(kind)
    seq = list(symbols)
    out = np.empty(len(seq), dtype=float)
    missing: list[str] = []
    for i, sym in enumerate(seq):
        z = atomic_numbers.get(str(sym))
        if z is None or int(z) <= 0:
            missing.append(str(sym))
            continue
        out[i] = radius_for_symbol(str(sym), kind)
    if missing:
        uniq = ", ".join(sorted(set(missing)))
        raise ValueError(f"no positive {label} radius for symbol(s): {uniq}")
    return out


def valid_radii_array(arr: np.ndarray | None, n: int) -> np.ndarray | None:
    """Return 1-D positive finite float array of length *n*, or ``None``."""
    if arr is None or n <= 0:
        return None
    out = np.asarray(arr, dtype=float).reshape(-1)
    if out.shape[0] == n and bool(np.all(np.isfinite(out))) and bool(np.all(out > 0.0)):
        return out
    return None


def radii_or_cached(
    symbols: Sequence[str],
    cached: np.ndarray | None,
    *,
    kind: RadiusKind,
) -> np.ndarray:
    """Return *cached* when it has length ``len(symbols)`` with finite positive entries.

    Only shape, finiteness, and positivity are validated here; callers are
    responsible for invalidating *cached* whenever *symbols* change.
    """
    valid = valid_radii_array(cached, len(symbols))
    return valid if valid is not None else tabulated_radii(symbols, kind=kind)


def pair_thresholds(
    radii_a: np.ndarray,
    radii_b: np.ndarray,
    scale: float,
) -> np.ndarray:
    """``scale * (r_a[:, None] + r_b[None, :])``."""
    factor = check_positive("scale", scale)
    ra = np.asarray(radii_a, dtype=float).reshape(-1)
    rb = np.asarray(radii_b, dtype=float).reshape(-1)
    return factor * (ra[:, None] + rb[None, :])


def within_cutoff(dists: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Return true where ``d <= threshold`` (inside, including equality)."""
    return np.asarray(dists, dtype=float) <= np.asarray(thresholds, dtype=float)


def substrate_floor_thresholds(
    moving_radii: np.ndarray,
    fixed_radii: np.ndarray,
    *,
    scale: float,
    absolute_floor: float,
) -> np.ndarray:
    """``max(absolute_floor, scale * (r_i + r_j))`` for mol–substrate pairs."""
    floor = check_non_negative("absolute_floor", absolute_floor)
    return np.maximum(floor, pair_thresholds(moving_radii, fixed_radii, scale))


def mixed_covalent_thresholds(
    moving_radii: np.ndarray,
    fixed_radii: np.ndarray,
    *,
    n_substrate: int,
    substrate_scale: float,
    adsorbate_scale: float,
    absolute_floor: float,
) -> np.ndarray:
    """Apply *absolute_floor* to all columns with substrate/adsorbate covalent scales."""
    fixed = np.asarray(fixed_radii, dtype=float).reshape(-1)
    n_fixed = int(fixed.shape[0])
    n_sub = int(n_substrate)
    if n_sub < 0 or n_sub > n_fixed:
        raise ValueError(f"n_substrate ({n_sub}) must be in [0, {n_fixed}] (n_fixed)")
    thresholds = substrate_floor_thresholds(
        moving_radii,
        fixed,
        scale=adsorbate_scale,
        absolute_floor=absolute_floor,
    )
    if n_sub:
        thresholds[:, :n_sub] = substrate_floor_thresholds(
            moving_radii,
            fixed[:n_sub],
            scale=substrate_scale,
            absolute_floor=absolute_floor,
        )
    return thresholds


def mixed_covalent_vdw_thresholds(
    moving_cov_radii: np.ndarray,
    fixed_cov_radii: np.ndarray,
    *,
    n_substrate: int,
    substrate_scale: float,
    adsorbate_scale: float,
    absolute_floor: float,
    enforce_vdw: bool = False,
    moving_vdw_radii: np.ndarray | None = None,
    fixed_vdw_radii: np.ndarray | None = None,
    vdw_scale: float = 1.0,
) -> np.ndarray:
    """Mixed covalent cutoffs with optional van der Waals floor across all fixed columns."""
    n_sub = int(n_substrate)
    n_fixed = int(np.asarray(fixed_cov_radii, dtype=float).reshape(-1).shape[0])
    thresholds = mixed_covalent_thresholds(
        moving_cov_radii,
        fixed_cov_radii,
        n_substrate=n_sub,
        substrate_scale=substrate_scale,
        adsorbate_scale=adsorbate_scale,
        absolute_floor=absolute_floor,
    )
    if enforce_vdw and n_fixed > 0:
        if moving_vdw_radii is None or fixed_vdw_radii is None:
            raise ValueError(
                "moving_vdw_radii and fixed_vdw_radii are required "
                "when van der Waals checks are enabled"
            )
        mov_vdw = np.asarray(moving_vdw_radii, dtype=float).reshape(-1)
        fix_vdw = np.asarray(fixed_vdw_radii, dtype=float).reshape(-1)
        n_mov = int(np.asarray(moving_cov_radii, dtype=float).reshape(-1).shape[0])
        if mov_vdw.shape[0] != n_mov:
            raise ValueError(
                f"moving_vdw_radii length ({mov_vdw.shape[0]}) must match "
                f"moving_cov_radii ({n_mov})"
            )
        if fix_vdw.shape[0] != n_fixed:
            raise ValueError(
                f"fixed_vdw_radii length ({fix_vdw.shape[0]}) must match "
                f"fixed_cov_radii ({n_fixed})"
            )
        vdw_thresh = pair_thresholds(mov_vdw, fix_vdw, vdw_scale)
        thresholds = np.maximum(thresholds, vdw_thresh)
    return thresholds


def _resolve_gate_radii(
    symbols: Sequence[str] | None,
    cached: np.ndarray | None,
    *,
    kind: RadiusKind,
    label: str,
) -> np.ndarray:
    """Resolve *kind* radii from *symbols* or validate precomputed *cached*."""
    if symbols is not None:
        return radii_or_cached(symbols, cached, kind=kind)
    if cached is None:
        raise ValueError(
            f"{label} symbols and precomputed {kind} radii cannot both be None"
        )
    arr = np.asarray(cached, dtype=float).reshape(-1)
    if arr.size == 0:
        return arr
    valid = valid_radii_array(arr, arr.shape[0])
    if valid is None:
        raise ValueError(
            f"{label} precomputed {kind} radii must be positive and finite"
        )
    return valid


def max_pair_gate(
    moving_symbols: Sequence[str] | None,
    fixed_symbols: Sequence[str] | None,
    *,
    min_distance: float,
    min_contact_ratio: float,
    connectivity_multiplier: float,
    n_substrate: int | None = None,
    include_vdw: bool = False,
    vdw_overlap_scale: float = 1.0,
    contact_covalent_scale: float | None = None,
    moving_cov_radii: np.ndarray | None = None,
    fixed_cov_radii: np.ndarray | None = None,
    moving_vdw_radii: np.ndarray | None = None,
    fixed_vdw_radii: np.ndarray | None = None,
) -> float:
    """Upper bound (Å) on any pair clearance gate between *moving* and *fixed*."""
    gate = check_non_negative("min_distance", min_distance)
    contact_ratio = check_positive("min_contact_ratio", min_contact_ratio)
    conn_mult = check_positive("connectivity_multiplier", connectivity_multiplier)
    contact_scale = (
        None
        if contact_covalent_scale is None
        else check_positive("contact_covalent_scale", contact_covalent_scale)
    )
    vdw_scale = check_positive("vdw_overlap_scale", vdw_overlap_scale)
    if (moving_symbols is None and moving_cov_radii is None) or (
        fixed_symbols is None and fixed_cov_radii is None
    ):
        raise ValueError(
            "moving_symbols/fixed_symbols and corresponding precomputed covalent "
            "radii cannot both be None"
        )
    if (moving_symbols is not None and not moving_symbols) or (
        fixed_symbols is not None and not fixed_symbols
    ):
        return float(gate)
    mov_cov = _resolve_gate_radii(
        moving_symbols, moving_cov_radii, kind="covalent", label="moving"
    )
    fix_cov = _resolve_gate_radii(
        fixed_symbols, fixed_cov_radii, kind="covalent", label="fixed"
    )
    if len(mov_cov) == 0 or len(fix_cov) == 0:
        return float(gate)
    max_mov_cov = float(np.max(mov_cov))
    n_fixed = len(fix_cov)
    n_sub = n_fixed if n_substrate is None else int(n_substrate)
    if n_sub < 0 or n_sub > n_fixed:
        raise ValueError(f"n_substrate ({n_sub}) must be in [0, {n_fixed}]")
    if n_sub > 0:
        max_sub_cov = float(np.max(fix_cov[:n_sub]))
        sub_scale = contact_ratio
        if contact_scale is not None:
            sub_scale = max(sub_scale, contact_scale)
        gate = max(gate, sub_scale * (max_mov_cov + max_sub_cov))
    if n_sub < n_fixed:
        max_ads_cov = float(np.max(fix_cov[n_sub:]))
        gate = max(gate, conn_mult * (max_mov_cov + max_ads_cov))
    if include_vdw:
        mov_vdw = _resolve_gate_radii(
            moving_symbols, moving_vdw_radii, kind="vdw", label="moving"
        )
        fix_vdw = _resolve_gate_radii(
            fixed_symbols, fixed_vdw_radii, kind="vdw", label="fixed"
        )
        if len(mov_vdw) != len(mov_cov) or len(fix_vdw) != n_fixed:
            raise ValueError(
                "precomputed vdw radii lengths must match covalent radii lengths"
            )
        gate = max(
            gate,
            vdw_scale * (float(np.max(mov_vdw)) + float(np.max(fix_vdw))),
        )
    return float(gate)
