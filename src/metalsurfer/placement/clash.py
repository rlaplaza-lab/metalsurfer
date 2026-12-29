"""Packmol-style overlap penalty and bounded rigid-body clash descent.

Used by placement distance recovery and n-tuplet near-miss / pre-relax packing.
Does not call Packmol; the merit function matches the distance term of Martinez
et al., J. Comput. Chem. 30, 2157 (2009).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from ase import Atoms
from scipy.optimize import minimize

from .._geom_pbc import (
    apply_reduced_basis_mic,
    project_out_normal,
    resolve_reduced_periodic_basis,
)
from .._utils import check_positive
from ..config import AdsorptionConfig
from . import geometry as geom
from ._constants import (
    _CLASH_AZIMUTH_DELTA_EPS_DEG,
    _CLASH_AZIMUTH_MIN_LEVER_ARM_ANGSTROM,
    _CLASH_DESCENT_AZIMUTH_BOUND_DEG,
    _CLASH_DESCENT_MAXFUN,
    _CLASH_DESCENT_MAXITER,
    _CLASH_LATERAL_FOOTPRINT_SCALE,
    _CLASH_LATERAL_MIN_HALF_ANGSTROM,
    _DISTANCE_ZERO_EPS,
    _MERIT_CLEARANCE_PAD_ANGSTROM,
    _TUPLET_CLASH_RESCUE_COVALENT_SCALE,
)
from .cutoffs import pair_thresholds, tabulated_radii

logger = logging.getLogger(__name__)

__all__ = [
    "atom_radii_for_symbols",
    "clash_bounds_for_adsorbate",
    "compose_quaternion_with_azimuth",
    "resolve_rigid_clash",
    "tuplet_clash_rescue_floor",
]


def atom_radii_for_symbols(
    symbols: Sequence[str],
    *,
    use_vdw: bool = False,
) -> np.ndarray:
    """Return per-atom tabulated radii (Å). Unknown symbols raise.

    Parameters
    ----------
    symbols
        Chemical symbols.
    use_vdw
        If True, use van der Waals radii; otherwise covalent.
    """
    return tabulated_radii(symbols, kind="vdw" if use_vdw else "covalent")


def _axis_range(
    configured: tuple[float, float] | None,
    auto_half: float,
) -> tuple[float, float]:
    """Return configured lateral bounds (zero-width stays disabled) or symmetric auto bounds."""
    if configured is None:
        return (-auto_half, auto_half)
    lo, hi = (float(v) for v in configured)
    return (0.0, 0.0) if abs(hi - lo) <= _DISTANCE_ZERO_EPS else (lo, hi)


def clash_bounds_for_adsorbate(
    adsorbate: Atoms,
    config: AdsorptionConfig,
    *,
    z_window: float | None = None,
    footprint_radius: float | None = None,
    moving_radii: np.ndarray | None = None,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Return ``(x_range, y_range, dz_bound)`` scaled by footprint / height window.

    Zero-width XY ranges stay disabled (height-only recovery).
    When *footprint_radius* is missing or near-zero, prefer *moving_radii* (mean)
    over recomputing atom radii.
    """
    r_char = float(footprint_radius) if footprint_radius is not None else 0.0
    if r_char <= _DISTANCE_ZERO_EPS:
        moving = (
            np.asarray(moving_radii, dtype=float) if moving_radii is not None else None
        )
        if moving is not None and moving.size:
            r_char = float(np.mean(moving))
        else:
            radii = atom_radii_for_symbols(
                list(adsorbate.get_chemical_symbols()),
                use_vdw=False,
            )
            if radii.size == 0:
                raise ValueError(
                    "clash_bounds_for_adsorbate requires a non-empty adsorbate"
                )
            r_char = float(np.mean(radii))

    lat = float(_CLASH_LATERAL_FOOTPRINT_SCALE) * r_char
    auto_half = max(_CLASH_LATERAL_MIN_HALF_ANGSTROM, lat)
    x_range = _axis_range(config.placement_x_range, auto_half)
    y_range = _axis_range(config.placement_y_range, auto_half)
    dz_bound = (
        float(z_window)
        if z_window is not None and float(z_window) > _DISTANCE_ZERO_EPS
        else r_char
    )
    return x_range, y_range, dz_bound


def tuplet_clash_rescue_floor(
    moving_symbols: Sequence[str],
    fixed_symbols: Sequence[str],
) -> float:
    """Skip n-tuplet rescue when atoms are closer than this (stacked nuclei).

    Floor is ``scale * min(covalent_i + covalent_j)`` over symbol pairs.
    """
    if not moving_symbols or not fixed_symbols:
        raise ValueError(
            "tuplet_clash_rescue_floor requires non-empty moving and fixed symbols"
        )
    mov_r = atom_radii_for_symbols(moving_symbols)
    fix_r = atom_radii_for_symbols(fixed_symbols)
    pair_min = float(np.min(mov_r)) + float(np.min(fix_r))
    return float(_TUPLET_CLASH_RESCUE_COVALENT_SCALE) * pair_min


def compose_quaternion_with_azimuth(
    quat_wxyz: Sequence[float] | np.ndarray,
    az_delta_deg: float | None,
    normal: np.ndarray,
) -> tuple[float, float, float, float]:
    """Left-compose a surface-normal azimuth into a ``(w, x, y, z)`` quaternion."""
    if az_delta_deg is not None and not np.isfinite(float(az_delta_deg)):
        raise ValueError(f"az_delta_deg must be finite, got {az_delta_deg!r}")
    q = geom.normalize_quaternion(np.asarray(quat_wxyz, dtype=float))
    if az_delta_deg is None or abs(float(az_delta_deg)) <= float(
        _CLASH_AZIMUTH_DELTA_EPS_DEG
    ):
        return float(q[0]), float(q[1]), float(q[2]), float(q[3])
    R_old = geom.quaternion_to_rotation_matrix(q)
    R_az = geom._rotation_around_axis(normal, float(az_delta_deg))
    q_new = geom.rotation_matrix_to_quaternion(R_az @ R_old)
    return float(q_new[0]), float(q_new[1]), float(q_new[2]), float(q_new[3])


def _normalize_pair_scales(
    pair_scales: np.ndarray | Sequence[float] | float | None,
    n_fixed: int,
) -> np.ndarray | None:
    """Broadcast a scalar / per-fixed scale array, or return ``None``."""
    if pair_scales is None:
        return None
    if isinstance(pair_scales, (bool, np.bool_, str, bytes)):
        raise ValueError(f"pair_scales must be numeric, got {pair_scales!r}")
    arr = np.asarray(pair_scales, dtype=float)
    if arr.ndim == 0:
        return np.full(n_fixed, check_positive("pair_scales", float(arr.item())))
    if arr.ndim != 1 or arr.shape[0] != n_fixed:
        raise ValueError(
            f"pair_scales length ({arr.size}) must match n_fixed ({n_fixed})"
        )
    if n_fixed > 0 and (not bool(np.all(np.isfinite(arr))) or bool(np.any(arr <= 0.0))):
        raise ValueError("pair_scales entries must be positive and finite")
    return arr


def _acceptance_thresholds(
    moving_radii: np.ndarray,
    fixed_radii: np.ndarray,
    pair_scales: np.ndarray | Sequence[float] | float | None,
    thresholds: np.ndarray | None,
) -> np.ndarray:
    """Return acceptance thresholds. Explicit *thresholds* win over *pair_scales*."""
    if thresholds is not None:
        acc = np.asarray(thresholds, dtype=float)
        expected = (int(moving_radii.shape[0]), int(fixed_radii.shape[0]))
        if acc.shape != expected:
            raise ValueError(
                f"thresholds shape {acc.shape} must be {expected} (n_moving, n_fixed)"
            )
        return acc
    scales = _normalize_pair_scales(pair_scales, int(fixed_radii.shape[0]))
    thresh = pair_thresholds(moving_radii, fixed_radii, 1.0)
    return thresh if scales is None else thresh * scales[None, :]


def _pairwise_mic_vectors_with_basis(
    mov: np.ndarray,
    fix: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Compute ``mov[:, None, :] - fix[None, :, :]`` under a precomputed reduced basis."""
    deltas = mov[:, None, :] - fix[None, :, :]
    if basis is None or deltas.size == 0:
        return deltas
    return apply_reduced_basis_mic(deltas.reshape(-1, 3), basis).reshape(deltas.shape)


def _merit_and_grad_from_vecs(
    mic_vecs: np.ndarray,
    dists_sq: np.ndarray,
    merit_sq: np.ndarray,
    n_mov: int,
) -> tuple[float, np.ndarray]:
    """Compute Packmol ``(merit_f, df/dmov)`` from precomputed MIC vectors/distances."""
    overlap = merit_sq - dists_sq
    active = overlap > 0.0
    if not np.any(active):
        return 0.0, np.zeros((n_mov, 3), dtype=float)
    overlap_pos = np.where(active, overlap, 0.0)
    f = float(np.sum(overlap_pos * overlap_pos))
    grad = np.einsum("ij,ijk->ik", -4.0 * overlap_pos, mic_vecs)
    return f, grad


def _overlap_merit_and_grad(
    mov: np.ndarray,
    fix: np.ndarray,
    merit_sq: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[float, np.ndarray]:
    """Return Packmol ``(merit_f, df/dmov)`` for squared target matrix *merit_sq*."""
    mic_vecs = _pairwise_mic_vectors_with_basis(mov, fix, basis)
    dists_sq = np.einsum("ijk,ijk->ij", mic_vecs, mic_vecs)
    return _merit_and_grad_from_vecs(mic_vecs, dists_sq, merit_sq, len(mov))


def _overlap_f_and_max_violation(
    mov: np.ndarray,
    fix: np.ndarray,
    acceptance: np.ndarray,
    acceptance_sq: np.ndarray,
    merit_sq: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[float, float, bool]:
    """Return ``(overlap_penalty_f, max_pair_violation, all_clear)`` from one MIC."""
    if mov.size == 0 or fix.size == 0:
        return 0.0, 0.0, True
    mic_vecs = _pairwise_mic_vectors_with_basis(mov, fix, basis)
    dists_sq = np.einsum("ijk,ijk->ij", mic_vecs, mic_vecs)
    overlap = np.maximum(0.0, merit_sq - dists_sq)
    f = float(np.sum(overlap * overlap))
    if bool(np.all(dists_sq > acceptance_sq)):
        return f, 0.0, True
    viol = float(np.max(np.maximum(0.0, acceptance - np.sqrt(dists_sq))))
    return f, viol, False


def resolve_rigid_clash(
    adsorbate: Atoms,
    fixed_pos: np.ndarray,
    fixed_radii: np.ndarray,
    *,
    origin: np.ndarray,
    site_frame: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool],
    config: AdsorptionConfig,
    rotate_azimuth: bool = True,
    fixed_pair_scales: np.ndarray | Sequence[float] | float | None = None,
    thresholds: np.ndarray | None = None,
    bounds: (
        tuple[tuple[float, float], tuple[float, float], float | tuple[float, float]]
        | None
    ) = None,
    moving_radii: np.ndarray | None = None,
) -> tuple[np.ndarray, float | None, bool]:
    """Bounded L-BFGS-B rigid-body descent to clear overlaps with *fixed* atoms.

    State is ``[dx, dy, dz, s_az]`` (arc length ``r_scale * theta_rad`` in Å)
    in the local site frame. Bounds default to :func:`clash_bounds_for_adsorbate`,
    or pass ``(x_range, y_range, dz_bound)`` where ``dz_bound`` may be a
    symmetric float or an asymmetric ``(lo, hi)`` tuple.

    *thresholds* are the acceptance cutoffs ``(n_moving, n_fixed)``. When
    omitted, *fixed_pair_scales* multiplies ``r_i + r_j`` per fixed atom.
    Success requires every pair strictly outside those unpadded thresholds.
    The merit itself targets the thresholds plus a 1e-4 Å pad.
    """
    base_pos = np.asarray(adsorbate.get_positions(), dtype=float)
    origin_arr = np.asarray(origin, dtype=float).reshape(3)
    frame = np.asarray(site_frame, dtype=float).reshape(3, 3)
    normal = geom.unit_normal(frame[:, 2])

    fix = np.asarray(fixed_pos, dtype=float)
    if fix.size == 0:
        fix = fix.reshape(0, 3)
    elif fix.ndim != 2 or fix.shape[1] != 3:
        raise ValueError(f"fixed_pos must have shape (n_fixed, 3), got {fix.shape}")
    fix_r = np.asarray(fixed_radii, dtype=float).reshape(-1)
    if fix.shape[0] != fix_r.shape[0]:
        raise ValueError(
            f"fixed_pos ({fix.shape[0]}) and fixed_radii ({fix_r.shape[0]}) "
            "must have matching lengths"
        )
    if moving_radii is None:
        moving_radii = (
            np.zeros(len(base_pos), dtype=float)
            if thresholds is not None and bounds is not None
            else atom_radii_for_symbols(
                list(adsorbate.get_chemical_symbols()),
                use_vdw=False,
            )
        )
    else:
        moving_radii = np.asarray(moving_radii, dtype=float).reshape(-1)
        if moving_radii.shape[0] != len(base_pos):
            raise ValueError(
                f"moving_radii ({moving_radii.shape[0]}) must match adsorbate "
                f"atom count ({len(base_pos)})"
            )
    acceptance = _acceptance_thresholds(
        moving_radii, fix_r, fixed_pair_scales, thresholds
    )
    acceptance_sq = acceptance * acceptance
    periodic_basis = resolve_reduced_periodic_basis(cell, pbc)

    merit = acceptance + _MERIT_CLEARANCE_PAD_ANGSTROM
    merit_sq = merit * merit

    # Compute initial merit+grad once: reuse for iteration 0 if clashing.
    init_vecs = _pairwise_mic_vectors_with_basis(base_pos, fix, periodic_basis)
    init_d_sq = np.einsum("ijk,ijk->ij", init_vecs, init_vecs)
    if bool(np.all(init_d_sq > acceptance_sq)):
        return base_pos.copy(), 0.0 if rotate_azimuth else None, True
    init_f, init_pos_grad = _merit_and_grad_from_vecs(
        init_vecs, init_d_sq, merit_sq, len(base_pos)
    )

    x_range, y_range, dz_b = bounds or clash_bounds_for_adsorbate(
        adsorbate, config, moving_radii=moving_radii
    )
    z_range = (
        (float(dz_b[0]), float(dz_b[1]))
        if isinstance(dz_b, tuple)
        else (-float(dz_b), float(dz_b))
    )
    centered0 = base_pos - origin_arr
    perp0 = project_out_normal(centered0, normal)
    r_gyr = (
        float(np.sqrt(np.mean(np.einsum("ij,ij->i", perp0, perp0))))
        if centered0.size > 0
        else 0.0
    )
    can_rotate = bool(rotate_azimuth and r_gyr > _DISTANCE_ZERO_EPS)
    r_scale = max(r_gyr, _CLASH_AZIMUTH_MIN_LEVER_ARM_ANGSTROM) if can_rotate else 1.0
    arc_b = (
        r_scale * float(np.radians(_CLASH_DESCENT_AZIMUTH_BOUND_DEG))
        if can_rotate
        else 0.0
    )
    bounds_list = [
        (float(x_range[0]), float(x_range[1])),
        (float(y_range[0]), float(y_range[1])),
        z_range,
        (-arc_b, arc_b),
    ]
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    K = np.array(
        [[0.0, -nz, ny], [nz, 0.0, -nx], [-ny, nx, 0.0]],
        dtype=float,
    )
    K2 = K @ K

    def _positions_for_state(
        state: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        dx, dy, dz, s_az = (
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[3]),
        )
        if can_rotate:
            theta = s_az / r_scale
            c_t, s_t = float(np.cos(theta)), float(np.sin(theta))
            R_az = np.eye(3, dtype=float) + s_t * K + (1.0 - c_t) * K2
            rotated = (R_az @ centered0.T).T
        else:
            c_t, s_t = 1.0, 0.0
            rotated = centered0
        pos = rotated + (origin_arr + frame @ np.array([dx, dy, dz], dtype=float))
        return pos, c_t, s_t

    init_used = False

    def objective(state: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal init_used
        if not init_used and not bool(np.any(state)):
            init_used = True
            f_val, pos_grad, c_t, s_t = init_f, init_pos_grad, 1.0, 0.0
        else:
            pos, c_t, s_t = _positions_for_state(state)
            f_val, pos_grad = _overlap_merit_and_grad(
                pos, fix, merit_sq, periodic_basis
            )
        if f_val == 0.0:
            return 0.0, np.zeros(4, dtype=float)
        jac = np.zeros(4, dtype=float)
        jac[:3] = pos_grad.sum(axis=0) @ frame
        if can_rotate:
            dR_dtheta = c_t * K + s_t * K2
            dpos_ds = ((dR_dtheta @ centered0.T).T) / r_scale
            jac[3] = float(np.sum(pos_grad * dpos_ds))
        return f_val, jac

    result = minimize(
        objective,
        x0=np.zeros(4, dtype=float),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_list,
        options={
            "maxiter": int(_CLASH_DESCENT_MAXITER),
            "maxfun": int(_CLASH_DESCENT_MAXFUN),
        },
    )
    best_state = np.asarray(result.x, dtype=float)
    best_az_deg = (
        float(np.degrees(float(best_state[3]) / r_scale)) if can_rotate else 0.0
    )
    best_pos, _, _ = _positions_for_state(best_state)
    f_best, viol, ok = _overlap_f_and_max_violation(
        best_pos,
        fix,
        acceptance,
        acceptance_sq,
        merit_sq,
        periodic_basis,
    )
    az_delta = best_az_deg if rotate_azimuth else None
    if not ok:
        logger.debug(
            "clash descent failed: f=%.3e violation=%.4f A",
            f_best,
            viol,
        )
        return best_pos, az_delta, False
    return best_pos, az_delta, True
