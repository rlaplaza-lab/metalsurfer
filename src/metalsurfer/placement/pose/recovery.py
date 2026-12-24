"""Distance and clash recovery for posed adsorbates."""

import dataclasses
import random
from typing import Literal

import numpy as np
from ase import Atoms

from ..._numeric_defaults import DEFAULT_PLACEMENT_XY_RANGE
from ..._utils import cell_has_volume
from ...config import AdsorptionConfig
from .. import geometry as geom
from .._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _CONTACT_SHELL_MARGIN_ANGSTROM,
    _DISTANCE_RECOVERY_XY_ATTEMPTS,
    _DISTANCE_ZERO_EPS,
    _FRAME_PROJECTION_TIE_EPS,
    _RECOVERY_INPLANE_PENETRATION_DOT,
    _RECOVERY_NORMAL_PENETRATION_WINDOW_FACTOR,
    _SPLITMIX64_MASK,
    _SPLITMIX64_MUL1,
    _SPLITMIX64_MUL2,
    _WALL_SHELL_MIN_GAP_ANGSTROM,
    _XY_RECOVERY_PLACEMENT_MIXER,
    _XY_RECOVERY_SEED_MIXER,
    _XY_RECOVERY_SITE_MIXER,
    RECOVERABLE_DISTANCE_REASONS,
)
from ..clash import (
    clash_bounds_for_adsorbate,
    compose_quaternion_with_azimuth,
    resolve_rigid_clash,
)
from ..cutoffs import (
    RadiusKind,
    max_pair_gate,
    mixed_covalent_vdw_thresholds,
    radii_or_cached,
    tabulated_radii,
)
from ..occupancy import incoming_inplane_radius
from ..site_coords import _frac_to_cart, _slab_normal, _wrapped_slab_fractional
from .checks import (
    _build_slab_distance_scratch,
    _saturation_exclude_count,
    _scratch_pre_ads_syms,
    _validate_posed_adsorbate,
)
from .context import (
    _PlacementContext,
    _PoseBatchCache,
    _require_pose_z_abs,
    pose_cache_cell,
)
from .height import _z_fraction_from_com_height


def _recover_z_offset(
    ctx: _PlacementContext,
    z_abs: float,
) -> float:
    """Recover COM height above the surface reference from absolute placement.

    Returned ``z_offset`` is the adsorbate COM displacement above
    *surface_ref* along the placement normal (site frame). It includes any
    clearance lift applied at placement time, so ``surface_ref + z_offset``
    reconstructs the COM height along that normal — not the closest-atom gap.
    """
    pose = ctx.pose
    placement = np.array([pose.x_abs, pose.y_abs, z_abs], dtype=float)
    n_hat = geom.unit_normal(ctx.normal)
    return float(np.dot(placement, n_hat) - ctx.surface_ref)


_CLASH_DESCENT_REASONS: frozenset[str] = frozenset(
    {"adsorbate_overlap", "vdw_overlap", "too_close"}
)


def _ctx_z_span(ctx: _PlacementContext) -> float:
    """Feasible normal-direction height window width (Å) for *ctx*."""
    if ctx.com_lo is not None and ctx.com_hi is not None:
        return max(0.0, float(ctx.com_hi) - float(ctx.com_lo))
    return max(0.0, float(ctx.z_base_hi - ctx.z_base_lo))


def _placement_normal(
    ctx: _PlacementContext,
    slab: Atoms,
) -> np.ndarray:
    """Return unit normal used for height/lateral recovery (site frame)."""
    return geom.unit_normal(
        ctx.normal,
        fallback=geom.unit_normal(
            _slab_normal(np.asarray(slab.get_cell(), dtype=float))
        ),
    )


def _contact_penetration_detail(
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    slab_scratch: geom._SlabDistanceScratch | None,
    slab_for_sites: Atoms | None,
    normal: np.ndarray | None,
    use_vdw: bool = False,
) -> tuple[float, float, float]:
    """Return ``(actual_min, max_penetration, signed_n_dot)`` for the worst/nearest pair.

    ``signed_n_dot`` is ``n·unit(slab - mol)``, or ``-1.0`` when *normal* is omitted.
    """
    exclude_n = _saturation_exclude_count(slab, slab_for_sites)
    mol_pos, slab_pos, mol_syms, slab_syms, cell, pbc, dists = (
        geom._mol_slab_contact_arrays(
            adsorbate,
            slab,
            material_type=material_type,
            exclude_slab_atoms=exclude_n,
            slab_scratch=slab_scratch,
        )
    )
    if dists.size == 0:
        return float("inf"), 0.0, -1.0
    radius_kind: RadiusKind = "vdw" if use_vdw else "covalent"
    cached_slab_r = (
        None
        if slab_scratch is None
        else (slab_scratch.slab_vdw_r if use_vdw else slab_scratch.slab_cov_r)
    )
    mol_r = tabulated_radii(mol_syms, kind=radius_kind)
    slab_r = radii_or_cached(slab_syms, cached_slab_r, kind=radius_kind)
    _clears, actual_min, max_pen, signed_dot = geom.covalent_floor_contact_metrics(
        dists,
        mol_pos,
        slab_pos,
        mol_r,
        slab_r,
        min_distance=0.0 if use_vdw else float(config.min_initial_distance),
        min_contact_ratio=(
            float(config.vdw_overlap_scale)
            if use_vdw
            else float(config.min_contact_ratio)
        ),
        on_floor_pad=_CONTACT_CLEARANCE_PAD_ANGSTROM,
        normal=None if normal is None else geom.unit_normal(normal),
        cell=cell,
        pbc=pbc,
    )
    return actual_min, max_pen, signed_dot


def _analytic_height_recovery(
    ctx: _PlacementContext,
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    height_mode: str,
    *,
    slab_for_sites: Atoms | None,
    slab_scratch: geom._SlabDistanceScratch | None,
    penetration: tuple[float, float] | None = None,
    signed_dot: float | None = None,
) -> tuple[np.ndarray, float] | None:
    """One signed height nudge along the placement normal; None if nothing to fix."""
    pose = ctx.pose
    z_abs = _require_pose_z_abs(pose)
    origin = np.array([pose.x_abs, pose.y_abs, z_abs], dtype=float)
    n_hat = _placement_normal(ctx, slab)
    com_h = float(np.dot(origin, n_hat))
    com_lo = ctx.com_lo
    com_nominal = ctx.com_nominal
    com_hi = ctx.com_hi
    if com_lo is None or com_nominal is None or com_hi is None:
        # Replay / synthetic contexts without a cached interval: build a
        # symmetric window around the posed COM so nudges and z_fraction
        # remain inverses of each other.
        z_span = _ctx_z_span(ctx)
        if z_span <= _DISTANCE_ZERO_EPS:
            return None
        half = 0.5 * z_span
        com_lo = com_h - half
        com_nominal = com_h
        com_hi = com_h + half
    if float(com_hi) + _DISTANCE_ZERO_EPS < float(com_lo):
        return None

    if penetration is not None:
        actual, max_pen = penetration
        n_dot = signed_dot
    else:
        actual, max_pen, n_dot = _contact_penetration_detail(
            adsorbate,
            slab,
            config,
            material_type=ctx.mat_type,
            slab_scratch=slab_scratch,
            slab_for_sites=slab_for_sites,
            normal=n_hat,
        )
    # Void sites use signed n·(slab - mol) to move away from a penetrating wall
    # or toward the nearest wall; wall sites nudge along +n / -n (or away from
    # an overhead opposite pore wall when n_dot > 0 on porous 3D-PBC sites).
    is_void = ctx.site is not None and ctx.site.kind == "void"
    if height_mode == "too_close":
        if max_pen <= _DISTANCE_ZERO_EPS:
            return None
        # Project radial shortfall onto n_hat (convexity guarantees d_new > allowed
        # in one nudge for both collinear and oblique contacts) and add clearance pad.
        denom = (
            max(abs(n_dot), _RECOVERY_INPLANE_PENETRATION_DOT)
            if n_dot is not None
            else 1.0
        )
        step = (max_pen / denom) + _CONTACT_CLEARANCE_PAD_ANGSTROM
        if is_void:
            assert ctx.site is not None
            if n_dot is not None and abs(n_dot) > _DISTANCE_ZERO_EPS:
                signed = -step if n_dot > 0.0 else step
            else:
                void_centre_h = float(
                    np.dot(np.asarray(ctx.site.xyz, dtype=float), n_hat)
                )
                signed = step if com_h < void_centre_h - _DISTANCE_ZERO_EPS else -step
        elif (
            ctx.mat_type == "porous"
            and n_dot is not None
            and n_dot > _DISTANCE_ZERO_EPS
            and com_h > float(com_lo) + _DISTANCE_ZERO_EPS
        ):
            signed = -step
        else:
            signed = step
    else:
        target: float | None = None
        if height_mode == "contact_distance_too_large":
            target = float(config.max_closest_approach)
        elif config.max_initial_distance is not None:
            target = float(config.max_initial_distance)
        if target is None:
            return None
        excess = actual - target
        if excess <= _DISTANCE_ZERO_EPS:
            return None
        denom = (
            max(abs(n_dot), _RECOVERY_INPLANE_PENETRATION_DOT)
            if n_dot is not None
            else 1.0
        )
        step = (excess / denom) + _CONTACT_CLEARANCE_PAD_ANGSTROM
        if is_void and n_dot is not None and abs(n_dot) > _DISTANCE_ZERO_EPS:
            signed = step if n_dot > 0.0 else -step
        elif (
            ctx.mat_type == "porous"
            and n_dot is not None
            and n_dot > _DISTANCE_ZERO_EPS
        ):
            signed = step
        else:
            signed = -step

    new_com_h = float(min(float(com_hi), max(float(com_lo), com_h + float(signed))))
    clipped_center = origin + (new_com_h - com_h) * n_hat
    new_zf = _z_fraction_from_com_height(
        new_com_h, float(com_lo), float(com_nominal), float(com_hi)
    )
    return clipped_center, new_zf


def _xy_recovery_offsets(
    config: AdsorptionConfig,
    *,
    placement_index: int,
    site_index: int,
) -> list[tuple[float, float]]:
    """Deterministic in-plane recovery offsets within configured XY ranges."""
    x_lo, x_hi = (
        DEFAULT_PLACEMENT_XY_RANGE
        if config.placement_x_range is None
        else config.placement_x_range
    )
    y_lo, y_hi = (
        DEFAULT_PLACEMENT_XY_RANGE
        if config.placement_y_range is None
        else config.placement_y_range
    )
    if abs(x_hi - x_lo) < _DISTANCE_ZERO_EPS and abs(y_hi - y_lo) < _DISTANCE_ZERO_EPS:
        return []
    raw_seed = (
        (int(config.seed) * _XY_RECOVERY_SEED_MIXER)
        ^ (int(placement_index) * _XY_RECOVERY_PLACEMENT_MIXER)
        ^ (int(site_index) * _XY_RECOVERY_SITE_MIXER)
    ) & _SPLITMIX64_MASK
    raw_seed = ((raw_seed ^ (raw_seed >> 30)) * _SPLITMIX64_MUL1) & _SPLITMIX64_MASK
    raw_seed = ((raw_seed ^ (raw_seed >> 27)) * _SPLITMIX64_MUL2) & _SPLITMIX64_MASK
    rng = random.Random(raw_seed ^ (raw_seed >> 31))
    x_mid = 0.5 * (x_lo + x_hi)
    y_mid = 0.5 * (y_lo + y_hi)
    quadrants = (
        (x_lo, x_mid, y_lo, y_mid),
        (x_mid, x_hi, y_lo, y_mid),
        (x_lo, x_mid, y_mid, y_hi),
        (x_mid, x_hi, y_mid, y_hi),
    )
    order = list(range(len(quadrants)))
    rng.shuffle(order)
    offsets: list[tuple[float, float]] = []
    for k in range(_DISTANCE_RECOVERY_XY_ATTEMPTS):
        qx_lo, qx_hi, qy_lo, qy_hi = quadrants[order[k % len(quadrants)]]
        offsets.append((rng.uniform(qx_lo, qx_hi), rng.uniform(qy_lo, qy_hi)))
    return offsets


def _apply_lateral_offset(
    center: np.ndarray,
    *,
    dx: float,
    dy: float,
    ctx: _PlacementContext,
    slab: Atoms,
    pose_cache: _PoseBatchCache | None = None,
    normal: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a lateral recovery offset in the plane perpendicular to the site/slab normal."""
    n_hat = normal if normal is not None else _placement_normal(ctx, slab)
    frame = geom.compute_surface_site_frame(
        n_hat,
        tangent_basis=ctx.site.tangent_basis if ctx.site is not None else None,
    )
    shifted = (
        np.asarray(center, dtype=float)
        + float(dx) * frame[:, 0]
        + float(dy) * frame[:, 1]
    )
    # Wrap slab in-plane coordinates only when n_hat is aligned with the slab
    # normal (preserves normal projection); leave tilted/stepped slab sites and
    # 3D-PBC porous coordinates unwrapped so ``dot(center, n_hat) - surface_ref``
    # stays consistent with ``_recover_z_offset`` (matching clash descent).
    if ctx.mat_type == "slab":
        cell = pose_cache_cell(pose_cache, slab)
        if (
            cell_has_volume(cell)
            and abs(float(np.dot(n_hat, _slab_normal(cell))))
            >= 1.0 - _FRAME_PROJECTION_TIE_EPS
        ):
            return _frac_to_cart(_wrapped_slab_fractional(shifted, cell), cell)
    return shifted


def _set_adsorbate_at_center(
    adsorbate: Atoms,
    rotated_pos: np.ndarray,
    center: np.ndarray,
) -> None:
    """Translate COM-centred *rotated_pos* so the COM sits at *center*."""
    center_arr = np.asarray(center, dtype=float).reshape(3)
    adsorbate.set_positions(np.asarray(rotated_pos, dtype=float) + center_arr)


def _recover_distance_failure(
    ctx: _PlacementContext,
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    fail_reason: str,
    *,
    slab_for_sites: Atoms | None = None,
    pose_cache: _PoseBatchCache | None = None,
    slab_scratch: geom._SlabDistanceScratch | None = None,
) -> tuple[_PlacementContext, str | None]:
    """One analytic height nudge, then clash descent (or XY if clash is off).

    ``too_close`` / ``too_far`` / ``contact_distance_too_large`` / ``vdw_overlap``
    try a single height shift first (skipped when the worst penetration is
    mostly in-plane). Huge normal penetration fails cheaply before Packmol
    clash. Remaining recoverable failures use clash descent when enabled;
    otherwise discrete XY jitter. Pore sites invert the height nudge toward
    the free-volume centre (``site.kind == "void"``), not ``material_type``.
    """
    if fail_reason not in RECOVERABLE_DISTANCE_REASONS:
        return ctx, fail_reason
    height_reasons: tuple[str, ...] = (
        "too_close",
        "too_far",
        "contact_distance_too_large",
        "vdw_overlap",
    )
    height_mode = "too_close" if fail_reason == "vdw_overlap" else fail_reason

    pose = ctx.pose
    origin = np.array([pose.x_abs, pose.y_abs, _require_pose_z_abs(pose)], dtype=float)
    work_zf = float(pose.z_fraction)
    work_center = origin.copy()
    last_reason: str | None = fail_reason
    n_hat = _placement_normal(ctx, slab)
    z_span = _ctx_z_span(ctx)

    _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, origin)
    try_height = fail_reason in height_reasons
    _actual = float("inf")
    max_pen = 0.0
    signed_dot = -1.0
    if try_height:
        _actual, max_pen, signed_dot = _contact_penetration_detail(
            adsorbate,
            slab,
            config,
            material_type=ctx.mat_type,
            slab_scratch=slab_scratch,
            slab_for_sites=slab_for_sites,
            normal=n_hat,
            use_vdw=(fail_reason == "vdw_overlap"),
        )
        abs_dot = abs(signed_dot)

        # Deep normal penetration: skip clash descent (floor narrow z_span so
        # tight pore/max_initial_distance windows still allow lateral rescue).
        if (
            fail_reason == "too_close"
            and z_span >= _WALL_SHELL_MIN_GAP_ANGSTROM
            and max_pen > _RECOVERY_NORMAL_PENETRATION_WINDOW_FACTOR * z_span
            and abs_dot >= _RECOVERY_INPLANE_PENETRATION_DOT
        ):
            return ctx, "too_close"

        # Mostly in-plane penetration → clash/XY, not height nudge.
        if (
            fail_reason in ("too_close", "vdw_overlap")
            and max_pen > _DISTANCE_ZERO_EPS
            and abs_dot < _RECOVERY_INPLANE_PENETRATION_DOT
        ):
            try_height = False

    def _fail(reason: str | None) -> tuple[_PlacementContext, str | None]:
        _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, origin)
        return ctx, reason

    if try_height:
        height_shift = _analytic_height_recovery(
            ctx,
            adsorbate,
            slab,
            config,
            height_mode,
            slab_for_sites=slab_for_sites,
            slab_scratch=slab_scratch,
            penetration=(_actual, max_pen),
            signed_dot=signed_dot,
        )
        if height_shift is not None:
            cand_center, cand_zf = height_shift
            # Short-circuit exact no-op nudges (e.g. clamped at wall com_lo or
            # degenerate void intervals) while preserving exact-floor 1e-6 nudges.
            if float(np.linalg.norm(cand_center - origin)) > _DISTANCE_ZERO_EPS:
                work_center, work_zf = cand_center, cand_zf
                _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, work_center)
                last_reason = _validate_posed_adsorbate(
                    adsorbate,
                    slab,
                    config,
                    slab_for_sites=slab_for_sites,
                    material_type=ctx.mat_type,
                    slab_scratch=slab_scratch,
                )
                if last_reason is None:
                    new_pose = dataclasses.replace(
                        pose,
                        x_abs=float(work_center[0]),
                        y_abs=float(work_center[1]),
                        z_abs=float(work_center[2]),
                        z_fraction=float(work_zf),
                    )
                    return dataclasses.replace(ctx, pose=new_pose), None
                if last_reason not in RECOVERABLE_DISTANCE_REASONS:
                    return _fail(last_reason)

    ran_clash_descent = False
    if config.placement_clash_descent and last_reason in _CLASH_DESCENT_REASONS:
        ran_clash_descent = True
        ctx_out, last_reason = _try_clash_descent_recovery(
            ctx,
            adsorbate,
            slab,
            config,
            fail_reason=last_reason or fail_reason,
            work_center=work_center,
            work_zf=work_zf,
            slab_for_sites=slab_for_sites,
            pose_cache=pose_cache,
            slab_scratch=slab_scratch,
            normal=n_hat,
        )
        if last_reason is None:
            return ctx_out, None
        if last_reason not in RECOVERABLE_DISTANCE_REASONS:
            return _fail(last_reason)

    if ran_clash_descent and last_reason in _CLASH_DESCENT_REASONS:
        return _fail(last_reason)

    for dx, dy in _xy_recovery_offsets(
        config,
        placement_index=pose.placement_index,
        site_index=pose.site_index,
    ):
        center = _apply_lateral_offset(
            work_center,
            dx=dx,
            dy=dy,
            ctx=ctx,
            slab=slab,
            pose_cache=pose_cache,
            normal=n_hat,
        )
        _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, center)
        last_reason = _validate_posed_adsorbate(
            adsorbate,
            slab,
            config,
            slab_for_sites=slab_for_sites,
            material_type=ctx.mat_type,
            slab_scratch=slab_scratch,
        )
        if last_reason is None:
            new_pose = dataclasses.replace(
                pose,
                x_abs=float(center[0]),
                y_abs=float(center[1]),
                z_abs=float(center[2]),
                z_fraction=float(work_zf),
            )
            return dataclasses.replace(ctx, pose=new_pose), None
        if last_reason not in RECOVERABLE_DISTANCE_REASONS:
            return _fail(last_reason)

    return _fail(last_reason)


def _recovery_thresholds(
    adsorbate: Atoms,
    moving_cov_radii: np.ndarray,
    fixed_cov_radii: np.ndarray,
    *,
    n_substrate: int,
    use_vdw: bool,
    config: AdsorptionConfig,
    fixed_sub_vdw_radii: np.ndarray | None = None,
    moving_vdw_radii: np.ndarray | None = None,
) -> np.ndarray:
    """Return acceptance cutoffs for clash recovery.

    Substrate columns always enforce the covalent crash floor, and take the
    elementwise maximum with van der Waals overlap thresholds whenever
    *use_vdw* or ``config.reject_vdw_overlaps`` is enabled. Pre-adsorbate
    columns stay on the covalent fusion cutoff.
    """
    n_sub = int(n_substrate)
    enforce_vdw = (use_vdw or bool(config.reject_vdw_overlaps)) and n_sub > 0
    if enforce_vdw and fixed_sub_vdw_radii is None:
        raise ValueError(
            "fixed_sub_vdw_radii is required when van der Waals checks are enabled"
        )
    moving_vdw = (
        radii_or_cached(
            list(adsorbate.get_chemical_symbols()), moving_vdw_radii, kind="vdw"
        )
        if enforce_vdw
        else None
    )
    return mixed_covalent_vdw_thresholds(
        moving_cov_radii,
        fixed_cov_radii,
        n_substrate=n_sub,
        substrate_scale=float(config.min_contact_ratio),
        adsorbate_scale=float(config.connectivity_multiplier),
        absolute_floor=float(config.min_initial_distance),
        enforce_vdw=enforce_vdw,
        moving_vdw_radii=moving_vdw,
        fixed_sub_vdw_radii=fixed_sub_vdw_radii,
        vdw_scale=float(config.vdw_overlap_scale),
    )


def _try_clash_descent_recovery(
    ctx: _PlacementContext,
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    fail_reason: str,
    work_center: np.ndarray,
    work_zf: float,
    slab_for_sites: Atoms | None,
    pose_cache: _PoseBatchCache | None = None,
    slab_scratch: geom._SlabDistanceScratch | None,
    normal: np.ndarray | None = None,
) -> tuple[_PlacementContext, str | None]:
    """Attempt bounded rigid-body clash descent; return updated ctx or last reason."""
    if slab_scratch is None:
        exclude_n = _saturation_exclude_count(slab, slab_for_sites)
        slab_scratch = _build_slab_distance_scratch(slab, exclude_n, ctx.mat_type)

    enforce_vdw = fail_reason == "vdw_overlap" or bool(config.reject_vdw_overlaps)
    z_window = _ctx_z_span(ctx)
    fp_scale = float(config.occupancy_footprint_scale)
    fp_key = (int(ctx.pose.conformer_index), fp_scale)
    footprint: float | None = None
    if pose_cache is not None:
        with pose_cache.lock:
            footprint = pose_cache.inplane_radii.get(fp_key)
    if footprint is None:
        footprint = incoming_inplane_radius(adsorbate, footprint_scale=fp_scale)
        if pose_cache is not None:
            with pose_cache.lock:
                pose_cache.inplane_radii.setdefault(fp_key, footprint)
    ads_syms = list(adsorbate.get_chemical_symbols())
    moving_cov_r = tabulated_radii(ads_syms, kind="covalent")
    if moving_cov_r.size == 0:
        raise ValueError("clash recovery requires a non-empty adsorbate")
    moving_vdw_r = tabulated_radii(ads_syms, kind="vdw") if enforce_vdw else None
    n_hat = normal if normal is not None else _placement_normal(ctx, slab)
    x_range, y_range, dz_sym = clash_bounds_for_adsorbate(
        adsorbate,
        config,
        z_window=z_window,
        footprint_radius=footprint,
        moving_radii=moving_cov_r,
    )
    dz_bound: float | tuple[float, float] = dz_sym
    if ctx.com_lo is not None and ctx.com_hi is not None:
        is_degenerate_void = (
            ctx.site is not None
            and ctx.site.kind == "void"
            and abs(float(ctx.com_hi) - float(ctx.com_lo)) <= _DISTANCE_ZERO_EPS
        )
        if not is_degenerate_void:
            cur_h = float(np.dot(np.asarray(work_center, dtype=float), n_hat))
            z_lo_delta = float(ctx.com_lo) - cur_h
            z_hi_delta = float(ctx.com_hi) - cur_h
            dz_bound = (z_lo_delta, max(z_lo_delta, z_hi_delta))
    bounds: tuple[
        tuple[float, float], tuple[float, float], float | tuple[float, float]
    ] = (
        x_range,
        y_range,
        dz_bound,
    )
    max_dx = max(abs(float(x_range[0])), abs(float(x_range[1])))
    max_dy = max(abs(float(y_range[0])), abs(float(y_range[1])))
    max_dz = (
        max(abs(dz_bound[0]), abs(dz_bound[1]))
        if isinstance(dz_bound, tuple)
        else abs(float(dz_bound))
    )
    max_shift = float(np.sqrt(max_dx * max_dx + max_dy * max_dy + max_dz * max_dz))
    mol_extent = (
        float(np.max(np.linalg.norm(np.asarray(ctx.rotated_pos, dtype=float), axis=1)))
        if len(ctx.rotated_pos) > 0
        else 0.0
    )

    all_fixed_syms = list(slab_scratch.slab_syms)
    all_fixed_cov_r: np.ndarray | None = slab_scratch.slab_cov_r
    if slab_scratch.pre_ads_pos is not None and slab_scratch.pre_ads_pos.size > 0:
        all_fixed_syms.extend(_scratch_pre_ads_syms(slab_scratch, slab))
        if (
            slab_scratch.slab_cov_r is not None
            and slab_scratch.pre_ads_cov_r is not None
        ):
            all_fixed_cov_r = np.concatenate(
                [slab_scratch.slab_cov_r, slab_scratch.pre_ads_cov_r]
            )
        else:
            all_fixed_cov_r = None
    max_thresh = max_pair_gate(
        ads_syms,
        all_fixed_syms,
        min_distance=float(config.min_initial_distance),
        min_contact_ratio=float(config.min_contact_ratio),
        connectivity_multiplier=float(config.connectivity_multiplier),
        n_substrate=len(slab_scratch.slab_syms),
        include_vdw=enforce_vdw,
        vdw_overlap_scale=float(config.vdw_overlap_scale),
        moving_cov_radii=moving_cov_r,
        fixed_cov_radii=all_fixed_cov_r,
        moving_vdw_radii=moving_vdw_r,
        fixed_sub_vdw_radii=slab_scratch.slab_vdw_r,
    )
    cutoff = mol_extent + max_shift + max_thresh + _CONTACT_SHELL_MARGIN_ANGSTROM
    fixed_pos, fixed_cov_r, n_substrate, fixed_sub_vdw_r = _clash_recovery_fixed_cloud(
        slab,
        slab_scratch,
        ads_com=np.asarray(work_center, dtype=float),
        use_vdw=enforce_vdw,
        neighbor_cutoff=cutoff,
    )
    if fixed_pos is None or fixed_cov_r is None or n_substrate is None:
        return ctx, fail_reason
    thresholds = _recovery_thresholds(
        adsorbate,
        moving_cov_r,
        fixed_cov_r,
        n_substrate=n_substrate,
        use_vdw=enforce_vdw,
        config=config,
        fixed_sub_vdw_radii=fixed_sub_vdw_r,
        moving_vdw_radii=moving_vdw_r,
    )
    site_frame = geom.compute_surface_site_frame(
        n_hat,
        tangent_basis=ctx.site.tangent_basis if ctx.site is not None else None,
    )
    new_pos, az_delta, ok = resolve_rigid_clash(
        adsorbate,
        fixed_pos,
        fixed_cov_r,
        origin=np.asarray(work_center, dtype=float),
        site_frame=site_frame,
        cell=slab_scratch.cell,
        pbc=slab_scratch.pbc,
        config=config,
        thresholds=thresholds,
        use_vdw_moving=False,
        bounds=bounds,
        moving_radii=moving_cov_r,
    )
    if not ok:
        return ctx, fail_reason

    new_center = np.mean(new_pos, axis=0)
    new_rotated = new_pos - new_center
    adsorbate.set_positions(new_pos)

    new_zf = float(work_zf)
    if (
        ctx.com_lo is not None
        and ctx.com_nominal is not None
        and ctx.com_hi is not None
    ):
        new_zf = _z_fraction_from_com_height(
            float(np.dot(new_center, n_hat)),
            float(ctx.com_lo),
            float(ctx.com_nominal),
            float(ctx.com_hi),
        )

    pose = ctx.pose
    quat_w, quat_x, quat_y, quat_z = compose_quaternion_with_azimuth(
        (pose.quat_w, pose.quat_x, pose.quat_y, pose.quat_z),
        az_delta,
        n_hat,
    )
    new_pose = dataclasses.replace(
        pose,
        x_abs=float(new_center[0]),
        y_abs=float(new_center[1]),
        z_abs=float(new_center[2]),
        z_fraction=float(new_zf),
        quat_w=quat_w,
        quat_x=quat_x,
        quat_y=quat_y,
        quat_z=quat_z,
    )
    new_ctx = dataclasses.replace(ctx, pose=new_pose, rotated_pos=new_rotated)
    last_reason = _validate_posed_adsorbate(
        adsorbate,
        slab,
        config,
        slab_for_sites=slab_for_sites,
        material_type=ctx.mat_type,
        slab_scratch=slab_scratch,
    )
    if last_reason is None:
        return new_ctx, None
    # restore adsorbate coords
    _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, work_center)
    return ctx, last_reason


def _clash_recovery_fixed_cloud(
    slab: Atoms,
    slab_scratch: geom._SlabDistanceScratch,
    *,
    ads_com: np.ndarray,
    use_vdw: bool,
    neighbor_cutoff: float,
) -> tuple[np.ndarray | None, np.ndarray | None, int | None, np.ndarray | None]:
    """Return nearby ``(positions, cov_radii, n_substrate, sub_vdw_radii)``."""
    fixed_chunks: list[np.ndarray] = []
    radius_chunks: list[np.ndarray] = []
    sub_vdw_radii: np.ndarray | None = None
    cutoff = float(neighbor_cutoff)
    n_substrate = 0

    def _nearby_mask(positions: np.ndarray) -> np.ndarray:
        if positions.size == 0:
            return np.zeros(0, dtype=bool)
        dists = geom._mol_slab_pairwise_distances(
            ads_com.reshape(1, 3),
            positions,
            slab_scratch.cell,
            slab_scratch.pbc,
        ).reshape(-1)
        return dists <= cutoff

    def _masked_radii(
        syms: list[str],
        cached: np.ndarray | None,
        mask: np.ndarray,
        kind: Literal["covalent", "vdw"],
    ) -> np.ndarray:
        sub = (
            np.asarray(cached, dtype=float)[mask]
            if cached is not None and len(cached) == len(mask)
            else None
        )
        return radii_or_cached(syms, sub, kind=kind)

    near = _nearby_mask(slab_scratch.slab_pos)
    if np.any(near):
        n_substrate = int(np.count_nonzero(near))
        fixed_chunks.append(slab_scratch.slab_pos[near])
        syms = [s for s, keep in zip(slab_scratch.slab_syms, near, strict=True) if keep]
        radius_chunks.append(
            _masked_radii(syms, slab_scratch.slab_cov_r, near, "covalent")
        )
        if use_vdw:
            sub_vdw_radii = _masked_radii(syms, slab_scratch.slab_vdw_r, near, "vdw")

    if slab_scratch.pre_ads_pos is not None and slab_scratch.pre_ads_pos.size:
        near_pre = _nearby_mask(slab_scratch.pre_ads_pos)
        if np.any(near_pre):
            fixed_chunks.append(slab_scratch.pre_ads_pos[near_pre])
            pre_syms = _scratch_pre_ads_syms(slab_scratch, slab)
            near_pre_syms = [s for s, k in zip(pre_syms, near_pre, strict=True) if k]
            radius_chunks.append(
                _masked_radii(
                    near_pre_syms, slab_scratch.pre_ads_cov_r, near_pre, "covalent"
                )
            )

    if not fixed_chunks:
        return None, None, None, None
    return (
        np.vstack(fixed_chunks),
        np.concatenate(radius_chunks),
        n_substrate,
        sub_vdw_radii,
    )
