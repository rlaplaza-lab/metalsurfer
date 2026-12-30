"""Distance and clash recovery for posed adsorbates."""

import dataclasses
import math
import random

import numpy as np
from ase import Atoms

from ..._geom_pbc import (
    apply_reduced_basis_mic,
    frac_to_cart,
    resolve_reduced_periodic_basis,
)
from ..._utils import cell_has_volume
from ...config import AdsorptionConfig
from .. import geometry as geom
from .._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _CONTACT_SHELL_MARGIN_ANGSTROM,
    _DISTANCE_RECOVERY_XY_ATTEMPTS,
    _DISTANCE_ZERO_EPS,
    _FRAME_PROJECTION_TIE_EPS,
    _GEOM_TOL_TINY,
    _RECOVERY_INPLANE_PENETRATION_DOT,
    _RECOVERY_NORMAL_PENETRATION_WINDOW_FACTOR,
    _SPLITMIX64_MASK,
    _SPLITMIX64_MUL1,
    _SPLITMIX64_MUL2,
    _VECTOR_NORM_EPS,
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
    pair_thresholds,
    radii_or_cached,
    valid_radii_array,
)
from ..occupancy import incoming_inplane_radius
from ..site_coords import _slab_normal, _wrapped_slab_fractional
from .checks import (
    _config_mixed_thresholds,
    _ensure_slab_distance_scratch,
    _saturation_exclude_count,
    _scratch_all_fixed_syms_and_cov,
    _scratch_all_fixed_vdw,
    _scratch_pre_ads_syms,
    _validate_posed_adsorbate,
)
from .context import (
    _PlacementContext,
    _PoseBatchCache,
    com_z_offset,
    default_slab_normal,
    pose_cache_cell,
    pose_cache_mol_radii,
    resolve_pose_cache_mol_radii,
)
from .height import _resolved_xy_recovery_bounds, _z_fraction_from_com_height


def _recover_z_offset(ctx: _PlacementContext, z_abs: float) -> float:
    """Recover COM height above the surface reference from absolute placement."""
    pose = ctx.pose
    return com_z_offset(
        np.array([pose.x_abs, pose.y_abs, z_abs], dtype=float),
        normal=ctx.normal,
        surface_ref=ctx.surface_ref,
        radial_origin=ctx.radial_origin,
    )


_CLASH_DESCENT_REASONS = frozenset({"adsorbate_overlap", "vdw_overlap", "too_close"})
_HEIGHT_RECOVERY_REASONS = frozenset(
    {
        "too_close",
        "too_far",
        "contact_distance_too_large",
        "insufficient_contact_atoms",
        "vdw_overlap",
    }
)


def _cached_inplane_footprint(
    adsorbate: Atoms,
    pose_cache: _PoseBatchCache | None,
    conformer_index: int,
    footprint_scale: float,
) -> float:
    """Return cached or freshly computed in-plane adsorbate footprint radius."""
    if pose_cache is None:
        return incoming_inplane_radius(adsorbate, footprint_scale=footprint_scale)
    fp_key = (conformer_index, footprint_scale)
    with pose_cache.lock:
        cached = pose_cache.inplane_radii.get(fp_key)
    if cached is not None:
        return cached
    footprint = incoming_inplane_radius(adsorbate, footprint_scale=footprint_scale)
    with pose_cache.lock:
        pose_cache.inplane_radii.setdefault(fp_key, footprint)
    return footprint


def _ctx_z_span(ctx: _PlacementContext) -> float:
    """Feasible normal-direction height window width (Å) for *ctx*."""
    if ctx.com_lo is not None and ctx.com_hi is not None:
        return max(0.0, float(ctx.com_hi) - float(ctx.com_lo))
    return max(0.0, float(ctx.z_base_hi - ctx.z_base_lo))


def _placement_normal(ctx: _PlacementContext, slab: Atoms) -> np.ndarray:
    """Return unit normal used for height/lateral recovery (site frame)."""
    raw = np.asarray(ctx.normal, dtype=float)
    nrm = float(np.linalg.norm(raw))
    if nrm > _VECTOR_NORM_EPS:
        return raw / nrm
    return default_slab_normal(
        np.asarray(slab.get_positions(), dtype=float),
        np.asarray(slab.get_cell(), dtype=float),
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
    mol_radii: np.ndarray | None = None,
    pairwise_distances: np.ndarray | None = None,
) -> tuple[float, float, float | None]:
    """Return ``(actual_min, max_penetration, signed_n_dot)`` for the worst/nearest pair."""
    exclude_n = _saturation_exclude_count(slab, slab_for_sites)
    mol_pos, slab_pos, mol_syms, slab_syms, cell, pbc, dists = (
        geom._mol_slab_contact_arrays(
            adsorbate,
            slab,
            material_type=material_type,
            exclude_slab_atoms=exclude_n,
            pairwise_distances=pairwise_distances,
            slab_scratch=slab_scratch,
        )
    )
    if dists.size == 0:
        return float("inf"), 0.0, None
    radius_kind: RadiusKind = "vdw" if use_vdw else "covalent"
    cached_slab_r = (
        None
        if slab_scratch is None
        else (slab_scratch.slab_vdw_r if use_vdw else slab_scratch.slab_cov_r)
    )
    mol_r = radii_or_cached(mol_syms, mol_radii, kind=radius_kind)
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


def _height_nudge_sign(
    ctx: _PlacementContext,
    height_mode: str,
    n_hat: np.ndarray,
    n_dot: float | None,
    com_h: float,
    com_lo: float,
) -> float | None:
    """Signed direction along ``n_hat`` (away on ``too_close``, toward otherwise).

    Returns ``None`` when an overhead collision (``n_dot > 0``) requires pushing
    downward but ``com_h`` is already at ``com_lo``, so recovery skips height
    nudging instead of driving into the overhead obstacle.
    """
    push_away = height_mode in ("too_close", "vdw_overlap")
    dir_sign = 1.0 if push_away else -1.0
    if ctx.site is not None and ctx.site.kind == "void":
        if n_dot is not None and abs(n_dot) > _DISTANCE_ZERO_EPS:
            return (-1.0 if n_dot > 0.0 else 1.0) * dir_sign
        if push_away:
            void_centre_h = float(np.dot(np.asarray(ctx.site.xyz, dtype=float), n_hat))
            return 1.0 if com_h < void_centre_h - _DISTANCE_ZERO_EPS else -1.0
        return -1.0
    if n_dot is not None and n_dot > _DISTANCE_ZERO_EPS:
        if push_away and com_h <= com_lo + _DISTANCE_ZERO_EPS:
            return None
        return -dir_sign
    return dir_sign


def _approach_step_along_normal(
    actual: float, target: float, n_dot: float | None
) -> float:
    """Return normal translation to bring an oblique pair from *actual* inside *target*."""
    if n_dot is None:
        return (actual - target) + _CONTACT_CLEARANCE_PAD_ANGSTROM
    z_comp = actual * abs(n_dot)
    lat_sq = max(0.0, actual * actual - z_comp * z_comp)
    if lat_sq < target * target:
        return (
            z_comp
            - math.sqrt(target * target - lat_sq)
            + _CONTACT_CLEARANCE_PAD_ANGSTROM
        )
    return z_comp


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
    mol_cov_r: np.ndarray | None = None,
    pairwise_distances: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | None:
    """One signed height nudge along the placement normal; None if nothing to fix."""
    pose = ctx.pose
    origin = np.array([pose.x_abs, pose.y_abs, float(pose.z_abs)], dtype=float)
    n_hat = _placement_normal(ctx, slab)
    com_h = float(np.dot(origin, n_hat))
    com_lo, com_nominal, com_hi = ctx.com_lo, ctx.com_nominal, ctx.com_hi
    if com_lo is None or com_nominal is None or com_hi is None:
        # Replay / synthetic contexts without a cached interval: symmetric window
        # around the posed COM so nudges and z_fraction remain inverses.
        z_span = _ctx_z_span(ctx)
        if z_span <= _DISTANCE_ZERO_EPS:
            return None
        half = 0.5 * z_span
        com_lo, com_nominal, com_hi = com_h - half, com_h, com_h + half
    com_lo_f, com_nom_f, com_hi_f = float(com_lo), float(com_nominal), float(com_hi)
    if com_hi_f + _DISTANCE_ZERO_EPS < com_lo_f:
        return None

    if height_mode == "insufficient_contact_atoms":
        if com_h <= com_lo_f + _DISTANCE_ZERO_EPS:
            return None
        min_contacts = max(
            int(config.min_contact_atoms),
            2 if config.require_multiple_contact else 0,
        )
        if len(adsorbate) < min_contacts or min_contacts <= 0:
            return None
        exclude_n = _saturation_exclude_count(slab, slab_for_sites)
        _mp, _sp, mol_syms, slab_syms, _cell, _pbc, dists = (
            geom._mol_slab_contact_arrays(
                adsorbate,
                slab,
                material_type=ctx.mat_type,
                exclude_slab_atoms=exclude_n,
                pairwise_distances=pairwise_distances,
                slab_scratch=slab_scratch,
            )
        )
        if dists.size == 0 or dists.shape[0] < min_contacts:
            return None
        mol_r = radii_or_cached(mol_syms, mol_cov_r, kind="covalent")
        slab_r = radii_or_cached(
            slab_syms,
            None if slab_scratch is None else slab_scratch.slab_cov_r,
            kind="covalent",
        )
        thresh = pair_thresholds(mol_r, slab_r, float(config.contact_covalent_scale))
        gap = dists - thresh
        best_j = np.argmin(gap, axis=1)
        per_atom_shortfall = gap[np.arange(dists.shape[0]), best_j]
        nth_mol = int(
            np.argpartition(per_atom_shortfall, min_contacts - 1)[min_contacts - 1]
        )
        nth_shortfall = float(per_atom_shortfall[nth_mol])
        if nth_shortfall <= _DISTANCE_ZERO_EPS:
            return None
        nth_slab = int(best_j[nth_mol])
        pair_vec = np.asarray(_sp[nth_slab], dtype=float) - np.asarray(
            _mp[nth_mol], dtype=float
        )
        basis = resolve_reduced_periodic_basis(_cell, _pbc)
        if basis is not None:
            pair_vec = apply_reduced_basis_mic(pair_vec.reshape(1, 3), basis)[0]
        pair_hat = geom.unit_normal(pair_vec, fallback=None)
        pair_n_dot: float | None = (
            float(np.dot(pair_hat, n_hat))
            if float(np.linalg.norm(pair_hat)) > _VECTOR_NORM_EPS
            else None
        )
        step = _approach_step_along_normal(
            float(dists[nth_mol, nth_slab]),
            float(thresh[nth_mol, nth_slab]),
            pair_n_dot,
        )
        n_dot = pair_n_dot
    else:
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
                use_vdw=(height_mode == "vdw_overlap"),
                mol_radii=mol_cov_r if height_mode != "vdw_overlap" else None,
                pairwise_distances=pairwise_distances,
            )
        if height_mode in ("too_close", "vdw_overlap"):
            if max_pen <= _DISTANCE_ZERO_EPS:
                return None
            # Project radial shortfall onto n_hat (convexity guarantees d_new > allowed
            # in one nudge for collinear and oblique contacts) and add clearance pad.
            denom = (
                max(abs(n_dot), _RECOVERY_INPLANE_PENETRATION_DOT)
                if n_dot is not None
                else 1.0
            )
            step = (max_pen / denom) + _CONTACT_CLEARANCE_PAD_ANGSTROM
        else:
            target = (
                float(config.max_closest_approach)
                if height_mode == "contact_distance_too_large"
                else (
                    None
                    if config.max_initial_distance is None
                    else float(config.max_initial_distance)
                )
            )
            if target is None or actual - target <= _DISTANCE_ZERO_EPS:
                return None
            step = _approach_step_along_normal(actual, target, n_dot)
    sign = _height_nudge_sign(ctx, height_mode, n_hat, n_dot, com_h, com_lo_f)
    if sign is None:
        return None
    new_com_h = float(min(com_hi_f, max(com_lo_f, com_h + sign * step)))
    clipped_center = origin + (new_com_h - com_h) * n_hat
    return clipped_center, _z_fraction_from_com_height(
        new_com_h, com_lo_f, com_nom_f, com_hi_f
    )


def _xy_recovery_offsets(
    config: AdsorptionConfig,
    *,
    placement_index: int,
    site_index: int,
) -> list[tuple[float, float]]:
    """Deterministic in-plane recovery offsets within configured XY ranges."""
    bounds = _resolved_xy_recovery_bounds(config)
    if bounds is None:
        return []
    x_lo, x_hi, y_lo, y_hi = bounds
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


def _wrap_aligned_slab_center(
    center: np.ndarray,
    ctx: _PlacementContext,
    slab: Atoms,
    n_hat: np.ndarray,
    pose_cache: _PoseBatchCache | None = None,
) -> np.ndarray:
    """Wrap slab in-plane coordinates when *n_hat* aligns with the slab normal.

    Preserves ``dot(center, n_hat) - surface_ref`` for ``_recover_z_offset``;
    tilted/stepped slab sites and 3D-PBC porous coordinates stay unwrapped.
    """
    arr = np.asarray(center, dtype=float)
    if ctx.mat_type == "slab":
        cell = pose_cache_cell(pose_cache, slab)
        if (
            cell_has_volume(cell)
            and float(np.linalg.norm(np.cross(n_hat, _slab_normal(cell))))
            <= _FRAME_PROJECTION_TIE_EPS
        ):
            wrapped = frac_to_cart(_wrapped_slab_fractional(arr, cell), cell)
            if (
                abs(float(np.dot(wrapped - arr, n_hat)))
                <= _FRAME_PROJECTION_TIE_EPS
                * max(1.0, float(np.linalg.norm(wrapped - arr)))
                + _GEOM_TOL_TINY
            ):
                return wrapped
    return arr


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
    return _wrap_aligned_slab_center(shifted, ctx, slab, n_hat, pose_cache)


def _set_adsorbate_at_center(
    adsorbate: Atoms, rotated_pos: np.ndarray, center: np.ndarray
) -> None:
    """Translate COM-centred *rotated_pos* so the COM sits at *center*."""
    adsorbate.set_positions(
        np.asarray(rotated_pos, dtype=float)
        + np.asarray(center, dtype=float).reshape(3)
    )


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
    mol_cov_r: np.ndarray | None = None,
    mol_vdw_r: np.ndarray | None = None,
    initial_dists: np.ndarray | None = None,
    _scratch_verified: bool = False,
) -> tuple[_PlacementContext, str | None]:
    """Attempt one analytic height nudge, then clash descent (or XY jitter)."""
    if fail_reason not in RECOVERABLE_DISTANCE_REASONS:
        return ctx, fail_reason

    pose = ctx.pose
    origin = np.array([pose.x_abs, pose.y_abs, float(pose.z_abs)], dtype=float)
    work_zf, work_center = float(pose.z_fraction), origin.copy()
    last_reason: str | None = fail_reason
    n_hat = _placement_normal(ctx, slab)
    ci = int(pose.conformer_index)
    mol_syms = adsorbate.get_chemical_symbols()
    mol_cov_r = resolve_pose_cache_mol_radii(
        mol_syms, pose_cache, ci, "covalent", precomputed=mol_cov_r, store=True
    )

    def _fail(reason: str | None) -> tuple[_PlacementContext, str | None]:
        _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, origin)
        return ctx, reason

    def _try(
        center: np.ndarray, z_fraction: float
    ) -> tuple[_PlacementContext, str | None]:
        _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, center)
        reason = _validate_posed_adsorbate(
            adsorbate,
            slab,
            config,
            slab_for_sites=slab_for_sites,
            material_type=ctx.mat_type,
            slab_scratch=slab_scratch,
            mol_cov_r=mol_cov_r,
            mol_vdw_r=mol_vdw_r,
            _scratch_verified=_scratch_verified,
        )
        if reason is not None:
            return ctx, reason
        return (
            dataclasses.replace(
                ctx,
                pose=dataclasses.replace(
                    pose,
                    x_abs=float(center[0]),
                    y_abs=float(center[1]),
                    z_abs=float(center[2]),
                    z_fraction=float(z_fraction),
                ),
            ),
            None,
        )

    _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, origin)
    height_shift: tuple[np.ndarray, float] | None = None
    if fail_reason in _HEIGHT_RECOVERY_REASONS:
        use_vdw = fail_reason == "vdw_overlap"
        pen_mol_r = (
            (
                mol_vdw_r
                if mol_vdw_r is not None
                else pose_cache_mol_radii(pose_cache, ci, len(mol_syms), kind="vdw")
            )
            if use_vdw
            else mol_cov_r
        )
        actual, max_pen, signed_dot = _contact_penetration_detail(
            adsorbate,
            slab,
            config,
            material_type=ctx.mat_type,
            slab_scratch=slab_scratch,
            slab_for_sites=slab_for_sites,
            normal=n_hat,
            use_vdw=use_vdw,
            mol_radii=pen_mol_r,
            pairwise_distances=initial_dists,
        )
        abs_dot = (
            1.0
            if signed_dot is None and max_pen > _DISTANCE_ZERO_EPS
            else (None if signed_dot is None else abs(signed_dot))
        )
        z_span = _ctx_z_span(ctx)
        # Deep normal penetration: skip clash descent (floor narrow z_span so
        # tight pore/max_initial_distance windows still allow lateral rescue).
        if (
            fail_reason == "too_close"
            and z_span >= _WALL_SHELL_MIN_GAP_ANGSTROM
            and max_pen > _RECOVERY_NORMAL_PENETRATION_WINDOW_FACTOR * z_span
            and abs_dot is not None
            and abs_dot >= _RECOVERY_INPLANE_PENETRATION_DOT
        ):
            return ctx, "too_close"
        # Mostly in-plane penetration -> clash/XY, not height nudge.
        if not (
            fail_reason in ("too_close", "vdw_overlap")
            and max_pen > _DISTANCE_ZERO_EPS
            and abs_dot is not None
            and abs_dot < _RECOVERY_INPLANE_PENETRATION_DOT
        ):
            height_shift = _analytic_height_recovery(
                ctx,
                adsorbate,
                slab,
                config,
                fail_reason,
                slab_for_sites=slab_for_sites,
                slab_scratch=slab_scratch,
                penetration=(actual, max_pen),
                signed_dot=signed_dot,
                mol_cov_r=mol_cov_r,
                pairwise_distances=initial_dists,
            )

    if (
        height_shift is not None
        and float(np.linalg.norm(height_shift[0] - origin)) > _DISTANCE_ZERO_EPS
    ):
        work_center, work_zf = height_shift
        ctx_out, last_reason = _try(work_center, work_zf)
        if last_reason is None:
            return ctx_out, None
        if last_reason not in RECOVERABLE_DISTANCE_REASONS:
            return _fail(last_reason)

    if config.placement_clash_descent and last_reason in _CLASH_DESCENT_REASONS:
        assert last_reason is not None
        ctx_out, last_reason = _try_clash_descent_recovery(
            ctx,
            adsorbate,
            slab,
            config,
            last_reason,
            work_center,
            work_zf,
            slab_for_sites,
            pose_cache,
            slab_scratch,
            n_hat,
            mol_cov_r,
            mol_vdw_r=mol_vdw_r,
            scratch_verified=_scratch_verified,
        )
        if last_reason is None:
            return ctx_out, None
        if (
            last_reason in _CLASH_DESCENT_REASONS
            or last_reason not in RECOVERABLE_DISTANCE_REASONS
        ):
            return _fail(last_reason)

    for dx, dy in _xy_recovery_offsets(
        config, placement_index=pose.placement_index, site_index=pose.site_index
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
        ctx_out, last_reason = _try(center, work_zf)
        if last_reason is None:
            return ctx_out, None
        if last_reason not in RECOVERABLE_DISTANCE_REASONS:
            return _fail(last_reason)
    return _fail(last_reason)


def _try_clash_descent_recovery(
    ctx: _PlacementContext,
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    fail_reason: str,
    work_center: np.ndarray,
    work_zf: float,
    slab_for_sites: Atoms | None,
    pose_cache: _PoseBatchCache | None,
    slab_scratch: geom._SlabDistanceScratch | None,
    n_hat: np.ndarray,
    mol_cov_r: np.ndarray | None,
    *,
    mol_vdw_r: np.ndarray | None = None,
    scratch_verified: bool = False,
) -> tuple[_PlacementContext, str | None]:
    """Attempt bounded rigid-body clash descent; return updated ctx or last reason."""
    enforce_vdw = fail_reason == "vdw_overlap" or bool(config.reject_vdw_overlaps)
    if (
        not scratch_verified
        or slab_scratch is None
        or (enforce_vdw and _scratch_all_fixed_vdw(slab_scratch) is None)
    ):
        _, slab_scratch = _ensure_slab_distance_scratch(
            slab, slab_for_sites, ctx.mat_type, slab_scratch, include_vdw=enforce_vdw
        )
    ci = int(ctx.pose.conformer_index)
    mol_syms = adsorbate.get_chemical_symbols()
    footprint = _cached_inplane_footprint(
        adsorbate, pose_cache, ci, float(config.occupancy_footprint_scale)
    )
    moving_cov_r = resolve_pose_cache_mol_radii(
        mol_syms, pose_cache, ci, "covalent", precomputed=mol_cov_r, store=True
    )
    if moving_cov_r.size == 0:
        return ctx, "empty_geometry"
    moving_vdw_r = (
        resolve_pose_cache_mol_radii(
            mol_syms, pose_cache, ci, "vdw", precomputed=mol_vdw_r, store=True
        )
        if enforce_vdw
        else None
    )
    x_range, y_range, dz_sym = clash_bounds_for_adsorbate(
        adsorbate,
        config,
        z_window=_ctx_z_span(ctx),
        footprint_radius=footprint,
        moving_radii=moving_cov_r,
    )
    dz_bound: float | tuple[float, float] = dz_sym
    work_arr = np.asarray(work_center, dtype=float)
    if (
        ctx.com_lo is not None
        and ctx.com_hi is not None
        and not (
            ctx.site is not None
            and ctx.site.kind == "void"
            and abs(float(ctx.com_hi) - float(ctx.com_lo)) <= _DISTANCE_ZERO_EPS
        )
    ):
        cur_h = float(np.dot(work_arr, n_hat))
        z_lo_delta = float(ctx.com_lo) - cur_h
        dz_bound = (z_lo_delta, max(z_lo_delta, float(ctx.com_hi) - cur_h))
    max_dz = (
        max(abs(dz_bound[0]), abs(dz_bound[1]))
        if isinstance(dz_bound, tuple)
        else abs(float(dz_bound))
    )
    max_shift = math.hypot(
        max(abs(float(x_range[0])), abs(float(x_range[1]))),
        max(abs(float(y_range[0])), abs(float(y_range[1]))),
        max_dz,
    )
    mol_extent = (
        float(np.max(np.linalg.norm(np.asarray(ctx.rotated_pos, dtype=float), axis=1)))
        if len(ctx.rotated_pos) > 0
        else 0.0
    )
    all_fixed_syms, all_fixed_cov_r = _scratch_all_fixed_syms_and_cov(
        slab_scratch, slab
    )
    all_fixed_vdw_r = _scratch_all_fixed_vdw(slab_scratch) if enforce_vdw else None
    max_thresh = max_pair_gate(
        mol_syms,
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
        fixed_vdw_radii=all_fixed_vdw_r,
    )
    cutoff = mol_extent + max_shift + max_thresh + _CONTACT_SHELL_MARGIN_ANGSTROM
    fixed_pos, fixed_cov_r, n_substrate, fixed_vdw_r = _clash_recovery_fixed_cloud(
        slab, slab_scratch, work_arr, enforce_vdw, cutoff
    )
    if fixed_pos is None or fixed_cov_r is None or n_substrate is None:
        return ctx, fail_reason
    use_vdw = enforce_vdw and len(fixed_pos) > 0
    thresholds = _config_mixed_thresholds(
        moving_cov_r,
        fixed_cov_r,
        n_substrate=int(n_substrate),
        config=config,
        enforce_vdw=use_vdw,
        moving_vdw_radii=moving_vdw_r if use_vdw else None,
        fixed_vdw_radii=fixed_vdw_r,
    )
    site_frame = geom.compute_surface_site_frame(
        n_hat,
        tangent_basis=ctx.site.tangent_basis if ctx.site is not None else None,
    )
    new_pos, az_delta, ok = resolve_rigid_clash(
        adsorbate,
        fixed_pos,
        fixed_cov_r,
        origin=work_arr,
        site_frame=site_frame,
        cell=slab_scratch.cell,
        pbc=slab_scratch.pbc,
        config=config,
        thresholds=thresholds,
        bounds=(x_range, y_range, dz_bound),
        moving_radii=moving_cov_r,
    )
    if not ok:
        return ctx, fail_reason

    adsorbate.set_positions(new_pos)
    last_reason = _validate_posed_adsorbate(
        adsorbate,
        slab,
        config,
        slab_for_sites=slab_for_sites,
        material_type=ctx.mat_type,
        slab_scratch=slab_scratch,
        mol_cov_r=moving_cov_r,
        mol_vdw_r=moving_vdw_r,
        _scratch_verified=True,
    )
    if last_reason is not None:
        _set_adsorbate_at_center(adsorbate, ctx.rotated_pos, work_center)
        return ctx, last_reason

    new_center = np.mean(new_pos, axis=0)
    wrapped_center = _wrap_aligned_slab_center(new_center, ctx, slab, n_hat, pose_cache)
    shift = wrapped_center - new_center
    if float(np.linalg.norm(shift)) > _DISTANCE_ZERO_EPS:
        new_pos = new_pos + shift
        new_center = wrapped_center
        adsorbate.set_positions(new_pos)
    new_zf = (
        _z_fraction_from_com_height(
            float(np.dot(new_center, n_hat)),
            float(ctx.com_lo),
            float(ctx.com_nominal),
            float(ctx.com_hi),
        )
        if ctx.com_lo is not None
        and ctx.com_nominal is not None
        and ctx.com_hi is not None
        else float(work_zf)
    )
    pose = ctx.pose
    quat_w, quat_x, quat_y, quat_z = compose_quaternion_with_azimuth(
        (pose.quat_w, pose.quat_x, pose.quat_y, pose.quat_z), az_delta, n_hat
    )
    new_pose = dataclasses.replace(
        pose,
        x_abs=float(new_center[0]),
        y_abs=float(new_center[1]),
        z_abs=float(new_center[2]),
        z_fraction=float(new_zf),
        azimuth_deg=(
            float(pose.azimuth_deg)
            if az_delta is None
            else (float(pose.azimuth_deg) + float(az_delta)) % 360.0
        ),
        quat_w=quat_w,
        quat_x=quat_x,
        quat_y=quat_y,
        quat_z=quat_z,
    )
    return dataclasses.replace(
        ctx, pose=new_pose, rotated_pos=new_pos - new_center
    ), None


def _spherical_mic_mask(
    origin: np.ndarray,
    positions: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: list[bool],
    cutoff: float,
) -> np.ndarray:
    """Boolean mask of *positions* within MIC distance *cutoff* of *origin*."""
    pos_arr = np.asarray(positions, dtype=float)
    if pos_arr.size == 0:
        return np.zeros(0, dtype=bool)
    dists = geom._mol_slab_pairwise_distances(
        np.asarray(origin, dtype=float).reshape(1, 3),
        pos_arr,
        cell,
        pbc,
    ).reshape(-1)
    return dists <= float(cutoff)


def cull_fixed_cloud_within_radius(
    origin: np.ndarray,
    fixed_pos: np.ndarray,
    fixed_cov_radii: np.ndarray,
    *,
    n_substrate: int,
    cell: np.ndarray,
    pbc: list[bool],
    cutoff: float,
    fixed_vdw_radii: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
    """Cull *fixed_pos* to atoms within MIC *cutoff* of *origin*, updating *n_substrate*."""
    pos_arr = np.asarray(fixed_pos, dtype=float)
    cov_arr = np.asarray(fixed_cov_radii, dtype=float).reshape(-1)
    n_fixed = len(pos_arr)
    n_sub = max(0, min(int(n_substrate), n_fixed))
    if n_fixed == 0:
        vdw_empty = np.empty(0, dtype=float) if fixed_vdw_radii is not None else None
        return pos_arr.reshape(0, 3), cov_arr, 0, vdw_empty
    near = _spherical_mic_mask(origin, pos_arr, cell=cell, pbc=pbc, cutoff=cutoff)
    new_n_sub = int(np.count_nonzero(near[:n_sub]))
    culled_vdw = (
        np.asarray(fixed_vdw_radii, dtype=float).reshape(-1)[near]
        if fixed_vdw_radii is not None
        else None
    )
    return pos_arr[near], cov_arr[near], new_n_sub, culled_vdw


def _clash_recovery_fixed_cloud(
    slab: Atoms,
    slab_scratch: geom._SlabDistanceScratch,
    ads_com: np.ndarray,
    use_vdw: bool,
    neighbor_cutoff: float,
) -> tuple[np.ndarray | None, np.ndarray | None, int | None, np.ndarray | None]:
    """Return nearby ``(positions, cov_radii, n_substrate, fixed_vdw_radii)``."""
    fixed_chunks: list[np.ndarray] = []
    radius_chunks: list[np.ndarray] = []
    vdw_chunks: list[np.ndarray] = []
    cutoff = float(neighbor_cutoff)
    n_substrate = 0

    def _nearby_mask(positions: np.ndarray) -> np.ndarray:
        return _spherical_mic_mask(
            ads_com,
            positions,
            cell=slab_scratch.cell,
            pbc=slab_scratch.pbc,
            cutoff=cutoff,
        )

    def _masked_radii(
        syms_src: list[str],
        cached: np.ndarray | None,
        mask: np.ndarray,
        kind: RadiusKind,
    ) -> np.ndarray:
        if cached is not None and len(cached) == len(mask):
            sub = valid_radii_array(
                np.asarray(cached, dtype=float)[mask], int(np.count_nonzero(mask))
            )
            if sub is not None:
                return sub
        filtered_syms = [s for s, keep in zip(syms_src, mask, strict=True) if keep]
        return radii_or_cached(filtered_syms, None, kind=kind)

    near = _nearby_mask(slab_scratch.slab_pos)
    if np.any(near):
        n_substrate = int(np.count_nonzero(near))
        fixed_chunks.append(slab_scratch.slab_pos[near])
        radius_chunks.append(
            _masked_radii(
                slab_scratch.slab_syms, slab_scratch.slab_cov_r, near, "covalent"
            )
        )
        if use_vdw:
            vdw_chunks.append(
                _masked_radii(
                    slab_scratch.slab_syms, slab_scratch.slab_vdw_r, near, "vdw"
                )
            )

    if slab_scratch.pre_ads_pos is not None and slab_scratch.pre_ads_pos.size:
        near_pre = _nearby_mask(slab_scratch.pre_ads_pos)
        if np.any(near_pre):
            pre_syms = _scratch_pre_ads_syms(slab_scratch, slab)
            fixed_chunks.append(slab_scratch.pre_ads_pos[near_pre])
            radius_chunks.append(
                _masked_radii(
                    pre_syms,
                    slab_scratch.pre_ads_cov_r,
                    near_pre,
                    "covalent",
                )
            )
            if use_vdw:
                vdw_chunks.append(
                    _masked_radii(
                        pre_syms,
                        slab_scratch.pre_ads_vdw_r,
                        near_pre,
                        "vdw",
                    )
                )

    if not fixed_chunks:
        return None, None, None, None
    return (
        np.vstack(fixed_chunks),
        np.concatenate(radius_chunks),
        n_substrate,
        np.concatenate(vdw_chunks) if (use_vdw and vdw_chunks) else None,
    )
