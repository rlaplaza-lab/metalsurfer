"""Height intervals, contact shells, and surface-reference resolution."""

import logging
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from ase import Atoms

from ..._geom_pbc import (
    minimum_image_cartesian_delta,
    project_out_normal,
    reciprocal_plane_spacings,
    resolve_reduced_periodic_basis,
    slab_normal,
)
from ..._numeric_defaults import DEFAULT_PLACEMENT_XY_RANGE
from ..._utils import cell_has_volume
from ...config import AdsorptionConfig
from ...models import PlacementSpec
from .. import geometry as geom
from .._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _CONTACT_SHELL_MARGIN_ANGSTROM,
    _DISTANCE_ZERO_EPS,
    _FRAME_PROJECTION_TIE_EPS,
    _GRID_AXIS_KEY_DECIMALS,
    _PBC3D_WALL_TRAVEL_GAP_FACTOR,
    _ROOF_CONE_SLOPE,
    _ROOF_CONE_WORK_FRACTION,
    _VECTOR_NORM_EPS,
    _VOID_DEFAULT_CLEARANCE_ANGSTROM,
    _WALL_SHELL_MIN_GAP_ANGSTROM,
    _WALL_VDW_Z_FRACTION,
    _WALL_Z_FRACTIONS,
    _Z_FRACTION_NOMINAL,
    _Z_FRACTIONS,
)
from .._material import material_aware_pbc
from ..cutoffs import (
    max_pair_gate,
    pair_thresholds,
    radii_or_cached,
    tabulated_radii,
    within_cutoff,
)
from ..site_coords import (
    _basis_image_offsets,
    _periodic_image_offsets,
    _slab_cell_for_2d_pbc,
    mic_support_positions,
)
from ..site_types import Site
from .checks import _config_mixed_thresholds
from .context import _HeightInterval, default_slab_normal

logger = logging.getLogger(__name__)


def _com_hi_for_vdw_landing(nominal: float, landing: float) -> float:
    """Choose ``com_hi`` so ``z_fraction`` 0.9 lands on *landing*."""
    z0 = float(_WALL_Z_FRACTIONS[0])
    frac = (float(_WALL_VDW_Z_FRACTION) - z0) / (1.0 - z0)
    gap = max(0.0, float(landing) - float(nominal))
    return float(nominal) + gap / frac


def _void_half_width_for_wall_step(gap: float) -> float:
    """Half-width whose first void ``z_fraction`` step matches the wall step."""
    z0 = float(_WALL_Z_FRACTIONS[0])
    wall_step_frac = float(_WALL_Z_FRACTIONS[1]) - z0
    wall_full_frac = float(_WALL_VDW_Z_FRACTION) - z0
    wall_step = (wall_step_frac / wall_full_frac) * max(float(gap), 0.0)
    void_step_frac = float(_Z_FRACTIONS[1] - _Z_FRACTIONS[0])
    return wall_step / (2.0 * void_step_frac)


def _height_interval_family_key(spec: PlacementSpec) -> tuple:
    """Canonical rounded family key shared by sibling ``z_fraction`` values."""
    return (
        int(spec.conformer_index),
        str(spec.orientation_type),
        int(spec.site_index),
        round(float(spec.tilt_deg), _GRID_AXIS_KEY_DECIMALS),
        round(float(spec.azimuth_deg), _GRID_AXIS_KEY_DECIMALS),
        round(float(spec.azimuth_in_plane_deg), _GRID_AXIS_KEY_DECIMALS),
        bool(spec.face_flip),
        None if spec.en_atom_index is None else int(spec.en_atom_index),
    )


def _com_height_from_z_fraction(
    zf: float, lo: float, nominal: float, hi: float
) -> float:
    """Map unit ``z_fraction`` onto *[lo, hi]* with ``_Z_FRACTION_NOMINAL`` at *nominal*."""
    z = float(zf)
    z0 = _Z_FRACTION_NOMINAL
    if z <= z0:
        return float(lo + (z / z0) * (nominal - lo))
    return float(nominal + ((z - z0) / (1.0 - z0)) * (hi - nominal))


def _z_fraction_from_com_height(
    com_h: float, lo: float, nominal: float, hi: float
) -> float:
    """Inverse of :func:`_com_height_from_z_fraction` (``_Z_FRACTION_NOMINAL`` at *nominal*)."""
    h = float(com_h)
    z0 = _Z_FRACTION_NOMINAL
    lo_f, nom_f, hi_f = float(lo), float(nominal), float(hi)
    if abs(hi_f - lo_f) <= _DISTANCE_ZERO_EPS:
        return z0
    if h <= nom_f:
        span = nom_f - lo_f
        if span <= _DISTANCE_ZERO_EPS:
            return z0
        return float(max(0.0, min(z0, z0 * (h - lo_f) / span)))
    span = hi_f - nom_f
    if span <= _DISTANCE_ZERO_EPS:
        return z0
    return float(max(z0, min(1.0, z0 + (1.0 - z0) * (h - nom_f) / span)))


def _height_above_supports(
    site: Site,
    positions: np.ndarray,
    n_hat: np.ndarray,
    *,
    fallback: float,
    cell: np.ndarray | None = None,
    pbc: list[bool] | np.ndarray | None = None,
) -> float:
    """Support-plane height along *n_hat*, or *fallback* when supports are empty."""
    if not site.slab_indices:
        return float(fallback)
    supp = mic_support_positions(
        site.xyz, positions, site.slab_indices, cell=cell, pbc=pbc
    )
    if len(supp) == 0:
        return float(fallback)
    return float(np.max(supp @ geom.unit_normal(n_hat)))


class _ContactFrame(NamedTuple):
    """MIC geometry shared by every clearance gate of one rigid pose."""

    mic_n: np.ndarray
    lateral: np.ndarray
    base_h: float
    rotated: np.ndarray
    n_hat: np.ndarray
    empty: bool


def _contact_frame(
    rotated_pos: np.ndarray,
    *,
    site_xyz: np.ndarray,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool],
) -> _ContactFrame:
    """Minimum-image mol–shell geometry at the support-plane seed."""
    n_hat = geom.unit_normal(place_normal)
    base = np.asarray(site_xyz, dtype=float)
    base_h = float(np.dot(base, n_hat))
    rotated = np.asarray(rotated_pos, dtype=float)
    slab_pos = np.asarray(slab_positions, dtype=float)
    if len(slab_pos) == 0 or len(rotated) == 0:
        return _ContactFrame(
            mic_n=np.empty((0, 0), dtype=float),
            lateral=np.empty((0, 0), dtype=float),
            base_h=base_h,
            rotated=rotated,
            n_hat=n_hat,
            empty=True,
        )
    mol_seed = rotated + base
    mic_vecs = geom._mol_slab_pairwise_mic_vectors(mol_seed, slab_pos, cell, pbc)
    mic_n = np.einsum("ijd,d->ij", mic_vecs, n_hat)
    perp = mic_vecs - mic_n[:, :, None] * n_hat.reshape(1, 1, 3)
    lateral = np.linalg.norm(perp, axis=2)
    return _ContactFrame(
        mic_n=mic_n,
        lateral=lateral,
        base_h=base_h,
        rotated=rotated,
        n_hat=n_hat,
        empty=False,
    )


def _allowed_clearances(
    symbols: Sequence[str],
    slab_symbols: Sequence[str],
    config: AdsorptionConfig,
    *,
    vdw_only: bool = False,
    n_substrate: int | None = None,
    mol_cov_r: np.ndarray | None = None,
    slab_cov_r: np.ndarray | None = None,
    mol_vdw_r: np.ndarray | None = None,
    slab_vdw_r: np.ndarray | None = None,
) -> np.ndarray:
    """Pair gates shaped ``(n_mol, n_slab)``."""
    if vdw_only:
        vdw_m = radii_or_cached(symbols, mol_vdw_r, kind="vdw")
        vdw_s = radii_or_cached(slab_symbols, slab_vdw_r, kind="vdw")
        return pair_thresholds(vdw_m, vdw_s, float(config.vdw_overlap_scale))
    cov_m = radii_or_cached(symbols, mol_cov_r, kind="covalent")
    cov_s = radii_or_cached(slab_symbols, slab_cov_r, kind="covalent")
    n_sub = (
        len(slab_symbols)
        if n_substrate is None or int(n_substrate) >= len(slab_symbols)
        else int(n_substrate)
    )
    enforce_vdw = bool(config.reject_vdw_overlaps) and len(slab_symbols) > 0
    return _config_mixed_thresholds(
        cov_m,
        cov_s,
        n_substrate=n_sub,
        config=config,
        enforce_vdw=enforce_vdw,
        moving_vdw_radii=(
            radii_or_cached(symbols, mol_vdw_r, kind="vdw") if enforce_vdw else None
        ),
        fixed_vdw_radii=(
            radii_or_cached(slab_symbols, slab_vdw_r, kind="vdw")
            if enforce_vdw
            else None
        ),
    )


def _cleared_height_intervals_from_active(
    act_n: np.ndarray,
    vert: np.ndarray,
    *,
    window: tuple[float, float],
) -> list[tuple[float, float]]:
    """Merge exclusion intervals from precomputed active normal offsets & half-spans."""
    w_lo, w_hi = float(window[0]), float(window[1])
    if w_hi < w_lo:
        return []
    starts = -act_n - vert
    ends = -act_n + vert
    keep_iv = ends > starts
    raw_intervals = sorted(
        zip(starts[keep_iv].tolist(), ends[keep_iv].tolist(), strict=True)
    )
    merged: list[tuple[float, float]] = []
    for a, b in raw_intervals:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    overlapping = [(a, b) for a, b in merged if b > w_lo and a < w_hi]
    if not overlapping:
        return [(w_lo, w_hi)]

    cleared: list[tuple[float, float]] = []
    if overlapping[0][0] >= w_lo:
        cleared.append((w_lo, overlapping[0][0]))
    for idx in range(len(overlapping) - 1):
        c_lo, c_hi = overlapping[idx][1], overlapping[idx + 1][0]
        if c_hi >= c_lo:
            cleared.append((c_lo, c_hi))
    if overlapping[-1][1] <= w_hi:
        cleared.append((overlapping[-1][1], w_hi))
    return cleared


def _active_contact_spans(
    frame: _ContactFrame,
    allowed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(work_allowed, active, act_n, act_vert)`` for overlapping pairs, or None."""
    work_allowed = np.asarray(allowed, dtype=float) + _CONTACT_CLEARANCE_PAD_ANGSTROM
    active = frame.lateral < work_allowed
    if not bool(np.any(active)):
        return None
    act_allow = work_allowed[active]
    act_lat = frame.lateral[active]
    act_n = frame.mic_n[active]
    act_vert = np.sqrt(np.maximum(0.0, act_allow * act_allow - act_lat * act_lat))
    return work_allowed, active, act_n, act_vert


def _pbc3d_max_travel(mol_extent: float, max_gate: float) -> float:
    """Maximum normal shift covered by the 3D-PBC spherical contact shell."""
    return (
        2.0 * float(mol_extent)
        + float(max_gate)
        + _PBC3D_WALL_TRAVEL_GAP_FACTOR * _WALL_SHELL_MIN_GAP_ANGSTROM
        + _CONTACT_SHELL_MARGIN_ANGSTROM
    )


def _periodic_min_spacing(cell_arr: np.ndarray, pbc_arr: np.ndarray) -> float:
    """Minimum reciprocal plane spacing over the reduced periodic basis."""
    basis = resolve_reduced_periodic_basis(cell_arr, pbc_arr)
    if basis is not None:
        spacings = reciprocal_plane_spacings(basis[0])
    elif bool(np.any(pbc_arr)) and cell_has_volume(cell_arr):
        spacings = reciprocal_plane_spacings(cell_arr[pbc_arr])
    else:
        return float("inf")
    return float(np.min(spacings)) if spacings.size > 0 else float("inf")


def _tilted_2d_pbc_sin_tilt(
    n_hat_unit: np.ndarray, cell_arr: np.ndarray, pbc_arr: np.ndarray
) -> float:
    """Return ``sin(tilt)`` between *n_hat_unit* and the 2D periodic slab normal, else 0."""
    if (
        not bool(np.any(pbc_arr))
        or bool(np.all(pbc_arr))
        or not cell_has_volume(cell_arr)
    ):
        return 0.0
    slab_n = (
        slab_normal(_slab_cell_for_2d_pbc(cell_arr, pbc_arr))
        if int(np.count_nonzero(pbc_arr)) == 2
        else slab_normal(cell_arr)
    )
    return float(np.linalg.norm(project_out_normal(n_hat_unit, slab_n)))


def _tilted_2d_pbc_expand_reach(
    n_hat_unit: np.ndarray,
    cell_arr: np.ndarray,
    pbc_arr: np.ndarray,
    mol_extent: float,
    max_gate: float,
    *,
    min_spacing: float | None = None,
) -> float:
    """Return 3D reach when a tilted 2D-slab normal approaches PBC half-span, else 0.0."""
    sin_tilt = _tilted_2d_pbc_sin_tilt(n_hat_unit, cell_arr, pbc_arr)
    if sin_tilt <= _FRAME_PROJECTION_TIE_EPS:
        return 0.0
    max_travel = _pbc3d_max_travel(mol_extent, max_gate)
    inplane_reach = float(mol_extent) + float(max_gate) + max_travel * sin_tilt
    sp = (
        _periodic_min_spacing(cell_arr, pbc_arr)
        if min_spacing is None
        else float(min_spacing)
    )
    if inplane_reach < 0.5 * sp:
        return 0.0
    return float(mol_extent) + float(max_gate) + max_travel


def _expand_pbc_contact_frame(
    rotated_pos: np.ndarray,
    *,
    site_xyz: np.ndarray,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    reach: float,
) -> tuple[_ContactFrame, np.ndarray]:
    """Build a non-periodic contact frame over periodic images within *reach*."""
    base = np.asarray(site_xyz, dtype=float)
    slab_pos = np.asarray(slab_positions, dtype=float)
    n_shell = len(slab_pos)
    if n_shell == 0:
        frame = _contact_frame(
            rotated_pos,
            site_xyz=base,
            place_normal=place_normal,
            slab_positions=slab_pos,
            cell=np.eye(3, dtype=float),
            pbc=[False, False, False],
        )
        return frame, np.empty(0, dtype=int)
    centered_slab = base + minimum_image_cartesian_delta(slab_pos - base, cell, pbc)
    basis = resolve_reduced_periodic_basis(cell, pbc)
    if basis is not None:
        offsets = _basis_image_offsets(basis[0], float(reach))
    else:
        offsets = np.asarray(
            _periodic_image_offsets(cell, pbc, float(reach)), dtype=float
        )
    ext_all = (centered_slab[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
    keep = (
        np.linalg.norm(ext_all - base, axis=1)
        <= float(reach) + _CONTACT_SHELL_MARGIN_ANGSTROM
    )
    ext_pos = ext_all[keep]
    orig_idx = np.flatnonzero(keep) % n_shell
    frame = _contact_frame(
        rotated_pos,
        site_xyz=base,
        place_normal=place_normal,
        slab_positions=ext_pos,
        cell=np.eye(3, dtype=float),
        pbc=[False, False, False],
    )
    return frame, orig_idx


def _wall_cleared_bounds_from_frame(
    frame: _ContactFrame,
    allowed: np.ndarray,
    *,
    support_plane_h: float | None = None,
    max_shift: float | None = None,
    cap_overhead: bool | None = None,
) -> tuple[float, float] | None:
    """Return ``(contact_h, upper_clear_h)`` for a wall site without wall-jumping."""
    hi_bound = float("inf") if max_shift is None else float(max_shift)
    if frame.empty:
        upper_empty = float("inf") if max_shift is None else frame.base_h + hi_bound
        return frame.base_h, upper_empty
    rel_h = frame.rotated @ frame.n_hat
    min_rel_h = float(np.min(rel_h))
    plane_delta = (
        float(support_plane_h) - frame.base_h if support_plane_h is not None else 0.0
    )
    # Anchor the search floor at min(site, support_plane) so curved NP hollows
    # (plane_delta > 0) keep their lower window while lifted plugin sites
    # (plane_delta < 0) can descend onto the support plane.
    floor_d = min(0.0, plane_delta) - min_rel_h
    d_support = plane_delta - min_rel_h

    spans = _active_contact_spans(frame, allowed)
    if spans is None:
        contact_h = float(frame.base_h + d_support) + _CONTACT_CLEARANCE_PAD_ANGSTROM
        upper_h = float("inf") if max_shift is None else frame.base_h + hi_bound
        if max_shift is not None and contact_h > upper_h + _DISTANCE_ZERO_EPS:
            return None
        return contact_h, upper_h

    work_allowed, active, act_n, act_vert = spans
    use_overhead = max_shift is not None if cap_overhead is None else bool(cap_overhead)
    if use_overhead:
        # Per-atom overhead ceiling for 3D-PBC porous walls:
        # 1. Opposite wall/roof strictly more than one contact radius above
        #    support_plane_h always caps hi_bound (prevents polyatomic piercing).
        # 2. Direct-overhead roof inside a narrow occlusion cone (> 0.5 * work
        #    above support and lateral < 0.5 * fw_above_support) blocks close roofs.
        # 3. Low side-wall overhang (< 45° from normal) caps hi_bound only when
        #    starts > d_support (genuine pocket above support, never falsely
        #    killing corrugated open-metal walls).
        starts = np.full(frame.lateral.shape, float("inf"), dtype=float)
        starts[active] = -act_n - act_vert
        fw_above_support = (rel_h[:, None] - frame.mic_n) - plane_delta
        overhead_pair = active & (
            (fw_above_support > work_allowed + _DISTANCE_ZERO_EPS)
            | (
                (
                    fw_above_support
                    > _ROOF_CONE_WORK_FRACTION * work_allowed + _DISTANCE_ZERO_EPS
                )
                & (
                    fw_above_support
                    > _ROOF_CONE_SLOPE * frame.lateral + _DISTANCE_ZERO_EPS
                )
            )
            | (
                (fw_above_support > frame.lateral + _DISTANCE_ZERO_EPS)
                & (starts > d_support + _DISTANCE_ZERO_EPS)
            )
        )
        if np.any(overhead_pair):
            hi_bound = min(hi_bound, float(np.min(starts[overhead_pair])))
    if hi_bound < floor_d:
        return None
    cleared = _cleared_height_intervals_from_active(
        act_n, act_vert, window=(floor_d, hi_bound)
    )

    # Never trap a wall pose in a sub-surface pocket beneath its own protruding
    # coordinating atom (e.g. curved nanoparticle hollows), while still capping
    # at any opposite pore wall strictly above the support plane.
    valid_wall = [(lo, hi) for lo, hi in cleared if hi > d_support + _DISTANCE_ZERO_EPS]
    for c_lo, c_hi in valid_wall:
        contact_h = float(frame.base_h + c_lo)
        if c_lo <= floor_d + _DISTANCE_ZERO_EPS:
            contact_h = float(frame.base_h + floor_d + _CONTACT_CLEARANCE_PAD_ANGSTROM)
        upper_h = float(frame.base_h + c_hi) if np.isfinite(c_hi) else float("inf")
        if contact_h <= upper_h + _DISTANCE_ZERO_EPS:
            return contact_h, upper_h
    return None


def _resolve_pbc_contact_frame(
    rotated_pos: np.ndarray,
    *,
    site_xyz: np.ndarray,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
    reach: float,
    min_spacing: float | None = None,
) -> tuple[_ContactFrame, np.ndarray | None]:
    """Build single- or multi-image contact frame depending on *reach* vs cell spacing."""
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    cell_arr = np.asarray(cell, dtype=float)
    if reach > 0.0 and bool(np.any(pbc_arr)) and cell_has_volume(cell_arr):
        sp = (
            _periodic_min_spacing(cell_arr, pbc_arr)
            if min_spacing is None
            else float(min_spacing)
        )
        if reach >= 0.5 * sp:
            return _expand_pbc_contact_frame(
                rotated_pos,
                site_xyz=site_xyz,
                place_normal=place_normal,
                slab_positions=slab_positions,
                cell=cell_arr,
                pbc=pbc_arr,
                reach=reach,
            )
    return (
        _contact_frame(
            rotated_pos,
            site_xyz=site_xyz,
            place_normal=place_normal,
            slab_positions=slab_positions,
            cell=cell_arr,
            pbc=[bool(flag) for flag in pbc_arr],
        ),
        None,
    )


class _ContactShell(NamedTuple):
    """Per-pose geometry, local substrate shell, and precomputed radii."""

    rot_arr: np.ndarray
    mol_syms: list[str]
    base: np.ndarray
    base_h: float
    n_hat: np.ndarray
    cell: np.ndarray
    pbc: list[bool]
    config: AdsorptionConfig
    pos: np.ndarray
    symbols: list[str]
    n_sub: int | None
    has_pre_ads: bool
    n_sub_val: int
    margin: float
    is_3d_pbc: bool
    cov_m: np.ndarray | None
    cov_s: np.ndarray | None
    vdw_m: np.ndarray | None
    shell_cov_r: np.ndarray | None
    shell_vdw_r: np.ndarray | None
    is_tilted_2d_pbc: bool = False
    mol_extent: float | None = None
    min_spacing: float | None = None
    max_gate: float = 0.0
    tilted_reach: float = 0.0


def _vdw_clearances_for_shell(shell: _ContactShell, base_cov: np.ndarray) -> np.ndarray:
    """Return vdW pair clearances over *shell*, preserving pre-adsorbate gates unless vdW rejection is active."""
    if (
        shell.has_pre_ads
        and not shell.config.reject_vdw_overlaps
        and shell.n_sub is not None
        and shell.n_sub < len(shell.symbols)
    ):
        vdw_mat = base_cov.copy()
        if shell.n_sub > 0:
            vdw_mat[:, : shell.n_sub] = _allowed_clearances(
                shell.mol_syms,
                shell.symbols[: shell.n_sub],
                shell.config,
                vdw_only=True,
                mol_vdw_r=shell.vdw_m,
                slab_vdw_r=(
                    None
                    if shell.shell_vdw_r is None
                    else shell.shell_vdw_r[: shell.n_sub]
                ),
            )
        return vdw_mat
    return _allowed_clearances(
        shell.mol_syms,
        shell.symbols,
        shell.config,
        vdw_only=True,
        mol_vdw_r=shell.vdw_m,
        slab_vdw_r=shell.shell_vdw_r,
    )


def _void_height_interval(
    site: Site, shell: _ContactShell, cov_allowed: np.ndarray | None
) -> tuple[float, float, float, bool]:
    """Return ``(com_lo, com_nominal, com_hi, degenerate)`` for a void site in closed form."""
    if cov_allowed is None:
        local_vdw_gap = 0.0
    else:
        if shell.config.reject_vdw_overlaps:
            # Compare vdW against the pure covalent floor (cov_allowed already has
            # max(cov, vdw) baked into fixed columns when reject_vdw_overlaps=True).
            cov_m = radii_or_cached(shell.mol_syms, shell.cov_m, kind="covalent")
            cov_s = radii_or_cached(shell.symbols, shell.shell_cov_r, kind="covalent")
            n_sub = (
                shell.n_sub
                if shell.has_pre_ads and shell.n_sub is not None
                else len(shell.symbols)
            )
            base_cov = _config_mixed_thresholds(
                cov_m, cov_s, n_substrate=n_sub, config=shell.config, enforce_vdw=False
            )
        else:
            base_cov = cov_allowed
        local_vdw_gap = float(
            np.median(_vdw_clearances_for_shell(shell, base_cov) - base_cov)
        )
    # Bound void diversity cleanly by local vdW-cov shell width and pore
    # clearance (never by un-floored wall solves that can jump by c/2).
    site_clear = (
        float(site.clearance)
        if site.clearance is not None
        else _VOID_DEFAULT_CLEARANCE_ANGSTROM
    )
    void_hi = max(
        _WALL_SHELL_MIN_GAP_ANGSTROM,
        min(_VOID_DEFAULT_CLEARANCE_ANGSTROM, site_clear),
    )
    void_gap = min(max(local_vdw_gap, _WALL_SHELL_MIN_GAP_ANGSTROM), void_hi)
    half = _void_half_width_for_wall_step(void_gap)
    base_h = shell.base_h
    probe_lo, probe_hi = float(base_h - half), float(base_h + half)
    if cov_allowed is None:
        return probe_lo, base_h, probe_hi, False

    mol_extent = (
        shell.mol_extent
        if shell.mol_extent is not None
        else float(np.max(np.linalg.norm(shell.rot_arr, axis=1)))
    )
    reach = mol_extent + float(np.max(cov_allowed)) + half
    work_frame, orig_idx = _resolve_pbc_contact_frame(
        shell.rot_arr,
        site_xyz=shell.base,
        place_normal=shell.n_hat,
        slab_positions=shell.pos,
        cell=np.asarray(shell.cell, dtype=float),
        pbc=shell.pbc,
        reach=reach,
        min_spacing=shell.min_spacing,
    )
    if work_frame.empty:
        return probe_lo, base_h, probe_hi, False
    work_allowed = cov_allowed[:, orig_idx] if orig_idx is not None else cov_allowed
    spans = _active_contact_spans(work_frame, work_allowed)
    if spans is None:
        return probe_lo, base_h, probe_hi, False
    cleared = _cleared_height_intervals_from_active(
        spans[2], spans[3], window=(-half, half)
    )
    if cleared:
        hit = next(((lo, hi) for lo, hi in cleared if lo <= 0.0 <= hi), None)
        if hit is not None:
            return float(base_h + hit[0]), base_h, float(base_h + hit[1]), False
        lo_b, hi_b = min(
            cleared, key=lambda iv: abs(iv[1]) if iv[1] < 0.0 else abs(iv[0])
        )
        nom_d = 0.5 * (lo_b + hi_b)
        return float(base_h + lo_b), float(base_h + nom_d), float(base_h + hi_b), False

    # Every shift in [-half, +half] penetrates: pick least-penetrating sample.
    samples = (-half, 0.0, half)
    lat_sq = work_frame.lateral * work_frame.lateral
    pens = [
        float(np.max(work_allowed - np.sqrt(lat_sq + (work_frame.mic_n + d) ** 2)))
        for d in samples
    ]
    best_pen = min(pens)
    d_pick = min(
        (
            d
            for d, p in zip(samples, pens, strict=True)
            if p <= best_pen + _DISTANCE_ZERO_EPS
        ),
        key=abs,
    )
    h_pick = float(base_h + d_pick)
    return h_pick, h_pick, h_pick, True


def _contact_shell_indices(
    site_xyz: np.ndarray,
    *,
    rotated_pos: np.ndarray,
    symbols: list[str],
    slab_positions: np.ndarray,
    slab_symbols: list[str],
    config: AdsorptionConfig,
    cell: np.ndarray,
    pbc: list[bool],
    place_normal: np.ndarray,
    has_pre_adsorbates: bool = False,
    mol_cov_r: np.ndarray | None = None,
    slab_cov_r: np.ndarray | None = None,
    mol_vdw_r: np.ndarray | None = None,
    slab_vdw_r: np.ndarray | None = None,
    mol_extent: float | None = None,
    min_spacing: float | None = None,
    _margin_out: list[tuple[float, bool, bool, float, float]] | None = None,
) -> np.ndarray:
    """Return substrate indices that can affect contact along *place_normal*."""

    def _ret(
        idx: np.ndarray,
        margin: float,
        is_3d: bool,
        is_tilted_2d: bool = False,
        gate: float = 0.0,
        t_reach: float = 0.0,
    ) -> np.ndarray:
        if _margin_out is not None:
            _margin_out.append((margin, is_3d, is_tilted_2d, gate, t_reach))
        return idx

    if len(slab_positions) == 0:
        return _ret(np.empty(0, dtype=int), float("inf"), False)
    rot_arr = np.asarray(rotated_pos, dtype=float)
    extent = (
        float(mol_extent)
        if mol_extent is not None
        else (
            float(np.max(np.linalg.norm(rot_arr, axis=1))) if len(rot_arr) > 0 else 0.0
        )
    )
    if not symbols or not slab_symbols:
        max_gate = float(config.min_initial_distance)
    else:
        eff_contact_ratio = (
            max(float(config.min_contact_ratio), float(config.connectivity_multiplier))
            if has_pre_adsorbates
            else float(config.min_contact_ratio)
        )
        contact_scale = (
            float(config.contact_covalent_scale)
            if (config.strict_initial_placement or config.require_multiple_contact)
            else None
        )
        have_all_r = (
            mol_cov_r is not None
            and slab_cov_r is not None
            and mol_vdw_r is not None
            and slab_vdw_r is not None
        )
        m_syms = symbols if have_all_r else list(dict.fromkeys(symbols))
        s_syms = slab_symbols if have_all_r else list(dict.fromkeys(slab_symbols))
        # Always include vdW radii in the contact-shell gate: wall vdW landing
        # heights (z_fraction=0.9) and void gap widths require vdW clearances
        # even when reject_vdw_overlaps=False.
        max_gate = max_pair_gate(
            m_syms,
            s_syms,
            min_distance=float(config.min_initial_distance),
            min_contact_ratio=eff_contact_ratio,
            connectivity_multiplier=float(config.connectivity_multiplier),
            n_substrate=len(s_syms),
            include_vdw=True,
            vdw_overlap_scale=float(config.vdw_overlap_scale),
            contact_covalent_scale=contact_scale,
            moving_cov_radii=mol_cov_r if have_all_r else None,
            fixed_cov_radii=slab_cov_r if have_all_r else None,
            moving_vdw_radii=mol_vdw_r if have_all_r else None,
            fixed_vdw_radii=slab_vdw_r if have_all_r else None,
        )
    shell_margin = max_gate + _CONTACT_SHELL_MARGIN_ANGSTROM
    radius = extent + shell_margin
    base = np.asarray(site_xyz, dtype=float).reshape(3)
    slab_pos = np.asarray(slab_positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    has_pbc = resolve_reduced_periodic_basis(cell_arr, pbc_arr) is not None
    n_hat = geom.unit_normal(place_normal)

    deltas = slab_pos - base
    if has_pbc:
        mic = minimum_image_cartesian_delta(deltas, cell_arr, pbc_arr)
        if bool(np.all(pbc_arr)):
            max_travel = _pbc3d_max_travel(extent, max_gate)
            sph_d = np.linalg.norm(mic, axis=1)
            return _ret(
                np.asarray(
                    np.nonzero(sph_d <= extent + max_gate + max_travel)[0],
                    dtype=int,
                ),
                max_gate + max_travel,
                True,
                False,
                max_gate,
            )
        lat_d = np.linalg.norm(project_out_normal(mic, n_hat), axis=1)
        is_tilted_2d = (
            _tilted_2d_pbc_sin_tilt(n_hat, cell_arr, pbc_arr)
            > _FRAME_PROJECTION_TIE_EPS
        )
        tilted_reach = (
            _tilted_2d_pbc_expand_reach(
                n_hat, cell_arr, pbc_arr, extent, max_gate, min_spacing=min_spacing
            )
            if is_tilted_2d
            else 0.0
        )
        mask = (
            (lat_d <= radius) | (np.linalg.norm(mic, axis=1) <= tilted_reach)
            if tilted_reach > 0.0
            else lat_d <= radius
        )
        return _ret(
            np.asarray(np.nonzero(mask)[0], dtype=int),
            shell_margin,
            False,
            is_tilted_2d,
            max_gate,
            tilted_reach,
        )
    lat_d = np.linalg.norm(project_out_normal(deltas, n_hat), axis=1)
    return _ret(
        np.asarray(np.nonzero(lat_d <= radius)[0], dtype=int),
        shell_margin,
        False,
        False,
        max_gate,
    )


def _wall_cleared_height_bounds(
    site: Site,
    slab_positions: np.ndarray,
    shell: _ContactShell,
    cov_allowed: np.ndarray | None,
) -> tuple[float, float, float] | None:
    """Return ``(contact_h, vdw_h, upper_clear_h)`` for a wall site, or None."""
    if cov_allowed is None:
        return shell.base_h, shell.base_h, float("inf")
    reject_vdw = bool(shell.config.reject_vdw_overlaps)
    vdw_allowed = (
        cov_allowed if reject_vdw else _vdw_clearances_for_shell(shell, cov_allowed)
    )
    support_plane_h = _height_above_supports(
        site,
        slab_positions,
        shell.n_hat,
        fallback=shell.base_h,
        cell=shell.cell,
        pbc=shell.pbc,
    )
    wall_max_shift: float | None = None
    pbc_arr = np.asarray(shell.pbc, dtype=bool).reshape(3)
    cell_arr = np.asarray(shell.cell, dtype=float)
    reach = 0.0
    if resolve_reduced_periodic_basis(cell_arr, pbc_arr) is not None:
        mol_extent = (
            shell.mol_extent
            if shell.mol_extent is not None
            else float(np.max(np.linalg.norm(shell.rot_arr, axis=1)))
        )
        max_gate = (
            shell.max_gate
            if shell.max_gate > 0.0
            else float(max(float(np.max(cov_allowed)), float(np.max(vdw_allowed))))
        )
        if bool(np.all(pbc_arr)):
            max_travel = _pbc3d_max_travel(mol_extent, max_gate)
            reach, wall_max_shift = mol_extent + max_gate + max_travel, max_travel
        elif shell.is_tilted_2d_pbc:
            reach = shell.tilted_reach
            if reach > 0.0:
                wall_max_shift = float(_pbc3d_max_travel(mol_extent, max_gate))
    wall_frame, orig_idx = _resolve_pbc_contact_frame(
        shell.rot_arr,
        site_xyz=shell.base,
        place_normal=shell.n_hat,
        slab_positions=shell.pos,
        cell=cell_arr,
        pbc=pbc_arr,
        reach=reach,
        min_spacing=shell.min_spacing,
    )
    if orig_idx is not None:
        wall_cov, wall_vdw = cov_allowed[:, orig_idx], vdw_allowed[:, orig_idx]
    else:
        wall_cov, wall_vdw = cov_allowed, vdw_allowed
    cap_overhead = bool(np.all(pbc_arr)) and cell_has_volume(cell_arr)
    contact_bounds = _wall_cleared_bounds_from_frame(
        wall_frame,
        wall_cov,
        support_plane_h=support_plane_h,
        max_shift=wall_max_shift,
        cap_overhead=cap_overhead,
    )
    if contact_bounds is None:
        return None
    contact_h, upper_clear_h = contact_bounds
    if reject_vdw:
        return contact_h, contact_h, upper_clear_h
    vdw_bounds = _wall_cleared_bounds_from_frame(
        wall_frame,
        wall_vdw,
        support_plane_h=support_plane_h,
        max_shift=wall_max_shift,
        cap_overhead=cap_overhead,
    )
    return (
        contact_h,
        (contact_h if vdw_bounds is None else vdw_bounds[0]),
        upper_clear_h,
    )


def _resolved_xy_recovery_bounds(
    config: AdsorptionConfig,
) -> tuple[float, float, float, float] | None:
    """Return ``(x_lo, x_hi, y_lo, y_hi)`` when lateral recovery span is non-zero, else None."""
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
    x_lo_f, x_hi_f = float(x_lo), float(x_hi)
    y_lo_f, y_hi_f = float(y_lo), float(y_hi)
    if (
        abs(x_hi_f - x_lo_f) < _DISTANCE_ZERO_EPS
        and abs(y_hi_f - y_lo_f) < _DISTANCE_ZERO_EPS
    ):
        return None
    return (x_lo_f, x_hi_f, y_lo_f, y_hi_f)


def _wall_nominal_cap_and_contact(
    com_nominal: float,
    landing: float,
    upper_clear_h: float,
    slab_positions: np.ndarray,
    slab_symbols: list[str],
    shell: _ContactShell,
) -> tuple[float, str | None]:
    """Cap wall landing height and check nominal-height contact constraints."""
    config = shell.config
    need_contact = bool(
        config.strict_initial_placement or config.require_multiple_contact
    )
    upper_targets: list[float] = []
    if config.max_initial_distance is not None:
        upper_targets.append(float(config.max_initial_distance))
    if need_contact:
        upper_targets.append(float(config.max_closest_approach))
    dists_nom: np.ndarray | None = None
    actual_at_nominal = float("inf")
    nom_sub_syms: list[str] = []
    nom_sub_cov: np.ndarray | None = None
    if upper_targets:
        safe_bound = (
            shell.margin - abs(com_nominal - shell.base_h)
            if (shell.is_3d_pbc or shell.is_tilted_2d_pbc)
            else shell.margin
        )
        shell_need = max(upper_targets)
        if need_contact and shell.mol_syms and slab_symbols:
            n_sv_cov = shell.n_sub_val if shell.has_pre_ads else len(slab_symbols)
            sub_cov_all = (
                shell.cov_s[:n_sv_cov]
                if shell.cov_s is not None and len(shell.cov_s) >= n_sv_cov
                else tabulated_radii(
                    list(dict.fromkeys(slab_symbols[:n_sv_cov])), kind="covalent"
                )
            )
            mol_cov_all = radii_or_cached(shell.mol_syms, shell.cov_m, kind="covalent")
            if mol_cov_all.size > 0 and sub_cov_all.size > 0:
                shell_need = max(
                    shell_need,
                    float(config.contact_covalent_scale)
                    * (float(np.max(mol_cov_all)) + float(np.max(sub_cov_all))),
                )
        sub_n = (
            shell.n_sub
            if shell.has_pre_ads and shell.n_sub is not None
            else len(shell.pos)
        )
        if shell_need <= safe_bound:
            nom_sub_pos, nom_sub_syms = shell.pos[:sub_n], shell.symbols[:sub_n]
            nom_sub_cov = (
                None if shell.shell_cov_r is None else shell.shell_cov_r[:sub_n]
            )
        else:
            n_sv = shell.n_sub_val
            nom_sub_pos = slab_positions[:n_sv] if shell.has_pre_ads else slab_positions
            nom_sub_syms = slab_symbols[:n_sv] if shell.has_pre_ads else slab_symbols
            nom_sub_cov = (
                shell.cov_s[:n_sv]
                if shell.cov_s is not None and len(shell.cov_s) >= n_sv
                else None
            )
        mol_nom = shell.rot_arr + (
            shell.base + (com_nominal - shell.base_h) * shell.n_hat
        )
        dists_nom = geom._mol_slab_pairwise_distances(
            mol_nom, nom_sub_pos, shell.cell, shell.pbc
        )
        if dists_nom.size > 0:
            actual_at_nominal = float(np.min(dists_nom))
        slack = max(0.0, float(min(upper_targets)) - actual_at_nominal)
        landing = max(com_nominal, min(landing, com_nominal + slack))

    com_hi = _com_hi_for_vdw_landing(com_nominal, landing)
    if np.isfinite(upper_clear_h):
        com_hi = max(com_nominal, min(com_hi, upper_clear_h))
    if not need_contact or dists_nom is None:
        return com_hi, None
    if actual_at_nominal > float(config.max_closest_approach):
        return com_hi, (
            None if config.placement_distance_recovery else "contact_distance_too_large"
        )
    min_contacts = geom.required_contact_atom_count(
        config.min_contact_atoms, config.require_multiple_contact
    )
    n_contact = 0
    if dists_nom.size > 0:
        sub_cov = (
            nom_sub_cov
            if nom_sub_cov is not None
            else tabulated_radii(nom_sub_syms, kind="covalent")
        )
        thresh = pair_thresholds(
            radii_or_cached(shell.mol_syms, shell.cov_m, kind="covalent"),
            sub_cov,
            float(config.contact_covalent_scale),
        )
        n_contact = int(np.sum(np.any(within_cutoff(dists_nom, thresh), axis=1)))
    if n_contact < min_contacts:
        # Wall sites sit at com_lo == com_nominal, so downward height nudging
        # cannot improve contact; defer only when lateral XY recovery can act.
        has_xy = bool(
            config.placement_distance_recovery
            and _resolved_xy_recovery_bounds(config) is not None
        )
        return com_hi, (None if has_xy else "insufficient_contact_atoms")
    return com_hi, None


def _feasible_height_interval(
    rotated_pos: np.ndarray,
    symbols: list[str],
    *,
    site: Site,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    slab_symbols: list[str],
    cell: np.ndarray,
    pbc: list[bool],
    config: AdsorptionConfig,
    n_substrate: int | None = None,
    mol_cov_r: np.ndarray | None = None,
    slab_cov_r: np.ndarray | None = None,
    mol_vdw_r: np.ndarray | None = None,
    slab_vdw_r: np.ndarray | None = None,
) -> _HeightInterval | None:
    """Compute feasible COM height interval along *place_normal* for one rigid pose."""
    base = np.asarray(site.xyz, dtype=float)
    rot_arr = np.asarray(rotated_pos, dtype=float)
    n_hat = geom.unit_normal(place_normal)
    base_h = float(np.dot(base, n_hat))
    n_sub_val = len(slab_symbols) if n_substrate is None else int(n_substrate)
    has_pre_ads = 0 <= n_sub_val < len(slab_symbols)
    cov_m = cov_s = vdw_m = vdw_s = None
    if symbols and slab_symbols:
        cov_m = radii_or_cached(symbols, mol_cov_r, kind="covalent")
        vdw_m = radii_or_cached(symbols, mol_vdw_r, kind="vdw")
        if slab_cov_r is not None:
            cov_s = radii_or_cached(slab_symbols, slab_cov_r, kind="covalent")
        if slab_vdw_r is not None:
            vdw_s = radii_or_cached(slab_symbols, slab_vdw_r, kind="vdw")
    mol_extent = (
        float(np.max(np.linalg.norm(rot_arr, axis=1))) if len(rot_arr) > 0 else 0.0
    )
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    min_spacing = _periodic_min_spacing(cell_arr, pbc_arr)
    shell_meta: list[tuple[float, bool, bool, float, float]] = []
    shell_idx = _contact_shell_indices(
        base,
        rotated_pos=rot_arr,
        symbols=symbols,
        slab_positions=slab_positions,
        slab_symbols=slab_symbols,
        config=config,
        cell=cell_arr,
        pbc=pbc,
        place_normal=n_hat,
        has_pre_adsorbates=has_pre_ads,
        mol_cov_r=cov_m,
        slab_cov_r=cov_s,
        mol_vdw_r=vdw_m,
        slab_vdw_r=vdw_s,
        mol_extent=mol_extent,
        min_spacing=min_spacing,
        _margin_out=shell_meta,
    )
    (
        shell_margin,
        shell_is_3d_pbc,
        shell_is_tilted_2d_pbc,
        shell_max_gate,
        shell_tilted_reach,
    ) = shell_meta[0]
    shell_n_sub: int | None = n_substrate
    shell_cov_r = shell_vdw_r = None
    if shell_idx.size > 0:
        if has_pre_ads:
            shell_n_sub = int(np.searchsorted(shell_idx, n_sub_val))
        shell_pos = np.asarray(slab_positions, dtype=float)[shell_idx]
        shell_syms = [slab_symbols[int(i)] for i in shell_idx]
        shell_cov_r = (
            cov_s[shell_idx]
            if cov_s is not None
            else tabulated_radii(shell_syms, kind="covalent")
        )
        shell_vdw_r = (
            vdw_s[shell_idx]
            if vdw_s is not None
            else tabulated_radii(shell_syms, kind="vdw")
        )
    else:
        shell_pos, shell_syms = np.empty((0, 3), dtype=float), []
    shell = _ContactShell(
        rot_arr,
        symbols,
        base,
        base_h,
        n_hat,
        cell_arr,
        pbc,
        config,
        shell_pos,
        shell_syms,
        shell_n_sub,
        has_pre_ads,
        n_sub_val,
        shell_margin,
        shell_is_3d_pbc,
        cov_m,
        cov_s,
        vdw_m,
        shell_cov_r,
        shell_vdw_r,
        shell_is_tilted_2d_pbc,
        mol_extent,
        min_spacing,
        shell_max_gate,
        shell_tilted_reach,
    )
    cov_allowed = (
        None
        if rot_arr.size == 0 or shell_pos.size == 0
        else _allowed_clearances(
            symbols,
            shell_syms,
            config,
            n_substrate=shell_n_sub,
            mol_cov_r=cov_m,
            slab_cov_r=shell_cov_r,
            mol_vdw_r=vdw_m,
            slab_vdw_r=shell_vdw_r,
        )
    )
    contact_fail_reason: str | None = None
    degenerate = False
    if site.kind == "void":
        com_lo, com_nominal, com_hi, degenerate = _void_height_interval(
            site, shell, cov_allowed
        )
    else:
        wall_bounds = _wall_cleared_height_bounds(
            site, slab_positions, shell, cov_allowed
        )
        if wall_bounds is None:
            return None
        contact_h, vdw_h, upper_clear_h = wall_bounds
        landing = max(float(vdw_h), float(contact_h) + _WALL_SHELL_MIN_GAP_ANGSTROM)
        if np.isfinite(upper_clear_h):
            landing = max(float(contact_h), min(landing, upper_clear_h))
        com_nominal = com_lo = float(contact_h)
        com_hi, contact_fail_reason = _wall_nominal_cap_and_contact(
            com_nominal, landing, upper_clear_h, slab_positions, slab_symbols, shell
        )

    return _HeightInterval(
        com_lo=float(com_lo),
        com_nominal=float(com_nominal),
        com_hi=float(com_hi),
        contact_fail_reason=contact_fail_reason,
        degenerate=degenerate,
    )


def _resolve_surface_ref(
    site: Site | None,
    slab: Atoms,
    mat_type: str,
    *,
    cell: np.ndarray | None = None,
    positions: np.ndarray | None = None,
    normal: np.ndarray | None = None,
) -> float:
    """Return ``surface_ref`` for height / z-offset calculations in the site frame.

    ``surface_ref`` is the coordinating-atom plane along the resolved placement
    normal (max of supports), or the site vertex for pores / empty supports.
    Slab-cell outward normal / radial COM distance is only used when *site* is
    ``None``.
    """
    cell_arr = (
        np.asarray(cell, dtype=float)
        if cell is not None
        else np.asarray(slab.get_cell(), dtype=float)
    )
    pos = (
        np.asarray(positions, dtype=float)
        if positions is not None
        else np.asarray(slab.get_positions(), dtype=float)
    )
    if site is not None:
        site_xyz = np.asarray(site.xyz, dtype=float)
        if normal is not None:
            n_hat = np.asarray(normal, dtype=float)
        else:
            raw_n = np.asarray(site.normal, dtype=float)
            nrm = float(np.linalg.norm(raw_n))
            n_hat = (
                raw_n / nrm
                if nrm > _VECTOR_NORM_EPS
                else default_slab_normal(pos, cell_arr)
            )
        vertex_h = float(np.dot(site_xyz, n_hat))
        if site.kind == "void":
            return vertex_h
        return _height_above_supports(
            site,
            pos,
            n_hat,
            fallback=vertex_h,
            cell=cell_arr,
            pbc=material_aware_pbc(mat_type),
        )
    if len(pos) == 0:
        return 0.0
    if cell_has_volume(cell_arr):
        outward = (
            np.asarray(normal, dtype=float)
            if normal is not None
            else default_slab_normal(pos, cell_arr)
        )
        return float(np.max(pos @ outward))
    com = np.mean(pos, axis=0)
    logger.debug(
        "Resolving surface reference for %s without a site; using radial distance from COM",
        mat_type,
    )
    return float(np.max(np.linalg.norm(pos - com, axis=1)))
