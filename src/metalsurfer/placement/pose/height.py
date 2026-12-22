"""Height intervals, contact shells, and surface-reference resolution."""

import logging
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np
from ase import Atoms

from ..._geom_pbc import (
    height_along_slab_normal as _height_along_slab_normal,
)
from ..._geom_pbc import (
    minimum_image_cartesian_delta,
)
from ..._utils import cell_has_volume
from ...config import AdsorptionConfig
from ...models import PlacementSpec
from .. import geometry as geom
from .._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _CONTACT_SHELL_MARGIN_ANGSTROM,
    _DISTANCE_ZERO_EPS,
    _GRID_AXIS_KEY_DECIMALS,
    _VECTOR_NORM_EPS,
    _WALL_SHELL_MIN_GAP_ANGSTROM,
    _WALL_VDW_Z_FRACTION,
    _WALL_Z_FRACTIONS,
    _Z_FRACTIONS,
)
from .._material import material_aware_pbc
from ..cutoffs import (
    mixed_covalent_vdw_thresholds,
    pair_thresholds,
    tabulated_radii,
    within_cutoff,
)
from ..site_coords import (
    _directional_mic_half_span,
    _periodic_image_offsets,
    _reciprocal_plane_spacings,
    _slab_outward_normal,
    mic_support_positions,
)
from ..site_types import Site
from .context import _HeightInterval

logger = logging.getLogger(__name__)
_DEFAULT_MIN_PAIR_CLEARANCE = geom.min_pair_clearance_angstrom


def _pair_clearance(
    config: AdsorptionConfig, mol_symbol: str, slab_symbol: str
) -> float:
    return geom.min_pair_clearance_angstrom(
        mol_symbol,
        slab_symbol,
        min_distance=float(config.min_initial_distance),
        min_contact_ratio=float(config.min_contact_ratio),
        reject_vdw_overlaps=bool(config.reject_vdw_overlaps),
        vdw_overlap_scale=float(config.vdw_overlap_scale),
    )


def _vdw_pair_clearance(
    config: AdsorptionConfig, mol_symbol: str, slab_symbol: str
) -> float:
    """Van der Waals pair gate (Å): ``vdw_overlap_scale × (R_i + R_j)``."""
    vdw = tabulated_radii((mol_symbol, slab_symbol), kind="vdw")
    return float(
        pair_thresholds(vdw[:1], vdw[1:], float(config.vdw_overlap_scale))[0, 0]
    )


def _com_hi_for_vdw_landing(nominal: float, landing: float) -> float:
    """Choose ``com_hi`` so ``z_fraction`` 0.9 lands on *landing*.

    With the lower bound equal to *nominal*, 0.7 then sits halfway between
    the contact and that landing.
    """
    frac = (_WALL_VDW_Z_FRACTION - 0.5) / 0.5
    gap = max(0.0, float(landing) - float(nominal))
    if frac <= _DISTANCE_ZERO_EPS:
        return float(landing)
    return float(nominal) + gap / frac


def _void_half_width_for_wall_step(gap: float) -> float:
    """Half-width whose first void ``z_fraction`` step matches the wall step."""
    wall_step_frac = (
        float(_WALL_Z_FRACTIONS[1] - _WALL_Z_FRACTIONS[0])
        if len(_WALL_Z_FRACTIONS) >= 2
        else 0.2
    )
    wall_full_frac = max(_WALL_VDW_Z_FRACTION - 0.5, _DISTANCE_ZERO_EPS)
    wall_step = (wall_step_frac / wall_full_frac) * max(float(gap), 0.0)
    void_step_frac = (
        float(_Z_FRACTIONS[1] - _Z_FRACTIONS[0]) if len(_Z_FRACTIONS) >= 2 else 0.2
    )
    return wall_step / max(2.0 * void_step_frac, _DISTANCE_ZERO_EPS)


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
    """Map unit ``z_fraction`` onto *[lo, hi]* with ``0.5`` at *nominal*."""
    z = float(zf)
    if z <= 0.5:
        return float(lo + (z / 0.5) * (nominal - lo))
    return float(nominal + ((z - 0.5) / 0.5) * (hi - nominal))


def _z_fraction_from_com_height(
    com_h: float, lo: float, nominal: float, hi: float
) -> float:
    """Inverse of :func:`_com_height_from_z_fraction` (``0.5`` at *nominal*)."""
    h = float(com_h)
    lo_f, nom_f, hi_f = float(lo), float(nominal), float(hi)
    if abs(hi_f - lo_f) <= _DISTANCE_ZERO_EPS:
        return 0.5
    if h <= nom_f:
        span = nom_f - lo_f
        if span <= _DISTANCE_ZERO_EPS:
            return 0.5
        return float(max(0.0, min(0.5, 0.5 * (h - lo_f) / span)))
    span = hi_f - nom_f
    if span <= _DISTANCE_ZERO_EPS:
        return 0.5
    return float(max(0.5, min(1.0, 0.5 + 0.5 * (h - nom_f) / span)))


def _framework_plane_height(
    site: Site,
    positions: np.ndarray,
    n_hat: np.ndarray,
    *,
    reduce: Literal["max", "mean"] = "max",
    cell: np.ndarray | None = None,
    pbc: list[bool] | np.ndarray | None = None,
) -> float | None:
    """Height of coordinating framework atoms along *n_hat*, or ``None``.

    Site vertices from any plugin may already sit above their supports
    (topology lift, clearance snap, free-volume). Clearance and height
    offsets must use this plane so lift is applied once. Supports use
    Cartesian MIC of ``site.xyz`` when *cell* / *pbc* are set.

    ``"max"`` clears every support (contact); ``"mean"`` is the NP shell ref.
    """
    if not site.slab_indices:
        return None
    supp = mic_support_positions(
        site.xyz, positions, site.slab_indices, cell=cell, pbc=pbc
    )
    if len(supp) == 0:
        return None
    heights = supp @ geom.unit_normal(n_hat)
    if reduce == "mean":
        return float(np.mean(heights))
    return float(np.max(heights))


def _height_above_supports(
    site: Site,
    positions: np.ndarray,
    n_hat: np.ndarray,
    *,
    reduce: Literal["max", "mean"] = "max",
    fallback: float,
    cell: np.ndarray | None = None,
    pbc: list[bool] | np.ndarray | None = None,
) -> float:
    """Support-plane height along *n_hat*, or *fallback* when supports are empty."""
    fw = _framework_plane_height(
        site, positions, n_hat, reduce=reduce, cell=cell, pbc=pbc
    )
    return float(fallback) if fw is None else fw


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
    mic_vecs, _ = geom._mol_slab_pairwise_mic(mol_seed, slab_pos, cell, pbc)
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
    clearance: Callable[[AdsorptionConfig, str, str], float] | None,
    *,
    n_substrate: int | None = None,
) -> np.ndarray:
    """Pair gates shaped ``(n_mol, n_slab)``."""
    if (
        clearance is None
        and geom.min_pair_clearance_angstrom is _DEFAULT_MIN_PAIR_CLEARANCE
    ):
        cov_m = tabulated_radii(symbols, kind="covalent")
        cov_s = tabulated_radii(slab_symbols, kind="covalent")
        n_sub = (
            len(slab_symbols)
            if n_substrate is None or int(n_substrate) >= len(slab_symbols)
            else int(n_substrate)
        )
        enforce_vdw = bool(config.reject_vdw_overlaps) and n_sub > 0
        return mixed_covalent_vdw_thresholds(
            cov_m,
            cov_s,
            n_substrate=n_sub,
            substrate_scale=float(config.min_contact_ratio),
            adsorbate_scale=float(config.connectivity_multiplier),
            absolute_floor=float(config.min_initial_distance),
            enforce_vdw=enforce_vdw,
            moving_vdw_radii=(
                tabulated_radii(symbols, kind="vdw") if enforce_vdw else None
            ),
            fixed_sub_vdw_radii=(
                tabulated_radii(slab_symbols[:n_sub], kind="vdw")
                if enforce_vdw
                else None
            ),
            vdw_scale=float(config.vdw_overlap_scale),
        )
    if clearance is _vdw_pair_clearance:
        vdw_m = tabulated_radii(symbols, kind="vdw")
        vdw_s = tabulated_radii(slab_symbols, kind="vdw")
        return pair_thresholds(vdw_m, vdw_s, float(config.vdw_overlap_scale))

    gate = _pair_clearance if clearance is None else clearance
    uniq_m = list(dict.fromkeys(symbols))
    uniq_s = list(dict.fromkeys(slab_symbols))
    mol_idx = {s: i for i, s in enumerate(uniq_m)}
    slab_idx = {s: j for j, s in enumerate(uniq_s)}
    table = np.array(
        [[float(gate(config, sm, ss)) for ss in uniq_s] for sm in uniq_m],
        dtype=float,
    )
    return table[
        np.ix_(
            np.fromiter((mol_idx[s] for s in symbols), dtype=int, count=len(symbols)),
            np.fromiter(
                (slab_idx[s] for s in slab_symbols), dtype=int, count=len(slab_symbols)
            ),
        )
    ]


def _cleared_height_intervals(
    frame: _ContactFrame,
    allowed: np.ndarray,
    *,
    window: tuple[float, float],
    pad: float = _CONTACT_CLEARANCE_PAD_ANGSTROM,
) -> tuple[list[tuple[float, float]], bool]:
    """Return ``(cleared_shift_intervals, any_active)`` inside *window* along ``n_hat``."""
    w_lo, w_hi = float(window[0]), float(window[1])
    if frame.empty or w_hi < w_lo:
        return ([(w_lo, w_hi)] if w_hi >= w_lo else []), False
    work_allowed = np.asarray(allowed, dtype=float) + float(pad)
    lat = frame.lateral
    active = lat < work_allowed
    if not np.any(active):
        return [(w_lo, w_hi)], False

    act_allow = work_allowed[active]
    act_lat = lat[active]
    act_n = frame.mic_n[active]
    vert = np.sqrt(np.maximum(0.0, act_allow * act_allow - act_lat * act_lat))
    starts = -act_n - vert
    ends = -act_n + vert
    keep_iv = ends > starts
    raw_intervals = sorted(
        zip(starts[keep_iv].tolist(), ends[keep_iv].tolist(), strict=True)
    )
    merged: list[tuple[float, float]] = []
    for a, b in raw_intervals:
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    overlapping = [(a, b) for a, b in merged if b > w_lo and a < w_hi]
    if not overlapping:
        return [(w_lo, w_hi)], True

    cleared: list[tuple[float, float]] = []
    if overlapping[0][0] >= w_lo:
        cleared.append((w_lo, overlapping[0][0]))
    for idx in range(len(overlapping) - 1):
        c_lo, c_hi = overlapping[idx][1], overlapping[idx + 1][0]
        if c_hi >= c_lo:
            cleared.append((c_lo, c_hi))
    if overlapping[-1][1] <= w_hi:
        cleared.append((overlapping[-1][1], w_hi))
    return cleared, True


def _pbc3d_max_travel(mol_extent: float, max_gate: float) -> float:
    """Maximum normal shift covered by the 3D-PBC spherical contact shell."""
    return (
        2.0 * float(mol_extent)
        + float(max_gate)
        + 2.0 * _WALL_SHELL_MIN_GAP_ANGSTROM
        + _CONTACT_SHELL_MARGIN_ANGSTROM
    )


def _expand_pbc_contact_frame(
    rotated_pos: np.ndarray,
    *,
    site_xyz: np.ndarray,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    reach: float,
) -> tuple[_ContactFrame, int]:
    """Build a non-periodic contact frame over periodic images within *reach*."""
    base = np.asarray(site_xyz, dtype=float)
    slab_pos = np.asarray(slab_positions, dtype=float)
    centered_slab = base + minimum_image_cartesian_delta(slab_pos - base, cell, pbc)
    offsets = _periodic_image_offsets(cell, pbc, float(reach))
    ext_pos = np.vstack([centered_slab + off for off in offsets])
    frame = _contact_frame(
        rotated_pos,
        site_xyz=base,
        place_normal=place_normal,
        slab_positions=ext_pos,
        cell=np.eye(3, dtype=float),
        pbc=[False, False, False],
    )
    return frame, len(offsets)


def _wall_cleared_bounds_from_frame(
    frame: _ContactFrame,
    allowed: np.ndarray,
    *,
    apply_anchor_floor: bool,
    support_plane_h: float | None = None,
    max_shift: float | None = None,
) -> tuple[float, float] | None:
    """Return ``(contact_h, upper_clear_h)`` for a wall site without wall-jumping.

    When *max_shift* is set (3D periodic cells), restricts the linear MIC search
    to shifts within ``[floor_d, min(max_shift, overhead_ceiling)]``, where any
    framework atom whose active exclusion starts strictly above the support-plane
    starting pose acts as an impassable overhead ceiling. Returns ``None`` if no
    cleared height exists above the support plane inside that domain.
    """
    hi_bound = float("inf") if max_shift is None else float(max_shift)
    if frame.empty:
        upper_empty = float("inf") if max_shift is None else frame.base_h + hi_bound
        return frame.base_h, upper_empty
    floor_d = (
        _com_floor_on_support_plane(frame.rotated, frame.n_hat, frame.base_h)
        - frame.base_h
        if apply_anchor_floor
        else float("-inf")
    )
    min_upper = (
        max(0.0, float(support_plane_h) - frame.base_h)
        if support_plane_h is not None
        else 0.0
    )
    d_support = floor_d + min_upper if apply_anchor_floor else min_upper
    if apply_anchor_floor and max_shift is not None:
        # Per-atom overhead ceiling: classify framework atoms strictly by their
        # height above the support plane, independent of adsorbate height.
        rel_h = frame.rotated @ frame.n_hat
        work_allowed = (
            np.asarray(allowed, dtype=float) + _CONTACT_CLEARANCE_PAD_ANGSTROM
        )
        active = frame.lateral < work_allowed
        if np.any(active):
            vert = np.where(
                active,
                np.sqrt(
                    np.maximum(
                        0.0, work_allowed * work_allowed - frame.lateral * frame.lateral
                    )
                ),
                0.0,
            )
            starts = np.where(active, -frame.mic_n - vert, float("inf"))
            # Exclude only low-angle grazing curved-wall neighbors within one
            # contact radius of the support plane (lateral >= fw_above_support):
            # any active framework atom strictly above the support plane that
            # either clears one contact radius or sits more overhead than
            # lateral (fw_above_support > lateral) caps the ceiling so narrow
            # opposite walls cannot be tunneled through.
            fw_above_support = (rel_h[:, None] - frame.mic_n) - min_upper
            overhead_pair = (
                active
                & (fw_above_support > _DISTANCE_ZERO_EPS)
                & (
                    (fw_above_support > work_allowed + _DISTANCE_ZERO_EPS)
                    | (fw_above_support > frame.lateral + _DISTANCE_ZERO_EPS)
                )
            )
            overhead = np.any(overhead_pair, axis=0)
            if np.any(overhead):
                atom_min_start = np.min(starts, axis=0)
                hi_bound = min(hi_bound, float(np.min(atom_min_start[overhead])))
    if hi_bound < floor_d:
        return None
    cleared, any_active = _cleared_height_intervals(
        frame, allowed, window=(floor_d, hi_bound)
    )
    if not any_active:
        rel_h = frame.rotated @ frame.n_hat
        i_low = int(np.argmin(rel_h))
        j_near = int(np.argmin(frame.lateral[i_low]))
        h_needed = (
            frame.base_h
            - float(frame.mic_n[i_low, j_near])
            + float(allowed[i_low, j_near])
        )
        if apply_anchor_floor:
            h_needed = max(float(h_needed), frame.base_h + floor_d)
        contact_h = float(h_needed) + _CONTACT_CLEARANCE_PAD_ANGSTROM
        upper_h = float("inf") if max_shift is None else frame.base_h + hi_bound
        if max_shift is not None and contact_h > upper_h + _DISTANCE_ZERO_EPS:
            return None
        return contact_h, upper_h

    if not apply_anchor_floor:
        if not cleared:
            return None
        top_lo = cleared[-1][0]
        upper_h = float("inf") if max_shift is None else frame.base_h + hi_bound
        return float(frame.base_h + top_lo), upper_h

    # Never trap a wall pose in a sub-surface pocket beneath its own protruding
    # coordinating atom (e.g. curved nanoparticle hollows), while still capping
    # at any opposite pore wall strictly above the support plane.
    valid_wall = [(lo, hi) for lo, hi in cleared if hi > d_support + _DISTANCE_ZERO_EPS]
    if not valid_wall:
        if max_shift is not None:
            return None
        c_lo, c_hi = cleared[-1]
    else:
        c_lo, c_hi = valid_wall[0]
    contact_h = float(frame.base_h + c_lo)
    if c_lo <= floor_d + _DISTANCE_ZERO_EPS:
        contact_h = float(frame.base_h + floor_d + _CONTACT_CLEARANCE_PAD_ANGSTROM)
    upper_h = float(frame.base_h + c_hi) if np.isfinite(c_hi) else float("inf")
    if max_shift is not None and contact_h > upper_h + _DISTANCE_ZERO_EPS:
        return None
    return contact_h, upper_h


def _com_height_from_frame(
    frame: _ContactFrame,
    allowed: np.ndarray,
    *,
    apply_anchor_floor: bool,
) -> float:
    """COM height that clears *allowed*, from a frame already solved at the seed."""
    bounds = _wall_cleared_bounds_from_frame(
        frame, allowed, apply_anchor_floor=apply_anchor_floor
    )
    assert bounds is not None
    return bounds[0]


def _mol_positions_at_com_height(
    rotated_pos: np.ndarray,
    *,
    site_xyz: np.ndarray,
    place_normal: np.ndarray,
    com_h: float,
) -> np.ndarray:
    """Translate *rotated_pos* so the COM sits at *com_h* along *place_normal*."""
    n_hat = geom.unit_normal(place_normal)
    base = np.asarray(site_xyz, dtype=float)
    center = base + (float(com_h) - float(np.dot(base, n_hat))) * n_hat
    return np.asarray(rotated_pos, dtype=float) + center


def _void_height_interval_analytic(
    rotated_pos: np.ndarray,
    symbols: list[str],
    *,
    site_xyz: np.ndarray,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    slab_symbols: list[str],
    cell: np.ndarray,
    pbc: list[bool],
    config: AdsorptionConfig,
    diversity: float,
    frame: _ContactFrame | None = None,
    allowed: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return ``(com_lo, com_nominal, com_hi)`` for a void site in closed form."""
    n_hat = geom.unit_normal(place_normal)
    base = np.asarray(site_xyz, dtype=float)
    base_h = float(np.dot(base, n_hat))
    half = 0.5 * float(diversity)
    probe_lo = base_h - half
    probe_hi = base_h + half
    slab_pos = np.asarray(slab_positions, dtype=float)
    if len(slab_pos) == 0 or len(rotated_pos) == 0:
        return float(probe_lo), float(base_h), float(probe_hi)

    base_allowed = (
        allowed
        if allowed is not None
        else _allowed_clearances(symbols, slab_symbols, config, None)
    )
    max_allowed = float(np.max(base_allowed)) if base_allowed.size > 0 else 0.0
    mol_extent = float(
        np.max(np.linalg.norm(np.asarray(rotated_pos, dtype=float), axis=1))
    )
    reach = mol_extent + max_allowed + half
    pbc_arr = np.asarray(pbc, dtype=bool)
    cell_arr = np.asarray(cell, dtype=float)
    has_pbc = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
    needs_multi_image = False
    if has_pbc:
        spacings = _reciprocal_plane_spacings(cell_arr)[pbc_arr]
        min_spacing = float(np.min(spacings)) if spacings.size > 0 else float("inf")
        needs_multi_image = reach >= 0.5 * min_spacing

    if needs_multi_image:
        work_frame, n_images = _expand_pbc_contact_frame(
            rotated_pos,
            site_xyz=base,
            place_normal=place_normal,
            slab_positions=slab_pos,
            cell=cell_arr,
            pbc=pbc_arr,
            reach=reach,
        )
        work_allowed = np.tile(base_allowed, (1, n_images))
    else:
        work_frame = (
            frame
            if frame is not None
            else _contact_frame(
                rotated_pos,
                site_xyz=base,
                place_normal=place_normal,
                slab_positions=slab_pos,
                cell=cell_arr,
                pbc=pbc,
            )
        )
        work_allowed = base_allowed

    if work_frame.empty:
        return float(probe_lo), float(base_h), float(probe_hi)

    cleared, any_active = _cleared_height_intervals(
        work_frame, work_allowed, window=(-half, half)
    )
    if not any_active:
        return float(probe_lo), float(base_h), float(probe_hi)

    if cleared:
        for lo_d, hi_d in cleared:
            if lo_d <= 0.0 <= hi_d:
                return float(base_h + lo_d), float(base_h), float(base_h + hi_d)
        lo_best, hi_best = min(
            cleared,
            key=lambda iv: abs(iv[1]) if iv[1] < 0.0 else abs(iv[0]),
        )
        nom_d = hi_best if hi_best < 0.0 else lo_best
        return float(base_h + lo_best), float(base_h + nom_d), float(base_h + hi_best)

    # Every shift in [-half, +half] penetrates: pick least-penetrating sample.
    samples = (-half, 0.0, half)
    lat_sq = work_frame.lateral * work_frame.lateral
    mic_n = work_frame.mic_n
    best_pen = float("inf")
    picks: list[float] = []
    for d_shift in samples:
        d_mat = np.sqrt(lat_sq + (mic_n + d_shift) ** 2)
        pen = float(np.max(work_allowed - d_mat))
        if pen < best_pen - _DISTANCE_ZERO_EPS:
            best_pen = pen
            picks = [d_shift]
        elif abs(pen - best_pen) <= _DISTANCE_ZERO_EPS:
            picks.append(d_shift)
    d_pick = float(min(picks, key=abs))
    h_pick = float(base_h + d_pick)
    return h_pick, h_pick, h_pick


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
) -> np.ndarray:
    """Return substrate indices that can affect contact along *place_normal*.

    Under 2D/0D PBC, membership is a lateral cylinder around the site:
    lateral MIC distance <= molecule extent + max pair gate. Under 3D PBC,
    uses a conservative spherical MIC bound ``mol_extent + max_gate + max_travel``
    so oblique normals never miss periodic images along the approach ray.
    """
    n_slab = len(slab_positions)
    if n_slab == 0:
        return np.empty(0, dtype=int)
    rot_arr = np.asarray(rotated_pos, dtype=float)
    mol_extent = (
        float(np.max(np.linalg.norm(rot_arr, axis=1))) if len(rot_arr) > 0 else 0.0
    )
    uniq_m = list(dict.fromkeys(symbols))
    uniq_s = list(dict.fromkeys(slab_symbols))
    if not uniq_m or not uniq_s:
        max_gate = float(config.min_initial_distance)
    elif geom.min_pair_clearance_angstrom is _DEFAULT_MIN_PAIR_CLEARANCE:
        cov_m_max = float(np.max(tabulated_radii(uniq_m, kind="covalent")))
        cov_s_max = float(np.max(tabulated_radii(uniq_s, kind="covalent")))
        vdw_m_max = float(np.max(tabulated_radii(uniq_m, kind="vdw")))
        vdw_s_max = float(np.max(tabulated_radii(uniq_s, kind="vdw")))
        cov_sum_max = cov_m_max + cov_s_max
        max_gate = max(
            float(config.min_initial_distance),
            float(config.min_contact_ratio) * cov_sum_max,
            float(config.vdw_overlap_scale) * (vdw_m_max + vdw_s_max),
        )
        if config.strict_initial_placement or config.require_multiple_contact:
            max_gate = max(max_gate, float(config.contact_covalent_scale) * cov_sum_max)
        if has_pre_adsorbates:
            max_gate = max(
                max_gate, float(config.connectivity_multiplier) * cov_sum_max
            )
    else:
        max_gate = max(
            max(
                _pair_clearance(config, sym_m, sym_s),
                _vdw_pair_clearance(config, sym_m, sym_s),
            )
            for sym_m in uniq_m
            for sym_s in uniq_s
        )
    radius = mol_extent + max_gate + _CONTACT_SHELL_MARGIN_ANGSTROM
    base = np.asarray(site_xyz, dtype=float).reshape(3)
    slab_pos = np.asarray(slab_positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    has_pbc = bool(np.any(pbc_arr)) and cell_has_volume(cell_arr)
    n_hat = geom.unit_normal(place_normal)

    deltas = slab_pos - base
    if has_pbc:
        mic = minimum_image_cartesian_delta(deltas, cell_arr, pbc_arr)
        if bool(np.all(pbc_arr)):
            max_travel = _pbc3d_max_travel(mol_extent, max_gate)
            sph_d = np.linalg.norm(mic, axis=1)
            return np.asarray(
                np.nonzero(sph_d <= mol_extent + max_gate + max_travel)[0], dtype=int
            )
        lat = mic - np.outer(mic @ n_hat, n_hat)
    else:
        lat = deltas - np.outer(deltas @ n_hat, n_hat)
    lat_d = np.linalg.norm(lat, axis=1)

    return np.asarray(np.nonzero(lat_d <= radius)[0], dtype=int)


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
) -> _HeightInterval | None:
    """Feasible COM height interval along *place_normal* for one rigid pose.

    Wall (``site.kind == "wall"``): nominal and lower bound are the covalent
    contact. ``z_fraction`` 0.5, 0.7, and 0.9 land on that contact, the
    halfway point, and the van der Waals standoff. An explicit
    ``max_initial_distance``, strict ``max_closest_approach``, or opposite
    pore wall caps the standoff.

    Void: nominal is the void-centre height when it clears. The half-width
    makes a 0.2 ``z_fraction`` step the same distance as the wall step from
    0.5 to 0.7. Bounds then shrink to the cleared span.
    """
    base = np.asarray(site.xyz, dtype=float)
    is_void = site.kind == "void"
    n_sub_val = len(slab_symbols) if n_substrate is None else int(n_substrate)
    has_pre_ads = 0 <= n_sub_val < len(slab_symbols)

    shell_idx = _contact_shell_indices(
        base,
        rotated_pos=rotated_pos,
        symbols=symbols,
        slab_positions=slab_positions,
        slab_symbols=slab_symbols,
        config=config,
        cell=cell,
        pbc=pbc,
        place_normal=place_normal,
        has_pre_adsorbates=has_pre_ads,
    )
    shell_n_sub: int | None = n_substrate
    if shell_idx.size > 0:
        if has_pre_ads:
            sub_sel = shell_idx[shell_idx < n_sub_val]
            pre_sel = shell_idx[shell_idx >= n_sub_val]
            shell_idx = np.concatenate([sub_sel, pre_sel])
            shell_n_sub = int(len(sub_sel))
        shell_pos = np.asarray(slab_positions, dtype=float)[shell_idx]
        shell_syms = [slab_symbols[int(i)] for i in shell_idx]
    else:
        shell_pos = slab_positions
        shell_syms = slab_symbols

    frame = _contact_frame(
        rotated_pos,
        site_xyz=base,
        place_normal=place_normal,
        slab_positions=shell_pos,
        cell=cell,
        pbc=pbc,
    )
    cov_allowed: np.ndarray | None = None
    upper_clear_h = float("inf")
    dists_nom: np.ndarray | None = None
    need_contact_check = bool(
        config.strict_initial_placement or config.require_multiple_contact
    )

    if is_void:
        if not frame.empty:
            cov_allowed = _allowed_clearances(
                symbols, shell_syms, config, None, n_substrate=shell_n_sub
            )
            vdw_allowed = _allowed_clearances(
                symbols, shell_syms, config, _vdw_pair_clearance
            )
            local_vdw_gap = (
                float(np.median(vdw_allowed - cov_allowed))
                if cov_allowed.size > 0
                else 0.0
            )
        else:
            local_vdw_gap = 0.0
        # Bound void diversity cleanly by local vdW-cov shell width and pore
        # clearance (never by un-floored wall solves that can jump by c/2).
        site_clear = (
            float(site.clearance)
            if site is not None and site.clearance is not None
            else 2.0
        )
        void_gap = float(
            np.clip(
                max(local_vdw_gap, _WALL_SHELL_MIN_GAP_ANGSTROM),
                _WALL_SHELL_MIN_GAP_ANGSTROM,
                max(_WALL_SHELL_MIN_GAP_ANGSTROM, min(2.0, site_clear)),
            )
        )
        com_lo, com_nominal, com_hi = _void_height_interval_analytic(
            rotated_pos,
            symbols,
            site_xyz=base,
            place_normal=place_normal,
            slab_positions=shell_pos,
            slab_symbols=shell_syms,
            cell=cell,
            pbc=pbc,
            config=config,
            diversity=2.0 * _void_half_width_for_wall_step(void_gap),
            frame=frame,
            allowed=cov_allowed,
        )
    else:
        if frame.empty:
            contact_h = frame.base_h
            vdw_h = contact_h
        else:
            cov_allowed = _allowed_clearances(
                symbols, shell_syms, config, None, n_substrate=shell_n_sub
            )
            vdw_allowed = _allowed_clearances(
                symbols, shell_syms, config, _vdw_pair_clearance
            )
            support_plane_h = _height_above_supports(
                site,
                slab_positions,
                place_normal,
                reduce="max",
                fallback=frame.base_h,
                cell=cell,
                pbc=pbc,
            )
            wall_frame = frame
            wall_cov_allowed = cov_allowed
            wall_vdw_allowed = vdw_allowed
            wall_max_shift: float | None = None
            pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
            cell_arr = np.asarray(cell, dtype=float)
            if bool(np.all(pbc_arr)) and cell_has_volume(cell_arr):
                min_spacing = float(np.min(_reciprocal_plane_spacings(cell_arr)))
                mol_extent = (
                    float(np.max(np.linalg.norm(frame.rotated, axis=1)))
                    if len(frame.rotated) > 0
                    else 0.0
                )
                max_gate = (
                    float(
                        max(
                            float(np.max(cov_allowed)) if cov_allowed.size > 0 else 0.0,
                            float(np.max(vdw_allowed)) if vdw_allowed.size > 0 else 0.0,
                        )
                    )
                    if (cov_allowed.size > 0 or vdw_allowed.size > 0)
                    else float(config.min_initial_distance)
                )
                max_travel = _pbc3d_max_travel(mol_extent, max_gate)
                reach = mol_extent + max_gate + max_travel
                if reach >= 0.5 * min_spacing:
                    wall_frame, n_images = _expand_pbc_contact_frame(
                        rotated_pos,
                        site_xyz=base,
                        place_normal=place_normal,
                        slab_positions=shell_pos,
                        cell=cell_arr,
                        pbc=pbc_arr,
                        reach=reach,
                    )
                    wall_cov_allowed = np.tile(cov_allowed, (1, n_images))
                    wall_vdw_allowed = np.tile(vdw_allowed, (1, n_images))
                    wall_max_shift = max_travel
                else:
                    dir_mic = float(
                        _directional_mic_half_span(frame.n_hat, cell_arr, pbc_arr)[0]
                    )
                    wall_max_shift = min(dir_mic, max_travel)
            contact_bounds = _wall_cleared_bounds_from_frame(
                wall_frame,
                wall_cov_allowed,
                apply_anchor_floor=True,
                support_plane_h=support_plane_h,
                max_shift=wall_max_shift,
            )
            if contact_bounds is None:
                return None
            contact_h, upper_clear_h = contact_bounds
            vdw_bounds = _wall_cleared_bounds_from_frame(
                wall_frame,
                wall_vdw_allowed,
                apply_anchor_floor=True,
                support_plane_h=support_plane_h,
                max_shift=wall_max_shift,
            )
            vdw_h = contact_h if vdw_bounds is None else vdw_bounds[0]
        landing = max(float(vdw_h), float(contact_h) + _WALL_SHELL_MIN_GAP_ANGSTROM)
        if np.isfinite(upper_clear_h):
            landing = max(float(contact_h), min(landing, upper_clear_h))
        com_nominal = float(contact_h)
        com_lo = float(com_nominal)
        upper_targets: list[float] = []
        if config.max_initial_distance is not None:
            upper_targets.append(float(config.max_initial_distance))
        if config.strict_initial_placement:
            upper_targets.append(float(config.max_closest_approach))
        sub_only_pos = (
            shell_pos[:shell_n_sub]
            if (has_pre_ads and shell_n_sub is not None)
            else shell_pos
        )
        sub_only_syms = (
            shell_syms[:shell_n_sub]
            if (has_pre_ads and shell_n_sub is not None)
            else shell_syms
        )
        if upper_targets or need_contact_check:
            mol_nom = _mol_positions_at_com_height(
                rotated_pos,
                site_xyz=base,
                place_normal=place_normal,
                com_h=com_nominal,
            )
            dists_nom = geom._mol_slab_pairwise_distances(
                mol_nom, sub_only_pos, cell, pbc
            )
        if upper_targets and dists_nom is not None:
            actual_at_nominal = (
                float(np.min(dists_nom)) if dists_nom.size > 0 else float("inf")
            )
            slack = max(0.0, float(min(upper_targets)) - actual_at_nominal)
            landing = min(landing, com_nominal + slack)
            landing = max(landing, com_nominal)
        com_hi = _com_hi_for_vdw_landing(com_nominal, landing)
        if np.isfinite(upper_clear_h):
            com_hi = max(com_lo, min(com_hi, upper_clear_h))

    if com_hi + _DISTANCE_ZERO_EPS < com_lo:
        return None

    contact_fail_reason: str | None = None
    if not is_void and need_contact_check and dists_nom is not None:
        min_contacts = int(config.min_contact_atoms)
        if config.require_multiple_contact:
            min_contacts = max(2, min_contacts)
        if dists_nom.size == 0:
            n_contact = 0
        else:
            thresh = pair_thresholds(
                tabulated_radii(symbols, kind="covalent"),
                tabulated_radii(sub_only_syms, kind="covalent"),
                float(config.contact_covalent_scale),
            )
            n_contact = int(np.sum(np.any(within_cutoff(dists_nom, thresh), axis=1)))
        if n_contact < min_contacts:
            contact_fail_reason = "insufficient_contact_atoms"
        elif config.strict_initial_placement and not config.placement_distance_recovery:
            actual_nom = (
                float(np.min(dists_nom)) if dists_nom.size > 0 else float("inf")
            )
            if actual_nom > float(config.max_closest_approach):
                contact_fail_reason = "contact_distance_too_large"

    return _HeightInterval(
        com_lo=float(com_lo),
        com_nominal=float(com_nominal),
        com_hi=float(max(com_hi, com_lo)),
        contact_fail_reason=contact_fail_reason,
    )


def _com_floor_on_support_plane(
    rotated_pos: np.ndarray,
    n_hat: np.ndarray,
    base_h: float,
) -> float:
    """COM height that places the lowest adsorbate atom on the support plane."""
    rel_h = np.asarray(rotated_pos, dtype=float) @ np.asarray(n_hat, dtype=float)
    return float(base_h - np.min(rel_h))


def _resolve_surface_ref(
    site: Site | None,
    slab: Atoms,
    mat_type: str,
    *,
    cell: np.ndarray | None = None,
    positions: np.ndarray | None = None,
) -> tuple[float, bool]:
    """Return *(surface_ref, is_local_ref)* for height / z-offset calculations.

    Placement always uses the **site frame**: ``surface_ref`` is the
    coordinating-atom plane along ``site.normal`` (max of supports), or the
    site vertex for pores / empty supports. Never a plugin-lifted ``site.xyz``.
    ``is_local_ref`` is always ``True`` when a site is present.
    Slab-cell ``+z`` is only the fallback when *site* is ``None`` or the site
    normal is degenerate.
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
        site_normal = np.asarray(site.normal, dtype=float)
        nrm = float(np.linalg.norm(site_normal))
        if nrm <= _VECTOR_NORM_EPS:
            # Degenerate site normal: match _pose_from_spec outward slab normal.
            if cell_has_volume(cell_arr):
                out_n = _slab_outward_normal(pos, cell_arr)
                return float(np.dot(site_xyz, out_n)), True
            return float(_height_along_slab_normal(site_xyz, cell_arr)), True
        n_hat = site_normal / nrm
        vertex_h = float(np.dot(site_xyz, n_hat))
        if site.kind == "void":
            return vertex_h, True
        return (
            _height_above_supports(
                site,
                pos,
                n_hat,
                reduce="max",
                fallback=vertex_h,
                cell=cell_arr,
                pbc=material_aware_pbc(mat_type),
            ),
            True,
        )
    # No site: Cartesian / radial fallback (intentional no-site generators).
    if cell_has_volume(cell_arr):
        return (
            float(np.max(_height_along_slab_normal(pos, cell_arr))),
            False,
        )
    com = np.mean(pos, axis=0)
    logger.debug(
        "Resolving surface reference for %s without a site; using radial "
        "distance from COM",
        mat_type,
    )
    return (
        float(np.max(np.linalg.norm(pos - com, axis=1))),
        False,
    )
