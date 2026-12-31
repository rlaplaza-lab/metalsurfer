"""Joint n-adsorbate configs for n-tuplet saturation.

With ``AdsorptionConfig.saturation_molecules_per_step > 1`` each saturation
trial is one initial structure with exactly *n* adsorbates, relaxed together
via TorchSim. Placement-only CPU work builds mutually clear packs
(:func:`assemble_quota_joint_configs`); relaxation and validation run in batch
(:func:`evaluate_composite_batch`).

INVARIANT (substrate-prefix contract): adsorbate atoms come strictly AFTER the
substrate prefix in every composite. Freeze constraints, desorption checks,
decomposition filters, symmetry analysis, and
:func:`workflow.shared._build_surface_reference_slab` all rely on it.

Energy representation: ``energy_adslab`` and ``energy_adsorbate`` are the
composite totals; ``energy_adsorption`` is **per molecule**
``E_ads_total / n`` where ``E_ads_total = E(composite) - E_slab - sum_i E_mol``.
Thus ``n * energy_adsorption = energy_adslab - energy_slab - energy_adsorbate``.
Per-unit identity lives in ``molecule``, ``placement_id``, ``placement_descriptor``,
and ``distance``.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from ase import Atoms

from .._geom_pbc import (
    mic_unwrapped_positions,
    minimum_image_cartesian_delta,
    slab_normal,
)
from .._logging import log_context
from .._utils import cell_has_volume
from ..config import AdsorptionConfig
from ..filters import (
    _min_covalent_ratio_from_arrays,
    _pbc_for_cell,
)
from ..models import PlacementDescriptor, ScreeningResult, saturation_molecule_label
from ..optimization import optimize_adsorbate_slab_batched
from ..placement._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _GEOM_TOL_FINE,
    _MOTIF_NOVELTY_WEIGHT,
    _VECTOR_NORM_EPS,
)
from ..placement._material import calculator_pbc_for_atoms, material_aware_pbc
from ..placement.clash import (
    clash_bounds_for_adsorbate,
    compose_quaternion_with_azimuth,
    resolve_rigid_clash,
    tuplet_clash_rescue_floor,
)
from ..placement.cutoffs import (
    pair_thresholds,
    tabulated_radii,
    within_cutoff,
)
from ..placement.geometry import (
    SiteNeighborTable,
    _mol_slab_pairwise_distances,
    build_site_neighbor_table,
    calculate_min_distance,
    compute_surface_site_frame,
    quaternion_to_rotation_matrix,
    unit_normal,
)
from ..placement.occupancy import incoming_inplane_radius, lateral_contact_shell
from ..placement.pose.checks import _validate_posed_adsorbate
from ..placement.pose.context import com_z_offset, no_site_radial_origin
from ..placement.pose.finalize import _optional_slab_xy_frac
from ..placement.pose.recovery import prepare_culled_clash_inputs
from ..placement.site_context import SiteContext
from ..surface_prep.freeze import frozen_indices_from_constraints
from .shared import (
    _check_adsorption_energy_cap,
    _check_binding_distance,
    _copy_with_material_pbc,
    _maybe_write_initial_placements,
    _propagate_charge_and_spin,
    _validate_relaxed_structure_common,
)

logger = logging.getLogger(__name__)

TopologyCheck = Callable[[Atoms, list[str], list[tuple[int, int]]], tuple[bool, str]]

__all__ = [
    "assemble_quota_joint_configs",
    "build_composite_candidate",
    "evaluate_composite_batch",
]


def _extract_adsorbate_for_composite(
    result: ScreeningResult,
    slab_atoms: Atoms,
) -> Atoms:
    """Slice the adsorbate suffix while stripping inherited slab charge/spin."""
    frag = result.atoms[result.slab_size :]
    if np.any(slab_atoms.get_pbc()):
        frag.info.pop("charge", None)
        frag.info.pop("spin", None)
        return frag
    slab_q, frag_q = slab_atoms.info.get("charge"), frag.info.get("charge")
    if slab_q is not None and frag_q is not None:
        dq = float(frag_q) - float(slab_q)
        frag.info["charge"] = round(dq) if dq.is_integer() else dq
    slab_s, frag_s = slab_atoms.info.get("spin"), frag.info.get("spin")
    if (
        slab_s is not None
        and frag_s is not None
        and int(slab_s) > 0
        and int(frag_s) > 0
    ):
        frag.info["spin"] = 1 + max(0, (int(frag_s) - 1) - (int(slab_s) - 1))
    return frag


def build_composite_candidate(
    slab_atoms: Atoms,
    adsorbates: Sequence[Atoms],
) -> Atoms:
    """Build one candidate: substrate prefix followed by *adsorbates* in order.

    Parameters
    ----------
    slab_atoms
        Current coverage slab (bare substrate prefix + any pre-adsorbed units).
    adsorbates
        Adsorbate-only fragments to append, in tuplet selection order.

    Returns
    -------
    Atoms
        Combined structure with PBC set via
        :func:`placement._material.calculator_pbc_for_atoms`. FixAtoms
        constraints refer to the untouched substrate prefix.
    """
    composite = slab_atoms.copy()
    for adsorbate in adsorbates:
        composite.extend(adsorbate)
    _propagate_charge_and_spin(composite, slab_atoms, *adsorbates)
    composite.set_pbc(calculator_pbc_for_atoms(composite))
    return composite


_FragCache = dict[int, tuple[ScreeningResult, Atoms]]


def _fragment_of(
    result: ScreeningResult,
    cache: _FragCache | None = None,
) -> Atoms:
    """Return the adsorbate suffix fragment of *result*, guarding id() reuse."""
    if cache is None:
        return result.atoms[result.slab_size :]
    key = id(result)
    cached = cache.get(key)
    if cached is not None and cached[0] is result:
        return cached[1]
    frag = result.atoms[result.slab_size :]
    cache[key] = (result, frag)
    return frag


def _unwrapped_positions_and_com(
    pos: np.ndarray,
    *,
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return PBC-unwrapped coordinates and mean COM for an adsorbate fragment."""
    arr = np.asarray(pos, dtype=float)
    if len(arr) == 0:
        return arr, np.zeros(3, dtype=float)
    unwrapped = (
        mic_unwrapped_positions(arr, cell, pbc)
        if (
            len(arr) > 1
            and cell is not None
            and pbc is not None
            and bool(np.any(pbc))
            and cell_has_volume(cell)
        )
        else arr
    )
    return unwrapped, np.mean(unwrapped, axis=0)


def _resolve_site_normal(
    candidate: ScreeningResult,
    slab_atoms: Atoms,
    *,
    site_context: SiteContext | None = None,
    site_normal: np.ndarray | None = None,
) -> np.ndarray:
    """Return unit outward normal from *site_normal*/*site_context*, else slab normal."""
    z_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    if site_normal is not None:
        arr = np.asarray(site_normal, dtype=float).reshape(3)
        if float(np.linalg.norm(arr)) > _VECTOR_NORM_EPS:
            return unit_normal(arr, fallback=z_hat)
    if site_context is not None and site_context.sites:
        idx = int(candidate.placement_descriptor.site_index)
        if 0 <= idx < len(site_context.sites):
            arr = np.asarray(site_context.sites[idx].normal, dtype=float).reshape(3)
            if float(np.linalg.norm(arr)) > _VECTOR_NORM_EPS:
                return unit_normal(arr, fallback=z_hat)
    cell = np.asarray(slab_atoms.get_cell(), dtype=float)
    if (
        cell.shape == (3, 3)
        and bool(np.all(np.isfinite(cell)))
        and float(np.linalg.norm(np.cross(cell[0], cell[1]))) > _VECTOR_NORM_EPS
    ):
        return slab_normal(cell)
    return z_hat


@dataclass(frozen=True)
class _SlabRescueCloud:
    """Precomputed slab positions and radii invariant across a tuplet assembly."""

    positions: np.ndarray
    covalent_radii: np.ndarray
    vdw_radii: np.ndarray | None = None


def _apply_suffix_to_result(
    result: ScreeningResult,
    new_suffix: np.ndarray,
    *,
    az_delta: float | None = None,
    slab_atoms: Atoms,
    site_normal: np.ndarray | None = None,
    material_type: str = "slab",
    n_substrate: int | None = None,
) -> ScreeningResult:
    """Return a copy with adsorbate suffix positions (and descriptor COM/quat) updated."""
    atoms = result.atoms.copy()
    pos = atoms.get_positions()
    pos[result.slab_size :] = np.asarray(new_suffix, dtype=float)
    atoms.set_positions(pos)
    cell = np.asarray(slab_atoms.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)
    _, com = _unwrapped_positions_and_com(new_suffix, cell=cell, pbc=pbc)
    desc = result.placement_descriptor
    quat_w, quat_x, quat_y, quat_z = desc.quat_w, desc.quat_x, desc.quat_y, desc.quat_z
    n_hat = _resolve_site_normal(result, slab_atoms, site_normal=site_normal)
    if (
        az_delta is not None
        and quat_w is not None
        and quat_x is not None
        and quat_y is not None
        and quat_z is not None
    ):
        quat_w, quat_x, quat_y, quat_z = compose_quaternion_with_azimuth(
            (quat_w, quat_x, quat_y, quat_z),
            az_delta,
            n_hat,
        )
    surface_ref = (
        float(desc.surface_ref_z_abs) if desc.surface_ref_z_abs is not None else 0.0
    )
    radial_origin: np.ndarray | None = None
    if int(desc.site_index) < 0:
        n_ref = (
            len(slab_atoms)
            if n_substrate is None or not (0 < int(n_substrate) <= len(slab_atoms))
            else int(n_substrate)
        )
        radial_origin = no_site_radial_origin(
            np.asarray(slab_atoms.get_positions()[:n_ref], dtype=float),
            cell,
        )
    z_offset = com_z_offset(
        com,
        normal=n_hat,
        surface_ref=surface_ref,
        radial_origin=radial_origin,
    )
    site_xy_frac_a, site_xy_frac_b = desc.site_xy_frac_a, desc.site_xy_frac_b
    if material_type in ("slab", "porous") and cell_has_volume(cell):
        site_xy_frac_a, site_xy_frac_b = _optional_slab_xy_frac(com, cell)
    new_desc = replace(
        desc,
        x=float(com[0]),
        y=float(com[1]),
        x_abs=float(com[0]),
        y_abs=float(com[1]),
        z_abs=float(com[2]),
        z_offset=z_offset,
        site_xy_frac_a=site_xy_frac_a,
        site_xy_frac_b=site_xy_frac_b,
        quat_w=quat_w,
        quat_x=quat_x,
        quat_y=quat_y,
        quat_z=quat_z,
    )
    return replace(result, atoms=atoms, placement_descriptor=new_desc)


def _try_rescue_suffix(
    candidate: ScreeningResult,
    fixed_pos: np.ndarray,
    fixed_radii: np.ndarray,
    *,
    n_substrate: int,
    slab_atoms: Atoms,
    cell: np.ndarray,
    pbc: list[bool],
    config: AdsorptionConfig,
    material_type: str = "slab",
    site_context: SiteContext | None = None,
    fixed_vdw_radii: np.ndarray | None,
) -> ScreeningResult | None:
    """Clash-descend a candidate suffix against *fixed_pos*; None if unsalvageable."""
    ads = candidate.atoms[candidate.slab_size :].copy()
    unwrapped_pos, origin = _unwrapped_positions_and_com(
        np.asarray(ads.get_positions(), dtype=float), cell=cell, pbc=pbc
    )
    n_hat = _resolve_site_normal(candidate, slab_atoms, site_context=site_context)
    frame = compute_surface_site_frame(n_hat)
    bounds = clash_bounds_for_adsorbate(
        ads,
        config,
        footprint_radius=incoming_inplane_radius(
            ads, footprint_scale=float(config.occupancy_footprint_scale)
        ),
    )
    ads_syms = list(ads.get_chemical_symbols())
    moving_r = tabulated_radii(ads_syms, kind="covalent")
    n_sub = int(n_substrate)
    enforce_vdw = bool(config.reject_vdw_overlaps) and len(fixed_radii) > 0
    moving_vdw = tabulated_radii(ads_syms, kind="vdw") if enforce_vdw else None
    mol_extent = (
        float(np.max(np.linalg.norm(unwrapped_pos - origin, axis=1)))
        if len(unwrapped_pos) > 0
        else 0.0
    )
    culled_pos, culled_radii, thresholds = prepare_culled_clash_inputs(
        origin,
        mol_extent,
        bounds,
        moving_cov_r=moving_r,
        fixed_pos=fixed_pos,
        fixed_cov_r=fixed_radii,
        n_substrate=n_sub,
        cell=cell,
        pbc=pbc,
        config=config,
        enforce_vdw=enforce_vdw,
        moving_vdw_r=moving_vdw,
        fixed_vdw_r=fixed_vdw_radii,
    )
    new_pos, az_delta, ok = resolve_rigid_clash(
        ads,
        culled_pos,
        culled_radii,
        origin=origin,
        site_frame=frame,
        cell=cell,
        pbc=pbc,
        config=config,
        thresholds=thresholds,
        bounds=bounds,
        moving_radii=moving_r,
    )
    if not ok:
        return None
    rescued_ads = ads.copy()
    rescued_ads.set_positions(new_pos)
    sub_for_sites = slab_atoms[:n_sub] if 0 < n_sub < len(slab_atoms) else None
    fail_reason = _validate_posed_adsorbate(
        rescued_ads,
        slab_atoms,
        config,
        slab_for_sites=sub_for_sites,
        material_type=material_type,
    )
    if fail_reason is not None:
        return None
    return _apply_suffix_to_result(
        candidate,
        new_pos,
        az_delta=az_delta,
        slab_atoms=slab_atoms,
        site_normal=n_hat,
        material_type=material_type,
        n_substrate=n_sub,
    )


def _maybe_slab_rescue_cloud(
    slab_atoms: Atoms,
    config: AdsorptionConfig,
) -> _SlabRescueCloud | None:
    """Build slab rescue cloud when clash descent is enabled, else ``None``."""
    if not config.placement_clash_descent:
        return None
    symbols = list(slab_atoms.get_chemical_symbols())
    fixed_vdw = (
        tabulated_radii(symbols, kind="vdw")
        if config.reject_vdw_overlaps and symbols
        else None
    )
    return _SlabRescueCloud(
        positions=np.asarray(slab_atoms.get_positions(), dtype=float),
        covalent_radii=tabulated_radii(symbols, kind="covalent"),
        vdw_radii=fixed_vdw,
    )


@dataclass(frozen=True)
class _PackingContext:
    """Shared geometry, caches, and config threaded through tuplet packing."""

    slab_atoms: Atoms
    cell: np.ndarray
    pbc: np.ndarray
    ratio_pbc: list[bool]
    inner: float
    outer: float
    config: AdsorptionConfig
    material_type: str
    n_substrate: int
    site_context: SiteContext | None
    neighbor_table: SiteNeighborTable
    frag_cache: _FragCache
    frame_cache: _FrameCache
    seen_motifs: _MotifHistory
    slab_cloud: _SlabRescueCloud | None
    pre_ads_frag: Atoms | None
    pre_ads_pos: np.ndarray | None
    pre_ads_radii: np.ndarray | None
    pre_ads_vdw_radii: np.ndarray | None


def _make_packing_context(
    slab_atoms: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    n_substrate: int | None = None,
    site_context: SiteContext | None = None,
    neighbor_table: SiteNeighborTable | None = None,
    frag_cache: _FragCache | None = None,
    frame_cache: _FrameCache | None = None,
    seen_motifs: _MotifHistory | None = None,
    slab_cloud: _SlabRescueCloud | None = None,
    resolve_slab_cloud: bool = True,
) -> _PackingContext:
    substrate_n = len(slab_atoms) if n_substrate is None else int(n_substrate)
    if substrate_n < 0 or substrate_n > len(slab_atoms):
        raise ValueError(
            f"n_substrate ({substrate_n}) must be in [0, {len(slab_atoms)}] "
            "(coverage slab length)"
        )
    cell = np.asarray(slab_atoms.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(material_type), dtype=bool)
    ratio_pbc = _pbc_for_cell(material_type, cell)
    inner, outer = lateral_contact_shell(config.connectivity_multiplier)
    pre_ads_frag = slab_atoms[substrate_n:] if substrate_n < len(slab_atoms) else None
    pre_ads_pos: np.ndarray | None = None
    pre_ads_radii: np.ndarray | None = None
    pre_ads_vdw_radii: np.ndarray | None = None
    if pre_ads_frag is not None and len(pre_ads_frag) > 0:
        pre_ads_syms = list(pre_ads_frag.get_chemical_symbols())
        pre_ads_pos = np.asarray(pre_ads_frag.get_positions(), dtype=float)
        pre_ads_radii = tabulated_radii(pre_ads_syms, kind="covalent")
        if config.reject_vdw_overlaps:
            pre_ads_vdw_radii = tabulated_radii(pre_ads_syms, kind="vdw")
    cloud = (
        slab_cloud
        if slab_cloud is not None or not resolve_slab_cloud
        else _maybe_slab_rescue_cloud(slab_atoms, config)
    )
    return _PackingContext(
        slab_atoms=slab_atoms,
        cell=cell,
        pbc=pbc,
        ratio_pbc=ratio_pbc,
        inner=inner,
        outer=outer,
        config=config,
        material_type=material_type,
        n_substrate=substrate_n,
        site_context=site_context,
        neighbor_table=(
            neighbor_table if neighbor_table is not None else SiteNeighborTable({}, {})
        ),
        frag_cache=frag_cache if frag_cache is not None else {},
        frame_cache=frame_cache if frame_cache is not None else {},
        seen_motifs=seen_motifs if seen_motifs is not None else {},
        slab_cloud=cloud,
        pre_ads_frag=pre_ads_frag,
        pre_ads_pos=pre_ads_pos,
        pre_ads_radii=pre_ads_radii,
        pre_ads_vdw_radii=pre_ads_vdw_radii,
    )


def _fragments_pair_clear(
    pos_a: np.ndarray,
    cov_a: np.ndarray,
    vdw_a: np.ndarray | None,
    pos_b: np.ndarray,
    cov_b: np.ndarray,
    vdw_b: np.ndarray | None,
    pack_ctx: _PackingContext,
    *,
    check_cov: bool,
) -> bool:
    """Return True when two adsorbate fragments satisfy covalent and optional vdW gates."""
    enforce_vdw = bool(pack_ctx.config.reject_vdw_overlaps)
    check_vdw = enforce_vdw and vdw_a is not None and vdw_b is not None
    if not check_cov and not check_vdw:
        return True
    dists = _mol_slab_pairwise_distances(
        pos_a, pos_b, pack_ctx.cell, pack_ctx.ratio_pbc
    )
    if check_cov and bool(
        np.any(
            within_cutoff(
                dists,
                pair_thresholds(
                    cov_a, cov_b, float(pack_ctx.config.connectivity_multiplier)
                ),
            )
        )
    ):
        return False
    return not (
        check_vdw
        and vdw_a is not None
        and vdw_b is not None
        and bool(
            np.any(
                within_cutoff(
                    dists,
                    pair_thresholds(
                        vdw_a, vdw_b, float(pack_ctx.config.vdw_overlap_scale)
                    ),
                )
            )
        )
    )


def _build_tuplet_rescue_cloud(
    packed: Sequence[ScreeningResult],
    fragments: Sequence[Atoms],
    pack_ctx: _PackingContext,
    *,
    enforce_vdw: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Assemble combined fixed positions, covalent radii, and optional vdW radii for clash rescue."""
    slab_cloud = (
        pack_ctx.slab_cloud
        if pack_ctx.slab_cloud is not None
        else _maybe_slab_rescue_cloud(pack_ctx.slab_atoms, pack_ctx.config)
    )
    assert slab_cloud is not None
    pos_chunks = [
        slab_cloud.positions,
        *(np.asarray(f.get_positions(), dtype=float) for f in fragments),
    ]
    rad_chunks = [slab_cloud.covalent_radii]
    vdw_chunks = (
        [slab_cloud.vdw_radii]
        if enforce_vdw and slab_cloud.vdw_radii is not None
        else []
    )
    for prev, frag_o in zip(packed, fragments, strict=True):
        rad_chunks.append(
            _pose_lateral_frame(
                frag_o,
                prev.placement_descriptor,
                pack_ctx.frame_cache,
                cell=pack_ctx.cell,
                pbc=pack_ctx.pbc,
            ).cov_radii
        )
        if enforce_vdw:
            vdw_chunks.append(
                tabulated_radii(list(frag_o.get_chemical_symbols()), kind="vdw")
            )
    return (
        np.vstack(pos_chunks),
        np.concatenate(rad_chunks),
        np.concatenate(vdw_chunks) if enforce_vdw and vdw_chunks else None,
    )


def _append_to_packed_tuplet(
    packed: Sequence[ScreeningResult],
    winner: ScreeningResult,
    pack_ctx: _PackingContext,
    *,
    group_cleared: bool = False,
    known_clash: bool = False,
) -> ScreeningResult | None:
    """Validate (and optionally clash-rescue) *winner* against already-packed units."""
    if not packed:
        return winner

    config, cell, pbc = pack_ctx.config, pack_ctx.cell, pack_ctx.ratio_pbc
    enforce_vdw = bool(config.reject_vdw_overlaps)
    fragments = [_fragment_of(prev, pack_ctx.frag_cache) for prev in packed]
    cand_frag = _fragment_of(winner, pack_ctx.frag_cache)
    group_targets: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] | None = None

    def _is_clear(
        frag: Atoms,
        desc: PlacementDescriptor,
        *,
        check_group: bool = True,
    ) -> bool:
        nonlocal group_targets
        need_group = check_group or enforce_vdw
        has_pre_ads = (
            pack_ctx.pre_ads_pos is not None and pack_ctx.pre_ads_radii is not None
        )
        if not need_group and not has_pre_ads:
            return True
        frame_f = _pose_lateral_frame(
            frag, desc, pack_ctx.frame_cache, cell=cell, pbc=pack_ctx.pbc
        )
        if frame_f.positions.size == 0:
            return True
        vdw_f = (
            tabulated_radii(list(frag.get_chemical_symbols()), kind="vdw")
            if enforce_vdw
            else None
        )
        if need_group:
            if group_targets is None:
                group_targets = [
                    (
                        frame_o.positions,
                        frame_o.cov_radii,
                        tabulated_radii(list(other.get_chemical_symbols()), kind="vdw")
                        if enforce_vdw
                        else None,
                    )
                    for prev, other in zip(packed, fragments, strict=True)
                    if (
                        frame_o := _pose_lateral_frame(
                            other,
                            prev.placement_descriptor,
                            pack_ctx.frame_cache,
                            cell=cell,
                            pbc=pack_ctx.pbc,
                        )
                    ).positions.size
                    > 0
                ]
            for pos_o, cov_o, vdw_o in group_targets:
                if not _fragments_pair_clear(
                    frame_f.positions,
                    frame_f.cov_radii,
                    vdw_f,
                    pos_o,
                    cov_o,
                    vdw_o,
                    pack_ctx,
                    check_cov=check_group,
                ):
                    return False
        if not has_pre_ads:
            return True
        assert pack_ctx.pre_ads_pos is not None and pack_ctx.pre_ads_radii is not None
        return _fragments_pair_clear(
            frame_f.positions,
            frame_f.cov_radii,
            vdw_f,
            pack_ctx.pre_ads_pos,
            pack_ctx.pre_ads_radii,
            pack_ctx.pre_ads_vdw_radii,
            pack_ctx,
            check_cov=True,
        )

    if not known_clash and _is_clear(
        cand_frag, winner.placement_descriptor, check_group=not group_cleared
    ):
        return winner
    if not config.placement_clash_descent:
        return None

    clearance_frags = (
        [*fragments, pack_ctx.pre_ads_frag]
        if pack_ctx.pre_ads_frag is not None
        else fragments
    )
    suffix = np.asarray(cand_frag.get_positions(), dtype=float)
    fixed_syms = [s for f in clearance_frags for s in f.get_chemical_symbols()]
    clearance_dists = [
        float(np.min(_mol_slab_pairwise_distances(suffix, pos, cell, pbc)))
        for f in clearance_frags
        if (pos := np.asarray(f.get_positions(), dtype=float)).size
    ]
    if min(clearance_dists, default=float("inf")) < tuplet_clash_rescue_floor(
        list(cand_frag.get_chemical_symbols()), fixed_syms
    ):
        return None

    fixed_pos, fixed_radii, fixed_vdw = _build_tuplet_rescue_cloud(
        packed, fragments, pack_ctx, enforce_vdw=enforce_vdw
    )
    rescued = _try_rescue_suffix(
        winner,
        fixed_pos,
        fixed_radii,
        n_substrate=pack_ctx.n_substrate,
        slab_atoms=pack_ctx.slab_atoms,
        cell=cell,
        pbc=pbc,
        config=config,
        material_type=pack_ctx.material_type,
        site_context=pack_ctx.site_context,
        fixed_vdw_radii=fixed_vdw,
    )
    if rescued is None:
        return None
    return (
        rescued
        if _is_clear(rescued.atoms[rescued.slab_size :], rescued.placement_descriptor)
        else None
    )


def _pose_site(pose: ScreeningResult) -> int:
    return int(pose.placement_descriptor.site_index)


def _resolve_typed_labels(
    site_ids: Iterable[int],
    site_types: Mapping[int, str] | None,
    fallback_labels: Mapping[int, str],
) -> dict[int, str] | None:
    """Return complete site-type map covering *site_ids*, or ``None`` if incomplete."""
    required = set(site_ids)
    labels: dict[int, str] = (
        {int(s): str(lbl) for s, lbl in site_types.items()}
        if site_types is not None
        else {}
    )
    if not (labels and required.issubset(labels)):
        labels.update(fallback_labels)
    return labels if labels and required.issubset(labels) else None


def _build_neighbor_table_from_fragments(
    fragments: Iterable[tuple[Atoms, PlacementDescriptor]],
    slab_atoms: Atoms,
    material_type: str,
    *,
    site_types: Mapping[int, str] | None = None,
) -> SiteNeighborTable | None:
    """Build a SiteNeighborTable from ``(adsorbate, descriptor)`` pairs."""
    cell = np.asarray(slab_atoms.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)
    acc: dict[int, list[np.ndarray]] = {}
    pose_labels: dict[int, str] = {}
    for ads, desc in fragments:
        sid = int(desc.site_index)
        _, com = _unwrapped_positions_and_com(
            np.asarray(ads.get_positions(), dtype=float),
            cell=cell,
            pbc=pbc,
        )
        acc.setdefault(sid, []).append(com)
        if desc.site_type is not None:
            pose_labels[sid] = str(desc.site_type)
    if not acc:
        return None
    positions = {sid: np.mean(np.stack(rows), axis=0) for sid, rows in acc.items()}
    typed = _resolve_typed_labels(positions, site_types, pose_labels)
    return build_site_neighbor_table(positions, cell, pbc, typed)


def _neighbor_table_for_poses(
    poses: Sequence[ScreeningResult],
    slab_atoms: Atoms,
    material_type: str,
    site_positions: Mapping[int, np.ndarray] | None,
    site_types: Mapping[int, str] | None,
) -> SiteNeighborTable:
    """Resolve site coordinates/types and build the neighbor table once."""
    if site_positions is None:
        table = _build_neighbor_table_from_fragments(
            (
                (pose.atoms[pose.slab_size :], pose.placement_descriptor)
                for pose in poses
            ),
            slab_atoms,
            material_type,
            site_types=site_types,
        )
        return table if table is not None else SiteNeighborTable({}, {})
    positions = dict(site_positions)
    pose_labels = {
        _pose_site(pose): str(lbl)
        for pose in poses
        if (lbl := pose.placement_descriptor.site_type) is not None
    }
    typed = _resolve_typed_labels(positions, site_types, pose_labels)
    return build_site_neighbor_table(
        positions,
        np.asarray(slab_atoms.get_cell(), dtype=float),
        material_aware_pbc(material_type),
        typed,
    )


def _catalog_site_geometry(
    site_context: SiteContext | None,
    site_ids: Sequence[int | None],
) -> tuple[dict[int, np.ndarray] | None, dict[int, str] | None]:
    """Return full catalog ``(positions, site_types)`` when all *site_ids* resolve."""
    if site_context is None or not site_context.sites:
        return None, None
    sites = site_context.sites
    if any(sid is None or sid < 0 or sid >= len(sites) for sid in site_ids):
        return None, None
    positions = {
        index: np.asarray(site.xyz, dtype=float) for index, site in enumerate(sites)
    }
    types = {index: str(site.site_type) for index, site in enumerate(sites)}
    return positions, types


def _resolve_catalog_neighbor_table(
    site_context: SiteContext | None,
    site_ids: Sequence[int | None],
    slab_atoms: Atoms,
    material_type: str,
) -> SiteNeighborTable | None:
    """Resolve full catalog geometry and precompute its neighbor table once."""
    catalog, catalog_types = _catalog_site_geometry(site_context, site_ids)
    if catalog is None:
        return None
    return build_site_neighbor_table(
        catalog,
        np.asarray(slab_atoms.get_cell(), dtype=float),
        material_aware_pbc(material_type),
        catalog_types,
    )


def _accept_packed_pose(
    group: Sequence[ScreeningResult],
    index: int,
    *,
    pose_at: Callable[[int], ScreeningResult | None],
    site_at: Callable[[int], int | None],
    packed_sites: set[int],
    pack_ctx: _PackingContext,
    group_cleared: bool = False,
    known_clash: bool = False,
) -> tuple[list[ScreeningResult], int] | None:
    """Materialize *index* and keep it when the exact pack is clash-free."""
    site = site_at(index)
    if site is None or (int(site) >= 0 and int(site) in packed_sites):
        return None
    pose = pose_at(index)
    if pose is None:
        return None
    pose_site = _pose_site(pose)
    if pose_site >= 0 and pose_site in packed_sites:
        return None
    accepted = _append_to_packed_tuplet(
        group,
        pose,
        pack_ctx,
        group_cleared=group_cleared,
        known_clash=known_clash,
    )
    return ([*group, accepted], index) if accepted is not None else None


_ContactMotif = tuple[np.ndarray, np.ndarray]
_SpeciesPairKey = tuple[str, str]
_MotifHistory = dict[_SpeciesPairKey, list[_ContactMotif]]
_MAX_MOTIF_DIST_SQ = 8.0  # max ||u1 - u2||^2 + ||v1 - v2||^2 on S^2 x S^2
_BIN_ISOLATED = 0
_BIN_NEIGHBOR = 1
_BIN_LATERAL = 2


@dataclass(frozen=True)
class _LateralPoseFrame:
    """Cached positions, covalent radii, bounding sphere, and rotation for packing."""

    positions: np.ndarray
    cov_radii: np.ndarray
    com: np.ndarray
    radius: float
    max_cov_r: float
    rot: np.ndarray
    isotropic: bool


_FrameCache = dict[int, tuple[Atoms, _LateralPoseFrame]]


def _pose_lateral_frame(
    frag: Atoms,
    descriptor: PlacementDescriptor,
    cache: _FrameCache,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> _LateralPoseFrame:
    """Return cached PBC-safe bounding-sphere and rotation metadata for an adsorbate pose."""
    key = id(frag)
    cached = cache.get(key)
    if cached is not None and cached[0] is frag:
        return cached[1]
    pos = np.asarray(frag.get_positions(), dtype=float)
    raw_q = (
        descriptor.quat_w,
        descriptor.quat_x,
        descriptor.quat_y,
        descriptor.quat_z,
    )
    has_rot = all(q is not None and math.isfinite(float(q)) for q in raw_q)
    rot = (
        quaternion_to_rotation_matrix(
            np.array([float(q) for q in raw_q], dtype=float)  # type: ignore[arg-type]
        )
        if has_rot
        else np.eye(3, dtype=float)
    )
    if len(pos) == 0:
        frame = _LateralPoseFrame(
            pos, np.empty(0, dtype=float), np.zeros(3, dtype=float), 0.0, 0.0, rot, True
        )
    else:
        unwrapped, com = _unwrapped_positions_and_com(pos, cell=cell, pbc=pbc)
        radius = float(np.max(np.linalg.norm(unwrapped - com, axis=1)))
        cov = tabulated_radii(frag.get_chemical_symbols(), kind="covalent")
        frame = _LateralPoseFrame(
            positions=pos,
            cov_radii=cov,
            com=com,
            radius=radius,
            max_cov_r=float(np.max(cov)),
            rot=rot,
            isotropic=(len(pos) <= 1)
            or (radius <= _CONTACT_CLEARANCE_PAD_ANGSTROM)
            or (not has_rot),
        )
    cache[key] = (frag, frame)
    return frame


def _motif_dist_sq(
    left: _ContactMotif, right: _ContactMotif, *, symmetric: bool
) -> float:
    """Squared distance between two ``(u_A, u_B)`` body-frame contacts."""
    u1, v1 = left
    u2, v2 = right
    direct = float(np.dot(u1 - u2, u1 - u2) + np.dot(v1 - v2, v1 - v2))
    if not symmetric:
        return direct
    return min(direct, float(np.dot(u1 - v2, u1 - v2) + np.dot(v1 - u2, v1 - u2)))


def _lateral_contact_geometry(
    cand_frame: _LateralPoseFrame,
    group_frames: Sequence[_LateralPoseFrame],
    *,
    cand_mol: str = "",
    group_mols: Sequence[str] | None = None,
    group_coms: np.ndarray | None = None,
    cell: np.ndarray,
    pbc: np.ndarray,
    ratio_pbc: list[bool],
    inner: float,
    outer: float,
    seen_motifs: Mapping[_SpeciesPairKey, Sequence[_ContactMotif]],
) -> tuple[int, float, float, list[tuple[_SpeciesPairKey, _ContactMotif]]]:
    """Return ``(n_lateral, novelty, best_ratio, keyed_motifs)``; ``n_lateral == -1`` on clash."""
    if not group_frames:
        return 0, 0.0, float("inf"), []
    n_lat = 0
    best_ratio = float("inf")
    motifs: list[tuple[_SpeciesPairKey, _ContactMotif]] = []
    g_mols = list(group_mols) if group_mols is not None else [""] * len(group_frames)
    coms = (
        group_coms
        if group_coms is not None
        else np.vstack([g.com for g in group_frames])
    )
    deltas = minimum_image_cartesian_delta(cand_frame.com - coms, cell, pbc)
    dists = np.linalg.norm(deltas, axis=1)
    for idx_g, (g_frame, g_mol) in enumerate(zip(group_frames, g_mols, strict=True)):
        dist = float(dists[idx_g])
        bound = (
            cand_frame.radius
            + g_frame.radius
            + outer * (cand_frame.max_cov_r + g_frame.max_cov_r)
            + _CONTACT_CLEARANCE_PAD_ANGSTROM
        )
        if dist > bound:
            continue
        ratio = _min_covalent_ratio_from_arrays(
            cand_frame.positions,
            cand_frame.cov_radii,
            g_frame.positions,
            g_frame.cov_radii,
            cell=cell,
            pbc=ratio_pbc,
        )
        if ratio <= inner:
            return -1, 0.0, float("inf"), []
        if ratio > outer:
            continue
        n_lat += 1
        best_ratio = min(best_ratio, ratio)
        if dist > _VECTOR_NORM_EPS and not (g_frame.isotropic and cand_frame.isotropic):
            v_gc = deltas[idx_g] / dist
            u_g = np.zeros(3) if g_frame.isotropic else g_frame.rot.T @ v_gc
            u_c = np.zeros(3) if cand_frame.isotropic else cand_frame.rot.T @ (-v_gc)
            motifs.append(
                ((g_mol, cand_mol), (u_g, u_c))
                if g_mol <= cand_mol
                else ((cand_mol, g_mol), (u_c, u_g))
            )
    if not motifs:
        return n_lat, 0.0, best_ratio, []
    novelty = max(
        _MAX_MOTIF_DIST_SQ
        if not (prior := seen_motifs.get(pair_key, ()))
        else min(
            _motif_dist_sq(cm, sm, symmetric=(pair_key[0] == pair_key[1]))
            for sm in prior
        )
        for pair_key, cm in motifs
    )
    return n_lat, novelty, best_ratio, motifs


def _select_packing_partner(
    group: Sequence[ScreeningResult],
    candidates: Sequence[int],
    *,
    pose_at: Callable[[int], ScreeningResult | None],
    site_at: Callable[[int], int | None],
    pack_ctx: _PackingContext,
    count_phase: int,
    peek_adsorbate: Callable[[int], tuple[Atoms, PlacementDescriptor] | None],
    mol_at: Callable[[int], str] | None = None,
) -> (
    tuple[
        list[ScreeningResult],
        int,
        int,
        list[tuple[_SpeciesPairKey, _ContactMotif]],
    ]
    | None
):
    """Next clash-free member. Later members round-robin occupancy & contact bins."""
    if not candidates:
        return None
    if not group:
        pose = pose_at(candidates[0])
        return ([pose], candidates[0], count_phase, []) if pose is not None else None

    packed_sites = {s for pose in group if (s := _pose_site(pose)) >= 0}
    cell, pbc, ratio_pbc = pack_ctx.cell, pack_ctx.pbc, pack_ctx.ratio_pbc
    inner, outer = pack_ctx.inner, pack_ctx.outer
    shell_mid = 0.5 * (inner + outer)
    shell_half = max(0.5 * (outer - inner), _GEOM_TOL_FINE)
    f_cache = pack_ctx.frame_cache
    motifs_history = pack_ctx.seen_motifs
    group_mols = [pose.molecule for pose in group]
    group_frames = [
        _pose_lateral_frame(
            _fragment_of(pose, pack_ctx.frag_cache),
            pose.placement_descriptor,
            f_cache,
            cell=cell,
            pbc=pbc,
        )
        for pose in group
    ]
    group_coms = np.vstack([g.com for g in group_frames])
    skip_clashing = not pack_ctx.config.placement_clash_descent

    bins: dict[int, list[tuple[tuple[float, ...], int]]] = defaultdict(list)
    motifs_by_idx: dict[int, list[tuple[_SpeciesPairKey, _ContactMotif]]] = {}
    cleared_indices: set[int] = set()
    clashing_indices: set[int] = set()
    for pos_i, index in enumerate(candidates):
        site = site_at(index)
        if site is None or (int(site) >= 0 and int(site) in packed_sites):
            continue
        nc = (
            pack_ctx.neighbor_table.count(int(site), packed_sites)
            if int(site) >= 0
            else 0
        )
        peeked = peek_adsorbate(index)
        if peeked is None:
            n_lat, contact_score, best_r = 0, 0.0, float("inf")
        else:
            cand_frag, cand_desc = peeked
            cand_mol = mol_at(index) if mol_at is not None else group_mols[0]
            n_lat, novelty, best_r, cand_motifs = _lateral_contact_geometry(
                _pose_lateral_frame(cand_frag, cand_desc, f_cache, cell=cell, pbc=pbc),
                group_frames,
                cand_mol=cand_mol,
                group_mols=group_mols,
                group_coms=group_coms,
                cell=cell,
                pbc=pbc,
                ratio_pbc=ratio_pbc,
                inner=inner,
                outer=outer,
                seen_motifs=motifs_history,
            )
            if n_lat < 0:
                if skip_clashing:
                    continue
                clashing_indices.add(index)
            else:
                cleared_indices.add(index)
            motifs_by_idx[index] = cand_motifs
            if n_lat > 0:
                shell_fit = max(0.0, 1.0 - abs(best_r - shell_mid) / shell_half)
                norm_nov = min(novelty, _MAX_MOTIF_DIST_SQ) / _MAX_MOTIF_DIST_SQ
                contact_score = -(shell_fit + _MOTIF_NOVELTY_WEIGHT * norm_nov)
            else:
                contact_score = 0.0
        if nc > 0:
            bins[_BIN_NEIGHBOR].append(
                (
                    (
                        0.0 if n_lat >= 0 else 1.0,
                        -float(nc),
                        -float(n_lat),
                        contact_score,
                        best_r,
                        float(pos_i),
                    ),
                    index,
                )
            )
        elif n_lat > 0:
            bins[_BIN_LATERAL].append(
                ((-float(n_lat), contact_score, best_r, float(pos_i)), index)
            )
        else:
            bins[_BIN_ISOLATED].append(
                ((0.0 if n_lat == 0 else 1.0, float(pos_i)), index)
            )
    if not bins:
        return None
    keys = sorted(bins)
    start = int(count_phase) % len(keys)
    for offset in range(len(keys)):
        key = keys[(start + offset) % len(keys)]
        for _rank, index in sorted(bins[key], key=lambda item: item[0]):
            picked = _accept_packed_pose(
                group,
                index,
                pose_at=pose_at,
                site_at=site_at,
                packed_sites=packed_sites,
                pack_ctx=pack_ctx,
                group_cleared=(index in cleared_indices),
                known_clash=(index in clashing_indices),
            )
            if picked is not None:
                packed, chosen = picked
                accepted_pose = packed[-1]
                orig_peek = peek_adsorbate(chosen)
                chosen_motifs = motifs_by_idx.get(chosen, [])
                if (
                    orig_peek is None
                    or accepted_pose.placement_descriptor is not orig_peek[1]
                    or not np.array_equal(
                        np.asarray(
                            accepted_pose.atoms.get_positions()[
                                accepted_pose.slab_size :
                            ],
                            dtype=float,
                        ),
                        np.asarray(orig_peek[0].get_positions(), dtype=float),
                    )
                ):
                    rescued_frag = _fragment_of(accepted_pose, pack_ctx.frag_cache)
                    rescued_frame = _pose_lateral_frame(
                        rescued_frag,
                        accepted_pose.placement_descriptor,
                        f_cache,
                        cell=cell,
                        pbc=pbc,
                    )
                    _, _, _, chosen_motifs = _lateral_contact_geometry(
                        rescued_frame,
                        group_frames,
                        cand_mol=accepted_pose.molecule,
                        group_mols=group_mols,
                        group_coms=group_coms,
                        cell=cell,
                        pbc=pbc,
                        ratio_pbc=ratio_pbc,
                        inner=inner,
                        outer=outer,
                        seen_motifs=motifs_history,
                    )
                return (
                    packed,
                    chosen,
                    int(count_phase) + offset + 1,
                    chosen_motifs,
                )
    return None


def _make_pool_accessors(
    pool: Sequence[ScreeningResult],
    frag_cache: _FragCache,
) -> tuple[
    Callable[[int], int],
    Callable[[int], tuple[Atoms, PlacementDescriptor]],
    Callable[[int], str],
]:
    """Build ``(site_at, peek_adsorbate, mol_at)`` closures for *pool*."""
    return (
        lambda index: _pose_site(pool[index]),
        lambda index: (
            _fragment_of(pool[index], frag_cache),
            pool[index].placement_descriptor,
        ),
        lambda index: pool[index].molecule,
    )


def _grow_packed_group(
    group: Sequence[ScreeningResult],
    candidates: Sequence[int],
    *,
    pose_at: Callable[[int], ScreeningResult | None],
    site_at: Callable[[int], int | None],
    pack_ctx: _PackingContext,
    count_phase: int,
    n_target: int,
    peek_adsorbate: Callable[[int], tuple[Atoms, PlacementDescriptor] | None],
    mol_at: Callable[[int], str] | None = None,
    out_motifs: list[tuple[_SpeciesPairKey, _ContactMotif]] | None = None,
) -> tuple[list[ScreeningResult], list[int], int]:
    """Extend *group* up to *n_target* by rotating across packing regimes."""
    packed = list(group)
    chosen: list[int] = []
    blocked: set[int] = set()
    phase = int(count_phase)
    group_motifs: list[tuple[_SpeciesPairKey, _ContactMotif]] = []
    while len(packed) < n_target:
        live = [index for index in candidates if index not in blocked]
        picked = _select_packing_partner(
            packed,
            live,
            pose_at=pose_at,
            site_at=site_at,
            pack_ctx=pack_ctx,
            count_phase=phase,
            peek_adsorbate=peek_adsorbate,
            mol_at=mol_at,
        )
        if picked is None:
            break
        packed, index, phase, new_motifs = picked
        blocked.add(index)
        chosen.append(index)
        group_motifs.extend(new_motifs)
    if out_motifs is not None:
        out_motifs.extend(group_motifs)
    return packed, chosen, phase


def _record_motifs(
    history: _MotifHistory,
    motifs: Sequence[tuple[tuple[str, str], _ContactMotif]],
) -> None:
    """Commit accepted lateral-contact motifs into *history*."""
    for pair_key, motif in motifs:
        history.setdefault(pair_key, []).append(motif)


def assemble_quota_joint_configs(
    pools: Mapping[str, Sequence[ScreeningResult]],
    *,
    quotas: Mapping[str, int],
    n_configs: int,
    slab_atoms: Atoms,
    config: AdsorptionConfig,
    material_type: str,
    n_substrate: int | None = None,
    site_positions: Mapping[int, np.ndarray] | None = None,
    site_types: Mapping[int, str] | None = None,
    neighbor_table: SiteNeighborTable | None = None,
    site_context: SiteContext | None = None,
    frag_cache: _FragCache | None = None,
    frame_cache: _FrameCache | None = None,
    seen_motifs: _MotifHistory | None = None,
    count_phase_state: list[int] | None = None,
    slab_cloud: _SlabRescueCloud | None = None,
) -> list[list[ScreeningResult]]:
    """Build joint configs with exact per-species slot counts from *quotas*.

    Later members round-robin isolated and interacting (catalog-neighbor or
    non-bonded lateral-contact) regimes, ranking interacting contacts by
    covalent-shell closeness and bounded body-frame orientation diversity,
    while holding the regime across members of a cluster. When
    *count_phase_state* (a mutable 1-element list) is supplied, packing-bin
    rotation starts at ``count_phase_state[0]`` and writes back the updated
    phase after each accepted pack so multi-composition loops do not reset to
    phase 0 on every composition.
    """
    if any(int(q) < 0 for q in quotas.values()):
        raise ValueError("quotas must be non-negative")
    n_total = sum(int(q) for q in quotas.values())
    if n_total <= 0 or n_configs <= 0:
        return []
    remaining: dict[str, list[ScreeningResult]] = {
        mol: list(pools.get(mol, [])) for mol in quotas
    }
    recipe = [mol for mol, q in quotas.items() for _ in range(int(q))]
    table = neighbor_table or _neighbor_table_for_poses(
        [pose for poses in remaining.values() for pose in poses],
        slab_atoms,
        material_type,
        site_positions,
        site_types,
    )
    pack_ctx = _make_packing_context(
        slab_atoms,
        config,
        material_type=material_type,
        n_substrate=n_substrate,
        site_context=site_context,
        neighbor_table=table,
        frag_cache=frag_cache,
        frame_cache=frame_cache,
        seen_motifs=seen_motifs,
        slab_cloud=slab_cloud,
    )
    accessors = {
        mol: _make_pool_accessors(mol_pool, pack_ctx.frag_cache)
        for mol, mol_pool in remaining.items()
    }
    groups: list[list[ScreeningResult]] = []
    if count_phase_state is not None:
        if not count_phase_state:
            count_phase_state.append(0)
        count_phase = int(count_phase_state[0])
    else:
        count_phase = 0
    seed_mol = recipe[0]
    while len(groups) < n_configs:
        if any(len(remaining[mol]) < int(quotas[mol]) for mol in quotas):
            break
        group: list[ScreeningResult] = []
        taken: list[tuple[str, int, ScreeningResult]] = []
        pending_motifs: list[tuple[_SpeciesPairKey, _ContactMotif]] = []
        failed = False
        next_phase = count_phase
        for mol in recipe:
            mol_pool = remaining[mol]
            mol_site, mol_ads, mol_name = accessors[mol]
            grown, chosen, next_phase = _grow_packed_group(
                group,
                range(len(mol_pool)),
                pose_at=mol_pool.__getitem__,
                site_at=mol_site,
                pack_ctx=pack_ctx,
                count_phase=count_phase,
                n_target=len(group) + 1,
                peek_adsorbate=mol_ads,
                mol_at=mol_name,
                out_motifs=pending_motifs,
            )
            if len(chosen) != 1:
                failed = True
                break
            index = chosen[0]
            group = grown
            taken.append((mol, index, mol_pool.pop(index)))
        if failed or len(group) != n_total:
            for mol, index, pose in reversed(taken):
                remaining[mol].insert(index, pose)
            if not remaining[seed_mol]:
                break
            remaining[seed_mol].pop(0)
            continue
        _record_motifs(pack_ctx.seen_motifs, pending_motifs)
        count_phase = next_phase
        if count_phase_state is not None:
            count_phase_state[0] = count_phase
        groups.append(group)
    return groups


def _per_unit_surface_distances(
    opt_atoms: Atoms,
    *,
    n_substrate: int,
    unit_sizes: Sequence[int],
    material_type: str,
    surface_prefix_atoms: int | None = None,
) -> list[float]:
    """Compute per-unit minimum adsorbate-to-surface MIC distances for a relaxed composite."""
    if n_substrate < 1:
        raise ValueError(f"n_substrate ({n_substrate}) must be >= 1")
    if any(int(size) <= 0 for size in unit_sizes):
        raise ValueError(f"unit_sizes must all be positive, got {list(unit_sizes)!r}")
    positions = opt_atoms.get_positions()
    total_units = sum(int(size) for size in unit_sizes)
    if len(positions) < n_substrate + total_units:
        raise ValueError(
            f"opt_atoms has {len(positions)} atoms, fewer than "
            f"n_substrate ({n_substrate}) + sum(unit_sizes) ({total_units})"
        )
    substrate_positions = positions[:n_substrate]
    if surface_prefix_atoms is not None:
        if surface_prefix_atoms < 1 or surface_prefix_atoms > n_substrate:
            raise ValueError(
                f"surface_prefix_atoms ({surface_prefix_atoms}) must be in "
                f"[1, {n_substrate}] (n_substrate)"
            )
        substrate_positions = substrate_positions[:surface_prefix_atoms]
    cell = np.asarray(opt_atoms.get_cell(), dtype=float)
    pbc = _pbc_for_cell(material_type, cell)
    distances: list[float] = []
    start = n_substrate
    for size in unit_sizes:
        unit_positions = positions[start : start + size]
        distances.append(
            calculate_min_distance(
                unit_positions,
                substrate_positions,
                cell,
                use_pbc=True,
                pbc=pbc,
            )
        )
        start += size
    return distances


def _finalize_relaxed_composite(
    winners: Sequence[ScreeningResult],
    opt_atoms: Atoms | None,
    *,
    slab_atoms: Atoms,
    base_slab: Atoms,
    config: AdsorptionConfig,
    material_type: str,
    E_slab: float,
    topology_check: TopologyCheck | None,
    site_base: Atoms | None = None,
    frozen_indices: list[int] | None = None,
) -> tuple[list[ScreeningResult], str]:
    """Validate + rewrite one relaxed composite; ``([], reason)`` on failure."""
    if opt_atoms is None:
        return [], "optimizer_returned_none"
    ok, kind, reason = _validate_relaxed_structure_common(
        opt_atoms,
        base_slab,
        config,
        material_type,
        frozen_indices=frozen_indices,
    )
    if not ok:
        return [], f"{kind}: {reason}"

    n_substrate = len(slab_atoms)
    surface_prefix = site_base if site_base is not None else base_slab
    unit_sizes = [len(w.atoms) - w.slab_size for w in winners]
    unit_distances = _per_unit_surface_distances(
        opt_atoms,
        n_substrate=n_substrate,
        unit_sizes=unit_sizes,
        material_type=material_type,
        surface_prefix_atoms=len(surface_prefix),
    )
    for k, dist in enumerate(unit_distances):
        unit_label = f"unit {k} ({winners[k].molecule})"
        ok, dist_reason = _check_binding_distance(dist, config, unit_label=unit_label)
        if not ok:
            if np.isfinite(dist):
                logger.debug(
                    "composite unit %d (%s) desorbed: %.2f A",
                    k,
                    winners[k].molecule,
                    dist,
                )
            return [], dist_reason

    e_adslab = float(opt_atoms.get_potential_energy())
    e_mol_sum = float(sum(w.energy_adsorbate for w in winners))
    e_ads_total = e_adslab - E_slab - e_mol_sum
    e_ads_per_mol = e_ads_total / len(winners)
    ok, stage, cap_reason = _check_adsorption_energy_cap(
        e_ads_per_mol, config, label="E_ads per molecule"
    )
    if not ok:
        return [], f"{stage}: {cap_reason}"
    if topology_check is not None:
        unit_ranges: list[tuple[int, int]] = []
        cursor = n_substrate
        for size in unit_sizes:
            unit_ranges.append((cursor, cursor + size))
            cursor += size
        ok, topo_reason = topology_check(
            opt_atoms, [w.molecule for w in winners], unit_ranges
        )
        if not ok:
            logger.debug("composite topology rearrangement guard: %s", topo_reason)
            return [], f"topology: {topo_reason}"

    # Give each winner row an independent copy of the relaxed composite geometry.
    rewritten = [
        replace(
            winner,
            energy_adslab=e_adslab,
            energy_slab=E_slab,
            energy_adsorbate=e_mol_sum,
            energy_adsorption=e_ads_per_mol,
            atoms=_copy_with_material_pbc(opt_atoms, material_type),
            slab_size=n_substrate,
            distance=float(dist),
            converged=bool(opt_atoms.info.get("converged", True)),
            pack_size=len(winners),
        )
        for winner, dist in zip(winners, unit_distances, strict=True)
    ]
    logger.info(
        "composite relaxed: %d units, E_ads/mol = %.4f eV (total %.4f eV)",
        len(rewritten),
        e_ads_per_mol,
        e_ads_total,
    )
    return rewritten, ""


@dataclass(frozen=True)
class CompositeBatchResult:
    """Valid joint configs and one stage-prefixed reject reason per drop."""

    valid: list[list[ScreeningResult]]
    failures: list[str]
    failed_groups: list[tuple[list[ScreeningResult], str]] = field(default_factory=list)


def evaluate_composite_batch(
    config_groups: Sequence[Sequence[ScreeningResult]],
    *,
    slab_atoms: Atoms,
    base_slab: Atoms,
    ts_model: object,
    config: AdsorptionConfig,
    material_type: str,
    E_slab: float,
    topology_check: TopologyCheck | None = None,
    log_prefix: str = "",
    site_base: Atoms | None = None,
    surface_type: str = "default",
    molecule_name: str | None = None,
    debug_sites_step: int | None = None,
    debug_batch_index: int | None = None,
) -> CompositeBatchResult:
    """Relax and validate many joint configs.

    *base_slab* supplies freeze constraints and drift reference. Optional
    *site_base* sets the desorption surface prefix; defaults to *base_slab*.
    """
    if not config_groups:
        return CompositeBatchResult(valid=[], failures=[], failed_groups=[])
    if any(len(g) == 0 for g in config_groups):
        raise ValueError("config_groups must not contain empty groups")
    composites = [
        build_composite_candidate(
            slab_atoms,
            [_extract_adsorbate_for_composite(w, slab_atoms) for w in group],
        )
        for group in config_groups
    ]
    if config.debug_write_initial_placements:
        anchor_ids = [int(group[0].placement_id) for group in config_groups]
        dump_ids = (
            anchor_ids
            if len(set(anchor_ids)) == len(anchor_ids)
            else list(range(len(composites)))
        )
        dump_label = molecule_name or saturation_molecule_label(
            list(dict.fromkeys(w.molecule for g in config_groups for w in g))
        )
        _maybe_write_initial_placements(
            composites,
            dump_ids,
            config=config,
            surface_type=surface_type,
            molecule_name=dump_label,
            step=debug_sites_step,
            batch_prefix=(
                f"batch{int(debug_batch_index):02d}"
                if debug_batch_index is not None
                else None
            ),
        )
    valid: list[list[ScreeningResult]] = []
    failures: list[str] = []
    failed_groups: list[tuple[list[ScreeningResult], str]] = []
    with log_context(phase=log_prefix.strip() or None):
        optimized = optimize_adsorbate_slab_batched(
            composites,
            slab_atoms,
            ts_model,
            config=config,
            base_slab_for_frozen=base_slab,
        )
        batch_frozen_idx = frozen_indices_from_constraints(base_slab)
        for group, opt_atoms in zip(config_groups, optimized, strict=True):
            rewritten, failure = _finalize_relaxed_composite(
                group,
                opt_atoms,
                slab_atoms=slab_atoms,
                base_slab=base_slab,
                config=config,
                material_type=material_type,
                E_slab=E_slab,
                topology_check=topology_check,
                site_base=site_base,
                frozen_indices=batch_frozen_idx,
            )
            if rewritten:
                valid.append(rewritten)
            elif failure:
                failures.append(failure)
                failed_groups.append((list(group), failure))
    return CompositeBatchResult(
        valid=valid, failures=failures, failed_groups=failed_groups
    )
