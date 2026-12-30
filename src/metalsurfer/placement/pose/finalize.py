"""Validate, describe, and emit placements from poses."""

import logging
import math
from numbers import Real

import numpy as np
from ase import Atoms

from ..._utils import cell_has_volume
from ...config import AdsorptionConfig
from ...models import PlacementDescriptor, PlacementPose
from .. import geometry as geom
from .._constants import RECOVERABLE_DISTANCE_REASONS
from ..site_context import SiteContext
from ..site_coords import _wrapped_slab_fractional
from .build import _context_from_pose
from .checks import (
    _ensure_slab_distance_scratch,
    _validate_posed_adsorbate,
)
from .context import (
    _PlacementContext,
    _PoseBatchCache,
    canonical_frame_for_conformer,
    com_z_offset,
    pose_cache_cell,
    resolve_pose_cache_mol_radii,
)
from .recovery import (
    _recover_distance_failure,
    _set_adsorbate_at_center,
)

logger = logging.getLogger(__name__)


def _optional_slab_xy_frac(
    xyz: np.ndarray,
    cell: np.ndarray,
) -> tuple[float | None, float | None]:
    """Return wrapped slab fractional ``(a, b)``, or ``(None, None)`` for degenerate cells."""
    if not cell_has_volume(cell):
        return None, None
    xy_frac = _wrapped_slab_fractional(xyz, cell)[..., :2]
    return float(xy_frac[0]), float(xy_frac[1])


def _finalize_placement(
    ctx: _PlacementContext,
    adsorbate: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    slab_for_sites: Atoms | None = None,
    allow_distance_recovery: bool = False,
    pose_cache: _PoseBatchCache | None = None,
    slab_scratch: geom._SlabDistanceScratch | None = None,
) -> tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]:
    """Translate the pre-rotated positions, validate, and build a descriptor."""
    pose = ctx.pose
    z_abs = float(pose.z_abs)

    _set_adsorbate_at_center(
        adsorbate,
        ctx.rotated_pos,
        np.array([pose.x_abs, pose.y_abs, z_abs], dtype=float),
    )

    # Share slab scratch and adsorbate radii across first validation and recovery.
    _, slab_scratch = _ensure_slab_distance_scratch(
        slab,
        slab_for_sites,
        ctx.mat_type,
        slab_scratch,
        include_vdw=bool(config.reject_vdw_overlaps),
    )
    mol_syms = adsorbate.get_chemical_symbols()
    mol_cov_r = (
        resolve_pose_cache_mol_radii(
            mol_syms, pose_cache, int(pose.conformer_index), "covalent", store=True
        )
        if mol_syms
        else None
    )
    mol_vdw_r = (
        resolve_pose_cache_mol_radii(
            mol_syms, pose_cache, int(pose.conformer_index), "vdw", store=True
        )
        if config.reject_vdw_overlaps and mol_syms
        else None
    )

    initial_dists: list[np.ndarray] = []
    fail_reason = _validate_posed_adsorbate(
        adsorbate,
        slab,
        config,
        slab_for_sites=slab_for_sites,
        material_type=ctx.mat_type,
        slab_scratch=slab_scratch,
        mol_cov_r=mol_cov_r,
        mol_vdw_r=mol_vdw_r,
        dists_out=initial_dists,
        _scratch_verified=True,
    )
    if fail_reason is not None:
        if (
            allow_distance_recovery
            and config.placement_distance_recovery
            and fail_reason in RECOVERABLE_DISTANCE_REASONS
        ):
            ctx, fail_reason = _recover_distance_failure(
                ctx,
                adsorbate,
                slab,
                config,
                fail_reason,
                slab_for_sites=slab_for_sites,
                pose_cache=pose_cache,
                slab_scratch=slab_scratch,
                mol_cov_r=mol_cov_r,
                mol_vdw_r=mol_vdw_r,
                initial_dists=initial_dists[0] if initial_dists else None,
                _scratch_verified=True,
            )
            pose = ctx.pose
            if fail_reason is not None:
                return None, fail_reason
            z_abs = float(pose.z_abs)
        else:
            return None, fail_reason

    # COM height above surface_ref (contact-solved / fractional window at pose).
    placement_xyz = np.array([pose.x_abs, pose.y_abs, z_abs], dtype=float)
    z_offset = com_z_offset(
        placement_xyz,
        normal=ctx.normal,
        surface_ref=ctx.surface_ref,
        radial_origin=ctx.radial_origin,
    )
    slab_indices: tuple[int, ...] | None = (
        ctx.site.slab_indices if ctx.site is not None else None
    )
    cell = pose_cache_cell(pose_cache, slab)
    xy_frac_a, xy_frac_b = _optional_slab_xy_frac(placement_xyz, cell)

    site_source = ctx.source if ctx.use_sites else "no_sites"
    descriptor = PlacementDescriptor(
        conformer_index=pose.conformer_index,
        orientation_type=pose.orientation_type or "round",
        face_flip=pose.face_flip,
        en_atom_index=pose.en_atom_index,
        site_index=pose.site_index,
        site_type=pose.site_type,
        tilt_deg=pose.tilt_deg,
        azimuth_deg=pose.azimuth_deg,
        azimuth_in_plane_deg=pose.azimuth_in_plane_deg,
        z_fraction=pose.z_fraction,
        placement_index=pose.placement_index,
        x=float(pose.x_abs),
        y=float(pose.y_abs),
        z_offset=z_offset,
        x_abs=float(pose.x_abs),
        y_abs=float(pose.y_abs),
        surface_ref_z_abs=ctx.surface_ref,
        z_abs=float(z_abs),
        shape=ctx.shape,
        slab_indices=slab_indices,
        placement_mode_resolved="sites" if ctx.use_sites else "no_sites",
        site_source=site_source,
        site_reference_frame=(
            "local_site" if ctx.site is not None else "global_top_layer"
        ),
        site_xy_frac_a=xy_frac_a,
        site_xy_frac_b=xy_frac_b,
        quat_w=float(pose.quat_w),
        quat_x=float(pose.quat_x),
        quat_y=float(pose.quat_y),
        quat_z=float(pose.quat_z),
    )
    return (adsorbate, descriptor), None


def generate_placement_from_pose(
    pose: PlacementPose,
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    site_context: SiteContext | None = None,
    slab_for_sites: Atoms | None = None,
    pose_cache: _PoseBatchCache | None = None,
    *,
    material_type: str,
    allow_distance_recovery: bool = False,
) -> tuple[Atoms, PlacementDescriptor] | None:
    """Generate adsorbate placement using universal single-body rigid-pose semantics.

    :class:`~metalsurfer.models.PlacementPose` represents a single-body rigid
    pose (replay dissociative placements via
    ``PlacementDescriptor.fragment_positions`` instead).

    Parameters
    ----------
    pose
        :class:`~metalsurfer.models.PlacementPose` with placement parameters.
    conformers
        List of adsorbate :class:`~ase.Atoms` conformers.
    slab
        Substrate :class:`~ase.Atoms` (may include pre-adsorbed molecules).
    config
        :class:`~metalsurfer.config.AdsorptionConfig` with placement settings.
    site_context
        Optional cached :class:`SiteContext`.
    slab_for_sites
        Optional bare-substrate reference for surface_ref / site detection
        (same contract as :func:`generate_placement_from_spec`).
    pose_cache
        Optional batch cache (planarity, surface ref) shared across poses on
        the same substrate; see :func:`build_pose_batch_cache`.
    material_type
        Material type (``"slab"``, ``"nanoparticle"``, or ``"porous"``).
    allow_distance_recovery
        When True (opt-in), allow analytic height recovery and clash descent
        to rescue recoverable distance failures on replayed poses; defaults to
        False for exact deterministic replay.
    """
    if not conformers:
        return None
    if pose.conformer_index < 0 or pose.conformer_index >= len(conformers):
        logger.warning(
            "Invalid conformer_index=%d for %d conformers",
            pose.conformer_index,
            len(conformers),
        )
        return None
    if not all(
        isinstance(v, Real)
        and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v))
        for v in (pose.x_abs, pose.y_abs, pose.z_abs)
    ):
        logger.warning("Pose must provide finite x_abs, y_abs, and z_abs")
        return None

    adsorbate = conformers[pose.conformer_index].copy()
    canonical_pos, shape = canonical_frame_for_conformer(
        adsorbate, int(pose.conformer_index), pose_cache
    )

    ctx = _context_from_pose(
        pose,
        canonical_pos,
        slab,
        config,
        site_context,
        slab_for_sites=slab_for_sites,
        pose_cache=pose_cache,
        material_type=material_type,
        shape=shape,
        conformers=conformers,
        allow_distance_recovery=allow_distance_recovery,
    )
    if ctx is None:
        return None
    result, fail_reason = _finalize_placement(
        ctx,
        adsorbate,
        slab,
        config,
        slab_for_sites=slab_for_sites,
        allow_distance_recovery=allow_distance_recovery,
        pose_cache=pose_cache,
    )
    if result is None:
        logger.debug("Pose placement rejected: %s", fail_reason)
        return None
    return result
