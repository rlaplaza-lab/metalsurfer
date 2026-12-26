"""Pose construction from placement specs and absolute pose replay."""

import dataclasses
import hashlib
import logging

import numpy as np
from ase import Atoms

from ..._utils import cell_has_volume
from ...config import AdsorptionConfig
from ...models import PlacementPose, PlacementSpec
from .. import geometry as geom
from .._cache_key import pack_atoms_geometry_bytes
from .._constants import _VECTOR_NORM_EPS, _XYZ_HASH_DECIMALS
from .._material import material_aware_pbc, material_type_for_placement
from ..cutoffs import tabulated_radii
from ..orientation import _marked_binders, orient_from_spec
from ..site_context import (
    SiteContext,
    _resolve_site_context_for_conformers,
    site_context_for_sampling,
)
from ..site_coords import _slab_outward_normal
from ..site_types import Site, is_ligand_site
from .checks import _saturation_exclude_count
from .context import (
    _HeightInterval,
    _PlacementContext,
    _PoseBatchCache,
    canonical_frame_for_conformer,
    pose_cache_cell,
    pose_cache_positions,
)
from .height import (
    _DEFAULT_MIN_PAIR_CLEARANCE,
    _com_height_from_z_fraction,
    _feasible_height_interval,
    _height_interval_family_key,
    _resolve_surface_ref,
)

logger = logging.getLogger(__name__)
_MISSING_INTERVAL = object()


def _slab_suffix_digest(atoms: Atoms) -> bytes:
    """Compact 16-byte geometry digest for a pre-adsorbate suffix slice."""
    return hashlib.blake2b(pack_atoms_geometry_bytes(atoms), digest_size=16).digest()


def build_pose_batch_cache(
    slab: Atoms,
    conformers: list[Atoms],
    *,
    full_slab: Atoms | None = None,
) -> _PoseBatchCache:
    """Precompute the slab frame, per-conformer frames, and optional coverage suffix."""
    cache = _PoseBatchCache()
    cell = np.asarray(slab.get_cell(), dtype=float)
    positions = np.asarray(slab.get_positions(), dtype=float)
    cache.cell = cell
    cache.n_hat = _slab_outward_normal(positions, cell)
    cache.positions = positions
    cache.symbols = list(slab.get_chemical_symbols())
    if cache.symbols:
        cache.slab_cov_r = tabulated_radii(cache.symbols, kind="covalent")
    if full_slab is not None and len(full_slab) > len(slab):
        cache.full_slab = full_slab
        cache.full_positions = np.asarray(full_slab.get_positions(), dtype=float)
        cache.full_symbols = list(full_slab.get_chemical_symbols())
        suffix_cov = tabulated_radii(cache.full_symbols[len(slab) :], kind="covalent")
        cache.full_cov_r = (
            np.concatenate([cache.slab_cov_r, suffix_cov])
            if cache.slab_cov_r is not None
            else tabulated_radii(cache.full_symbols, kind="covalent")
        )
        cache.slab_suffix_tag = _slab_suffix_digest(full_slab[len(slab) :])
    for i, conf in enumerate(conformers):
        cache.frames[i] = canonical_frame_for_conformer(conf, i, None)
        conf_syms = conf.get_chemical_symbols()
        if conf_syms:
            cache.mol_cov_r[i] = tabulated_radii(conf_syms, kind="covalent")
    return cache


def _pose_cache_radii(
    pose_cache: _PoseBatchCache | None,
    *,
    conformer_index: int,
    mol_symbols: list[str],
    slab_symbols: list[str],
    has_ligand_suffix: bool,
    full_slab: Atoms,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Fetch cached covalent radii and lazily populate vdW radii on *pose_cache*."""
    if (
        pose_cache is None
        or geom.min_pair_clearance_angstrom is not _DEFAULT_MIN_PAIR_CLEARANCE
    ):
        return None, None, None, None
    ci = int(conformer_index)
    with pose_cache.lock:
        mol_cov = pose_cache.mol_cov_r.get(ci)
        if mol_cov is None or len(mol_cov) != len(mol_symbols):
            mol_cov = tabulated_radii(mol_symbols, kind="covalent")
            pose_cache.mol_cov_r[ci] = mol_cov
        mol_vdw = pose_cache.mol_vdw_r.get(ci)
        if mol_vdw is None or len(mol_vdw) != len(mol_symbols):
            mol_vdw = tabulated_radii(mol_symbols, kind="vdw")
            pose_cache.mol_vdw_r[ci] = mol_vdw
        if has_ligand_suffix:
            if (
                pose_cache.full_slab is full_slab
                and pose_cache.full_symbols is not None
                and len(pose_cache.full_symbols) == len(slab_symbols)
            ):
                if pose_cache.full_cov_r is None:
                    pose_cache.full_cov_r = tabulated_radii(
                        slab_symbols, kind="covalent"
                    )
                if pose_cache.full_vdw_r is None:
                    pose_cache.full_vdw_r = tabulated_radii(slab_symbols, kind="vdw")
                return mol_cov, pose_cache.full_cov_r, mol_vdw, pose_cache.full_vdw_r
            return mol_cov, None, mol_vdw, None
        if pose_cache.symbols is not None and len(pose_cache.symbols) == len(
            slab_symbols
        ):
            if pose_cache.slab_cov_r is None:
                pose_cache.slab_cov_r = tabulated_radii(slab_symbols, kind="covalent")
            if pose_cache.slab_vdw_r is None:
                pose_cache.slab_vdw_r = tabulated_radii(slab_symbols, kind="vdw")
            return mol_cov, pose_cache.slab_cov_r, mol_vdw, pose_cache.slab_vdw_r
        return mol_cov, None, mol_vdw, None


def _sampling_site_context(
    slab: Atoms,
    config: AdsorptionConfig,
    site_context: SiteContext | None,
    slab_for_sites: Atoms | None,
    *,
    material_type: str,
) -> SiteContext:
    reference = slab_for_sites if slab_for_sites is not None else slab
    return site_context_for_sampling(
        reference,
        config,
        site_context,
        material_type=material_type,
        full_slab=slab if slab_for_sites is not None else None,
    )


def _resolve_placement_frame(
    *,
    site,
    reference: Atoms,
    material_type: str,
    pose_cache: _PoseBatchCache | None,
) -> tuple[str, float, np.ndarray]:
    """Shared site frame: ``(mat_type, surface_ref, normal)``."""
    mat_type = material_type_for_placement(site, when_no_site=material_type)
    cell_arr = pose_cache_cell(pose_cache, reference)
    pos_arr = pose_cache_positions(pose_cache, reference)
    if site is not None:
        raw_n = np.asarray(site.normal, dtype=float)
        if float(np.linalg.norm(raw_n)) > _VECTOR_NORM_EPS:
            normal = geom.unit_normal(raw_n)
        elif pose_cache is not None and pose_cache.n_hat is not None:
            normal = geom.unit_normal(pose_cache.n_hat)
        else:
            normal = geom.unit_normal(_slab_outward_normal(pos_arr, cell_arr))
    elif pose_cache is not None and pose_cache.n_hat is not None:
        normal = geom.unit_normal(pose_cache.n_hat)
    else:
        normal = (
            geom.unit_normal(_slab_outward_normal(pos_arr, cell_arr))
            if cell_has_volume(cell_arr)
            else np.array([0.0, 0.0, 1.0], dtype=float)
        )
    surface_ref, _ = _resolve_surface_ref(
        site,
        reference,
        mat_type,
        cell=cell_arr,
        positions=pos_arr,
        normal=normal if site is not None else None,
    )
    return mat_type, float(surface_ref), normal


def _resolve_site_frame_with_suffix(
    *,
    material_type: str,
    site: Site | None,
    slab: Atoms,
    reference: Atoms,
    has_ligand_suffix: bool,
    pose_cache: _PoseBatchCache | None,
) -> tuple[str, float, np.ndarray]:
    """Resolve frame switching to *slab* only when *site* indexes ligand atoms."""
    is_ligand = (
        site is not None and has_ligand_suffix and is_ligand_site(site, len(reference))
    )
    return _resolve_placement_frame(
        material_type=material_type,
        site=site,
        reference=slab if is_ligand else reference,
        pose_cache=None if is_ligand else pose_cache,
    )


def _pose_from_spec(
    adsorbate: Atoms,
    spec: PlacementSpec,
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None,
    site_context: SiteContext | None = None,
    slab_for_sites: Atoms | None = None,
    pose_cache: _PoseBatchCache | None = None,
    *,
    material_type: str,
    _site_context_resolved: bool = False,
) -> tuple[_PlacementContext | None, str | None]:
    """Build a placement context (pose + resolved geometry) from a spec.

    *slab* may already contain previously placed adsorbates (saturation); when
    it does, *slab_for_sites* must be the bare substrate used for site
    enumeration and ``surface_ref``. Occupancy and clash checks still use the
    full *slab*.

    Returns ``(ctx, None)`` on success, or ``(None, reason)`` when placement
    cannot proceed (``"no_sites_found"`` or ``"invalid_site_index"``).
    """
    symbols = adsorbate.get_chemical_symbols()
    canonical_pos, shape = canonical_frame_for_conformer(
        adsorbate, int(spec.conformer_index), pose_cache
    )

    reference = slab_for_sites if slab_for_sites is not None else slab
    ctx = (
        site_context
        if _site_context_resolved and site_context is not None
        else _sampling_site_context(
            slab, config, site_context, slab_for_sites, material_type=material_type
        )
    )
    if not ctx.use_sites or len(ctx.sites) == 0:
        logger.debug(
            "No sites available for spec placement_index=%d",
            spec.placement_index,
        )
        return None, "no_sites_found"
    if not (0 <= spec.site_index < len(ctx.sites)):
        logger.debug(
            "Site_index=%d out of range for %d sites (placement_index=%d)",
            spec.site_index,
            len(ctx.sites),
            spec.placement_index,
        )
        return None, "invalid_site_index"
    site = ctx.sites[spec.site_index]

    zf = float(spec.z_fraction)
    # Coverage suffix: clearance uses full slab; frame/surface_ref switch to full
    # slab only when the site itself touches pre-adsorbed ligand atoms (matching
    # _context_from_pose replay).
    has_ligand_suffix = _saturation_exclude_count(slab, slab_for_sites) is not None
    mat_type, surface_ref, place_normal = _resolve_site_frame_with_suffix(
        material_type=material_type,
        site=site,
        slab=slab,
        reference=reference,
        has_ligand_suffix=has_ligand_suffix,
        pose_cache=pose_cache,
    )

    marked, exclusive = _marked_binders(smiles)

    base = np.asarray(site.xyz, dtype=float)
    base_h = float(np.dot(base, place_normal))
    if has_ligand_suffix:
        if (
            pose_cache is not None
            and pose_cache.full_slab is slab
            and pose_cache.full_positions is not None
            and pose_cache.full_symbols is not None
            and len(pose_cache.full_positions) == len(slab)
            and len(pose_cache.full_symbols) == len(slab)
        ):
            pos_for_support = pose_cache.full_positions
            clear_symbols = pose_cache.full_symbols
        else:
            pos_for_support = np.asarray(slab.get_positions(), dtype=float)
            clear_symbols = list(slab.get_chemical_symbols())
    else:
        pos_for_support = pose_cache_positions(pose_cache, reference)
        clear_symbols = (
            pose_cache.symbols
            if pose_cache is not None
            and pose_cache.symbols is not None
            and len(pose_cache.symbols) == len(reference)
            else list(reference.get_chemical_symbols())
        )
    cell_arr = pose_cache_cell(pose_cache, slab)
    pbc = material_aware_pbc(mat_type)
    oriented = orient_from_spec(
        canonical_pos,
        normal=place_normal,
        symbols=symbols,
        spec=spec,
        marked_indices=marked,
        exclusive_marked=exclusive,
        tangent_basis=site.tangent_basis,
    )
    rotated_pos = oriented.rotated_pos
    quat = oriented.quat
    if has_ligand_suffix:
        if (
            pose_cache is not None
            and pose_cache.full_slab is slab
            and pose_cache.full_positions is not None
            and len(pose_cache.full_positions) == len(slab)
            and pose_cache.slab_suffix_tag is not None
        ):
            slab_cache_tag: int | bytes = pose_cache.slab_suffix_tag
        else:
            slab_cache_tag = _slab_suffix_digest(slab[len(reference) :])
    else:
        slab_cache_tag = len(slab)
    height_cfg_key = (
        mat_type,
        config.min_initial_distance,
        config.min_contact_ratio,
        config.reject_vdw_overlaps,
        config.vdw_overlap_scale,
        config.connectivity_multiplier,
        config.max_initial_distance,
        config.strict_initial_placement,
        config.require_multiple_contact,
        config.max_closest_approach,
        config.min_contact_atoms,
        config.contact_covalent_scale,
        config.placement_distance_recovery,
    )
    tb0_key = (
        None
        if site.tangent_basis is None
        else tuple(
            round(float(v), _XYZ_HASH_DECIMALS)
            for v in np.asarray(site.tangent_basis, dtype=float).reshape(2, 3)[0]
        )
    )
    site_geom_key = (
        site.kind,
        None
        if site.clearance is None
        else round(float(site.clearance), _XYZ_HASH_DECIMALS),
        tuple(int(i) for i in site.slab_indices),
        *(round(float(v), _XYZ_HASH_DECIMALS) for v in (*site.xyz, *place_normal)),
        tb0_key,
    )
    family_key = (
        *_height_interval_family_key(spec),
        slab_cache_tag,
        height_cfg_key,
        tuple(marked),
        bool(exclusive),
        site_geom_key,
    )
    cached_iv: _HeightInterval | None | object = _MISSING_INTERVAL
    if pose_cache is not None:
        with pose_cache.lock:
            cached_iv = pose_cache.height_intervals.get(family_key, _MISSING_INTERVAL)
    if cached_iv is _MISSING_INTERVAL:
        mol_cov_r, slab_cov_r, mol_vdw_r, slab_vdw_r = _pose_cache_radii(
            pose_cache,
            conformer_index=int(spec.conformer_index),
            mol_symbols=symbols,
            slab_symbols=clear_symbols,
            has_ligand_suffix=has_ligand_suffix,
            full_slab=slab,
        )
        interval = _feasible_height_interval(
            rotated_pos,
            symbols,
            site=site,
            place_normal=place_normal,
            slab_positions=pos_for_support,
            slab_symbols=clear_symbols,
            cell=cell_arr,
            pbc=pbc,
            config=config,
            n_substrate=len(reference) if has_ligand_suffix else None,
            mol_cov_r=mol_cov_r,
            slab_cov_r=slab_cov_r,
            mol_vdw_r=mol_vdw_r,
            slab_vdw_r=slab_vdw_r,
        )
        if pose_cache is not None:
            with pose_cache.lock:
                interval = pose_cache.height_intervals.setdefault(family_key, interval)
    else:
        interval = cached_iv  # type: ignore[assignment]
    if interval is None:
        return None, "infeasible_pose"
    if interval.contact_fail_reason is not None:
        return None, interval.contact_fail_reason

    com_h = _com_height_from_z_fraction(
        zf, interval.com_lo, interval.com_nominal, interval.com_hi
    )
    placement_center = base + (com_h - base_h) * place_normal
    ctx_z_lo = float(interval.com_lo) - float(surface_ref)
    ctx_z_hi = max(ctx_z_lo, float(interval.com_hi) - float(surface_ref))

    pose = PlacementPose(
        conformer_index=spec.conformer_index,
        site_index=spec.site_index,
        site_type=spec.site_type,
        placement_index=spec.placement_index,
        quat_w=float(quat[0]),
        quat_x=float(quat[1]),
        quat_y=float(quat[2]),
        quat_z=float(quat[3]),
        x_abs=float(placement_center[0]),
        y_abs=float(placement_center[1]),
        z_fraction=float(zf),
        z_abs=float(placement_center[2]),
        orientation_type=spec.orientation_type,
        face_flip=spec.face_flip,
        en_atom_index=spec.en_atom_index,
        tilt_deg=spec.tilt_deg,
        azimuth_deg=spec.azimuth_deg,
        azimuth_in_plane_deg=spec.azimuth_in_plane_deg,
    )
    return (
        _PlacementContext(
            pose=pose,
            site=site,
            mat_type=mat_type,
            surface_ref=float(surface_ref),
            source=ctx.source,
            use_sites=True,
            rotated_pos=rotated_pos,
            z_base_lo=float(ctx_z_lo),
            z_base_hi=float(ctx_z_hi),
            normal=np.asarray(place_normal, dtype=float),
            shape=shape,
            com_lo=float(interval.com_lo),
            com_nominal=float(interval.com_nominal),
            com_hi=float(interval.com_hi),
        ),
        None,
    )


def _context_from_pose(
    pose: PlacementPose,
    canonical_pos: np.ndarray,
    slab: Atoms,
    config: AdsorptionConfig,
    site_context: SiteContext | None,
    slab_for_sites: Atoms | None = None,
    pose_cache: _PoseBatchCache | None = None,
    *,
    material_type: str,
    shape: str | None = None,
    conformers: list[Atoms] | None = None,
) -> _PlacementContext | None:
    """Replay path: normalize quaternion, rotate *canonical_pos*, resolve site for ``_finalize_placement``."""
    raw_q = np.array([pose.quat_w, pose.quat_x, pose.quat_y, pose.quat_z], dtype=float)
    if (
        not np.all(np.isfinite(raw_q))
        or float(np.linalg.norm(raw_q)) < _VECTOR_NORM_EPS
    ):
        logger.warning(
            "Degenerate or non-finite quaternion for placement_index=%d; skipping",
            pose.placement_index,
        )
        return None
    quat = geom.normalize_quaternion(raw_q)
    rotated_pos = (geom.quaternion_to_rotation_matrix(quat) @ canonical_pos.T).T

    reference = slab_for_sites if slab_for_sites is not None else slab
    site = None
    source = "no_sites"
    if int(pose.site_index) >= 0:
        if conformers:
            ctx, _ = _resolve_site_context_for_conformers(
                reference,
                conformers,
                config,
                site_context,
                material_type=material_type,
                full_slab=slab if slab_for_sites is not None else None,
            )
        else:
            ctx = _sampling_site_context(
                slab, config, site_context, slab_for_sites, material_type=material_type
            )
        if ctx.use_sites and 0 <= pose.site_index < len(ctx.sites):
            site = ctx.sites[pose.site_index]
            source = ctx.source
    has_site = site is not None
    mat_type, surface_ref, normal = _resolve_site_frame_with_suffix(
        material_type=material_type,
        site=site,
        slab=slab,
        reference=reference,
        has_ligand_suffix=(_saturation_exclude_count(slab, slab_for_sites) is not None),
        pose_cache=pose_cache,
    )

    pose_normalized = dataclasses.replace(
        pose,
        quat_w=float(quat[0]),
        quat_x=float(quat[1]),
        quat_y=float(quat[2]),
        quat_z=float(quat[3]),
    )

    return _PlacementContext(
        pose=pose_normalized,
        site=site,
        mat_type=mat_type,
        surface_ref=float(surface_ref),
        source=source,
        use_sites=has_site,
        rotated_pos=rotated_pos,
        normal=normal,
        shape=(
            shape
            if shape is not None
            else geom._classify_molecule_shape(canonical_pos)[0]
        ),
    )
