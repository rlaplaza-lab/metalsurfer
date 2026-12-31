"""Pose construction from placement specs and absolute pose replay."""

import dataclasses
import hashlib
import logging

import numpy as np
from ase import Atoms

from ..._numeric_defaults import XYZ_HASH_DECIMALS
from ...config import AdsorptionConfig
from ...models import PlacementPose, PlacementSpec
from .. import geometry as geom
from .._cache_key import pack_atoms_geometry_bytes
from .._constants import (
    _DISTANCE_ZERO_EPS,
    _VECTOR_NORM_EPS,
    _VOID_DEFAULT_CLEARANCE_ANGSTROM,
)
from .._material import material_aware_pbc, validate_material_type
from ..cutoffs import tabulated_radii
from ..orientation import _marked_binders, orient_from_spec
from ..site_context import (
    SiteContext,
    _resolve_site_context_for_conformers,
    site_context_for_sampling,
)
from ..site_types import Site, is_ligand_site
from .checks import _saturation_exclude_count
from .context import (
    _HeightInterval,
    _PlacementContext,
    _PoseBatchCache,
    canonical_frame_for_conformer,
    default_slab_normal,
    no_site_radial_origin,
    pose_cache_cell,
    pose_cache_matches_slab,
    pose_cache_positions,
    resolve_pose_cache_mol_radii,
)
from .height import (
    _com_height_from_z_fraction,
    _feasible_height_interval,
    _height_interval_family_key,
    _resolve_surface_ref,
)

logger = logging.getLogger(__name__)
_CACHE_MISS = object()


def _slab_suffix_digest(atoms: Atoms) -> bytes:
    """Compact 16-byte geometry digest for a substrate or full slab."""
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
    cache.n_hat = default_slab_normal(positions, cell)
    cache.positions = positions
    cache.symbols = list(slab.get_chemical_symbols())
    cache.slab_numbers = np.asarray(slab.numbers, dtype=int).copy()
    cache.slab_digest = _slab_suffix_digest(slab)
    if cache.symbols:
        cache.slab_cov_r = tabulated_radii(cache.symbols, kind="covalent")
        cache.slab_vdw_r = tabulated_radii(cache.symbols, kind="vdw")
    if full_slab is not None and len(full_slab) > len(slab):
        cache.full_positions = np.asarray(full_slab.get_positions(), dtype=float)
        cache.full_symbols = list(full_slab.get_chemical_symbols())
        cache.full_numbers = np.asarray(full_slab.numbers, dtype=int).copy()
        suffix_syms = cache.full_symbols[len(slab) :]
        suffix_cov = tabulated_radii(suffix_syms, kind="covalent")
        suffix_vdw = tabulated_radii(suffix_syms, kind="vdw")
        cache.full_cov_r = (
            np.concatenate([cache.slab_cov_r, suffix_cov])
            if cache.slab_cov_r is not None
            else tabulated_radii(cache.full_symbols, kind="covalent")
        )
        cache.full_vdw_r = (
            np.concatenate([cache.slab_vdw_r, suffix_vdw])
            if cache.slab_vdw_r is not None
            else tabulated_radii(cache.full_symbols, kind="vdw")
        )
        cache.slab_suffix_tag = _slab_suffix_digest(full_slab)
    for i, conf in enumerate(conformers):
        cache.frames[i] = canonical_frame_for_conformer(conf, i, None)
        conf_syms = conf.get_chemical_symbols()
        if conf_syms:
            cache.mol_cov_r[i] = tabulated_radii(conf_syms, kind="covalent")
            cache.mol_vdw_r[i] = tabulated_radii(conf_syms, kind="vdw")
    return cache


def _pose_cache_radii(
    pose_cache: _PoseBatchCache | None,
    *,
    conformer_index: int,
    mol_symbols: list[str],
    has_ligand_suffix: bool,
    slab_matched: bool,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Fetch precomputed covalent and vdW radii from *pose_cache*."""
    if pose_cache is None:
        return None, None, None, None
    ci = int(conformer_index)
    mol_cov = resolve_pose_cache_mol_radii(
        mol_symbols, pose_cache, ci, "covalent", store=True
    )
    mol_vdw = resolve_pose_cache_mol_radii(
        mol_symbols, pose_cache, ci, "vdw", store=True
    )
    if not slab_matched:
        return mol_cov, None, mol_vdw, None
    slab_cov = pose_cache.full_cov_r if has_ligand_suffix else pose_cache.slab_cov_r
    slab_vdw = pose_cache.full_vdw_r if has_ligand_suffix else pose_cache.slab_vdw_r
    return mol_cov, slab_cov, mol_vdw, slab_vdw


def _pose_cache_support_arrays(
    pose_cache: _PoseBatchCache | None,
    slab: Atoms,
    reference: Atoms,
    *,
    has_ligand_suffix: bool,
    slab_matched: bool,
) -> tuple[np.ndarray, list[str], bytes]:
    """Return ``(positions, symbols, slab_cache_tag)`` using *pose_cache* when matching."""
    target = slab if has_ligand_suffix else reference
    if pose_cache is not None and slab_matched:
        if has_ligand_suffix:
            assert pose_cache.full_positions is not None
            assert pose_cache.full_symbols is not None
            assert pose_cache.slab_suffix_tag is not None
            return (
                pose_cache.full_positions,
                pose_cache.full_symbols,
                pose_cache.slab_suffix_tag,
            )
        assert pose_cache.positions is not None
        assert pose_cache.slab_digest is not None
        symbols = (
            pose_cache.symbols
            if pose_cache.symbols is not None
            and len(pose_cache.symbols) == len(reference)
            else list(reference.get_chemical_symbols())
        )
        return pose_cache.positions, symbols, pose_cache.slab_digest
    return (
        np.asarray(target.get_positions(), dtype=float),
        list(target.get_chemical_symbols()),
        _slab_suffix_digest(target),
    )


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
    material_type: str,
    site: Site | None,
    slab: Atoms,
    reference: Atoms,
    has_ligand_suffix: bool,
    pose_cache: _PoseBatchCache | None,
    slab_matched: bool = False,
) -> tuple[str, float, np.ndarray]:
    """Shared site frame ``(mat_type, surface_ref, normal)``, switching to *slab* for ligand sites."""
    mat_type = validate_material_type(
        str(site.material_type) if site is not None else material_type
    )
    is_ligand = (
        site is not None and has_ligand_suffix and is_ligand_site(site, len(reference))
    )
    frame_atoms = slab if is_ligand else reference
    cell_arr = pose_cache_cell(pose_cache, frame_atoms)
    ref_matched = (
        not is_ligand
        and pose_cache is not None
        and (
            (not has_ligand_suffix and slab_matched)
            or pose_cache_matches_slab(pose_cache, reference)
        )
    )
    if is_ligand:
        pos_arr = (
            pose_cache.full_positions
            if pose_cache is not None
            and slab_matched
            and pose_cache.full_positions is not None
            else np.asarray(slab.get_positions(), dtype=float)
        )
    elif ref_matched and pose_cache is not None and pose_cache.positions is not None:
        pos_arr = pose_cache.positions
    else:
        pos_arr = np.asarray(reference.get_positions(), dtype=float)
    raw_n = np.asarray(site.normal, dtype=float) if site is not None else None
    if raw_n is not None and float(np.linalg.norm(raw_n)) > _VECTOR_NORM_EPS:
        normal = geom.unit_normal(raw_n)
    elif ref_matched and pose_cache is not None and pose_cache.n_hat is not None:
        normal = geom.unit_normal(pose_cache.n_hat)
    else:
        normal = default_slab_normal(pos_arr, cell_arr)
    surface_ref = _resolve_surface_ref(
        site,
        frame_atoms,
        mat_type,
        cell=cell_arr,
        positions=pos_arr,
        normal=normal,
    )
    return mat_type, float(surface_ref), normal


def _compute_height_interval(
    rotated_pos: np.ndarray,
    mol_symbols: list[str],
    *,
    site: Site,
    place_normal: np.ndarray,
    slab_positions: np.ndarray,
    slab_symbols: list[str],
    cell: np.ndarray,
    pbc: list[bool],
    config: AdsorptionConfig,
    n_substrate: int | None,
    pose_cache: _PoseBatchCache | None,
    conformer_index: int,
    has_ligand_suffix: bool,
    slab_matched: bool,
) -> _HeightInterval | None:
    """Resolve cached radii and compute the feasible COM height interval."""
    mol_cov_r, slab_cov_r, mol_vdw_r, slab_vdw_r = _pose_cache_radii(
        pose_cache,
        conformer_index=conformer_index,
        mol_symbols=mol_symbols,
        has_ligand_suffix=has_ligand_suffix,
        slab_matched=slab_matched,
    )
    return _feasible_height_interval(
        rotated_pos,
        mol_symbols,
        site=site,
        place_normal=place_normal,
        slab_positions=slab_positions,
        slab_symbols=slab_symbols,
        cell=cell,
        pbc=pbc,
        config=config,
        n_substrate=n_substrate,
        mol_cov_r=mol_cov_r,
        slab_cov_r=slab_cov_r,
        mol_vdw_r=mol_vdw_r,
        slab_vdw_r=slab_vdw_r,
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
    """Build a placement context (pose + resolved geometry) from *spec*."""
    if spec.orientation_type == "dissociative":
        return None, "dissociative_spec_not_single_pose"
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
    support_target = slab if has_ligand_suffix else reference
    slab_matched = pose_cache_matches_slab(
        pose_cache, support_target, full=has_ligand_suffix
    )
    mat_type, surface_ref, place_normal = _resolve_placement_frame(
        material_type=material_type,
        site=site,
        slab=slab,
        reference=reference,
        has_ligand_suffix=has_ligand_suffix,
        pose_cache=pose_cache,
        slab_matched=slab_matched,
    )

    marked, exclusive = _marked_binders(smiles, symbols)

    base = np.asarray(site.xyz, dtype=float)
    base_h = float(np.dot(base, place_normal))
    pos_for_support, clear_symbols, slab_cache_tag = _pose_cache_support_arrays(
        pose_cache,
        slab,
        reference,
        has_ligand_suffix=has_ligand_suffix,
        slab_matched=slab_matched,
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
    n_substrate = len(reference) if has_ligand_suffix else None
    family_key: tuple | None = None
    cached_iv: _HeightInterval | object | None = _CACHE_MISS
    if pose_cache is not None:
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
            config.placement_x_range,
            config.placement_y_range,
        )
        tb_key = (
            None
            if site.tangent_basis is None
            else tuple(
                round(float(v), XYZ_HASH_DECIMALS)
                for v in np.asarray(site.tangent_basis, dtype=float).reshape(6)
            )
        )
        site_geom_key = (
            site.kind,
            None
            if site.clearance is None
            else round(float(site.clearance), XYZ_HASH_DECIMALS),
            tuple(int(i) for i in site.slab_indices),
            *(round(float(v), XYZ_HASH_DECIMALS) for v in (*site.xyz, *place_normal)),
            tb_key,
        )
        spec_family = _height_interval_family_key(spec)
        family_key = (
            *spec_family,
            slab_cache_tag,
            n_substrate,
            height_cfg_key,
            tuple(marked),
            bool(exclusive),
            site_geom_key,
        )
        cached_iv = pose_cache.height_intervals.get(family_key, _CACHE_MISS)
    if cached_iv is _CACHE_MISS:
        interval = _compute_height_interval(
            rotated_pos,
            symbols,
            site=site,
            place_normal=place_normal,
            slab_positions=pos_for_support,
            slab_symbols=clear_symbols,
            cell=cell_arr,
            pbc=pbc,
            config=config,
            n_substrate=n_substrate,
            pose_cache=pose_cache,
            conformer_index=int(spec.conformer_index),
            has_ligand_suffix=has_ligand_suffix,
            slab_matched=slab_matched,
        )
        if pose_cache is not None and family_key is not None:
            interval = pose_cache.height_intervals.store(family_key, interval)
    else:
        interval = cached_iv  # type: ignore[assignment]
    if interval is None:
        return None, "infeasible_pose"
    if (
        pose_cache is not None
        and family_key is not None
        and (
            interval.degenerate
            or interval.com_hi <= interval.com_lo + _DISTANCE_ZERO_EPS
        )
    ):
        with pose_cache.lock:
            pose_cache.degenerate_families.add(spec_family)
    if interval.degenerate and not config.placement_distance_recovery:
        return None, "infeasible_pose"
    if interval.contact_fail_reason is not None:
        return None, interval.contact_fail_reason

    com_h = _com_height_from_z_fraction(
        zf, interval.com_lo, interval.com_nominal, interval.com_hi
    )
    placement_center = base + (com_h - base_h) * place_normal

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
    allow_distance_recovery: bool = False,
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
    has_ligand_suffix = _saturation_exclude_count(slab, slab_for_sites) is not None
    support_target = slab if has_ligand_suffix else reference
    slab_matched = pose_cache_matches_slab(
        pose_cache, support_target, full=has_ligand_suffix
    )
    mat_type, surface_ref, normal = _resolve_placement_frame(
        material_type=material_type,
        site=site,
        slab=slab,
        reference=reference,
        has_ligand_suffix=has_ligand_suffix,
        pose_cache=pose_cache,
        slab_matched=slab_matched,
    )
    radial_origin = (
        None
        if has_site
        else no_site_radial_origin(
            pose_cache_positions(pose_cache, reference),
            pose_cache_cell(pose_cache, reference),
        )
    )

    com_lo: float | None = None
    com_nominal: float | None = None
    com_hi: float | None = None
    if allow_distance_recovery and config.placement_distance_recovery:
        interval: _HeightInterval | None = None
        if (
            site is not None
            and conformers is not None
            and 0 <= int(pose.conformer_index) < len(conformers)
        ):
            mol_syms = list(
                conformers[int(pose.conformer_index)].get_chemical_symbols()
            )
            pos_for_support, clear_symbols, _ = _pose_cache_support_arrays(
                pose_cache,
                slab,
                reference,
                has_ligand_suffix=has_ligand_suffix,
                slab_matched=slab_matched,
            )
            interval = _compute_height_interval(
                rotated_pos,
                mol_syms,
                site=site,
                place_normal=normal,
                slab_positions=pos_for_support,
                slab_symbols=clear_symbols,
                cell=pose_cache_cell(pose_cache, slab),
                pbc=material_aware_pbc(mat_type),
                config=config,
                n_substrate=len(reference) if has_ligand_suffix else None,
                pose_cache=pose_cache,
                conformer_index=int(pose.conformer_index),
                has_ligand_suffix=has_ligand_suffix,
                slab_matched=slab_matched,
            )
        if interval is not None:
            com_lo = float(interval.com_lo)
            com_nominal = float(interval.com_nominal)
            com_hi = float(interval.com_hi)
        else:
            com_h = float(
                np.dot(
                    np.array([pose.x_abs, pose.y_abs, float(pose.z_abs)], dtype=float),
                    normal,
                )
            )
            half = float(_VOID_DEFAULT_CLEARANCE_ANGSTROM)
            com_lo = com_h - half
            com_nominal = com_h
            com_hi = com_h + half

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
        com_lo=com_lo,
        com_nominal=com_nominal,
        com_hi=com_hi,
        radial_origin=radial_origin,
    )
