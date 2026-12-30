"""Build placements from specs: sites, orientations, and validation.

Public orchestration façade (enumerate, materialize, complexity/budget).
Private helpers live in ``dissociative``, ``orientation``, ``pose``,
and ``site_context`` — import those modules directly in tests.
"""

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby, zip_longest
from typing import Literal

import numpy as np
from ase import Atoms

from .._numeric_defaults import (
    DEFAULT_FLAT_AROMATIC_PARALLEL_FRACTION,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
)
from ..config import AdsorptionConfig
from ..models import PlacementDescriptor, PlacementSpec
from . import geometry as geom
from . import policy
from ._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _DISTANCE_ZERO_EPS,
    _PARALLEL_MATERIALIZE_MIN_TASKS,
    _PORE_SITE_CAP_FLOOR,
    _PORE_SITE_CAP_MULTIPLIER,
    _PORE_SITE_CAP_NUM_PLACEMENTS_DEFAULT,
    _SITE_CAP_WALL_RESERVE_FRACTION,
    _WALL_OPENNESS_PROBE_OFFSETS_ANGSTROM,
    _WALL_OPENNESS_TREE_MAX_DISTANCE_ANGSTROM,
)
from ._material import material_aware_pbc
from ._parallel import parallel_map, resolve_materialize_workers
from .dissociative import (
    _available_dissociative_pair_indices,
    _generate_dissociative_placement_from_spec,
    _get_dissociative_site_pairs,
    _is_dissociable_diatomic,
)
from .occupancy import (
    _footprint_clearances_from_mic,
    _sites_clearance_and_anchor_mask,
    bound_existing_adsorbate_cloud,
    incoming_inplane_radius,
)
from .orientation import (
    _adsorbate_binder_indices,
    _estimate_parallel_fraction,
    _is_flat_aromatic,
)
from .pose import (
    _finalize_placement,
    _pose_from_spec,
    _PoseBatchCache,
    build_pose_batch_cache,
)
from .pose.checks import _build_slab_distance_scratch, _saturation_exclude_count
from .site_context import (
    SiteContext,
    _resolve_site_context_for_conformers,
)
from .site_coords import (
    batch_clearances,
    periodic_accessibility_tree,
    wrap_if_periodic,
)
from .site_types import Site, is_ligand_site
from .spec_height_policy import _same_height_key, _wall_contact_z_fraction

logger = logging.getLogger(__name__)


def generate_placements_from_specs(
    specs: Sequence[PlacementSpec],
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    smiles: str | None = None,
    site_context: SiteContext | None = None,
    slab_for_sites: Atoms | None = None,
    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]] | None = None,
    pose_cache: _PoseBatchCache | None = None,
) -> list[tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]]:
    """Materialize specs in input order, optionally via a thread pool.

    Each entry is ``(result, fail_reason)`` matching
    :func:`generate_placement_from_spec_with_reason`. Calculator attachment is
    left to the caller. Worker count comes from
    ``config.placement_materialize_workers``, inheriting the global
    ``config.n_jobs`` when unset (both joblib-style ``n_jobs``).

    Parameters
    ----------
    specs
        Sequence of placement specifications.
    conformers
        List of adsorbate conformers.
    slab
        Substrate slab.
    config
        Adsorption configuration.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    smiles
        Optional SMILES string for the adsorbate.
    site_context
        Optional precomputed site context.
    slab_for_sites
        Optional substrate for site detection.
    materialization_cache
        Optional cache of materialized placements keyed by placement index.
    pose_cache
        Prebuilt pose batch. Built here when omitted and any spec is uncached.
    """
    if not specs:
        return []
    if not conformers:
        return [(None, "no_conformers")] * len(specs)

    workers_setting = (
        config.placement_materialize_workers
        if config.placement_materialize_workers is not None
        else config.n_jobs
    )
    placement_ref = slab_for_sites if slab_for_sites is not None else slab
    uncached = (
        list(specs)
        if materialization_cache is None
        else [
            spec
            for spec in specs
            if materialization_cache.get(int(spec.placement_index)) is None
        ]
    )
    dissociative_pairs_by_syms: dict[tuple[str, ...], list] = {}
    full_slab = slab if slab_for_sites is not None else None
    if uncached:
        has_nondissoc = any(
            spec.orientation_type != "dissociative" and int(spec.site_index) >= 0
            for spec in uncached
        )
        dissoc_specs = [s for s in uncached if s.orientation_type == "dissociative"]
        if pose_cache is None and (has_nondissoc or dissoc_specs):
            pose_cache = build_pose_batch_cache(
                placement_ref, conformers, full_slab=full_slab
            )
        if has_nondissoc or dissoc_specs:
            site_context, _ = _resolve_site_context_for_conformers(
                placement_ref,
                conformers,
                config,
                site_context,
                material_type=material_type,
                full_slab=full_slab,
            )
            shared_scratch = _build_slab_distance_scratch(
                slab,
                _saturation_exclude_count(slab, slab_for_sites),
                material_type,
                include_vdw=bool(config.reject_vdw_overlaps),
            )
        else:
            shared_scratch = None
        if dissoc_specs:
            for spec in dissoc_specs:
                if not (0 <= spec.conformer_index < len(conformers)):
                    continue
                conf = conformers[spec.conformer_index]
                if not _is_dissociable_diatomic(conf):
                    continue
                syms_key = tuple(conf.get_chemical_symbols())
                if syms_key not in dissociative_pairs_by_syms:
                    dissociative_pairs_by_syms[syms_key] = _get_dissociative_site_pairs(
                        slab,
                        config,
                        slab_for_sites=slab_for_sites,
                        material_type=material_type,
                        existing_adsorbate_positions=None,
                        site_context=site_context,
                        adsorbate_symbols=list(syms_key),
                    )
    else:
        shared_scratch = None

    def _one(
        spec: PlacementSpec,
    ) -> tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]:
        cached = (
            materialization_cache.get(int(spec.placement_index))
            if materialization_cache is not None
            else None
        )
        if cached is not None:
            adsorbate, descriptor = cached
            return (adsorbate.copy(), descriptor), None
        precomputed_pairs = None
        if spec.orientation_type == "dissociative" and 0 <= spec.conformer_index < len(
            conformers
        ):
            syms_key = tuple(conformers[spec.conformer_index].get_chemical_symbols())
            precomputed_pairs = dissociative_pairs_by_syms.get(syms_key)
        return generate_placement_from_spec_with_reason(
            spec,
            conformers,
            slab,
            config,
            smiles=smiles,
            site_context=site_context,
            slab_for_sites=slab_for_sites,
            pose_cache=pose_cache,
            slab_scratch=shared_scratch,
            material_type=material_type,
            _dissociative_pairs=precomputed_pairs,
            _site_context_resolved=True,
        )

    return parallel_map(
        _one,
        specs,
        n_jobs=workers_setting,
        min_tasks=_PARALLEL_MATERIALIZE_MIN_TASKS,
    )


@dataclass
class _SpecGridInfo:
    is_dissociative: bool
    unique_sites: list[Site]
    use_sites: bool
    site_indices: list[int]
    shape: str
    symbols: list[str]
    n_binders: int
    flat_aromatic: bool
    n_hollow_pairs: int
    asymmetric_linear: bool = False
    clearances: np.ndarray | None = None
    site_source: str = "no_sites"
    n_clustered: int = 0
    n_substrate: int | None = None
    # None on a bare surface, so the bins stay site_type.
    occupied_neighbor_counts: dict[int, int] | None = None
    # Resolved SiteContext (including any narrow-pore auto-relaxation) for materialization.
    site_context: SiteContext | None = None
    dissociative_pair_types: tuple[str, ...] = ()
    dissociative_pair_indices: tuple[int, ...] = ()


_SITE_TYPE_LOG_ORDER = ("hollow", "bridge", "atop", "pore")


def log_site_sample(
    info: _SpecGridInfo,
    n_placements: int,
    specs: Sequence[PlacementSpec] | None = None,
) -> None:
    """Log placements drawn against the open site catalog.

    INFO reports the draw and its share of open sites. DEBUG adds the catalog
    source, open versus full size, symmetry orbits when reduced, and per-type
    counts. Per-type sampled counts are included when *specs* is that draw.

    Parameters
    ----------
    info
        Placement grid for this draw.
    n_placements
        Screening sample size, not the oversample buffer.
    specs
        Specs in that sample. ``None`` skips per-type sampled counts.
    """
    if info.is_dissociative:
        n_open = info.n_hollow_pairs
        unit = "hollow pairs"
        catalog = Counter({"hollow": n_open}) if n_open else Counter()
        detail = f"Site catalog ({info.site_source}): {n_open} hollow pairs"
    else:
        indices = info.site_indices if info.use_sites else ()
        n_open = len(indices)
        unit = "sites"
        catalog = Counter(str(info.unique_sites[index].site_type) for index in indices)
        detail = (
            f"Site catalog ({info.site_source}): "
            f"{n_open} open, {len(info.unique_sites)} catalog"
        )
    percent = f" ({100.0 * n_placements / n_open:.0f}%)" if n_open else ""
    logger.info(
        "Site sample: %d placements, %d %s%s",
        n_placements,
        n_open,
        unit,
        percent,
    )

    if info.site_source == "symmetry_aware" and info.unique_sites:
        multiplicity = sum(
            site.symmetry_multiplicity or 1 for site in info.unique_sites
        )
        detail += (
            f", {len(info.unique_sites)} orbits "
            f"(multiplicity {multiplicity}, clustered {info.n_clustered})"
        )
    sampled = (
        None if specs is None else Counter(spec.site_type or "none" for spec in specs)
    )
    present = set(catalog)
    if sampled is not None:
        present |= set(sampled)
    names = [name for name in _SITE_TYPE_LOG_ORDER if name in present]
    names.extend(sorted(present - set(_SITE_TYPE_LOG_ORDER)))
    bits = [
        (
            f"{name} {catalog[name]}"
            if sampled is None
            else f"{name} {catalog[name]} (sampled {sampled[name]})"
        )
        for name in names
    ]
    if bits:
        detail = f"{detail}, {', '.join(bits)}"
    logger.debug("%s", detail)


def _site_band_key(site: Site) -> tuple[int, int]:
    kind_rank = 0 if site.kind == "void" else 1
    coord = {"hollow": 0, "bridge": 1, "atop": 2, "pore": 0}.get(str(site.site_type), 3)
    return (kind_rank, coord)


def _span_ranked_clearances(
    sites: list[Site],
    ranked: list[int],
    clearances: np.ndarray,
) -> list[int]:
    """Within each kind/coordination band, open with a lateral contact.

    The first site is the closest non-overlapping clearance, then the farthest.
    Overlaps follow, mildest first. Equal clearances keep *ranked* order, so a
    bare slab is unchanged.
    """

    def _clearance(index: int) -> float:
        value = float(clearances[index])
        return value if np.isfinite(value) else float("inf")

    def _interleave(ordered: list[int]) -> list[int]:
        mixed: list[int] = []
        lo, hi = 0, len(ordered) - 1
        while lo <= hi:
            mixed.append(ordered[lo])
            lo += 1
            if lo <= hi:
                mixed.append(ordered[hi])
                hi -= 1
        return mixed

    def _span(band: list[int]) -> list[int]:
        if len(band) < 2 or policy._clearances_tie(
            _clearance(band[0]), _clearance(band[-1])
        ):
            return list(band)
        ordered = sorted(band, key=_clearance)
        clashes = [index for index in ordered if _clearance(index) < 0.0]
        contacts = [index for index in ordered if _clearance(index) >= 0.0]
        if not contacts:
            return _interleave(list(reversed(ordered)))
        return _interleave(contacts) + list(reversed(clashes))

    return [
        index
        for _key, band in groupby(
            ranked, key=lambda index: _site_band_key(sites[index])
        )
        for index in _span(list(band))
    ]


def _filter_voids_for_adsorbate_size(
    sites: list[Site],
    indices: list[int],
    *,
    cylindrical_min: float,
    slit_min: float,
) -> list[int]:
    """Drop porous void sites narrower than an adsorbate's cross-section.

    Keeps voids with ``clearance >= cylindrical_min`` when at least one exists;
    otherwise keeps only voids clearing the molecule's thinnest 3D orientation
    (``clearance >= slit_min``) so flat molecules still work in 2D slit pores
    while impossible narrow pockets are excluded.
    """
    void_ids = [i for i in indices if sites[i].kind == "void"]
    if not void_ids:
        return indices

    def _clears(idx: int, floor: float) -> bool:
        clr = sites[idx].clearance
        return clr is None or float(clr) >= floor - _CONTACT_CLEARANCE_PAD_ANGSTROM

    wide = {i for i in void_ids if _clears(i, cylindrical_min)}
    keep_voids = wide or {i for i in void_ids if _clears(i, slit_min)}
    return [i for i in indices if sites[i].kind != "void" or i in keep_voids]


def _bare_porous_wall_openness(
    sites: list[Site],
    slab: Atoms,
    *,
    cell: np.ndarray,
    pbc: list[bool],
) -> np.ndarray | None:
    """Outward free-space clearance at +1.5/+2.5 Å along each bare porous wall normal."""
    wall_ids = [i for i, s in enumerate(sites) if s.kind == "wall"]
    if not wall_ids or len(slab) == 0:
        return None
    pos = np.asarray(slab.get_positions(), dtype=float)
    radii = geom.framework_radii_from_symbols(list(slab.get_chemical_symbols()))
    pbc_arr = np.asarray(pbc, dtype=bool)
    tree = periodic_accessibility_tree(
        pos, cell, pbc_arr, max_distance=_WALL_OPENNESS_TREE_MAX_DISTANCE_ANGSTROM
    )
    wxyz = np.asarray([sites[i].xyz for i in wall_ids], dtype=float).reshape(-1, 3)
    wnorm = geom._normalize_rows(
        np.asarray([sites[i].normal for i in wall_ids], dtype=float).reshape(-1, 3)
    )
    offsets = np.asarray(_WALL_OPENNESS_PROBE_OFFSETS_ANGSTROM, dtype=float)
    probes = wrap_if_periodic(
        (wxyz[:, None, :] + offsets[None, :, None] * wnorm[:, None, :]).reshape(-1, 3),
        cell,
        pbc_arr,
    )
    clr = batch_clearances(probes, tree, radii, len(pos)).reshape(
        len(wall_ids), len(offsets)
    )
    out = np.full(len(sites), np.nan, dtype=float)
    out[wall_ids] = np.mean(clr, axis=1)
    return out


def _rank_site_indices(
    sites: list[Site],
    indices: list[int],
    *,
    clearances: np.ndarray | None = None,
    wall_openness: np.ndarray | None = None,
) -> list[int]:
    """Order *indices* by kind, coordination, and clearance (not site_source)."""

    def _rank(i: int) -> tuple[int, int, float, int]:
        if (
            clearances is not None
            and i < len(clearances)
            and np.isfinite(clearances[i])
        ):
            clear = float(clearances[i])
        elif sites[i].kind == "void":
            nn_distance = sites[i].nn_distance
            clear = float(nn_distance) if nn_distance is not None else 0.0
        elif (
            wall_openness is not None
            and i < len(wall_openness)
            and np.isfinite(wall_openness[i])
        ):
            clear = float(wall_openness[i])
        else:
            clear = float("inf")
        return (*_site_band_key(sites[i]), -float(clear), int(i))

    return sorted(indices, key=_rank)


def _cap_ranked_site_indices(
    sites: list[Site],
    ranked: list[int],
    *,
    cap: int,
) -> list[int]:
    """Apply *cap* while reserving the last quarter for wall sites when present."""
    if cap <= 0:
        return []
    if len(ranked) <= cap:
        return list(ranked)
    wall = [i for i in ranked if sites[i].kind == "wall"]
    void = [i for i in ranked if sites[i].kind != "wall"]
    if not wall or not void:
        return ranked[:cap]
    wall_reserve = min(len(wall), max(1, int(cap * _SITE_CAP_WALL_RESERVE_FRACTION)))
    kept_void = void[: cap - wall_reserve]
    wall_slots = cap - len(kept_void)
    # Round-robin across wall coordination types so reserved wall slots span
    # hollow, bridge, and atop (widest-open first within each type).
    by_type: dict[str, list[int]] = {}
    for idx in wall:
        by_type.setdefault(str(sites[idx].site_type), []).append(idx)
    kept_wall = [
        idx for row in zip_longest(*by_type.values()) for idx in row if idx is not None
    ][:wall_slots]
    kept = set(kept_void) | set(kept_wall)
    return [i for i in ranked if i in kept]


def _spec_grid_info(
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None,
    site_context: SiteContext | None,
    full_slab: Atoms | None = None,
    *,
    material_type: str,
) -> _SpecGridInfo:
    """Build enumerate/estimate inputs; footprint views leave SiteContext untouched."""
    is_dissociative = config.enable_dissociative_placement and _is_dissociable_diatomic(
        conformers[0]
    )
    _ctx, auto_void_bounds = _resolve_site_context_for_conformers(
        slab,
        conformers,
        config,
        site_context,
        material_type=material_type,
        full_slab=full_slab,
    )
    unique_sites = _ctx.sites
    use_sites = _ctx.use_sites
    n_clustered = (
        len(_ctx.clustered_sites)
        if _ctx.clustered_sites is not None
        else len(unique_sites)
    )
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)
    occupancy_pos, occupancy_radii = bound_existing_adsorbate_cloud(
        slab,
        full_slab,
        cell=cell_arr,
        pbc=pbc,
        connectivity_multiplier=float(config.connectivity_multiplier),
        material_type=material_type,
    )
    if occupancy_pos is not None and np.asarray(occupancy_pos).size == 0:
        occupancy_pos = None

    clearances: np.ndarray | None = None
    occupied_ids: frozenset[int] | None = None
    if is_dissociative:
        site_indices = []
    elif use_sites and unique_sites:
        if occupancy_pos is None:
            site_indices = list(range(len(unique_sites)))
            clearances = np.full(len(unique_sites), np.inf, dtype=float)
        else:
            footprint_radii: np.ndarray | None = None
            min_conf_radius = 0.0
            if config.occupancy_use_footprint and occupancy_radii is not None:
                scale = float(config.occupancy_footprint_scale)
                min_r = min(
                    float(incoming_inplane_radius(conf, footprint_scale=scale))
                    for conf in conformers
                )
                if min_r > _DISTANCE_ZERO_EPS:
                    footprint_radii = occupancy_radii
                    min_conf_radius = min_r
            anchor_mask, min_dists, mic_vecs = _sites_clearance_and_anchor_mask(
                unique_sites,
                occupancy_pos,
                cell=cell_arr,
                pbc=pbc,
                min_separation=float(config.min_adsorbate_separation),
                need_mic_vecs=footprint_radii is not None,
            )
            # Ligand atop/bridge sites sit on the ligand by construction; keep eligible.
            n_sub = len(slab)
            site_indices = [
                i
                for i, keep in enumerate(anchor_mask)
                if keep or is_ligand_site(unique_sites[i], n_sub)
            ]
            occupied_ids = frozenset(
                i
                for i, keep in enumerate(anchor_mask)
                if not keep and not is_ligand_site(unique_sites[i], n_sub)
            )
            clearances = (
                _footprint_clearances_from_mic(
                    unique_sites, mic_vecs, footprint_radii, min_conf_radius
                )
                if footprint_radii is not None
                else min_dists
            )
        if not site_indices:
            logger.warning(
                "Occupancy pruning removed all %d sites under coverage; "
                "no site-based placement specs will be generated",
                len(unique_sites),
            )
            use_sites = False
        else:
            if (
                auto_void_bounds is not None
                and auto_void_bounds[0]
                > DEFAULT_SITE_VOID_MIN_CLEARANCE + _CONTACT_CLEARANCE_PAD_ANGSTROM
            ):
                site_indices = _filter_voids_for_adsorbate_size(
                    unique_sites,
                    site_indices,
                    cylindrical_min=auto_void_bounds[0],
                    slit_min=auto_void_bounds[1],
                )
            if not site_indices:
                logger.warning(
                    "Adsorbate size filtering removed all %d candidate sites; "
                    "no site-based placement specs will be generated",
                    len(unique_sites),
                )
                use_sites = False
            else:
                wall_openness = (
                    _bare_porous_wall_openness(
                        unique_sites, slab, cell=cell_arr, pbc=pbc
                    )
                    if material_type == "porous" and occupancy_pos is None
                    else None
                )
                site_indices = _rank_site_indices(
                    unique_sites,
                    site_indices,
                    clearances=clearances,
                    wall_openness=wall_openness,
                )
                site_indices = _span_ranked_clearances(
                    unique_sites, site_indices, clearances
                )
                if any(unique_sites[i].kind == "void" for i in site_indices):
                    pore_cap = max(
                        int(
                            config.num_placements
                            or _PORE_SITE_CAP_NUM_PLACEMENTS_DEFAULT
                        )
                        * _PORE_SITE_CAP_MULTIPLIER,
                        _PORE_SITE_CAP_FLOOR,
                    )
                    site_indices = _cap_ranked_site_indices(
                        unique_sites, site_indices, cap=pore_cap
                    )
    else:
        site_indices = []
        use_sites = False

    conf0_pos = np.asarray(conformers[0].get_positions(), dtype=float)
    ads_pos = (
        conf0_pos - np.mean(conf0_pos, axis=0) if len(conf0_pos) > 0 else conf0_pos
    )
    shape, _, _ = geom._classify_molecule_shape(ads_pos)
    symbols = conformers[0].get_chemical_symbols()
    asymmetric_linear = shape == "linear" and geom._is_asymmetric_linear(
        ads_pos, symbols
    )
    binders = _adsorbate_binder_indices(symbols, smiles)
    flat_aromatic = _is_flat_aromatic(shape, smiles, symbols)

    n_hollow_pairs = 0
    dissociative_pair_types: tuple[str, ...] = ()
    dissociative_pair_indices: tuple[int, ...] = ()
    if is_dissociative:
        working_slab = full_slab if full_slab is not None else slab
        all_dissoc_pairs = _get_dissociative_site_pairs(
            working_slab,
            config,
            slab_for_sites=slab,
            material_type=material_type,
            existing_adsorbate_positions=None,
            site_context=_ctx,
            adsorbate_symbols=symbols,
        )
        open_pair_indices = _available_dissociative_pair_indices(
            all_dissoc_pairs,
            occupancy_pos,
            cell=cell_arr,
            pbc=pbc,
            min_separation=float(config.min_adsorbate_separation),
        )
        n_hollow_pairs = len(open_pair_indices)
        dissociative_pair_indices = tuple(open_pair_indices)
        dissociative_pair_types = tuple(str(p.site_type1) for p in all_dissoc_pairs)

    neighbor_counts: dict[int, int] | None = None
    if occupied_ids is not None and unique_sites:
        positions = {
            index: np.asarray(site.xyz, dtype=float)
            for index, site in enumerate(unique_sites)
        }
        site_types = {
            index: str(site.site_type) for index, site in enumerate(unique_sites)
        }
        neighbor_counts = geom.occupied_neighbor_counts(
            positions,
            occupied_ids,
            cell_arr,
            pbc,
            site_types=site_types,
        )
    return _SpecGridInfo(
        is_dissociative=is_dissociative,
        unique_sites=unique_sites,
        use_sites=use_sites,
        site_indices=site_indices,
        shape=shape,
        symbols=symbols,
        n_binders=len(binders),
        flat_aromatic=flat_aromatic,
        n_hollow_pairs=n_hollow_pairs,
        asymmetric_linear=asymmetric_linear,
        clearances=clearances,
        site_source=_ctx.source,
        n_clustered=n_clustered,
        n_substrate=len(slab),
        occupied_neighbor_counts=neighbor_counts,
        site_context=_ctx,
        dissociative_pair_types=dissociative_pair_types,
        dissociative_pair_indices=dissociative_pair_indices,
    )


def _grid_site(info: _SpecGridInfo, site_idx: int) -> Site | None:
    """Return catalog site at *site_idx*, or ``None`` when unavailable."""
    if (
        info.is_dissociative
        or not info.use_sites
        or not (0 <= site_idx < len(info.unique_sites))
    ):
        return None
    return info.unique_sites[site_idx]


def _site_type_for_grid(info: _SpecGridInfo, site_idx: int) -> str | None:
    """Site type for a grid index, or ``None`` when the catalog has no site."""
    if info.is_dissociative:
        if 0 <= site_idx < len(info.dissociative_pair_types):
            return info.dissociative_pair_types[site_idx]
        return "hollow"
    site = _grid_site(info, site_idx)
    return None if site is None else str(site.site_type)


def _site_is_void_for_grid(info: _SpecGridInfo, site_idx: int) -> bool:
    """Whether the catalog site at *site_idx* is a void (full ``z_fraction`` axis)."""
    site = _grid_site(info, site_idx)
    return site is not None and site.kind == "void"


def _site_is_ligand_for_grid(info: _SpecGridInfo, site_idx: int) -> bool:
    """Whether *site_idx* sits on a ligand atom (beyond the bare substrate)."""
    if info.n_substrate is None:
        return False
    site = _grid_site(info, site_idx)
    return site is not None and is_ligand_site(site, info.n_substrate)


def _site_bin_for_grid(info: _SpecGridInfo, site_idx: int) -> str:
    """Occupancy count under coverage, otherwise site type."""
    if info.is_dissociative:
        return _site_type_for_grid(info, site_idx) or "hollow"
    counts = info.occupied_neighbor_counts
    if counts is not None:
        return str(int(counts.get(int(site_idx), 0)))
    site_type = _site_type_for_grid(info, site_idx)
    return str(site_type) if site_type is not None else "none"


def _clearance_for_grid(info: _SpecGridInfo) -> Callable[[int], float] | None:
    """Clearance lookup for the working set, or ``None`` when it was not ranked."""
    clearances = info.clearances
    if clearances is None:
        return None

    def _clearance(site_idx: int) -> float:
        if site_idx < 0 or site_idx >= len(clearances):
            return float("-inf")
        return float(clearances[int(site_idx)])

    return _clearance


def _open_substrate_clearance(info: _SpecGridInfo, site_idx: int) -> float | None:
    """Open substrate clearance (including ``+inf`` far-side sites), excluding ligands."""
    if _site_is_ligand_for_grid(info, site_idx):
        return None
    clearances = info.clearances
    if clearances is None or site_idx < 0 or site_idx >= len(clearances):
        return None
    value = float(clearances[int(site_idx)])
    return value if policy._open_nonnegative(value) else None


def _clearest_site_per_type(info: _SpecGridInfo) -> list[int]:
    """Clearest count-0 substrate site of each type, plus sites that tie its clearance.

    Count 0 is the terrace when any site has that count. Ligand sites are
    excluded so contact poses start on the substrate; unobstructed far-side
    substrate sites with ``+inf`` clearance rank ahead of finite clearances.
    A second site of the same type within the site-identity tolerance (fcc
    and hcp on an open terrace) is kept. One site of each type comes first;
    ties follow.
    """
    counts = info.occupied_neighbor_counts or {}
    has_terrace = any(
        int(counts.get(int(index), 0)) == 0
        and _open_substrate_clearance(info, int(index)) is not None
        for index in info.site_indices
    )
    best: dict[str, float] = {}
    ranked: list[tuple[str, float, int]] = []
    for index in info.site_indices:
        if has_terrace and int(counts.get(int(index), 0)) != 0:
            continue
        clearance = _open_substrate_clearance(info, int(index))
        if clearance is None:
            continue
        site_type = _site_type_for_grid(info, int(index)) or "none"
        current = best.get(site_type)
        if current is None or clearance > current:
            best[site_type] = clearance
        ranked.append((site_type, clearance, int(index)))
    primary: list[int] = []
    ties: list[int] = []
    seen: set[str] = set()
    for _order, (site_type, clearance, index) in sorted(
        enumerate(ranked), key=lambda item: (-item[1][1], item[0])
    ):
        if not policy._clearances_tie(clearance, best[site_type]):
            continue
        if site_type in seen:
            ties.append(index)
        else:
            seen.add(site_type)
            primary.append(index)
    return [*primary, *ties]


def _upright_contact_spec(
    info: _SpecGridInfo,
    site_idx: int,
    placement_index: int,
    *,
    conformer_index: int = 0,
    parallel_fraction: float = DEFAULT_FLAT_AROMATIC_PARALLEL_FRACTION,
) -> PlacementSpec:
    """One covalent-contact, upright pose on *site_idx*."""
    site_type = _site_type_for_grid(info, site_idx)
    orientation: Literal["parallel", "EN-down", "vertical", "round"] = "round"
    if info.flat_aromatic:
        orientation = (
            "parallel"
            if float(parallel_fraction) >= 1.0 - _DISTANCE_ZERO_EPS
            else "EN-down"
        )
    elif info.shape == "linear":
        orientation = "vertical"
    return PlacementSpec(
        conformer_index=int(conformer_index),
        orientation_type=orientation,
        face_flip=False,
        en_atom_index=(
            0
            if (
                orientation in ("EN-down", "round")
                and info.shape != "atomic"
                and info.n_binders > 1
            )
            else None
        ),
        site_index=int(site_idx),
        site_type=site_type,
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=_wall_contact_z_fraction(),
        placement_index=int(placement_index),
    )


def _grid_policy_base_kwargs(
    info: _SpecGridInfo,
    *,
    n_conformers: int,
    dissociative: bool | None = None,
    n_hollow_pairs: int | None = None,
) -> dict:
    """Return policy-grid kwargs shared by capacity estimation and spec builds."""
    return {
        "n_conformers": n_conformers,
        "site_indices": list(info.site_indices),
        "n_binders": info.n_binders,
        "flat_aromatic": info.flat_aromatic,
        "dissociative": (
            bool(info.is_dissociative) if dissociative is None else dissociative
        ),
        "n_hollow_pairs": (
            int(info.n_hollow_pairs) if n_hollow_pairs is None else n_hollow_pairs
        ),
        "dissociative_pair_indices": (
            info.dissociative_pair_indices if n_hollow_pairs is None else None
        ),
        "shape": info.shape,
        "asymmetric_linear": bool(info.asymmetric_linear),
        "site_type_for_index": lambda site_idx: _site_type_for_grid(info, site_idx),
        "site_is_void_for_index": lambda site_idx: _site_is_void_for_grid(
            info, site_idx
        ),
    }


def _grid_batch_kwargs(
    info: _SpecGridInfo,
    *,
    n_conformers: int,
    n_desired: int,
    parallel_fraction: float,
    filter_spec: Callable[[PlacementSpec], bool] | None,
    seed: int,
    conformer_energies: list[float] | None,
    conformer_weighting: str,
    boltzmann_temperature: float,
    preferred_site_types: tuple[str, ...] = (),
    round_robin_sites: bool = False,
    dissociative: bool | None = None,
    n_hollow_pairs: int | None = None,
) -> dict:
    """Shared kwargs for :func:`policy.build_batch_placement_specs` grid draws."""
    return {
        **_grid_policy_base_kwargs(
            info,
            n_conformers=n_conformers,
            dissociative=dissociative,
            n_hollow_pairs=n_hollow_pairs,
        ),
        "parallel_fraction": parallel_fraction,
        "n_desired": n_desired,
        "filter_spec": filter_spec,
        "seed": seed,
        "preferred_site_types": preferred_site_types,
        "round_robin_sites": round_robin_sites,
        "conformer_energies": conformer_energies,
        "conformer_weighting": conformer_weighting,
        "boltzmann_temperature": boltzmann_temperature,
        "site_bin_for_index": lambda site_idx: _site_bin_for_grid(info, site_idx),
        "site_clearance_for_index": _clearance_for_grid(info),
        "site_is_ligand_for_index": lambda site_idx: _site_is_ligand_for_grid(
            info, site_idx
        ),
    }


def _enumerate_covered_specs(
    info: _SpecGridInfo,
    *,
    n_desired: int,
    parallel_fraction: float,
    filter_spec: Callable[[PlacementSpec], bool] | None,
    seed: int,
    conformer_energies: list[float] | None,
    conformer_weighting: str,
    boltzmann_temperature: float,
    n_conformers: int,
) -> list[PlacementSpec]:
    """One contact pose per terrace type, then occupancy counts.

    The prefix is a single upright covalent-contact pose on the clearest
    count-0 site of each type, including a clearance tie. When an open site
    has a positive occupancy count and the request is longer than that
    prefix, the remaining slots come from the count round-robin. A geometry
    already emitted is skipped.
    """
    n_desired = max(0, int(n_desired))
    if n_desired <= 0:
        return []
    contact_sites = _clearest_site_per_type(info)
    counts = info.occupied_neighbor_counts or {}
    has_edge = any(int(counts.get(int(index), 0)) > 0 for index in info.site_indices)
    n_types = len(
        {_site_type_for_grid(info, index) or "none" for index in contact_sites}
    )
    n_prefix = len(contact_sites)
    if has_edge and int(n_desired) > n_types and n_prefix >= int(n_desired):
        n_prefix = int(n_desired) - 1
    else:
        n_prefix = min(int(n_desired), n_prefix)

    conformer_weights = policy.resolve_conformer_weights(
        n_conformers=n_conformers,
        conformer_energies=conformer_energies,
        conformer_weighting=conformer_weighting,
        boltzmann_temperature=boltzmann_temperature,
    )
    best_ci = policy._best_conformer_index(conformer_weights)

    specs: list[PlacementSpec] = []
    seen: set[tuple[object, ...]] = set()
    for site_idx in contact_sites[:n_prefix]:
        spec = _upright_contact_spec(
            info,
            site_idx,
            len(specs),
            conformer_index=best_ci,
            parallel_fraction=parallel_fraction,
        )
        if filter_spec is not None and not filter_spec(spec):
            continue
        identity = _same_height_key(
            spec, is_void=_site_is_void_for_grid(info, int(site_idx))
        )
        if identity in seen:
            continue
        seen.add(identity)
        specs.append(spec)

    remaining = int(n_desired) - len(specs)
    if remaining > 0 and info.site_indices:

        def _unseen_filter(spec: PlacementSpec) -> bool:
            ident = _same_height_key(
                spec, is_void=_site_is_void_for_grid(info, int(spec.site_index))
            )
            if ident in seen:
                return False
            return filter_spec is None or filter_spec(spec)

        batch = policy.build_batch_placement_specs(
            **_grid_batch_kwargs(
                info,
                n_conformers=n_conformers,
                n_desired=remaining,
                parallel_fraction=parallel_fraction,
                filter_spec=_unseen_filter,
                seed=int(seed),
                conformer_energies=conformer_energies,
                conformer_weighting=conformer_weighting,
                boltzmann_temperature=boltzmann_temperature,
                preferred_site_types=(),
                round_robin_sites=False,
                dissociative=False,
                n_hollow_pairs=0,
            )
        )
        specs.extend(batch[:remaining])
    for index, spec in enumerate(specs[:n_desired]):
        spec.placement_index = index
    return specs[:n_desired]


def _resolve_active_grid_info(
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None,
    site_context: SiteContext | None,
    *,
    full_slab: Atoms | None,
    grid_info: _SpecGridInfo | None,
    material_type: str,
) -> _SpecGridInfo | None:
    """Resolve placement grid info or return None when no sites/pairs remain."""
    info = grid_info or _spec_grid_info(
        conformers,
        slab,
        config,
        smiles,
        site_context,
        full_slab=full_slab,
        material_type=material_type,
    )
    if info.is_dissociative:
        if info.n_hollow_pairs < 1:
            logger.warning(
                "Dissociative placement found 0 valid wall hollow/bridge site pairs "
                "meeting the adsorbate separation and occupancy constraints."
            )
            return None
    elif not info.site_indices:
        # Occupancy pruned all sites (empty list) — do not fall back to random XY.
        return None
    return info


def enumerate_placement_specs(
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None,
    n_desired: int,
    filter_spec: Callable[[PlacementSpec], bool] | None = None,
    site_context: SiteContext | None = None,
    seed: int | None = None,
    full_slab: Atoms | None = None,
    conformer_energies: list[float] | None = None,
    grid_info: _SpecGridInfo | None = None,
    *,
    material_type: str,
) -> list[PlacementSpec]:
    """Enumerate placement specs for diverse sampling.

    Normal, sequential, and n-tuple screens share one stratified height-shell
    walk over the open catalog. Under coverage the bucket is how many occupied
    sites of the same type lie within two neighbor-graph steps. Those counts
    are drawn equally, and ``site_type`` still rotates inside a count. A
    covered short draw keeps one upright contact pose on the clearest open
    site of each type, including a clearance tie, then fills the rest by
    occupancy count. A bare surface keeps ``site_type`` buckets, with pores
    preferred.

    *conformer_energies* (same order/length as *conformers*) enables the
    deterministic Boltzmann conformer prior when
    ``config.conformer_weighting == "boltzmann"``. Without them the draw stays
    conformer-agnostic (the default).

    Parameters
    ----------
    conformers
        List of adsorbate conformers.
    slab
        Substrate slab.
    config
        Adsorption configuration.
    smiles
        SMILES string or None.
    n_desired
        Number of specs to generate.
    filter_spec
        Optional callable to filter generated specs.
    site_context
        Optional precomputed site context.
    seed
        Optional random seed override.
    full_slab
        Optional full slab including pre-adsorbed atoms.
    conformer_energies
        Optional conformer energies for Boltzmann weighting.
    grid_info
        Optional precomputed :class:`_SpecGridInfo` (shared with estimate).
    """
    if not conformers or int(n_desired) <= 0:
        return []

    eff_seed = config.seed if seed is None else seed
    info = _resolve_active_grid_info(
        conformers,
        slab,
        config,
        smiles,
        site_context,
        full_slab=full_slab,
        grid_info=grid_info,
        material_type=material_type,
    )
    if info is None:
        return []

    if config.flat_aromatic_parallel_fraction is not None:
        parallel_fraction = float(config.flat_aromatic_parallel_fraction)
    elif config.adaptive_parallel_fraction and info.flat_aromatic:
        parallel_fraction = _estimate_parallel_fraction(info.symbols, smiles)
    else:
        parallel_fraction = float(DEFAULT_FLAT_AROMATIC_PARALLEL_FRACTION)

    if info.occupied_neighbor_counts is not None and not info.is_dissociative:
        return _enumerate_covered_specs(
            info,
            n_desired=n_desired,
            parallel_fraction=parallel_fraction,
            filter_spec=filter_spec,
            seed=eff_seed,
            conformer_energies=conformer_energies,
            conformer_weighting=config.conformer_weighting,
            boltzmann_temperature=config.boltzmann_temperature,
            n_conformers=len(conformers),
        )
    prefer_pores = (
        any(info.unique_sites[i].kind == "void" for i in info.site_indices)
        if info.use_sites and info.site_indices
        else False
    )
    return policy.build_batch_placement_specs(
        **_grid_batch_kwargs(
            info,
            n_conformers=len(conformers),
            n_desired=n_desired,
            parallel_fraction=parallel_fraction,
            filter_spec=filter_spec,
            seed=eff_seed,
            conformer_energies=conformer_energies,
            conformer_weighting=config.conformer_weighting,
            boltzmann_temperature=config.boltzmann_temperature,
            preferred_site_types=("pore",) if prefer_pores else (),
            round_robin_sites=prefer_pores,
        )
    )


def estimate_placement_spec_capacity(
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None,
    site_context: SiteContext | None = None,
    full_slab: Atoms | None = None,
    grid_info: _SpecGridInfo | None = None,
    *,
    material_type: str,
) -> int:
    """Estimate total enumerated specs for current conformers/site grid.

    Parameters
    ----------
    conformers
        List of adsorbate conformers.
    slab
        Substrate slab.
    config
        Adsorption configuration.
    smiles
        SMILES string or None.
    site_context
        Optional precomputed site context.
    full_slab
        Optional full slab including pre-adsorbed atoms.
    grid_info
        Optional precomputed :class:`_SpecGridInfo` (shared with enumerate).
    """
    if not conformers:
        return 0
    info = _resolve_active_grid_info(
        conformers,
        slab,
        config,
        smiles,
        site_context,
        full_slab=full_slab,
        grid_info=grid_info,
        material_type=material_type,
    )
    if info is None:
        return 0

    return policy.max_batch_placement_specs(
        **_grid_policy_base_kwargs(info, n_conformers=len(conformers))
    )


def estimate_conformer_count(conformers: list[Atoms]) -> float:
    """Conformer count for budget distribution.

    Returns the conformer count (with a floor of 1),
    directly reflecting the number of conformer-based placement
    enumerations that must be evaluated. Unlike
    :func:`estimate_placement_spec_capacity`, this does not query the
    policy grid and is safe to use for budget allocation without
    affecting capacity clamping.

    Parameters
    ----------
    conformers
        List of adsorbate conformers (already deduplicated).
    """
    return float(max(1, len(conformers)))


def distribute_placement_budget(
    complexities: dict[str, float],
    total_budget: int,
) -> dict[str, int]:
    """Split *total_budget* across molecules in proportion to complexity scores.

    Uses largest-remainder (Hamilton) allocation with a floor of 1 per molecule
    so the returned values always sum to exactly *total_budget*.

    When *total_budget* is smaller than the number of molecules, only the
    top-*total_budget* molecules by complexity receive 1 placement each; the
    rest are omitted (callers already skip molecules missing from the budget).

    Parameters
    ----------
    complexities
        Mapping from molecule name to complexity score.
    total_budget
        Total number of placements to distribute.
    """
    if not complexities:
        return {}
    if total_budget <= 0:
        raise ValueError(f"total_budget must be positive, got {total_budget}")

    names = list(complexities)
    n = len(names)
    if total_budget < n:
        # Prefer higher complexity; stable tie-break by name for determinism.
        ranked = sorted(
            names,
            key=lambda name: (-max(1.0, float(complexities[name])), name),
        )
        return dict.fromkeys(ranked[:total_budget], 1)

    scores = [max(1.0, float(complexities[name])) for name in names]
    total_score = sum(scores)

    # Reserve 1 per molecule, distribute the remainder proportionally.
    remaining = total_budget - n
    exact = [remaining * (s / total_score) for s in scores]
    floors = [int(x) for x in exact]
    allocated = remaining - sum(floors)
    frac_order = sorted(
        range(n),
        key=lambda i: (exact[i] - floors[i], scores[i], -i),
        reverse=True,
    )
    extras = [0] * n
    for k in range(allocated):
        extras[frac_order[k]] += 1

    return {names[i]: 1 + floors[i] + extras[i] for i in range(n)}


def generate_placement_from_spec(
    spec: PlacementSpec,
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None = None,
    site_context: SiteContext | None = None,
    slab_for_sites: Atoms | None = None,
    *,
    material_type: str,
) -> tuple[Atoms, PlacementDescriptor] | None:
    """Generate adsorbate placement from spec. Returns (adsorbate, descriptor) or None.

    *slab* may already contain previously placed adsorbates (saturation); when
    it does, *slab_for_sites* must be the bare substrate used for site
    enumeration and ``surface_ref`` resolution.

    Parameters
    ----------
    spec
        Placement specification.
    conformers
        List of adsorbate conformers.
    slab
        Substrate slab (may include pre-adsorbed atoms).
    config
        Adsorption configuration.
    smiles
        Optional SMILES string.
    site_context
        Optional precomputed site context.
    slab_for_sites
        Optional bare substrate for site detection (required when *slab* has
        pre-adsorbates).
    """
    result, _ = generate_placement_from_spec_with_reason(
        spec,
        conformers,
        slab,
        config,
        smiles=smiles,
        site_context=site_context,
        slab_for_sites=slab_for_sites,
        material_type=material_type,
    )
    return result


def generate_placement_from_spec_with_reason(
    spec: PlacementSpec,
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str | None = None,
    site_context: SiteContext | None = None,
    slab_for_sites: Atoms | None = None,
    pose_cache: _PoseBatchCache | None = None,
    *,
    material_type: str,
    slab_scratch: geom._SlabDistanceScratch | None = None,
    _dissociative_pairs: list | None = None,
    _site_context_resolved: bool = False,
) -> tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]:
    """Generate placement from spec and provide a failure reason when unavailable.

    *slab* may already contain previously placed adsorbates (saturation); when
    it does, *slab_for_sites* must be the bare substrate used for site
    enumeration and ``surface_ref`` resolution.

    Parameters
    ----------
    spec
        Placement specification.
    conformers
        List of adsorbate conformers.
    slab
        Substrate slab (may include pre-adsorbed atoms).
    config
        Adsorption configuration.
    smiles
        Optional SMILES string.
    site_context
        Optional precomputed site context.
    slab_for_sites
        Optional bare substrate for site detection (required when *slab* has
        pre-adsorbates).
    pose_cache
        Optional per-batch slab/conformer cache.
    """
    if not conformers:
        return None, "no_conformers"
    if spec.conformer_index < 0 or spec.conformer_index >= len(conformers):
        logger.warning(
            "Spec conformer_index=%d out of range for %d conformers",
            spec.conformer_index,
            len(conformers),
        )
        return None, "invalid_conformer_index"

    if int(spec.site_index) < 0 and spec.orientation_type != "dissociative":
        if site_context is not None and (
            not site_context.use_sites or len(site_context.sites) == 0
        ):
            return None, "no_sites_found"
        return None, "invalid_site_index"

    reference = slab_for_sites if slab_for_sites is not None else slab
    if _site_context_resolved:
        resolved_ctx = site_context
    else:
        resolved_ctx, _ = _resolve_site_context_for_conformers(
            reference,
            conformers,
            config,
            site_context,
            material_type=material_type,
            full_slab=slab if slab_for_sites is not None else None,
        )
    if spec.orientation_type == "dissociative":
        return _generate_dissociative_placement_from_spec(
            conformers[spec.conformer_index],
            spec,
            slab,
            config,
            slab_for_sites=slab_for_sites,
            site_context=resolved_ctx,
            slab_scratch=slab_scratch,
            pose_cache=pose_cache,
            material_type=material_type,
            pairs=_dissociative_pairs,
        )

    placement_ctx, pose_fail = _pose_from_spec(
        conformers[spec.conformer_index],
        spec,
        slab,
        config,
        smiles,
        site_context=resolved_ctx,
        slab_for_sites=slab_for_sites,
        pose_cache=pose_cache,
        material_type=material_type,
        _site_context_resolved=(resolved_ctx is not None),
    )
    if placement_ctx is None:
        return None, pose_fail

    adsorbate = conformers[spec.conformer_index].copy()
    result, fail_reason = _finalize_placement(
        placement_ctx,
        adsorbate,
        slab,
        config,
        slab_for_sites=slab_for_sites,
        allow_distance_recovery=True,
        pose_cache=pose_cache,
        slab_scratch=slab_scratch,
    )
    if result is not None:
        return result, None
    return None, fail_reason


__all__ = [
    "distribute_placement_budget",
    "enumerate_placement_specs",
    "estimate_conformer_count",
    "estimate_placement_spec_capacity",
    "generate_placement_from_spec",
    "generate_placement_from_spec_with_reason",
    "generate_placements_from_specs",
    "resolve_materialize_workers",
]
