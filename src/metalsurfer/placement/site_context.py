"""Cached site context for placement sampling."""

import hashlib
import logging
import struct
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from .._messages import no_accessible_sites_message
from ..config import AdsorptionConfig
from ..symmetry import SymmetryAnalysisError
from ._cache_key import (
    BoundedFifoCache,
    pack_atoms_geometry_bytes,
    pack_voronoi_site_config_bytes,
)
from ._material import material_aware_pbc, validate_material_type
from .site_enumeration import (
    _cluster_equivalent_sites,
    _get_unified_sites_with_plugin_vertices,
    get_symmetry_aware_sites,
)
from .site_ligands import drop_sites_near_catalog, ligand_local_sites
from .site_plugins import resolved_site_generator_name
from .site_types import Site

logger = logging.getLogger(__name__)


@dataclass
class SiteContext:
    """Cached site catalog for a substrate geometry.

    ``sites`` is the catalog used for molecular placement sampling (clustered,
    then optionally symmetry-reduced on a clean single-molecule substrate).
    Coverage, n-tuplet mode, and a broken substrate make
    ``site_context_for_sampling`` rebuild the full clustered catalog on the
    current atoms. ``clustered_sites`` is always the fingerprint-aware geometric
    clustering result (full translational lattice). ``raw_unclustered`` is the
    pre-clustering ``get_unified_sites`` output. ``plugin_vertices`` is the
    raw plugin candidate coordinates before shared post-processing.
    """

    sites: list[Site]
    use_sites: bool
    source: str
    raw_unclustered: list[Site] | None = None
    clustered_sites: list[Site] | None = None
    plugin_vertices: np.ndarray | None = None
    ligand_geometry_key: bytes | None = None


# Bounded FIFO cache for unique-sites (pre-symmetry) and resolved site contexts.
# Unique-sites + resolved context use 2 slots per geometry; 64 covers ~32 slabs
# (e.g. miller/facet sweeps) without thrashing.
_SITE_CONTEXT_CACHE_MAX_ENTRIES = 64
_SITE_CONTEXT_CACHE: BoundedFifoCache[SiteContext] = BoundedFifoCache(
    _SITE_CONTEXT_CACHE_MAX_ENTRIES
)
_LIGAND_CONTEXT_CACHE: BoundedFifoCache[SiteContext] = BoundedFifoCache(
    _SITE_CONTEXT_CACHE_MAX_ENTRIES
)


def _no_sites_context(
    *,
    raw_unclustered: list[Site] | None = None,
    clustered_sites: list[Site] | None = None,
    plugin_vertices: np.ndarray | None = None,
) -> SiteContext:
    return SiteContext(
        sites=[],
        use_sites=False,
        source="no_sites",
        raw_unclustered=raw_unclustered,
        clustered_sites=clustered_sites,
        plugin_vertices=plugin_vertices,
    )


def _unique_sites_cache_key(
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
) -> str:
    """Geometry + chemistry + Voronoi config key (pre-symmetry).

    Every generator uses the validated atoms PBC mask (must match
    ``material_type``). Spacing knobs for ``adaptive_grid`` and ``side_policy``
    for wall-near plugins are part of the key when those generators are selected.
    """
    geometry_bytes = pack_atoms_geometry_bytes(slab, include_pbc=True)
    cfg_bytes = pack_voronoi_site_config_bytes(config, material_type)
    return hashlib.sha256(geometry_bytes + cfg_bytes).hexdigest()


def _sampling_symmetry_broken(
    config: AdsorptionConfig,
    *,
    symmetry_broken: bool,
) -> bool:
    """Skip orbit reduction for a C1 substrate or an n-tuplet config."""
    return bool(symmetry_broken) or int(config.saturation_molecules_per_step) > 1


def _site_context_cache_key(
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    symmetry_broken: bool,
) -> str:
    effective_broken = _sampling_symmetry_broken(
        config, symmetry_broken=symmetry_broken
    )
    base = _unique_sites_cache_key(slab, config, material_type=material_type)
    sym_bytes = struct.pack(
        "<?d",
        bool(effective_broken),
        float(config.symmetry_tolerance) + 0.0,
    )
    return hashlib.sha256(base.encode("ascii") + sym_bytes).hexdigest()


def _store_site_context_cache(cache_key: str, ctx: SiteContext) -> SiteContext:
    return _SITE_CONTEXT_CACHE.store(cache_key, ctx)


def resolve_site_context_for_sampling(
    slab_atoms: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    symmetry_broken: bool,
) -> SiteContext:
    """Return clustered sites, then optional spglib orbit reduction.

    Symmetry reduction runs on the **clustered** catalog so geometric uniqueness
    and orbit reduction compose. Dissociative / adatom paths should use
    ``clustered_sites`` (full lattice), not ``sites`` after symmetry reduction.

    Skipped when *symmetry_broken* or when
    ``config.saturation_molecules_per_step`` > 1. For ``adaptive_grid``, catalog
    density follows ``config.adaptive_grid_spacing``.

    Parameters
    ----------
    slab_atoms
        :class:`~ase.Atoms` substrate.
    config
        :class:`~metalsurfer.config.AdsorptionConfig` with placement settings.
    symmetry_broken
        If True, skip symmetry reduction.
    """
    effective_broken = _sampling_symmetry_broken(
        config, symmetry_broken=symmetry_broken
    )
    cache_key = _site_context_cache_key(
        slab_atoms,
        config,
        material_type=material_type,
        symmetry_broken=symmetry_broken,
    )

    cached = _SITE_CONTEXT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Reuses unique-sites entry in the same cache (key without |sym=).
    _core_ctx = _get_unique_sites_for_specs(
        slab_atoms, config, material_type=material_type
    )
    core_sites = _core_ctx.sites
    use_sites = _core_ctx.use_sites
    raw_unclustered = _core_ctx.raw_unclustered
    clustered_sites = _core_ctx.clustered_sites
    plugin_vertices = _core_ctx.plugin_vertices

    if not use_sites or not core_sites:
        result = _core_ctx
    elif effective_broken:
        logger.debug("Site context: symmetry broken, using clustered site set")
        result = SiteContext(
            sites=core_sites,
            use_sites=True,
            source=_core_ctx.source,
            raw_unclustered=raw_unclustered,
            clustered_sites=clustered_sites,
            plugin_vertices=plugin_vertices,
        )
    else:
        try:
            symmetry_aware_sites = get_symmetry_aware_sites(
                slab_atoms,
                top_layer_tolerance=config.top_layer_tolerance,
                symmetry_tolerance=config.symmetry_tolerance,
                material_type=material_type,
                probe_radius=config.voronoi_probe_radius,
                max_site_distance=config.voronoi_max_site_distance,
                enrich=config.voronoi_site_enrichment,
                site_classification_method=config.site_classification_method,
                raw_sites=core_sites,
                planar_z_variance_threshold=config.planar_z_variance_threshold,
                site_generator=config.site_generator,
            )
        except SymmetryAnalysisError as exc:
            logger.warning(
                "Symmetry site reduction failed; using clustered sites (%s)",
                exc,
            )
            symmetry_aware_sites = []

        if symmetry_aware_sites:
            logger.debug(
                "Using symmetry-reduced sites (%d sites)", len(symmetry_aware_sites)
            )
            result = SiteContext(
                sites=symmetry_aware_sites,
                use_sites=True,
                source="symmetry_aware",
                raw_unclustered=raw_unclustered,
                clustered_sites=clustered_sites,
                plugin_vertices=plugin_vertices,
            )
        else:
            logger.debug("Using clustered sites (no symmetry-reduced set)")
            result = SiteContext(
                sites=core_sites,
                use_sites=True,
                source=_core_ctx.source,
                raw_unclustered=raw_unclustered,
                clustered_sites=clustered_sites,
                plugin_vertices=plugin_vertices,
            )

    return _store_site_context_cache(cache_key, result)


def skip_symmetry_for_sampling(
    *,
    symmetry_broken: bool,
    slab_for_sites: Atoms,
    full_slab: Atoms | None,
    config: AdsorptionConfig | None = None,
) -> bool:
    """Whether molecular sampling should skip orbit reduction.

    True when the substrate is already C1, when *full_slab* has an adsorbate
    suffix, or when *config.saturation_molecules_per_step* > 1 (n-tuplet
    co-adsorption needs distinct translational copies). Occupied vertices are
    dropped later by occupancy pruning.
    """
    if config is not None and int(config.saturation_molecules_per_step) > 1:
        return True
    if symmetry_broken:
        return True
    return full_slab is not None and len(full_slab) > len(slab_for_sites)


def _indexes_ligand(site: Site, n_substrate: int) -> bool:
    return any(int(i) >= int(n_substrate) for i in site.slab_indices)


def _strip_ligand_sites(ctx: SiteContext, n_substrate: int) -> SiteContext:
    base_sites = [s for s in ctx.sites if not _indexes_ligand(s, n_substrate)]
    base_clustered = (
        None
        if ctx.clustered_sites is None
        else [s for s in ctx.clustered_sites if not _indexes_ligand(s, n_substrate)]
    )
    use_sites = bool(base_sites)
    source = ctx.source
    if not use_sites and source == "ligand_local":
        source = "no_sites"
    return SiteContext(
        sites=base_sites,
        use_sites=use_sites,
        source=source,
        raw_unclustered=ctx.raw_unclustered,
        clustered_sites=base_clustered,
        plugin_vertices=ctx.plugin_vertices,
        ligand_geometry_key=None,
    )


def attach_ligand_sites(
    ctx: SiteContext,
    slab: Atoms,
    full_slab: Atoms | None,
    *,
    material_type: str,
) -> SiteContext:
    """Append exposed-ligand atop and ligand–metal bridge sites.

    The substrate catalog is left cached without these sites. Supports on a
    ligand atom use full-slab indices.
    """
    n_sub = len(slab)
    has_existing_ligand = ctx.ligand_geometry_key is not None or any(
        _indexes_ligand(site, n_sub) for site in ctx.sites
    )
    if full_slab is None or len(full_slab) <= n_sub:
        return _strip_ligand_sites(ctx, n_sub) if has_existing_ligand else ctx
    lig_key = hashlib.sha256(
        pack_atoms_geometry_bytes(full_slab, include_pbc=True)
    ).digest()
    if ctx.ligand_geometry_key == lig_key and has_existing_ligand:
        return ctx
    base_ctx = _strip_ligand_sites(ctx, n_sub) if has_existing_ligand else ctx
    cache_key = (id(base_ctx), lig_key)
    cached_lig = _LIGAND_CONTEXT_CACHE.get(cache_key)
    if cached_lig is not None:
        return cached_lig

    extra = ligand_local_sites(slab, full_slab, material_type=material_type)
    if not extra:
        if not has_existing_ligand:
            return base_ctx
        out_empty = SiteContext(
            sites=list(base_ctx.sites),
            use_sites=base_ctx.use_sites,
            source=base_ctx.source,
            raw_unclustered=base_ctx.raw_unclustered,
            clustered_sites=base_ctx.clustered_sites,
            plugin_vertices=base_ctx.plugin_vertices,
            ligand_geometry_key=lig_key,
        )
        return _LIGAND_CONTEXT_CACHE.store(cache_key, out_empty)
    cell = np.asarray(full_slab.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(material_type), dtype=bool)
    clustered = list(
        base_ctx.clustered_sites
        if base_ctx.clustered_sites is not None
        else base_ctx.sites
    )
    # Deduplicate catalog anchors before distance checks against extra ligand sites.
    seen_ids = {id(s) for s in base_ctx.sites}
    existing_catalog = list(base_ctx.sites) + [
        s for s in clustered if id(s) not in seen_ids
    ]
    extra = drop_sites_near_catalog(extra, existing_catalog, cell=cell, pbc=pbc)
    if not extra:
        if not has_existing_ligand:
            return base_ctx
        out_dropped = SiteContext(
            sites=list(base_ctx.sites),
            use_sites=base_ctx.use_sites,
            source=base_ctx.source,
            raw_unclustered=base_ctx.raw_unclustered,
            clustered_sites=base_ctx.clustered_sites,
            plugin_vertices=base_ctx.plugin_vertices,
            ligand_geometry_key=lig_key,
        )
        return _LIGAND_CONTEXT_CACHE.store(cache_key, out_dropped)
    out_attached = SiteContext(
        sites=list(base_ctx.sites) + extra,
        use_sites=True,
        source=base_ctx.source if base_ctx.use_sites else "ligand_local",
        raw_unclustered=base_ctx.raw_unclustered,
        clustered_sites=clustered + extra,
        plugin_vertices=base_ctx.plugin_vertices,
        ligand_geometry_key=lig_key,
    )
    return _LIGAND_CONTEXT_CACHE.store(cache_key, out_attached)


def site_context_for_sampling(
    slab: Atoms,
    config: AdsorptionConfig,
    site_context: SiteContext | None = None,
    *,
    material_type: str,
    symmetry_broken: bool = False,
    full_slab: Atoms | None = None,
) -> SiteContext:
    """Return the catalog molecular sampling should index.

    Clean single-molecule substrates keep a symmetry-reduced catalog. Coverage,
    n-tuplet mode, and *symmetry_broken* rebuild the full clustered catalog on
    *slab*. A passed ``symmetry_aware`` context is not reused. Other
    caller-built contexts are returned unchanged.
    """
    skip = skip_symmetry_for_sampling(
        symmetry_broken=symmetry_broken,
        slab_for_sites=slab,
        full_slab=full_slab,
        config=config,
    )
    if skip and (site_context is None or site_context.source == "symmetry_aware"):
        ctx = resolve_site_context_for_sampling(
            slab,
            config,
            material_type=material_type,
            symmetry_broken=True,
        )
    elif site_context is not None:
        ctx = site_context
    else:
        ctx = resolve_site_context_for_sampling(
            slab,
            config,
            material_type=material_type,
            symmetry_broken=False,
        )
    return attach_ligand_sites(ctx, slab, full_slab, material_type=material_type)


def _get_unique_sites_for_specs(
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
) -> SiteContext:
    """Get unique non-identical sites using unified site detection.

    Works for slabs, nanoparticles, and porous materials.
    Returns ``SiteContext(sites=[], use_sites=False, source="no_sites")`` when
    site detection yields nothing.

    Cached under the geometry key (no ``|sym=`` suffix) in the shared
    :data:`_SITE_CONTEXT_CACHE`. Both ``sites`` and ``clustered_sites`` are the
    geometric clustering result (no spglib).
    """
    cache_key = _unique_sites_cache_key(slab, config, material_type=material_type)
    cached = _SITE_CONTEXT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    validate_material_type(material_type)

    mat_type = material_type
    probe_radius = config.voronoi_probe_radius
    max_site_dist = config.voronoi_max_site_distance

    if len(slab) == 0:
        return _store_site_context_cache(cache_key, _no_sites_context())

    raw_sites, plugin_vertices = _get_unified_sites_with_plugin_vertices(
        slab,
        probe_radius=probe_radius,
        max_site_distance=max_site_dist,
        top_layer_tolerance=config.top_layer_tolerance,
        material_type=mat_type,
        enrich=config.voronoi_site_enrichment,
        site_classification_method=config.site_classification_method,
        auto_widen=config.voronoi_auto_widen,
        planar_z_variance_threshold=config.planar_z_variance_threshold,
        site_generator=config.site_generator,
        adaptive_grid_spacing=float(config.adaptive_grid_spacing),
        adaptive_grid_refine_levels=int(config.adaptive_grid_refine_levels),
        adaptive_grid_nms_framework_scale=float(
            config.adaptive_grid_nms_framework_scale
        ),
        n_jobs=int(config.n_jobs),
        side_policy=config.side_policy,
    )
    if not raw_sites:
        logger.warning(
            "%s",
            no_accessible_sites_message(
                len(slab),
                probe_radius=probe_radius,
                max_distance=max_site_dist,
                material_type=mat_type,
                unified=True,
            ),
        )
        return _store_site_context_cache(
            cache_key,
            _no_sites_context(plugin_vertices=plugin_vertices),
        )

    cell = np.array(slab.get_cell())
    unique_sites = _cluster_equivalent_sites(
        raw_sites,
        cell,
        tolerance=config.site_equivalence_tolerance,
    )
    if not unique_sites:
        logger.warning(
            "Site clustering eliminated all %d raw sites for %d-atom structure "
            "(tolerance=%.3f, material_type=%r)",
            len(raw_sites),
            len(slab),
            config.site_equivalence_tolerance,
            mat_type,
        )
        return _store_site_context_cache(
            cache_key,
            _no_sites_context(
                raw_unclustered=raw_sites,
                plugin_vertices=plugin_vertices,
            ),
        )

    plugin_source = resolved_site_generator_name(config.site_generator, material_type)
    return _store_site_context_cache(
        cache_key,
        SiteContext(
            sites=unique_sites,
            use_sites=True,
            source=plugin_source,
            raw_unclustered=raw_sites,
            clustered_sites=unique_sites,
            plugin_vertices=plugin_vertices,
        ),
    )
