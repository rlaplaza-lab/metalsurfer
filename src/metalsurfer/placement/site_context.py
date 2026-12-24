"""Cached site context for placement sampling."""

import hashlib
import logging
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from ase import Atoms

from .._messages import no_accessible_sites_message
from .._numeric_defaults import (
    DEFAULT_SITE_PROBE_RADIUS,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
)
from ..config import AdsorptionConfig
from ..symmetry import SymmetryAnalysisError
from ._cache_key import (
    BoundedFifoCache,
    pack_atoms_geometry_bytes,
    pack_site_config_bytes,
)
from ._constants import _CONTACT_CLEARANCE_PAD_ANGSTROM
from ._material import material_aware_pbc, validate_material_type
from .cutoffs import tabulated_radii
from .site_coords import SidePolicy
from .site_enumeration import (
    _cluster_equivalent_sites,
    _get_unified_sites_with_plugin_vertices,
    enumeration_options_from_config,
    get_symmetry_aware_sites,
)
from .site_ligands import drop_sites_near_catalog, ligand_local_sites
from .site_plugins import resolved_site_generator_name
from .site_types import Site

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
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

    def __post_init__(self) -> None:
        """Freeze ``plugin_vertices`` so callers cannot mutate cached arrays."""
        if self.plugin_vertices is not None:
            pv = np.asarray(self.plugin_vertices, dtype=float)
            if pv.flags.writeable:
                pv = pv.copy()
                pv.flags.writeable = False
            object.__setattr__(self, "plugin_vertices", pv)


def _clone_context(ctx: SiteContext) -> SiteContext:
    """Return a shallow list-cloned copy so callers cannot mutate cached lists."""
    return replace(
        ctx,
        sites=list(ctx.sites),
        raw_unclustered=(
            None if ctx.raw_unclustered is None else list(ctx.raw_unclustered)
        ),
        clustered_sites=(
            None if ctx.clustered_sites is None else list(ctx.clustered_sites)
        ),
    )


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
    """Geometry + chemistry + site config key (pre-symmetry).

    Every generator uses the validated atoms PBC mask (must match
    ``material_type``) and hashes the site-detection knobs via
    :func:`~metalsurfer.placement._cache_key.pack_site_config_bytes`.
    """
    geometry_bytes = pack_atoms_geometry_bytes(slab, include_pbc=True)
    cfg_bytes = pack_site_config_bytes(config, material_type)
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
    sym_tol = 0.0 if effective_broken else float(config.symmetry_tolerance) + 0.0
    sym_bytes = struct.pack(
        "<?d",
        bool(effective_broken),
        sym_tol,
    )
    return hashlib.sha256(base.encode("ascii") + sym_bytes).hexdigest()


def _store_site_context_cache(cache_key: str, ctx: SiteContext) -> SiteContext:
    stored = _SITE_CONTEXT_CACHE.store(cache_key, _clone_context(ctx))
    return _clone_context(stored)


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
    ``config.saturation_molecules_per_step`` > 1.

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
    if effective_broken:
        core_ctx = _get_unique_sites_for_specs(
            slab_atoms, config, material_type=material_type
        )
        if core_ctx.use_sites and core_ctx.sites:
            logger.debug("Site context: symmetry broken, using clustered site set")
        # Already cached under the geometry key in _get_unique_sites_for_specs;
        # avoid occupying a second slot in the bounded cache.
        return core_ctx

    cache_key = _site_context_cache_key(
        slab_atoms,
        config,
        material_type=material_type,
        symmetry_broken=False,
    )

    cached = _SITE_CONTEXT_CACHE.get(cache_key)
    if cached is not None:
        return _clone_context(cached)

    core_ctx = _get_unique_sites_for_specs(
        slab_atoms, config, material_type=material_type
    )
    if not core_ctx.use_sites or not core_ctx.sites:
        return core_ctx
    try:
        symmetry_aware_sites = get_symmetry_aware_sites(
            slab_atoms,
            symmetry_tolerance=config.symmetry_tolerance,
            material_type=material_type,
            raw_sites=core_ctx.sites,
            side_policy=config.side_policy,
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
        result = replace(core_ctx, sites=symmetry_aware_sites, source="symmetry_aware")
    else:
        logger.debug("Using clustered sites (no symmetry-reduced set)")
        result = core_ctx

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
    broken = (
        _sampling_symmetry_broken(config, symmetry_broken=symmetry_broken)
        if config is not None
        else bool(symmetry_broken)
    )
    return broken or (full_slab is not None and len(full_slab) > len(slab_for_sites))


def _indexes_ligand(site: Site, n_substrate: int) -> bool:
    return any(int(i) >= int(n_substrate) for i in site.slab_indices)


def _base_context_digest(ctx: SiteContext) -> bytes:
    hasher = hashlib.sha256()
    hasher.update(struct.pack("<?", bool(ctx.use_sites)))
    hasher.update(ctx.source.encode("utf-8") + b"\x00")
    for site_list in (ctx.sites, ctx.clustered_sites):
        if site_list is None:
            hasher.update(b"\x00")
            continue
        hasher.update(b"\x01" + struct.pack("<i", len(site_list)))
        for s in site_list:
            for vec in (s.xyz, s.normal):
                hasher.update(
                    np.ascontiguousarray(
                        np.asarray(vec, dtype=np.float64) + 0.0, dtype="<f8"
                    ).tobytes()
                )
            if s.tangent_basis is not None:
                hasher.update(
                    b"\x01"
                    + np.ascontiguousarray(
                        np.asarray(s.tangent_basis, dtype=np.float64) + 0.0, dtype="<f8"
                    ).tobytes()
                )
            else:
                hasher.update(b"\x00")
            hasher.update(
                f"{s.site_type}\x00{s.material_type}\x00"
                f"{s.site_source}\x00{s.kind}\x00".encode()
            )
            hasher.update(
                struct.pack(
                    f"<i{len(s.slab_indices)}i",
                    len(s.slab_indices),
                    *s.slab_indices,
                )
            )
            hasher.update(repr(s.env_fingerprint).encode("utf-8") + b"\x00")
            hasher.update(
                struct.pack(
                    "<i?d?dii",
                    -1 if s.hollow_order is None else int(s.hollow_order),
                    s.clearance is not None,
                    0.0 if s.clearance is None else float(s.clearance) + 0.0,
                    s.nn_distance is not None,
                    0.0 if s.nn_distance is None else float(s.nn_distance) + 0.0,
                    -1
                    if s.symmetry_multiplicity is None
                    else int(s.symmetry_multiplicity),
                    -1
                    if s.symmetry_equivalent_sites is None
                    else len(s.symmetry_equivalent_sites),
                )
            )
    return hasher.digest()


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
    side_policy: SidePolicy = "all",
) -> SiteContext:
    """Append exposed-ligand atop and ligand–metal bridge sites.

    The substrate catalog is left cached without these sites. Supports on a
    ligand atom use full-slab indices.
    """
    n_sub = len(slab)
    has_existing_ligand = (
        ctx.ligand_geometry_key is not None
        or any(_indexes_ligand(site, n_sub) for site in ctx.sites)
        or (
            ctx.clustered_sites is not None
            and any(_indexes_ligand(site, n_sub) for site in ctx.clustered_sites)
        )
    )
    if full_slab is None or len(full_slab) <= n_sub:
        return _strip_ligand_sites(ctx, n_sub) if has_existing_ligand else ctx
    lig_key = hashlib.sha256(
        pack_atoms_geometry_bytes(full_slab, include_pbc=True)
        + struct.pack("<i", int(n_sub))
        + f"{material_type}\x00{side_policy}".encode()
    ).digest()
    if ctx.ligand_geometry_key == lig_key:
        return ctx
    base_ctx = _strip_ligand_sites(ctx, n_sub) if has_existing_ligand else ctx
    cache_key = (
        _base_context_digest(base_ctx),
        int(n_sub),
        str(material_type),
        lig_key,
    )
    cached_lig = _LIGAND_CONTEXT_CACHE.get(cache_key)
    if cached_lig is not None:
        return replace(
            _clone_context(cached_lig),
            raw_unclustered=(
                list(base_ctx.raw_unclustered)
                if base_ctx.raw_unclustered is not None
                else None
            ),
            plugin_vertices=base_ctx.plugin_vertices,
        )

    def _store_lig(out_ctx: SiteContext) -> SiteContext:
        cached_entry = replace(
            _clone_context(out_ctx),
            raw_unclustered=None,
            plugin_vertices=None,
        )
        _LIGAND_CONTEXT_CACHE.store(cache_key, cached_entry)
        return _clone_context(out_ctx)

    extra = ligand_local_sites(
        slab, full_slab, material_type=material_type, side_policy=side_policy
    )
    if not extra:
        return _store_lig(replace(base_ctx, ligand_geometry_key=lig_key))
    cell = np.asarray(full_slab.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(material_type), dtype=bool)
    clustered = list(
        base_ctx.clustered_sites
        if base_ctx.clustered_sites is not None
        else base_ctx.sites
    )
    seen_ids = {id(s) for s in base_ctx.sites}
    existing_catalog = list(base_ctx.sites) + [
        s for s in clustered if id(s) not in seen_ids
    ]
    extra = drop_sites_near_catalog(extra, existing_catalog, cell=cell, pbc=pbc)
    if not extra:
        return _store_lig(replace(base_ctx, ligand_geometry_key=lig_key))
    return _store_lig(
        replace(
            base_ctx,
            sites=list(base_ctx.sites) + extra,
            use_sites=True,
            source=base_ctx.source if base_ctx.use_sites else "ligand_local",
            clustered_sites=clustered + extra,
            ligand_geometry_key=lig_key,
        )
    )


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
    return attach_ligand_sites(
        ctx,
        slab,
        full_slab,
        material_type=material_type,
        side_policy=config.side_policy,
    )


def _adsorbate_auto_void_clearance_bounds(
    conformers: Sequence[Atoms],
    *,
    min_contact_ratio: float,
) -> tuple[float, float]:
    """Return ``(cylindrical_min, slit_min)`` pore clearances (Å) for the smallest conformer."""
    best_r2 = float("inf")
    best_r3 = float("inf")
    for conf in conformers:
        pos = np.asarray(conf.get_positions(), dtype=float)
        if len(pos) == 0:
            continue
        radii = tabulated_radii(list(conf.get_chemical_symbols()), kind="covalent")
        if len(pos) == 1:
            r2 = r3 = float(radii[0])
        else:
            centered = pos - np.mean(pos, axis=0)
            _, vecs = np.linalg.eigh(centered.T @ centered)
            ext = sorted(
                (
                    float(np.max(np.abs(centered @ vecs[:, k]) + radii))
                    for k in range(3)
                ),
                reverse=True,
            )
            r2, r3 = ext[1], ext[2]
        best_r2 = min(best_r2, r2)
        best_r3 = min(best_r3, r3)
    if not math.isfinite(best_r2):
        return (DEFAULT_SITE_VOID_MIN_CLEARANCE, 0.0)
    scale = float(min_contact_ratio)
    return (max(DEFAULT_SITE_PROBE_RADIUS, scale * best_r2), scale * best_r3)


def _resolve_site_context_for_conformers(
    slab: Atoms,
    conformers: Sequence[Atoms],
    config: AdsorptionConfig,
    site_context: SiteContext | None,
    *,
    material_type: str,
    full_slab: Atoms | None = None,
) -> tuple[SiteContext, tuple[float, float] | None]:
    """Resolve *site_context* including the narrow-pore auto-void fallback."""
    auto_porous_void = (
        material_type == "porous"
        and config.site_generator == "auto"
        and config.site_void_min_clearance is None
        and bool(config.site_include_voids)
        and bool(conformers)
    )
    auto_void_bounds = (
        _adsorbate_auto_void_clearance_bounds(
            conformers, min_contact_ratio=float(config.min_contact_ratio)
        )
        if auto_porous_void
        else None
    )
    ctx = site_context_for_sampling(
        slab,
        config,
        site_context,
        material_type=material_type,
        full_slab=full_slab,
    )
    allow_auto_void_relax = site_context is None or site_context.source in (
        resolved_site_generator_name(
            config.site_generator,
            material_type,
            include_voids=bool(config.site_include_voids),
        ),
        "symmetry_aware",
        "no_sites",
    )
    if (
        allow_auto_void_relax
        and auto_void_bounds is not None
        and auto_void_bounds[0]
        < DEFAULT_SITE_VOID_MIN_CLEARANCE - _CONTACT_CLEARANCE_PAD_ANGSTROM
        and not any(s.kind == "void" for s in ctx.sites)
    ):
        ctx = site_context_for_sampling(
            slab,
            replace(config, site_void_min_clearance=auto_void_bounds[0]),
            None,
            material_type=material_type,
            full_slab=full_slab,
        )
    return ctx, auto_void_bounds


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
        return _clone_context(cached)

    validate_material_type(material_type)

    if len(slab) == 0:
        return _store_site_context_cache(cache_key, _no_sites_context())

    opts = enumeration_options_from_config(config, material_type=material_type)
    raw_sites, plugin_vertices = _get_unified_sites_with_plugin_vertices(slab, opts)
    if not raw_sites:
        if len(plugin_vertices) > 0:
            logger.warning(
                "%s",
                no_accessible_sites_message(
                    len(slab),
                    probe_radius=float(config.site_probe_radius),
                    void_min_clearance=(
                        opts.void_min_clearance
                        if config.site_void_min_clearance is None
                        else float(config.site_void_min_clearance)
                    ),
                    material_type=material_type,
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
            material_type,
        )
        return _store_site_context_cache(
            cache_key,
            _no_sites_context(
                raw_unclustered=raw_sites,
                plugin_vertices=plugin_vertices,
            ),
        )

    plugin_source = resolved_site_generator_name(
        config.site_generator,
        material_type,
        include_voids=bool(config.site_include_voids),
    )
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
