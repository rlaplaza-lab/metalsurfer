"""Unified site enumeration, clustering, and symmetry reduction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import cast

import numpy as np
from ase import Atoms

from .._geom_pbc import _wrap_unit_interval, slab_plane_projectors
from .._messages import no_accessible_sites_message
from .._numeric_defaults import (
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    DEFAULT_N_JOBS,
    DEFAULT_SITE_CONTACT_TOLERANCE,
    DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    DEFAULT_SITE_PROBE_RADIUS,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
    DEFAULT_SYMMETRY_TOLERANCE,
    DEFAULT_TOP_LAYER_TOLERANCE,
)
from .._utils import cell_has_volume
from ..config import AdsorptionConfig
from ..exceptions import GeometryValidationError
from ..symmetry import SymmetryAnalyzer
from ._material import (
    material_aware_pbc,
    require_atoms_pbc_matches_material,
    symmetry_mode_for_material,
    validate_material_type,
)
from .site_classify import build_site_records
from .site_coords import (
    SidePolicy,
    _cart_to_frac,
    _height_along_slab_normal,
    _require_side_policy,
    _wrap_cartesian,
    _wrap_fractional,
    dedup_normals_for_sites,
    deduplicate_points_hemisphere_aware,
    periodic_accessibility_tree,
)
from .site_plugins import (
    SiteGenerationContext,
    concat_candidate_batches,
    resolve_site_generators,
)
from .site_plugins import (
    bounding_box_cell as _bounding_box_cell,
)
from .site_types import Site, _rounded_normal_key, site_sort_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _EnumerationOptions:
    """Internal bundle of site-enumeration options shared across helpers."""

    material_type: str
    site_generator: str = "auto"
    probe_radius: float = DEFAULT_SITE_PROBE_RADIUS
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE
    include_voids: bool = True
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE
    equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    n_jobs: int = DEFAULT_N_JOBS
    side_policy: str = "positive"

    def __post_init__(self) -> None:
        object.__setattr__(self, "probe_radius", float(self.probe_radius))
        object.__setattr__(self, "contact_tolerance", float(self.contact_tolerance))
        object.__setattr__(self, "include_voids", bool(self.include_voids))
        object.__setattr__(self, "void_min_clearance", float(self.void_min_clearance))
        object.__setattr__(
            self,
            "void_max_distance",
            None if self.void_max_distance is None else float(self.void_max_distance),
        )
        object.__setattr__(self, "top_layer_tolerance", float(self.top_layer_tolerance))
        object.__setattr__(
            self, "equivalence_tolerance", float(self.equivalence_tolerance)
        )
        object.__setattr__(self, "n_jobs", int(self.n_jobs))


def enumeration_options_from_config(
    config: AdsorptionConfig,
    *,
    material_type: str,
) -> _EnumerationOptions:
    """Build :class:`_EnumerationOptions` from an :class:`AdsorptionConfig`."""
    return _EnumerationOptions(
        material_type=material_type,
        site_generator=config.site_generator,
        probe_radius=config.site_probe_radius,
        contact_tolerance=config.site_contact_tolerance,
        include_voids=config.site_include_voids,
        void_min_clearance=(
            DEFAULT_SITE_VOID_MIN_CLEARANCE
            if config.site_void_min_clearance is None
            else config.site_void_min_clearance
        ),
        void_max_distance=config.binding_distance_threshold,
        top_layer_tolerance=config.top_layer_tolerance,
        equivalence_tolerance=config.site_equivalence_tolerance,
        n_jobs=config.n_jobs,
        side_policy=config.side_policy,
    )


def get_unified_sites(
    atoms: Atoms,
    *,
    material_type: str,
    site_generator: str = "auto",
    probe_radius: float = DEFAULT_SITE_PROBE_RADIUS,
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE,
    include_voids: bool = True,
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE,
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
    equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    n_jobs: int = DEFAULT_N_JOBS,
    side_policy: str = "positive",
) -> list[Site]:
    """Return adsorption/placement sites for *atoms*.

    - **auto** (default): exact rolling-probe wall contacts on all materials,
      plus 3D periodic Voronoi free-volume pore centres on ``porous`` frameworks
      when *include_voids* is True.
    - **rolling_probe**: wall-near exact empty-sphere contacts only (all materials).
    - **voronoi**: 3D periodic free-volume pore centres only (``porous``).
    - **topology**: fast Delaunay / covalent-hull motifs (``slab`` / ``nanoparticle``).
    """
    opts = _EnumerationOptions(
        material_type=material_type,
        site_generator=site_generator,
        probe_radius=probe_radius,
        contact_tolerance=contact_tolerance,
        include_voids=include_voids,
        void_min_clearance=void_min_clearance,
        void_max_distance=void_max_distance,
        top_layer_tolerance=top_layer_tolerance,
        equivalence_tolerance=equivalence_tolerance,
        n_jobs=n_jobs,
        side_policy=side_policy,
    )
    sites, _ = _get_unified_sites_with_plugin_vertices(atoms, opts)
    return sites


def _get_unified_sites_with_plugin_vertices(
    atoms: Atoms,
    opts: _EnumerationOptions,
    *,
    sort_output: bool = True,
) -> tuple[list[Site], np.ndarray]:
    """Like :func:`get_unified_sites`, also returning raw plugin vertices."""
    if len(atoms) == 0:
        raise GeometryValidationError("atoms must contain at least one atom")
    material_type = opts.material_type
    validate_material_type(material_type)
    _require_side_policy(opts.side_policy)
    validated_side_policy = cast(SidePolicy, opts.side_policy)

    if not np.isfinite(opts.probe_radius) or opts.probe_radius <= 0.0:
        raise ValueError(
            f"probe_radius must be finite and > 0, got {opts.probe_radius!r}"
        )
    if not np.isfinite(opts.contact_tolerance) or opts.contact_tolerance < 0.0:
        raise ValueError(
            f"contact_tolerance must be finite and >= 0, got {opts.contact_tolerance!r}"
        )
    if not np.isfinite(opts.void_min_clearance) or opts.void_min_clearance <= 0.0:
        raise ValueError(
            "void_min_clearance must be finite and > 0, "
            f"got {opts.void_min_clearance!r}"
        )
    if opts.void_max_distance is not None and (
        not np.isfinite(opts.void_max_distance) or opts.void_max_distance <= 0.0
    ):
        raise ValueError(
            "void_max_distance must be finite and > 0 when set, "
            f"got {opts.void_max_distance!r}"
        )

    plugins = resolve_site_generators(
        opts.site_generator,
        material_type,
        include_voids=opts.include_voids,
    )

    positions = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc_for_sites = require_atoms_pbc_matches_material(
        atoms, material_type, context="site enumeration"
    )

    if not cell_has_volume(cell):
        if np.any(pbc_for_sites):
            raise GeometryValidationError(
                "site enumeration: cell is degenerate while PBC is enabled; "
                "provide a non-zero periodic cell during preparation."
            )
        cell = _bounding_box_cell(positions)
    elif np.any(pbc_for_sites):
        positions = _wrap_cartesian(positions, cell, pbc_for_sites)

    symbols = list(atoms.get_chemical_symbols())
    ctx = SiteGenerationContext(
        positions=positions,
        cell=cell,
        pbc=pbc_for_sites,
        symbols=symbols,
        material_type=material_type,
        probe_radius=opts.probe_radius,
        contact_tolerance=opts.contact_tolerance,
        void_min_clearance=opts.void_min_clearance,
        void_max_distance=opts.void_max_distance,
        top_layer_tolerance=opts.top_layer_tolerance,
        equivalence_tolerance=opts.equivalence_tolerance,
        n_jobs=opts.n_jobs,
        side_policy=validated_side_policy,
    )

    batches = [plugin.generate(ctx) for plugin in plugins]
    batch = concat_candidate_batches(batches)
    plugin_vertices = np.asarray(batch.vertices, dtype=float).reshape(-1, 3).copy()

    if len(batch.vertices) == 0:
        logger.warning(
            "%s",
            no_accessible_sites_message(
                len(atoms),
                probe_radius=opts.probe_radius,
                void_min_clearance=opts.void_min_clearance,
                material_type=material_type,
            ),
        )
        return [], plugin_vertices

    local_tree = batch.accessibility_tree
    if local_tree is None:
        local_tree = periodic_accessibility_tree(
            positions,
            cell,
            pbc_for_sites,
            max(opts.probe_radius, opts.void_min_clearance)
            + BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
        )

    sites = build_site_records(
        batch.vertices,
        positions,
        symbols,
        local_tree,
        material_type,
        cell=cell,
        pbc=pbc_for_sites,
        source_hints=batch.source_hints,
        atom_indices=batch.atom_indices,
        normals=batch.normals,
        clearances=batch.clearances,
        support_positions=batch.support_positions,
    )
    if sort_output and cell_has_volume(cell) and sites:
        all_xyz = np.asarray([s.xyz for s in sites], dtype=float).reshape(-1, 3)
        all_frac = _wrap_fractional(_cart_to_frac(all_xyz, cell), pbc_for_sites)

        def _site_frac_key(i: int) -> tuple:
            frac = all_frac[i]
            return (
                float(frac[0]),
                float(frac[1]),
                float(frac[2]),
                str(sites[i].site_type),
                *_rounded_normal_key(sites[i].normal),
            )

        order = sorted(range(len(sites)), key=_site_frac_key)
        sites = [sites[i] for i in order]

    return sites, plugin_vertices


def _get_clustered_sites(slab: Atoms, opts: _EnumerationOptions) -> list[Site]:
    """Run unified site detection and fingerprint-aware geometric clustering."""
    raw, _ = _get_unified_sites_with_plugin_vertices(slab, opts, sort_output=False)
    if not raw:
        return []
    return _cluster_equivalent_sites(
        raw,
        np.asarray(slab.get_cell(), dtype=float),
        tolerance=opts.equivalence_tolerance,
    )


def get_hollow_sites_for_adatoms(
    slab: Atoms,
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
    *,
    material_type: str,
    site_generator: str = "auto",
    probe_radius: float = DEFAULT_SITE_PROBE_RADIUS,
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE,
    include_voids: bool = True,
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE,
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    site_equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    side_policy: str = "positive",
    n_jobs: int = DEFAULT_N_JOBS,
) -> list[Site]:
    """Return hollow/pore sites for adatom placement from the clustered catalog."""
    opts = _EnumerationOptions(
        material_type=material_type,
        site_generator=site_generator,
        probe_radius=probe_radius,
        contact_tolerance=contact_tolerance,
        include_voids=include_voids,
        void_min_clearance=void_min_clearance,
        void_max_distance=void_max_distance,
        top_layer_tolerance=top_layer_tolerance,
        equivalence_tolerance=site_equivalence_tolerance,
        n_jobs=n_jobs,
        side_policy=side_policy,
    )
    clustered = _get_clustered_sites(slab, opts)
    return [s for s in clustered if s.site_type in ("hollow", "pore")]


def _fps_compatible(fp_a: tuple, fp_b: tuple) -> bool:
    """Match support chemistry and side; tolerate ±1 distance-bin boundary drift."""
    if fp_a == fp_b:
        return True
    if len(fp_a) != 3 or len(fp_b) != 3:
        return False
    if fp_a[0] != fp_b[0] or fp_a[2] != fp_b[2]:
        return False
    bins_a, bins_b = fp_a[1], fp_b[1]
    if not isinstance(bins_a, tuple) or not isinstance(bins_b, tuple):
        return False
    if len(bins_a) != len(bins_b):
        return False
    return all(
        abs(int(ba) - int(bb)) <= 1 for ba, bb in zip(bins_a, bins_b, strict=True)
    )


def _cluster_equivalent_sites(
    sites: list[Site],
    cell: np.ndarray,
    tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
) -> list[Site]:
    """Group equivalent sites; return unique representatives.

    Uses non-transitive hemisphere-aware greedy clustering across 0D, 2D, and
    3D materials, merging only when spatially close (PBC-aware MIC),
    ``env_fingerprint`` is compatible (±1 distance-bin boundary drift), and
    wall normals do not oppose.
    """
    if not sites:
        return []

    n = len(sites)
    mat_type = validate_material_type(str(sites[0].material_type))
    pbc = np.asarray(material_aware_pbc(mat_type), dtype=bool)
    n_periodic = int(np.count_nonzero(pbc))

    def _dedup_order_key(i: int) -> tuple:
        s = sites[i]
        if s.kind == "void":
            clr = (
                float(s.clearance)
                if s.clearance is not None and np.isfinite(s.clearance)
                else -float("inf")
            )
            return (0, -clr, site_sort_key(s))
        return (1, 0.0, site_sort_key(s))

    order = sorted(range(n), key=_dedup_order_key)
    sorted_sites = [sites[i] for i in order]
    fps = [tuple(s.env_fingerprint) for s in sorted_sites]
    coords = np.asarray([s.xyz for s in sorted_sites], dtype=float).reshape(n, 3)
    normals = dedup_normals_for_sites(sorted_sites)

    def _pair_fp_ok(a: int, b: int) -> bool:
        return _fps_compatible(fps[a], fps[b])

    eff_pbc = pbc if cell_has_volume(cell) else np.zeros(3, dtype=bool)
    keep_mask = deduplicate_points_hemisphere_aware(
        coords,
        float(tolerance),
        cell=cell,
        pbc=eff_pbc,
        normals=normals,
        pair_compatible=_pair_fp_ok,
    )

    result = [sorted_sites[i] for i in np.flatnonzero(keep_mask)]

    if n_periodic == 0 or not cell_has_volume(cell):
        return sorted(result, key=site_sort_key)

    if n_periodic == 3:

        def _void_priority(s: Site) -> tuple:
            xyz = np.asarray(s.xyz, dtype=float)
            nn = float(s.nn_distance) if s.nn_distance is not None else -1.0
            void_rank = 0 if s.kind == "void" else 1
            return (
                void_rank,
                -nn,
                float(xyz[0]),
                float(xyz[1]),
                float(xyz[2]),
                *_rounded_normal_key(s.normal),
            )

        return sorted(result, key=_void_priority)

    pinv_ab_T, _ = slab_plane_projectors(cell)
    rep_xyz = np.asarray([s.xyz for s in result], dtype=float).reshape(-1, 3)
    rep_heights = _height_along_slab_normal(rep_xyz, cell)
    rep_frac2 = _wrap_unit_interval(rep_xyz @ pinv_ab_T)

    def _slab_key(i: int) -> tuple:
        return (
            float(rep_frac2[i, 0]),
            float(rep_frac2[i, 1]),
            float(rep_heights[i]),
            str(result[i].site_type),
            *_rounded_normal_key(result[i].normal),
        )

    order_by_slab = sorted(range(len(result)), key=_slab_key)
    return [result[i] for i in order_by_slab]


def get_symmetry_aware_sites(
    slab: Atoms,
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
    symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE,
    *,
    material_type: str,
    site_generator: str = "auto",
    probe_radius: float = DEFAULT_SITE_PROBE_RADIUS,
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE,
    include_voids: bool = True,
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE,
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    raw_sites: list[Site] | None = None,
    side_policy: str = "positive",
    n_jobs: int = DEFAULT_N_JOBS,
) -> list[Site]:
    """Return symmetry-reduced adsorption sites using spglib."""
    validate_material_type(material_type)
    _require_side_policy(side_policy)

    if len(slab) == 0 or (raw_sites is not None and not raw_sites):
        return []

    if raw_sites is not None:
        site_list = raw_sites
    else:
        opts = _EnumerationOptions(
            material_type=material_type,
            site_generator=site_generator,
            probe_radius=probe_radius,
            contact_tolerance=contact_tolerance,
            include_voids=include_voids,
            void_min_clearance=void_min_clearance,
            void_max_distance=void_max_distance,
            top_layer_tolerance=top_layer_tolerance,
            equivalence_tolerance=equivalence_tolerance,
            n_jobs=n_jobs,
            side_policy=side_policy,
        )
        site_list = _get_clustered_sites(slab, opts)
    if not site_list:
        return []

    sym_mode = symmetry_mode_for_material(material_type)
    # Slabs auto-detect planarity from actual site heights inside SymmetryAnalyzer.
    planar_for_symmetry: bool | None = (
        None
        if material_type == "slab" and side_policy in ("positive", "negative")
        else False
    )

    symmetry_analyzer = SymmetryAnalyzer(
        slab,
        symmetry_tolerance=symmetry_tolerance,
        mode=sym_mode,
    )
    return symmetry_analyzer.analyze_site_symmetry(
        site_list,
        planar=planar_for_symmetry,
    )
