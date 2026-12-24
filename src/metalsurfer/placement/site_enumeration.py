"""Unified site enumeration, clustering, and symmetry reduction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import cast

import numpy as np
from ase import Atoms

from .._geom_pbc import FRAC_WRAP_EPS, project_out_normal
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
from ._constants import _XYZ_HASH_DECIMALS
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
    _minimum_image_cartesian_delta,
    _normals_distinct,
    _pbc_merge_pair_set,
    _periodic_image_offsets,
    _require_side_policy,
    _slab_normal,
    _slab_plane_projectors,
    _wrap_cartesian,
    _wrap_fractional,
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
from .site_types import Site, site_sort_key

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


def enumeration_options_from_config(
    config: AdsorptionConfig,
    *,
    material_type: str,
    top_layer_tolerance: float | None = None,
) -> _EnumerationOptions:
    """Build :class:`_EnumerationOptions` from an :class:`AdsorptionConfig`."""
    return _EnumerationOptions(
        material_type=material_type,
        site_generator=config.site_generator,
        probe_radius=float(config.site_probe_radius),
        contact_tolerance=float(config.site_contact_tolerance),
        include_voids=bool(config.site_include_voids),
        void_min_clearance=(
            DEFAULT_SITE_VOID_MIN_CLEARANCE
            if config.site_void_min_clearance is None
            else float(config.site_void_min_clearance)
        ),
        void_max_distance=float(config.binding_distance_threshold),
        top_layer_tolerance=(
            float(top_layer_tolerance)
            if top_layer_tolerance is not None
            else float(config.top_layer_tolerance)
        ),
        equivalence_tolerance=float(config.site_equivalence_tolerance),
        n_jobs=int(config.n_jobs),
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
        probe_radius=float(probe_radius),
        contact_tolerance=float(contact_tolerance),
        include_voids=bool(include_voids),
        void_min_clearance=float(void_min_clearance),
        void_max_distance=void_max_distance,
        top_layer_tolerance=float(top_layer_tolerance),
        equivalence_tolerance=float(equivalence_tolerance),
        n_jobs=int(n_jobs),
        side_policy=side_policy,
    )
    sites, _ = _get_unified_sites_with_plugin_vertices(atoms, opts)
    return sites


def _get_unified_sites_with_plugin_vertices(
    atoms: Atoms,
    opts: _EnumerationOptions,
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
        include_voids=bool(opts.include_voids),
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
        probe_radius=float(opts.probe_radius),
        contact_tolerance=float(opts.contact_tolerance),
        include_voids=bool(opts.include_voids),
        void_min_clearance=float(opts.void_min_clearance),
        void_max_distance=opts.void_max_distance,
        top_layer_tolerance=float(opts.top_layer_tolerance),
        equivalence_tolerance=float(opts.equivalence_tolerance),
        n_jobs=int(opts.n_jobs),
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
                probe_radius=float(opts.probe_radius),
                void_min_clearance=float(opts.void_min_clearance),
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
            max(float(opts.probe_radius), float(opts.void_min_clearance))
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
    if cell_has_volume(cell) and sites:
        all_xyz = np.asarray([s.xyz for s in sites], dtype=float).reshape(-1, 3)
        all_frac = _wrap_fractional(_cart_to_frac(all_xyz, cell), pbc_for_sites)

        def _site_frac_key(i: int) -> tuple:
            frac = all_frac[i]
            norm = sites[i].normal
            return (
                float(frac[0]),
                float(frac[1]),
                float(frac[2]),
                str(sites[i].site_type),
                round(float(norm[0]), _XYZ_HASH_DECIMALS) + 0.0,
                round(float(norm[1]), _XYZ_HASH_DECIMALS) + 0.0,
                round(float(norm[2]), _XYZ_HASH_DECIMALS) + 0.0,
            )

        order = sorted(range(len(sites)), key=_site_frac_key)
        sites = [sites[i] for i in order]

    return sites, plugin_vertices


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
    raw = get_unified_sites(
        slab,
        material_type=material_type,
        site_generator=site_generator,
        probe_radius=probe_radius,
        contact_tolerance=contact_tolerance,
        include_voids=include_voids,
        void_min_clearance=void_min_clearance,
        void_max_distance=void_max_distance,
        top_layer_tolerance=top_layer_tolerance,
        equivalence_tolerance=site_equivalence_tolerance,
        side_policy=side_policy,
        n_jobs=n_jobs,
    )
    if not raw:
        return []
    cell = np.asarray(slab.get_cell(), dtype=float)
    clustered = _cluster_equivalent_sites(
        raw,
        cell,
        tolerance=site_equivalence_tolerance,
    )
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
    z_abs_tolerance: float | None = None,
) -> list[Site]:
    """Group equivalent sites; return unique representatives.

    Uses non-transitive hemisphere-aware greedy clustering across 0D, 2D, and
    3D materials, merging only when spatially close (PBC-aware MIC),
    ``env_fingerprint`` is compatible (±1 distance-bin boundary drift), and
    wall normals do not oppose. Passing an explicit *z_abs_tolerance* on a 2D
    slab switches to cylindrical ``(d_xy < tolerance, |dz| < z_abs_tolerance)``.
    """
    if not sites:
        return []

    n = len(sites)
    mat_type = validate_material_type(str(sites[0].material_type))
    pbc = np.asarray(material_aware_pbc(mat_type), dtype=bool)
    n_periodic = int(np.count_nonzero(pbc))

    order = sorted(range(n), key=lambda i: site_sort_key(sites[i]))
    sorted_sites = [sites[i] for i in order]
    fps = [tuple(s.env_fingerprint) for s in sorted_sites]
    coords = np.asarray([s.xyz for s in sorted_sites], dtype=float).reshape(n, 3)
    normals = np.asarray(
        [
            np.zeros(3, dtype=float)
            if s.kind == "void"
            else np.asarray(s.normal, dtype=float).reshape(3)
            for s in sorted_sites
        ],
        dtype=float,
    )

    def _pair_fp_ok(a: int, b: int) -> bool:
        return _fps_compatible(fps[a], fps[b])

    eff_pbc = pbc if cell_has_volume(cell) else np.zeros(3, dtype=bool)

    if n_periodic == 2 and cell_has_volume(cell) and z_abs_tolerance is not None:
        # Explicit cylindrical slab tolerance (non-transitive, normal-aware).
        z_tol = float(z_abs_tolerance)
        heights = _height_along_slab_normal(coords, cell)
        r_search = float(np.hypot(float(tolerance), z_tol))
        image_offsets = _periodic_image_offsets(cell, pbc, r_search)
        n_hat = _slab_normal(cell)
        raw_pairs = _pbc_merge_pair_set(coords, r_search, image_offsets=image_offsets)
        kept_pairs = [
            (a, b)
            for a, b in raw_pairs
            if _pair_fp_ok(a, b)
            and abs(float(heights[a]) - float(heights[b])) < z_tol
            and not _normals_distinct(normals[a], normals[b])
        ]
        neighbors: list[list[int]] = [[] for _ in range(n)]
        if kept_pairs:
            idx_a = np.fromiter(
                (a for a, _ in kept_pairs), dtype=int, count=len(kept_pairs)
            )
            idx_b = np.fromiter(
                (b for _, b in kept_pairs), dtype=int, count=len(kept_pairs)
            )
            deltas = _minimum_image_cartesian_delta(
                coords[idx_b] - coords[idx_a], cell, pbc
            )
            proj = project_out_normal(deltas, n_hat)
            dxy_sq = np.einsum("ij,ij->i", proj, proj)
            tol_sq = float(tolerance) * float(tolerance)
            for (a, b), d2 in zip(kept_pairs, dxy_sq, strict=True):
                if float(d2) < tol_sq:
                    neighbors[a].append(b)
                    neighbors[b].append(a)
        suppressed = np.zeros(n, dtype=bool)
        keep_mask = np.zeros(n, dtype=bool)
        for i in range(n):
            if suppressed[i]:
                continue
            keep_mask[i] = True
            for j in neighbors[i]:
                if j > i:
                    suppressed[j] = True
    else:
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
            norm = np.asarray(s.normal, dtype=float).reshape(3)
            nn = float(s.nn_distance) if s.nn_distance is not None else -1.0
            void_rank = 0 if s.kind == "void" else 1
            return (
                void_rank,
                -nn,
                float(xyz[0]),
                float(xyz[1]),
                float(xyz[2]),
                round(float(norm[0]), _XYZ_HASH_DECIMALS) + 0.0,
                round(float(norm[1]), _XYZ_HASH_DECIMALS) + 0.0,
                round(float(norm[2]), _XYZ_HASH_DECIMALS) + 0.0,
            )

        return sorted(result, key=_void_priority)

    pinv_ab_T, _ = _slab_plane_projectors(cell)
    rep_xyz = np.asarray([s.xyz for s in result], dtype=float).reshape(-1, 3)
    rep_heights = _height_along_slab_normal(rep_xyz, cell)

    def _slab_key(i: int) -> tuple:
        frac2 = rep_xyz[i] @ pinv_ab_T
        frac2 = frac2 - np.floor(frac2)
        frac2 = np.where((frac2 >= 1.0 - FRAC_WRAP_EPS) | (frac2 < 0.0), 0.0, frac2)
        norm = result[i].normal
        return (
            float(frac2[0]),
            float(frac2[1]),
            float(rep_heights[i]),
            str(result[i].site_type),
            round(float(norm[0]), _XYZ_HASH_DECIMALS) + 0.0,
            round(float(norm[1]), _XYZ_HASH_DECIMALS) + 0.0,
            round(float(norm[2]), _XYZ_HASH_DECIMALS) + 0.0,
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
        raw = get_unified_sites(
            slab,
            material_type=material_type,
            site_generator=site_generator,
            probe_radius=probe_radius,
            contact_tolerance=contact_tolerance,
            include_voids=include_voids,
            void_min_clearance=void_min_clearance,
            void_max_distance=void_max_distance,
            top_layer_tolerance=top_layer_tolerance,
            equivalence_tolerance=equivalence_tolerance,
            side_policy=side_policy,
            n_jobs=n_jobs,
        )
        site_list = (
            _cluster_equivalent_sites(
                raw,
                np.asarray(slab.get_cell(), dtype=float),
                tolerance=equivalence_tolerance,
            )
            if raw
            else []
        )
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
