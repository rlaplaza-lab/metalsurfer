"""Site generator plugins, contract, and name resolution.

Registered plugins:
- ``rolling_probe``: exact empty-sphere wall contacts (all materials).
- ``voronoi``: 3D periodic Voronoi free-volume voids (``porous`` only).
- ``topology``: fast Delaunay/covalent-hull motifs (``slab`` / ``nanoparticle``).

``auto`` (default) runs ``rolling_probe`` on all materials, and composes
``rolling_probe`` + ``voronoi`` on ``porous`` frameworks when
``include_voids=True``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial import KDTree

from .._numeric_defaults import (
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    DEFAULT_N_JOBS,
    DEFAULT_SITE_CONTACT_TOLERANCE,
    DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    DEFAULT_SITE_PROBE_RADIUS,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
    DEFAULT_TOP_LAYER_TOLERANCE,
)
from ..config import validate_site_generator_for_material
from ..site_plugin_ids import PLUGIN_ALLOWED_MATERIALS, SITE_GENERATORS
from ._constants import (
    _BOUNDING_BOX_CELL_PAD_ANGSTROM,
    _SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _SURFACE_NORMAL_FALLBACK_NORM_EPS,
    _VORONOI_DEDUP_TOLERANCE,
)
from ._material import validate_material_type
from .geometry import framework_radii_from_symbols
from .site_coords import (
    SidePolicy,
    _slab_vacuum_face_sign,
    exposed_lower_band_indices,
    framework_median_nn,
    periodic_accessibility_tree,
    top_layer_mask_by_normal,
)
from .site_rolling_probe import generate_rolling_probe_sites
from .site_topology import (
    _convex_hull_surface_mask,
    _generate_nanoparticle_topology_sites,
    _generate_slab_topology_sites,
    _try_convex_hull,
)
from .site_types import SiteCandidateBatch, empty_candidate_batch
from .site_voronoi import generate_voronoi_void_sites

__all__ = [
    "PLUGIN_ALLOWED_MATERIALS",
    "SITE_GENERATORS",
    "RollingProbeGenerator",
    "SiteCandidateBatch",
    "SiteGenerationContext",
    "SiteGenerator",
    "TopologyGenerator",
    "VoronoiGenerator",
    "bounding_box_cell",
    "concat_candidate_batches",
    "empty_candidate_batch",
    "resolve_site_generator",
    "resolve_site_generators",
    "resolved_site_generator_name",
    "resolved_site_generator_names",
]


@dataclass
class SiteGenerationContext:
    """Shared geometry and site-knob inputs prepared by the enumerator."""

    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    symbols: list[str]
    material_type: str
    probe_radius: float = DEFAULT_SITE_PROBE_RADIUS
    contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE
    include_voids: bool = True
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE
    equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    n_jobs: int = DEFAULT_N_JOBS
    side_policy: SidePolicy = "positive"


def bounding_box_cell(
    positions: np.ndarray,
    pad: float = _BOUNDING_BOX_CELL_PAD_ANGSTROM,
) -> np.ndarray:
    """Orthorhombic cell spanning atomic positions plus padding."""
    lo = positions.min(axis=0)
    hi = positions.max(axis=0)
    return np.diag(np.maximum(hi - lo + pad, pad))


def concat_candidate_batches(
    batches: Sequence[SiteCandidateBatch],
) -> SiteCandidateBatch:
    """Concatenate plugin batches preserving the richest accessibility tree."""
    non_empty = [b for b in batches if len(b.vertices) > 0]
    best_tree = None
    best_margin: float | None = None
    for b in batches:
        if b.accessibility_tree is not None:
            m = float(b.accessibility_tree_margin or 0.0)
            if best_tree is None or best_margin is None or m > best_margin:
                best_tree = b.accessibility_tree
                best_margin = m
    if not non_empty:
        return empty_candidate_batch(
            accessibility_tree=best_tree,
            accessibility_tree_margin=best_margin,
        )
    if len(non_empty) == 1:
        only = non_empty[0]
        return SiteCandidateBatch(
            vertices=only.vertices,
            source_hints=list(only.source_hints),
            atom_indices=list(only.atom_indices),
            normals=only.normals,
            clearances=only.clearances,
            accessibility_tree=best_tree or only.accessibility_tree,
            accessibility_tree_margin=(
                best_margin
                if best_margin is not None
                else only.accessibility_tree_margin
            ),
            support_positions=(
                list(only.support_positions)
                if only.support_positions is not None
                else None
            ),
        )
    has_any_supp = any(b.support_positions is not None for b in non_empty)
    merged_supp: list[np.ndarray] | None = None
    if has_any_supp:
        merged_supp = []
        for b in non_empty:
            if b.support_positions is not None:
                merged_supp.extend(b.support_positions)
            else:
                merged_supp.extend(np.empty((0, 3), dtype=float) for _ in b.vertices)
    return SiteCandidateBatch(
        vertices=np.vstack([b.vertices for b in non_empty]),
        source_hints=[h for b in non_empty for h in b.source_hints],
        atom_indices=[a for b in non_empty for a in b.atom_indices],
        normals=np.vstack([b.normals for b in non_empty]),
        clearances=np.concatenate([b.clearances for b in non_empty]),
        accessibility_tree=best_tree,
        accessibility_tree_margin=best_margin,
        support_positions=merged_supp,
    )


class SiteGenerator(Protocol):
    """Plugin that enumerates pre-anchored adsorption-site candidates."""

    name: str

    def generate(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        """Produce a candidate batch for *ctx*."""
        ...


class RollingProbeGenerator:
    """Exact Connolly / empty-sphere wall contacts (all materials)."""

    name = "rolling_probe"

    def generate(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        """Enumerate rolling-probe wall-contact candidates for *ctx*."""
        return generate_rolling_probe_sites(
            ctx.positions,
            ctx.cell,
            ctx.pbc,
            probe_radius=float(ctx.probe_radius),
            contact_tolerance=float(ctx.contact_tolerance),
            equivalence_tolerance=float(ctx.equivalence_tolerance),
            n_jobs=int(ctx.n_jobs),
            symbols=list(ctx.symbols),
            side_policy=ctx.side_policy,
        )


class VoronoiGenerator:
    """3D periodic Voronoi free-volume pore centres (``porous`` only)."""

    name = "voronoi"

    def generate(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        """Enumerate free-volume pore centres for *ctx*."""
        verts, _nn_dists, clears, tree, margin = generate_voronoi_void_sites(
            ctx.positions,
            ctx.cell,
            ctx.pbc,
            symbols=ctx.symbols,
            void_min_clearance=float(ctx.void_min_clearance),
            void_max_distance=ctx.void_max_distance,
        )
        if len(verts) == 0:
            return empty_candidate_batch(
                accessibility_tree=tree,
                accessibility_tree_margin=margin if tree is not None else None,
            )
        normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(verts), 1))
        if tree is not None and len(tree.data) > 0:
            # Deterministic cage-shell normal: include all framework atoms in the
            # first coordination shell (within min_d + 0.05 Å) so symmetric 6-/8-
            # coordinated cages don't tie-break arbitrarily on k=4.
            k_shell = min(12, len(tree.data))
            d_raw, idx_raw = tree.query(
                np.asarray(verts, dtype=np.float64).reshape(-1, 3), k=k_shell
            )
            d_mat = np.asarray(d_raw, dtype=float).reshape(len(verts), -1)
            idx_mat = np.asarray(idx_raw, dtype=int).reshape(len(verts), -1)
            tree_data = np.asarray(tree.data, dtype=float)
            for row in range(len(verts)):
                shell = (
                    d_mat[row] <= float(d_mat[row, 0]) + _SITE_NEIGHBOR_ABS_TOL_ANGSTROM
                )
                centroid = np.mean(tree_data[idx_mat[row, shell]], axis=0)
                raw_n = verts[row] - centroid
                nrm = float(np.linalg.norm(raw_n))
                if nrm > _SURFACE_NORMAL_FALLBACK_NORM_EPS:
                    normals[row] = raw_n / nrm
        return SiteCandidateBatch(
            vertices=verts,
            source_hints=["voronoi_void"] * len(verts),
            atom_indices=[() for _ in range(len(verts))],
            normals=normals,
            clearances=clears,
            accessibility_tree=tree,
            accessibility_tree_margin=margin if tree is not None else None,
        )


class TopologyGenerator:
    """Fast lattice/hull motif plugin for slabs and nanoparticles."""

    name = "topology"

    def generate(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        """Enumerate topology candidates for *ctx*."""
        if ctx.material_type == "nanoparticle":
            return self._generate_np(ctx)
        return self._generate_slab(ctx)

    def _generate_slab(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        positions = ctx.positions
        cell = ctx.cell
        pbc = ctx.pbc
        symbols = ctx.symbols
        radii = framework_radii_from_symbols(symbols)
        max_r = (
            float(np.max(radii)) if len(radii) else _SURFACE_COVALENT_RADIUS_FALLBACK
        )
        tree_margin = 2.0 * max_r + 2.0 * float(ctx.probe_radius) + 1.0
        accessibility_tree = periodic_accessibility_tree(
            positions, cell, pbc, tree_margin
        )
        effective_margin = tree_margin + _VORONOI_DEDUP_TOLERANCE

        vac_sign = float(_slab_vacuum_face_sign(positions, cell))
        if ctx.side_policy == "positive":
            face_signs: tuple[float, ...] = (vac_sign,)
        elif ctx.side_policy == "negative":
            face_signs = (-vac_sign,)
        else:
            face_signs = (vac_sign, -vac_sign)

        face_batches: list[SiteCandidateBatch] = []
        for sign in face_signs:
            top_mask = top_layer_mask_by_normal(
                positions,
                cell,
                float(ctx.top_layer_tolerance),
                face_sign_override=sign,
            )
            top_idx = np.nonzero(top_mask)[0]
            if len(top_idx) == 0:
                continue
            metal_nn = framework_median_nn(positions[top_idx], cell, pbc)
            extra_idx = exposed_lower_band_indices(
                positions,
                top_idx,
                cell,
                pbc,
                float(metal_nn),
                face_sign_override=sign,
            )
            mesh_idx = (
                np.concatenate([top_idx, extra_idx]) if len(extra_idx) > 0 else top_idx
            )
            topo = _generate_slab_topology_sites(
                positions,
                cell,
                pbc,
                mesh_idx,
                accessibility_tree,
                symbols=symbols,
                probe_radius=float(ctx.probe_radius),
                face_sign=sign,
                framework_radii=radii,
            )
            if len(topo.vertices) == 0:
                continue
            face_batches.append(
                SiteCandidateBatch(
                    vertices=topo.vertices,
                    source_hints=list(topo.sources),
                    atom_indices=list(topo.atom_indices),
                    normals=topo.normals,
                    clearances=topo.clearances,
                    accessibility_tree=accessibility_tree,
                    accessibility_tree_margin=effective_margin,
                )
            )

        if not face_batches:
            return empty_candidate_batch(
                accessibility_tree=accessibility_tree,
                accessibility_tree_margin=effective_margin,
            )
        return concat_candidate_batches(face_batches)

    def _generate_np(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        positions = ctx.positions
        cell = ctx.cell
        pbc = ctx.pbc
        local_tree = KDTree(positions)
        radii = framework_radii_from_symbols(ctx.symbols)
        max_r = (
            float(np.max(radii)) if len(radii) else _SURFACE_COVALENT_RADIUS_FALLBACK
        )
        margin = 2.0 * max_r + 2.0 * float(ctx.probe_radius) + _VORONOI_DEDUP_TOLERANCE

        hull = _try_convex_hull(positions)
        surface_idx: np.ndarray | None = None
        if hull is not None:
            surface_idx = np.nonzero(_convex_hull_surface_mask(positions, hull=hull))[0]
            ref_positions = (
                positions[surface_idx] if len(surface_idx) >= 2 else positions
            )
        else:
            ref_positions = positions
        metal_nn = framework_median_nn(ref_positions, cell, pbc)

        topo = _generate_nanoparticle_topology_sites(
            positions,
            local_tree,
            float(ctx.probe_radius),
            metal_nn=metal_nn,
            cell=cell,
            pbc=pbc,
            symbols=list(ctx.symbols),
            hull=hull,
            hull_surface_indices=surface_idx,
            framework_radii=radii,
        )
        if len(topo.vertices) == 0 or topo.normals is None:
            return empty_candidate_batch(
                accessibility_tree=local_tree,
                accessibility_tree_margin=margin,
            )
        return SiteCandidateBatch(
            vertices=topo.vertices,
            source_hints=list(topo.sources),
            atom_indices=list(topo.atom_indices),
            normals=topo.normals.copy(),
            clearances=topo.clearances.copy(),
            accessibility_tree=local_tree,
            accessibility_tree_margin=margin,
        )


_SITE_GENERATOR_FACTORY: dict[str, type] = {
    "rolling_probe": RollingProbeGenerator,
    "voronoi": VoronoiGenerator,
    "topology": TopologyGenerator,
}


def resolved_site_generator_names(
    name: str,
    material_type: str,
    *,
    include_voids: bool = True,
) -> tuple[str, ...]:
    """Resolve ``auto`` / explicit plugin name to an ordered tuple of plugin ids."""
    validate_material_type(material_type)
    if name == "auto":
        if material_type == "porous" and include_voids:
            return ("rolling_probe", "voronoi")
        return ("rolling_probe",)
    if name not in SITE_GENERATORS:
        raise ValueError(
            f"Unknown site_generator {name!r}; "
            f"expected one of {('auto',) + SITE_GENERATORS}"
        )
    validate_site_generator_for_material(name, material_type)
    return (name,)


def resolved_site_generator_name(
    name: str,
    material_type: str,
    *,
    include_voids: bool = True,
) -> str:
    """Resolve ``auto`` / explicit name to a display/source string."""
    names = resolved_site_generator_names(
        name, material_type, include_voids=include_voids
    )
    return "+".join(names)


def resolve_site_generators(
    name: str,
    material_type: str,
    *,
    include_voids: bool = True,
) -> tuple[SiteGenerator, ...]:
    """Return the ordered tuple of plugin instances for *name* and *material_type*."""
    resolved = resolved_site_generator_names(
        name, material_type, include_voids=include_voids
    )
    return tuple(_SITE_GENERATOR_FACTORY[plugin_id]() for plugin_id in resolved)


def resolve_site_generator(name: str, material_type: str) -> SiteGenerator:
    """Return the single plugin for an explicit plugin *name* (or primary for ``auto``)."""
    return resolve_site_generators(name, material_type, include_voids=False)[0]
