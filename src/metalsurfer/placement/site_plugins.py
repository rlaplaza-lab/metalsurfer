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
from ._material import validate_material_type
from .geometry import framework_radii_from_symbols
from .site_coords import SidePolicy
from .site_rolling_probe import generate_rolling_probe_sites
from .site_topology import generate_topology_sites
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
    "concat_candidate_batches",
    "empty_candidate_batch",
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
    void_min_clearance: float = DEFAULT_SITE_VOID_MIN_CLEARANCE
    void_max_distance: float | None = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE
    equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    n_jobs: int = DEFAULT_N_JOBS
    side_policy: SidePolicy = "positive"
    framework_radii: np.ndarray | None = None

    def resolved_framework_radii(self) -> np.ndarray:
        """Return cached per-atom framework radii, computing them once on demand."""
        if self.framework_radii is None:
            self.framework_radii = framework_radii_from_symbols(self.symbols)
        return self.framework_radii


def concat_candidate_batches(
    batches: Sequence[SiteCandidateBatch],
) -> SiteCandidateBatch:
    """Concatenate plugin batches preserving the richest accessibility tree."""
    if len(batches) == 1:
        return batches[0]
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
        if (
            only.accessibility_tree is best_tree
            and only.accessibility_tree_margin == best_margin
        ):
            return only
        return SiteCandidateBatch(
            vertices=only.vertices,
            source_hints=list(only.source_hints),
            atom_indices=list(only.atom_indices),
            normals=only.normals,
            clearances=only.clearances,
            accessibility_tree=best_tree,
            accessibility_tree_margin=best_margin,
            support_positions=(
                list(only.support_positions)
                if only.support_positions is not None
                else None
            ),
            nn_distances=only.nn_distances,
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
    has_any_nn = any(b.nn_distances is not None for b in non_empty)
    merged_nn: np.ndarray | None = None
    if has_any_nn:
        merged_nn = np.concatenate(
            [
                b.nn_distances
                if b.nn_distances is not None
                else np.full(len(b.vertices), np.nan, dtype=float)
                for b in non_empty
            ]
        )
    return SiteCandidateBatch(
        vertices=np.vstack([b.vertices for b in non_empty]),
        source_hints=[h for b in non_empty for h in b.source_hints],
        atom_indices=[a for b in non_empty for a in b.atom_indices],
        normals=np.vstack([b.normals for b in non_empty]),
        clearances=np.concatenate([b.clearances for b in non_empty]),
        accessibility_tree=best_tree,
        accessibility_tree_margin=best_margin,
        support_positions=merged_supp,
        nn_distances=merged_nn,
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
            framework_radii=ctx.resolved_framework_radii(),
            symbols=list(ctx.symbols),
            side_policy=ctx.side_policy,
        )


class VoronoiGenerator:
    """3D periodic Voronoi free-volume pore centres (``porous`` only)."""

    name = "voronoi"

    def generate(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        """Enumerate free-volume pore centres for *ctx*."""
        verts, nn_dists, clears, normals, tree, margin = generate_voronoi_void_sites(
            ctx.positions,
            ctx.cell,
            ctx.pbc,
            symbols=ctx.symbols,
            framework_radii=ctx.resolved_framework_radii(),
            void_min_clearance=float(ctx.void_min_clearance),
            void_max_distance=ctx.void_max_distance,
        )
        if len(verts) == 0:
            return empty_candidate_batch(
                accessibility_tree=tree,
                accessibility_tree_margin=margin if tree is not None else None,
            )
        return SiteCandidateBatch(
            vertices=verts,
            source_hints=["voronoi_void"] * len(verts),
            atom_indices=[() for _ in range(len(verts))],
            normals=normals,
            clearances=clears,
            accessibility_tree=tree,
            accessibility_tree_margin=margin if tree is not None else None,
            nn_distances=nn_dists,
        )


class TopologyGenerator:
    """Fast lattice/hull motif plugin for slabs and nanoparticles."""

    name = "topology"

    def generate(self, ctx: SiteGenerationContext) -> SiteCandidateBatch:
        """Enumerate topology candidates for *ctx*."""
        return generate_topology_sites(
            ctx.positions,
            ctx.cell,
            ctx.pbc,
            symbols=list(ctx.symbols),
            material_type=ctx.material_type,
            probe_radius=float(ctx.probe_radius),
            top_layer_tolerance=float(ctx.top_layer_tolerance),
            side_policy=ctx.side_policy,
            framework_radii=ctx.resolved_framework_radii(),
        )


_SITE_GENERATOR_FACTORY: dict[str, type] = {
    cls.name: cls
    for cls in (RollingProbeGenerator, VoronoiGenerator, TopologyGenerator)
}
if frozenset(_SITE_GENERATOR_FACTORY) != frozenset(SITE_GENERATORS):
    raise RuntimeError(
        "Site generator plugin registry out of sync with site_plugin_ids.SITE_GENERATORS"
    )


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
            f"expected one of {('auto', *SITE_GENERATORS)}"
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
