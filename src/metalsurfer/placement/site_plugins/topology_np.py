"""Nanoparticle topology plugin: convex-hull skin + NN-graph sites."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import KDTree

from .._constants import _ATOP_INJECTION_HEIGHT_FACTOR
from ..site_coords import median_nn_or_fallback
from ..site_np import (
    _convex_hull_surface_mask,
    _generate_nanoparticle_topology_sites,
    _try_convex_hull,
)
from .base import SiteCandidateBatch, SiteGenerationContext
from .helpers import (
    PlanarWidenScratch,
    candidate_enrichment_frames,
    inject_atop_sites,
)


class TopologyNPGenerator:
    """Hull + nearest-neighbour topology for finite metal clusters."""

    name = "topology"
    widens_distance_window = True

    def generate(
        self,
        ctx: SiteGenerationContext,
        *,
        reuse: Any = None,
    ) -> SiteCandidateBatch:
        """Enumerate hull topology candidates for *ctx*."""
        positions = ctx.positions
        cell = ctx.cell
        pbc = ctx.pbc
        local_tree = KDTree(positions)
        hull = (
            reuse.np_hull
            if isinstance(reuse, PlanarWidenScratch) and reuse.np_hull is not None
            else _try_convex_hull(positions)
        )
        if hull is not None:
            surface_idx = np.nonzero(_convex_hull_surface_mask(positions, hull=hull))[0]
            ref_positions = (
                positions[surface_idx] if len(surface_idx) >= 2 else positions
            )
        else:
            ref_positions = positions
        metal_nn = median_nn_or_fallback(
            np.empty(0, dtype=float),
            reference_positions=ref_positions,
            cell=cell,
            pbc=pbc,
        )
        topology_median_nn = float(metal_nn)
        site_height = _ATOP_INJECTION_HEIGHT_FACTOR * metal_nn
        topo = _generate_nanoparticle_topology_sites(
            positions,
            local_tree,
            site_height,
            float(ctx.probe_radius),
            float(ctx.max_site_distance),
            metal_nn=metal_nn,
            cell=cell,
            pbc=pbc,
            symbols=list(ctx.symbols),
            hull=hull,
            local_tree=local_tree,
        )
        topo_vertices = topo.vertices
        topo_dists = topo.nn_dists
        topo_sources = topo.sources
        topo_atoms = topo.atom_indices
        has_topology_atop = "topology_atop" in topo_sources
        atom_indices = list(topo_atoms)
        normals: np.ndarray | None
        clearances: np.ndarray | None
        if topo.normals is not None and len(topo.normals) == len(topo_vertices):
            normals = topo.normals.copy()
            clearances = topo_dists.copy()
        else:
            normals, clearances = candidate_enrichment_frames(
                topo_vertices,
                topo_dists,
                atom_indices,
                positions=positions,
                cell=cell,
                pbc=pbc,
                material_type="nanoparticle",
                accessibility_tree=local_tree,
            )
        (
            topo_vertices,
            topo_dists,
            topo_sources,
            atom_indices,
            normals,
            clearances,
        ) = inject_atop_sites(
            topo_vertices,
            topo_dists,
            list(topo_sources),
            positions=positions,
            cell=cell,
            pbc=pbc,
            material_type="nanoparticle",
            local_tree=local_tree,
            accessibility_tree=local_tree,
            median_nn=topology_median_nn,
            slab_top_atom_indices=None,
            has_topology_atop=has_topology_atop,
            probe_radius=float(ctx.probe_radius),
            max_site_distance=float(ctx.max_site_distance),
            atom_indices=atom_indices,
            normals=normals,
            clearances=clearances,
            hull=topo.hull,
        )
        return SiteCandidateBatch(
            vertices=topo_vertices,
            nn_dists=topo_dists,
            source_hints=list(topo_sources),
            atom_indices=atom_indices,
            accessibility_tree=local_tree,
            reuse=PlanarWidenScratch(np_hull=topo.hull),
            normals=normals,
            clearances=clearances,
        )
