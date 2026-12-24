"""Occupancy helpers for packing-aware site selection under coverage.

Prunes catalog anchors closer than ``min_separation`` (in-plane MIC) to existing
adsorbates; optional footprint radius only ranks survivors, never rejects.
Existing atoms more than ``_BEHIND_SITE_DEPTH_ANGSTROM`` behind a site
(``mic·n`` for ``mic = site - existing``) are ignored so far-side ligands on
nanoparticles do not occupy opposite faces.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms

from .._geom_pbc import project_out_normal
from .._numeric_defaults import OCCUPANCY_FOOTPRINT_SCALE_DEFAULT
from . import geometry as geom
from ._constants import (
    _BEHIND_SITE_DEPTH_ANGSTROM,
    _FRONT_SITE_HEIGHT_ANGSTROM,
    _OCCUPANCY_SIGMA_SHELL_SCALE,
    _OCCUPANCY_TAPER_SPAN_FRACTION,
    _PHYSISORPTION_H_SURFACE_CUTOFF_ANGSTROM,
    _PHYSISORPTION_NEIGHBOR_COVALENT_SCALE,
    _PHYSISORPTION_SURFACE_CUTOFF_ANGSTROM,
    _VECTOR_NORM_EPS,
)
from .cutoffs import pair_thresholds, tabulated_radii, within_cutoff
from .site_types import Site


def lateral_contact_shell(connectivity_multiplier: float) -> tuple[float, float]:
    """Return ``(m, m * shell scale]`` for a non-bonded intermolecular contact."""
    multiplier = float(connectivity_multiplier)
    return multiplier, multiplier * float(_OCCUPANCY_SIGMA_SHELL_SCALE)


def existing_adsorbate_positions(
    slab_for_sites: Atoms,
    full_slab: Atoms | None,
) -> np.ndarray | None:
    """Positions of atoms in *full_slab* beyond ``len(slab_for_sites)``, else None.

    Contract: *slab_for_sites* is the bare substrate used for site detection;
    *full_slab* may append previously placed adsorbate atoms.  Returns ``None``
    when there is no adsorbate suffix.

    Parameters
    ----------
    slab_for_sites
        Bare substrate used for site detection.
    full_slab
        Full system that may include pre-adsorbed atoms.
    """
    if full_slab is None:
        return None
    n_sub = len(slab_for_sites)
    if len(full_slab) <= n_sub:
        return None
    return np.asarray(full_slab.get_positions()[n_sub:], dtype=float)


def existing_adsorbate_cloud(
    slab_for_sites: Atoms,
    full_slab: Atoms | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Existing adsorbate positions and covalent radii, or ``(None, None)``.

    Parameters
    ----------
    slab_for_sites
        Bare substrate used for site detection.
    full_slab
        Full system that may include pre-adsorbed atoms.
    """
    pos = existing_adsorbate_positions(slab_for_sites, full_slab)
    if pos is None or full_slab is None:
        return None, None
    n_sub = len(slab_for_sites)
    symbols = list(full_slab.get_chemical_symbols()[n_sub:])
    radii = tabulated_radii(symbols, kind="covalent")
    return pos, radii


def bound_adsorbate_cloud(
    positions: np.ndarray,
    radii: np.ndarray,
    slab: Atoms,
    *,
    cell: np.ndarray,
    pbc: Sequence[bool],
    connectivity_multiplier: float,
    material_type: str = "slab",
) -> tuple[np.ndarray, np.ndarray]:
    """Keep adsorbate atoms actually bound to *slab* inside the connectivity cutoff.

    A tail standing off a slab/nanoparticle does not occupy sites beside the
    bound head, so the footprint disk follows atoms inside the covalent
    connectivity cutoff. On 3D ``"porous"`` frameworks, pore-centered guests
    sit at van der Waals distances from pore walls and are kept intact so
    occupied pores are never treated as empty.
    """
    if len(positions) == 0 or len(slab) == 0 or material_type == "porous":
        return positions, radii
    slab_pos = np.asarray(slab.get_positions(), dtype=float)
    slab_radii = tabulated_radii(list(slab.get_chemical_symbols()), kind="covalent")
    pbc_list = list(pbc)
    dists = geom._mol_slab_pairwise_distances(positions, slab_pos, cell, pbc_list)
    r_sum = pair_thresholds(radii, slab_radii, 1.0)
    cov_bound = np.any(
        within_cutoff(dists, float(connectivity_multiplier) * r_sum),
        axis=1,
    )
    # Surface-contact window for unbound (physisorbed) adsorbate components:
    # keeps physisorbed guests (e.g. CH4/CO2/benzene at ~2.7–4.0 Å) while still
    # rejecting floating chains far above the surface (>= 5 Å).
    phys_cut = np.minimum(
        _PHYSISORPTION_SURFACE_CUTOFF_ANGSTROM,
        np.maximum(
            _PHYSISORPTION_H_SURFACE_CUTOFF_ANGSTROM,
            _PHYSISORPTION_NEIGHBOR_COVALENT_SCALE * r_sum,
        ),
    )
    phys_contact = np.any(dists <= phys_cut, axis=1)

    n_ads = len(positions)
    if bool(np.all(cov_bound)):
        return positions, radii
    if not bool(np.any(cov_bound | phys_contact)):
        return (
            np.zeros((0, positions.shape[-1]), dtype=float),
            np.zeros((0,), dtype=float),
        )
    if n_ads == 1 or not bool(np.any(cov_bound)):
        keep = cov_bound | phys_contact
    else:
        keep = np.zeros(n_ads, dtype=bool)
        ads_dists = geom._mol_slab_pairwise_distances(
            positions, positions, cell, pbc_list
        )
        ads_cut = pair_thresholds(radii, radii, float(connectivity_multiplier))
        np.fill_diagonal(ads_dists, np.inf)
        adj = ads_dists <= ads_cut
        visited = np.zeros(n_ads, dtype=bool)
        for start in range(n_ads):
            if visited[start]:
                continue
            comp: list[int] = []
            stack = [start]
            visited[start] = True
            while stack:
                node = stack.pop()
                comp.append(node)
                for nbr in np.flatnonzero(adj[node]):
                    ni = int(nbr)
                    if not visited[ni]:
                        visited[ni] = True
                        stack.append(ni)
            comp_idx = np.asarray(comp, dtype=int)
            if np.any(cov_bound[comp_idx]):
                keep[comp_idx] = cov_bound[comp_idx]
            else:
                keep[comp_idx] = phys_contact[comp_idx]
    if not np.any(keep):
        return (
            np.zeros((0, positions.shape[-1]), dtype=float),
            np.zeros((0,), dtype=float),
        )
    return positions[keep], radii[keep]


def bound_existing_adsorbate_cloud(
    slab_for_sites: Atoms,
    full_slab: Atoms | None,
    *,
    cell: np.ndarray,
    pbc: Sequence[bool],
    connectivity_multiplier: float,
    material_type: str = "slab",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract and filter the pre-adsorbed occupancy cloud in one call."""
    pos, radii = existing_adsorbate_cloud(slab_for_sites, full_slab)
    if pos is None or radii is None:
        return None, None
    return bound_adsorbate_cloud(
        pos,
        radii,
        slab_for_sites,
        cell=cell,
        pbc=pbc,
        connectivity_multiplier=connectivity_multiplier,
        material_type=material_type,
    )


def incoming_inplane_radius(
    conformer: Atoms,
    *,
    footprint_scale: float = OCCUPANCY_FOOTPRINT_SCALE_DEFAULT,
) -> float:
    """COM-centred in-plane envelope after dropping the standing/thickness axis.

    Flat molecules drop the plane normal (``eigenvecs[:, 2]``, largest inertia);
    linear and 3D/chain conformers drop their longest molecular axis
    (``eigenvecs[:, 0]``, smallest inertia) so upright/tilted chains keep their
    cross-sectional cylinder radius. Returns ``footprint_scale * max||p_perp||``.

    Parameters
    ----------
    conformer
        Molecule geometry.
    footprint_scale
        Scale applied to the raw envelope radius.
    """
    pos = np.asarray(conformer.get_positions(), dtype=float)
    if len(pos) <= 1:
        return 0.0
    centered = pos - np.mean(pos, axis=0)
    shape, _, eigenvecs = geom._classify_molecule_shape(centered)
    axis = eigenvecs[:, 2] if shape == "flat" else eigenvecs[:, 0]
    proj = project_out_normal(centered, axis)
    norms = np.linalg.norm(proj, axis=1)
    return float(footprint_scale) * float(np.max(norms))


def _normalize_existing_positions(existing: np.ndarray) -> np.ndarray:
    arr = np.asarray(existing, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"existing adsorbate positions must have shape (n, 3), got {arr.shape}"
        )
    return arr


def _site_is_void_mask(sites: Sequence[Site]) -> np.ndarray:
    return np.asarray(
        [s.kind == "void" or s.site_type == "pore" for s in sites],
        dtype=bool,
    )


def _lateral_distances(
    mic_vecs: np.ndarray,
    normals: np.ndarray,
    *,
    is_void: np.ndarray | None = None,
    euclid: np.ndarray | None = None,
) -> np.ndarray:
    """Return effective occupancy distances; atoms deep behind wall planes are ``inf``.

    *mic_vecs* has shape ``(n_sites, n_existing, 3)`` and is ``site - existing``.
    ``"void"`` sites use 3D Euclidean MIC distance. ``"wall"`` sites use
    unit-normalized *normals* with a bounded overhead height cone above
    :data:`_FRONT_SITE_HEIGHT_ANGSTROM` and ignore atoms more than
    :data:`_BEHIND_SITE_DEPTH_ANGSTROM` behind the support plane.
    """
    vecs = np.asarray(mic_vecs, dtype=float)
    n_sites = vecs.shape[0]
    n_exist = vecs.shape[1] if vecs.ndim >= 2 else 0
    if n_sites == 0 or n_exist == 0:
        return np.zeros((n_sites, n_exist), dtype=float)

    euclid_arr = np.linalg.norm(vecs, axis=2) if euclid is None else euclid
    n_hat = geom._normalize_rows(normals, eps=_VECTOR_NORM_EPS)
    valid_n = np.linalg.norm(n_hat, axis=1) > _VECTOR_NORM_EPS

    dots = np.einsum("sjd,sd->sj", vecs, n_hat)
    perp = vecs - dots[:, :, None] * n_hat[:, None, :]
    lateral = np.linalg.norm(perp, axis=2)
    front_h = float(_FRONT_SITE_HEIGHT_ANGSTROM)
    taper_span = max(_OCCUPANCY_TAPER_SPAN_FRACTION * front_h, _VECTOR_NORM_EPS)
    alpha = np.clip((-dots - front_h) / taper_span, 0.0, 1.0)
    wall_dist = (1.0 - alpha) * lateral + alpha * euclid_arr
    wall_dist[dots > float(_BEHIND_SITE_DEPTH_ANGSTROM)] = np.inf
    if not np.all(valid_n):
        wall_dist[~valid_n] = euclid_arr[~valid_n]
    if is_void is not None:
        void_mask = np.asarray(is_void, dtype=bool).reshape(n_sites)
        if np.any(void_mask):
            wall_dist[void_mask] = euclid_arr[void_mask]
    return wall_dist


def _sites_clearance_and_anchor_mask(
    sites: Sequence[Site],
    existing: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: list[bool],
    min_separation: float,
    need_mic_vecs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(anchor_mask, min_dists, lateral_or_empty)`` for sites×existing.

    Wall sites use bounded-cone in-plane MIC distances; void sites use 3D MIC.
    When *need_mic_vecs* is True, the third element is the precomputed
    ``(n_sites, n_existing)`` effective distance matrix for reuse in
    :func:`_footprint_clearances_from_mic`; otherwise an empty ``(n, 0)`` array.
    """
    n = len(sites)
    if n == 0:
        return (
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=float),
            np.zeros((0, 0), dtype=float),
        )

    existing_arr = _normalize_existing_positions(existing)
    if existing_arr.size == 0:
        return (
            np.ones(n, dtype=bool),
            np.full(n, np.inf, dtype=float),
            np.zeros((n, 0), dtype=float),
        )

    site_xyz = np.asarray([s.xyz for s in sites], dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    mic_vecs, euclid = geom._mol_slab_pairwise_mic(
        site_xyz, existing_arr, cell_arr, pbc
    )
    normals = np.asarray([s.normal for s in sites], dtype=float)
    lateral = _lateral_distances(
        mic_vecs, normals, is_void=_site_is_void_mask(sites), euclid=euclid
    )
    min_dists = np.min(lateral, axis=1)
    reusable = lateral if need_mic_vecs else np.zeros((n, 0), dtype=float)
    return min_dists >= float(min_separation), min_dists, reusable


def _footprint_clearances_from_mic(
    sites: Sequence[Site],
    mic_vecs: np.ndarray,
    existing_radii: np.ndarray,
    incoming_radius: float,
) -> np.ndarray:
    """``min_j (d_eff_ij - r_j) - incoming_radius`` from precomputed lateral distances."""
    arr = np.asarray(mic_vecs, dtype=float)
    if arr.ndim >= 2 and arr.shape[1] == 0:
        return np.full(len(sites), np.inf, dtype=float)
    r_exist = np.asarray(existing_radii, dtype=float).reshape(1, -1)
    return np.min(arr - r_exist, axis=1) - float(incoming_radius)


def available_site_indices(
    sites: Sequence[Site],
    existing_positions: np.ndarray | None,
    *,
    cell: np.ndarray,
    pbc: list[bool],
    min_separation: float,
) -> list[int]:
    """Original indices into *sites* that pass in-plane occupancy (or all if empty).

    Empty mask means zero capacity.
    """
    if existing_positions is None or np.asarray(existing_positions).size == 0:
        return list(range(len(sites)))

    anchor_mask, _min_dists, _mic_vecs = _sites_clearance_and_anchor_mask(
        sites,
        existing_positions,
        cell=cell,
        pbc=pbc,
        min_separation=min_separation,
    )
    return [i for i, keep in enumerate(anchor_mask) if keep]


def filter_sites_by_occupancy(
    sites: Sequence[Site],
    existing_positions: np.ndarray | None,
    *,
    cell: np.ndarray,
    pbc: list[bool],
    min_separation: float,
) -> list[Site]:
    """Keep sites that pass in-plane occupancy (order preserved)."""
    keep = available_site_indices(
        sites,
        existing_positions,
        cell=cell,
        pbc=pbc,
        min_separation=min_separation,
    )
    return [sites[i] for i in keep]
