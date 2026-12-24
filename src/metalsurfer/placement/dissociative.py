"""Dissociative diatomic placement and hollow site pair enumeration."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from scipy.spatial import KDTree

from .._geom_pbc import minimum_image_cartesian_delta
from .._numeric_defaults import DEFAULT_SITE_VOID_MIN_CLEARANCE
from ..config import AdsorptionConfig
from ..models import PlacementDescriptor, PlacementPose, PlacementSpec
from . import geometry as geom
from ._cache_key import (
    BoundedFifoCache,
    pack_atoms_geometry_bytes,
    pack_site_config_bytes,
)
from ._constants import (
    _CONTACT_CLEARANCE_PAD_ANGSTROM,
    _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM,
    _DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM,
    _DISSOCIATIVE_MAX_ADJACENT_SEP_NN_SCALE,
    _DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM,
    _DISSOCIATIVE_MIN_FRAGMENT_SEP_NN_SCALE,
    _DISSOCIATIVE_MIN_FRAGMENT_SEP_RADIUS_SCALE,
    _DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM,
    _DISSOCIATIVE_PAIR_DIST_MIN_ANGSTROM,
    _DISSOCIATIVE_PAIR_DIST_TIE_TOL_ANGSTROM,
    _DISSOCIATIVE_PAIR_WINDOW_SCALE,
    _SITE_NEIGHBOR_REL_TOL,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _VECTOR_NORM_EPS,
    _WALL_VDW_Z_FRACTION,
    _XYZ_HASH_DECIMALS,
)
from ._material import material_aware_pbc
from .cutoffs import tabulated_radii
from .occupancy import (
    bound_existing_adsorbate_cloud,
    filter_sites_by_occupancy,
)
from .pose.checks import _validate_posed_adsorbate
from .pose.finalize import _descriptor_from_placement, _optional_slab_xy_frac
from .pose.height import (
    _com_height_from_z_fraction,
    _com_hi_for_vdw_landing,
    _feasible_height_interval,
    _height_above_supports,
    _resolve_surface_ref,
)
from .site_context import SiteContext
from .site_coords import (
    _mean_covalent_radius,
    _pbc_pair_min_distances,
    _periodic_image_offsets,
    _slab_normal,
    mic_nn_distances,
    top_layer_mask_by_normal,
)
from .site_enumeration import (
    _cluster_equivalent_sites,
    get_hollow_sites_for_adatoms,
    get_unified_sites,
)
from .site_types import Site


@dataclass(frozen=True)
class _DissociativeSitePair:
    xyz1: np.ndarray
    normal1: np.ndarray
    xyz2: np.ndarray
    normal2: np.ndarray
    indices1: tuple[int, ...] = ()
    indices2: tuple[int, ...] = ()


_DISSOCIATIVE_PAIR_CACHE_MAX_ENTRIES = 16
_DISSOCIATIVE_PAIR_CACHE: BoundedFifoCache[list[_DissociativeSitePair]] = (
    BoundedFifoCache(_DISSOCIATIVE_PAIR_CACHE_MAX_ENTRIES)
)


def _is_dissociable_diatomic(adsorbate: Atoms) -> bool:
    """Check whether the molecule is a homonuclear diatomic (e.g. H2, O2, N2)."""
    syms = adsorbate.get_chemical_symbols()
    return len(syms) == 2 and syms[0] == syms[1]


def _site_outward_normal(
    site_xyz: np.ndarray,
    site: Site,
    *,
    material_type: str,
    reference_positions: np.ndarray,
    slab_normal: np.ndarray,
) -> np.ndarray:
    """Return unit outward normal for dissociative fragment placement."""
    unit = geom.unit_normal(site.normal, fallback=None)
    if np.linalg.norm(unit) > _VECTOR_NORM_EPS:
        return unit
    if material_type == "nanoparticle" and len(reference_positions) > 0:
        com = np.mean(reference_positions, axis=0)
        outward = geom.unit_normal(
            np.asarray(site_xyz, dtype=float) - com, fallback=None
        )
        if np.linalg.norm(outward) > _VECTOR_NORM_EPS:
            return outward
    if material_type == "porous" and len(reference_positions) > 0 and site.slab_indices:
        valid_idx = [
            int(i) for i in site.slab_indices if 0 <= int(i) < len(reference_positions)
        ]
        if valid_idx:
            support_com = np.mean(reference_positions[valid_idx], axis=0)
            outward = geom.unit_normal(
                np.asarray(site_xyz, dtype=float) - support_com, fallback=None
            )
            if np.linalg.norm(outward) > _VECTOR_NORM_EPS:
                return outward
    return np.asarray(slab_normal, dtype=float)


def _xyz_array_hash(positions: np.ndarray | None) -> str:
    """Stable short hash of an ``(n, 3)`` position array (rounded Å decimals)."""
    if positions is None:
        return "none"
    arr = np.asarray(positions, dtype=float)
    if arr.size == 0:
        return "none"
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    rounded = np.ascontiguousarray(np.round(arr, _XYZ_HASH_DECIMALS) + 0.0, dtype="<f8")
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:32]


def _sites_signature_hash(sites: Sequence[Site]) -> str:
    """Hash site xyz, normals, types, and support indices for pair-cache keying."""
    hasher = hashlib.sha256()
    for site in sites:
        for vec in (site.xyz, site.normal):
            arr = (
                np.round(np.asarray(vec, dtype=float).reshape(3), _XYZ_HASH_DECIMALS)
                + 0.0
            )
            hasher.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
        hasher.update(str(site.site_type).encode("utf-8") + b"\x00")
        hasher.update(np.asarray(site.slab_indices, dtype="<i4").tobytes() + b"\x01")
    return hasher.hexdigest()[:32]


def _dissociative_pair_cache_key(
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    cell: np.ndarray | None = None,
) -> str:
    geometry_bytes = pack_atoms_geometry_bytes(slab_for_sites, include_pbc=False)
    cell_bytes = (
        np.ascontiguousarray(np.asarray(cell, dtype=float) + 0.0, dtype="<f8").tobytes()
        if cell is not None
        else b""
    )
    cfg_bytes = pack_site_config_bytes(
        config,
        material_type,
        append_min_adsorbate_separation=True,
    )
    return hashlib.sha256(geometry_bytes + cell_bytes + cfg_bytes).hexdigest()


def _filter_hollow_pore_sites(
    sites: Sequence[Site],
    *,
    n_substrate: int | None = None,
) -> list[Site]:
    """Keep substrate wall hollow/bridge sites for dissociative pairing.

    Void sites and ligand sites (support index outside ``[0, n_substrate)``)
    are never dissociation anchors.
    """
    return [
        s
        for s in sites
        if s.kind == "wall"
        and s.site_type in ("hollow", "bridge")
        and (
            n_substrate is None
            or all(0 <= int(idx) < int(n_substrate) for idx in s.slab_indices)
        )
    ]


def _resolve_dissociative_site_entries(
    sites_slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    raw_sites: list[Site] | None = None,
    site_context: SiteContext | None = None,
    cell_arr: np.ndarray,
) -> list[Site]:
    """Resolve wall hollow/bridge sites from the clustered (non-symmetry) catalog.

    Prefers ``site_context.clustered_sites`` so pairs see the full translational
    lattice. Explicit *raw_sites* (or ``raw_unclustered`` when
    ``clustered_sites`` is missing) are clustered with
    ``site_equivalence_tolerance`` before the wall hollow/bridge filter.
    """
    n_sub = len(sites_slab)
    if raw_sites is not None:
        site_entries = _cluster_equivalent_sites(
            list(raw_sites),
            cell_arr,
            tolerance=config.site_equivalence_tolerance,
        )
    elif site_context is not None:
        # Stay within the provided catalog; do not re-enumerate/widen.
        if site_context.clustered_sites is not None:
            site_entries = list(site_context.clustered_sites)
        elif site_context.raw_unclustered is not None:
            site_entries = _cluster_equivalent_sites(
                list(site_context.raw_unclustered),
                cell_arr,
                tolerance=config.site_equivalence_tolerance,
            )
        else:
            site_entries = list(site_context.sites or [])
    else:
        site_kwargs: dict[str, Any] = {
            "material_type": material_type,
            "site_generator": config.site_generator,
            "probe_radius": config.site_probe_radius,
            "contact_tolerance": config.site_contact_tolerance,
            "include_voids": config.site_include_voids,
            "void_min_clearance": (
                DEFAULT_SITE_VOID_MIN_CLEARANCE
                if config.site_void_min_clearance is None
                else float(config.site_void_min_clearance)
            ),
            "void_max_distance": config.binding_distance_threshold,
            "top_layer_tolerance": config.top_layer_tolerance,
            "side_policy": config.side_policy,
            "n_jobs": config.n_jobs,
        }
        if material_type == "slab":
            site_entries = get_hollow_sites_for_adatoms(
                sites_slab,
                site_equivalence_tolerance=config.site_equivalence_tolerance,
                **site_kwargs,
            )
        else:
            site_entries = _cluster_equivalent_sites(
                get_unified_sites(
                    sites_slab,
                    equivalence_tolerance=config.site_equivalence_tolerance,
                    **site_kwargs,
                ),
                cell_arr,
                tolerance=config.site_equivalence_tolerance,
            )

    return _filter_hollow_pore_sites(site_entries, n_substrate=n_sub)


def _get_dissociative_site_pairs(
    slab: Atoms,
    config: AdsorptionConfig,
    slab_for_sites: Atoms | None = None,
    existing_adsorbate_positions: np.ndarray | None = None,
    *,
    material_type: str,
    raw_sites: list[Site] | None = None,
    site_context: SiteContext | None = None,
    adsorbate_symbols: Sequence[str] | None = None,
) -> list[_DissociativeSitePair]:
    """Return outward-oriented site pairs for dissociative diatomic placement.

    Catalogs are cached in a process-local store keyed by substrate geometry,
    dissociative-relevant config, the hollow-site XYZ set actually used (so
    ``site_context`` / ``raw_sites`` cannot poison the clean-slab entry), an
    occupancy-position hash when coverage is active, and optional
    *adsorbate_symbols* (used to floor fragment separation above the adsorbate's
    own covalent fusion cutoff).
    """
    if material_type not in ("slab", "nanoparticle", "porous"):
        return []

    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)

    pre_resolved: list[Site] | None = None
    if raw_sites is not None or site_context is not None:
        pre_resolved = _resolve_dissociative_site_entries(
            sites_slab,
            config,
            material_type=material_type,
            raw_sites=raw_sites,
            site_context=site_context,
            cell_arr=cell_arr,
        )
        if len(pre_resolved) < 2:
            return []
        sites_tag = _sites_signature_hash(pre_resolved)
    else:
        sites_tag = "default"

    occupancy_active = (
        existing_adsorbate_positions is not None
        and len(existing_adsorbate_positions) > 0
    )
    occ_tag = (
        _xyz_array_hash(existing_adsorbate_positions) if occupancy_active else "none"
    )
    ads_tag = (
        f"ads={','.join(str(s) for s in adsorbate_symbols)}|"
        f"cm={round(float(config.connectivity_multiplier), 4)}"
        if adsorbate_symbols
        else "ads=none"
    )
    base = _dissociative_pair_cache_key(
        sites_slab, config, material_type=material_type, cell=cell_arr
    )
    cache_key = hashlib.sha256(
        f"{base}|sites={sites_tag}|occ={occ_tag}|{ads_tag}".encode()
    ).hexdigest()

    cached = _DISSOCIATIVE_PAIR_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    pairs = _compute_dissociative_site_pairs(
        slab,
        config,
        slab_for_sites=slab_for_sites,
        material_type=material_type,
        existing_adsorbate_positions=existing_adsorbate_positions,
        raw_sites=raw_sites,
        site_context=site_context,
        pre_resolved_sites=pre_resolved,
        adsorbate_symbols=adsorbate_symbols,
    )
    return list(_DISSOCIATIVE_PAIR_CACHE.store(cache_key, list(pairs)))


def _compute_dissociative_site_pairs(
    slab: Atoms,
    config: AdsorptionConfig,
    slab_for_sites: Atoms | None = None,
    existing_adsorbate_positions: np.ndarray | None = None,
    *,
    material_type: str,
    raw_sites: list[Site] | None = None,
    site_context: SiteContext | None = None,
    pre_resolved_sites: list[Site] | None = None,
    adsorbate_symbols: Sequence[str] | None = None,
) -> list[_DissociativeSitePair]:
    """Return outward-oriented site pairs for dissociative diatomic placement."""
    if material_type not in ("slab", "nanoparticle", "porous"):
        return []

    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    # Calculator copies store [T, T, T]; slab geometry stays open along z.
    pbc = material_aware_pbc(material_type)
    slab_normal = _slab_normal(cell_arr)

    if pre_resolved_sites is not None:
        site_entries = list(pre_resolved_sites)
    else:
        site_entries = _resolve_dissociative_site_entries(
            sites_slab,
            config,
            material_type=material_type,
            raw_sites=raw_sites,
            site_context=site_context,
            cell_arr=cell_arr,
        )
    if len(site_entries) < 2:
        return []

    site_xyz = np.array(
        [np.asarray(s.xyz, dtype=float) for s in site_entries], dtype=float
    )

    if (
        existing_adsorbate_positions is not None
        and len(existing_adsorbate_positions) > 0
    ):
        # Dissociative fragments are atomic-scale; vertex occupancy is enough.
        available = filter_sites_by_occupancy(
            site_entries,
            existing_adsorbate_positions,
            cell=cell_arr,
            pbc=pbc,
            min_separation=float(config.min_adsorbate_separation),
        )
        if len(available) < 2:
            return []
        site_xyz = np.asarray([s.xyz for s in available], dtype=float)
        site_entries = list(available)

    symbols = sites_slab.get_chemical_symbols()
    top_positions = sites_slab.get_positions()
    is_2d_slab = bool(pbc[0]) and bool(pbc[1]) and not bool(pbc[2])
    if not is_2d_slab:
        radius_indices = list(range(len(top_positions)))
    else:
        top_mask = top_layer_mask_by_normal(
            top_positions,
            cell_arr,
            float(config.top_layer_tolerance),
        )
        radius_indices = list(np.nonzero(top_mask)[0])
        if not radius_indices:
            radius_indices = list(range(len(top_positions)))
    top_radii_symbols = [symbols[int(i)] for i in radius_indices]
    mean_top_radius = _mean_covalent_radius(
        top_radii_symbols, fallback=_SURFACE_COVALENT_RADIUS_FALLBACK
    )

    site_3d = site_xyz
    # Spacing scale from hollows when ≥2 exist so nearby bridges do not
    # collapse mean NN and wipe the pairing window.
    scale_entries = [s for s in site_entries if s.site_type == "hollow"]
    if len(scale_entries) < 2:
        scale_entries = list(site_entries)
    scale_xyz = np.asarray([s.xyz for s in scale_entries], dtype=float)
    mean_nn_sep = _mean_nn_separation_mic(scale_xyz, cell_arr, pbc)

    atomic_constraint = _DISSOCIATIVE_MIN_FRAGMENT_SEP_RADIUS_SCALE * (
        2.0 * mean_top_radius
    )
    surface_constraint = _DISSOCIATIVE_MIN_FRAGMENT_SEP_NN_SCALE * mean_nn_sep
    adaptive_min = min(atomic_constraint, surface_constraint)
    min_fragment_sep = max(_DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM, adaptive_min)
    max_adjacent_sep = float(
        np.clip(
            _DISSOCIATIVE_MAX_ADJACENT_SEP_NN_SCALE * mean_nn_sep,
            _DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM,
            _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM,
        )
    )
    # Ensure pair separation clears the adsorbate's own covalent fusion cutoff
    # (critical for O2, Cl2, Br2, I2, S2 on dense FCC(111) metals where adjacent
    # fcc-hcp hollows are closer than connectivity_multiplier * 2*r_ads).
    if adsorbate_symbols is not None and len(adsorbate_symbols) >= 2:
        frag_r = tabulated_radii(adsorbate_symbols[:2], kind="covalent")
        frag_fuse = float(config.connectivity_multiplier) * float(frag_r[0] + frag_r[1])
        min_fragment_sep = max(
            min_fragment_sep, frag_fuse + _DISSOCIATIVE_PAIR_DIST_MIN_ANGSTROM
        )
        if (
            max_adjacent_sep
            < min_fragment_sep + _DISSOCIATIVE_PAIR_DIST_TIE_TOL_ANGSTROM
        ):
            max_adjacent_sep = min(
                max(
                    max_adjacent_sep,
                    min_fragment_sep + _DISSOCIATIVE_PAIR_WINDOW_SCALE,
                ),
                _DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM,
            )
    # Hollow-only NP catalogs can have mean NN just above the global cap
    # (large-metal icosahedra). Keep nearest neighbors of the pairing set
    # eligible without widening beyond that local spacing.
    if not np.any(pbc) and mean_nn_sep > _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM:
        max_adjacent_sep = min(
            max(max_adjacent_sep, (1.0 + _SITE_NEIGHBOR_REL_TOL) * mean_nn_sep),
            _DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM,
        )

    if np.any(pbc):
        pair_distances = _periodic_site_pair_candidates(
            site_3d, cell_arr, pbc, max_adjacent_sep
        )
    else:
        tree = KDTree(site_3d)
        pair_distances = {
            (min(int(i), int(j)), max(int(i), int(j))): float(
                np.linalg.norm(site_3d[i] - site_3d[j])
            )
            for i, j in tree.query_pairs(r=max_adjacent_sep)
        }

    pairs: list[_DissociativeSitePair] = []
    # Sorting by the origin-index key keeps the catalog order deterministic:
    # ``spec.site_index`` indexes straight into the returned list.
    n_hat = geom.unit_normal(slab_normal, fallback=slab_normal)
    sorted_pairs = sorted(pair_distances.items())
    mic_deltas: np.ndarray | None = None
    slab_like = bool(pbc[0] or pbc[1]) and not bool(pbc[2])
    if np.any(pbc) and sorted_pairs:
        # Vectorized MIC: place fragment 2 on the image of j relative to i.
        raw_deltas = np.asarray(
            [site_3d[j] - site_3d[i] for (i, j), _ in sorted_pairs], dtype=float
        )
        mic_deltas = np.asarray(
            minimum_image_cartesian_delta(raw_deltas, cell_arr, pbc), dtype=float
        )
    for k, ((i, j), d) in enumerate(sorted_pairs):
        # Slab: gate on in-plane MIC (shared height later). Else: full MIC length.
        if mic_deltas is not None:
            delta = mic_deltas[k]
            if slab_like:
                d_gate = float(np.linalg.norm(delta - np.dot(delta, n_hat) * n_hat))
            else:
                d_gate = float(np.linalg.norm(delta))
            xyz2 = site_3d[i] + delta
        else:
            d_gate = float(d)
            xyz2 = site_3d[j].copy()
        if not (min_fragment_sep <= d_gate <= max_adjacent_sep):
            continue
        normal_i = _site_outward_normal(
            site_3d[i],
            site_entries[i],
            material_type=material_type,
            reference_positions=top_positions,
            slab_normal=slab_normal,
        )
        normal_j = _site_outward_normal(
            site_3d[j],
            site_entries[j],
            material_type=material_type,
            reference_positions=top_positions,
            slab_normal=slab_normal,
        )
        if float(np.dot(normal_i, normal_j)) <= 0.0:
            continue
        pairs.append(
            _DissociativeSitePair(
                xyz1=site_3d[i].copy(),
                normal1=normal_i,
                xyz2=xyz2,
                normal2=normal_j,
                indices1=tuple(int(k) for k in site_entries[i].slab_indices),
                indices2=tuple(int(k) for k in site_entries[j].slab_indices),
            )
        )
    return pairs


def _mean_nn_separation_mic(
    site_3d: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool] | np.ndarray,
) -> float:
    """Mean nearest-neighbour separation under MIC for slab sites.

    Distances come from :func:`mic_nn_distances`. Images use the original cell
    basis rather than a Minkowski-reduced one, the same assumption as
    :func:`site_coords._deduplicate_points`; ASE slab cells are near-reduced.
    """
    nn = mic_nn_distances(site_3d, cell, np.asarray(pbc, dtype=bool))
    finite = nn[np.isfinite(nn)]
    if len(finite) == 0:
        return _DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM
    return float(np.mean(finite))


def _periodic_site_pair_candidates(
    site_3d: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool] | np.ndarray,
    max_sep: float,
) -> dict[tuple[int, int], float]:
    """Origin-index pairs within *max_sep*, mapped to their minimum-image distance.

    Pairs further apart than *max_sep* are dropped. Images are enumerated from
    the original basis rather than a Minkowski-reduced one; see
    :func:`_mean_nn_separation_mic`.
    """
    pts = np.asarray(site_3d, dtype=float)
    if len(pts) < 2:
        return {}
    pbc_arr = np.asarray(pbc, dtype=bool)
    offsets = _periodic_image_offsets(
        np.asarray(cell, dtype=float), pbc_arr, margin=float(max_sep)
    )
    return _pbc_pair_min_distances(pts, max_sep, image_offsets=offsets)


def _place_dissociative_two_sites(
    adsorbate: Atoms,
    sites: Sequence[Site],
    *,
    config: AdsorptionConfig,
    material_type: str,
    spec: PlacementSpec,
    height_override: float,
    slab: Atoms,
    slab_for_sites: Atoms | None,
    slab_scratch: geom._SlabDistanceScratch | None = None,
    shared_normal: np.ndarray | None = None,
    plane_heights: tuple[float, float] | None = None,
) -> tuple[Atoms, PlacementDescriptor] | None:
    """Place a diatomic at two sites with a shared height offset.

    ``height_override`` is the gap above each site's coordinating-atom plane
    (same ``_height_above_supports`` rule as molecular contact). Plugin-lifted
    ``site.xyz`` is never the clearance baseline. Nanoparticle fragments share
    one offset direction so pair spacing is preserved.
    """
    if len(sites) != 2 or len(adsorbate) != 2:
        return None
    site1, site2 = sites[0], sites[1]
    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    ref_pos = sites_slab.get_positions()
    if shared_normal is not None:
        n_hat = geom.unit_normal(shared_normal)
    else:
        slab_normal = _slab_normal(cell_arr)
        n1 = _site_outward_normal(
            np.asarray(site1.xyz, dtype=float),
            site1,
            material_type=material_type,
            reference_positions=ref_pos,
            slab_normal=slab_normal,
        )
        n2 = _site_outward_normal(
            np.asarray(site2.xyz, dtype=float),
            site2,
            material_type=material_type,
            reference_positions=ref_pos,
            slab_normal=slab_normal,
        )
        n_hat = geom.unit_normal(
            np.asarray(n1, dtype=float) + np.asarray(n2, dtype=float),
            fallback=geom.unit_normal(n1),
        )

    z_offset = float(height_override)
    base1 = np.asarray(site1.xyz, dtype=float)
    base2 = np.asarray(site2.xyz, dtype=float)
    site_reference_frame = "local_site"
    pbc = material_aware_pbc(material_type)

    if plane_heights is not None:
        h1, h2 = float(plane_heights[0]), float(plane_heights[1])
    else:
        surface_ref1, _ = _resolve_surface_ref(site1, sites_slab, material_type)
        surface_ref2, _ = _resolve_surface_ref(site2, sites_slab, material_type)
        h1 = _height_above_supports(
            site1,
            ref_pos,
            n_hat,
            reduce="max",
            fallback=float(surface_ref1),
            cell=cell_arr,
            pbc=pbc,
        )
        h2 = _height_above_supports(
            site2,
            ref_pos,
            n_hat,
            reduce="max",
            fallback=float(surface_ref2),
            cell=cell_arr,
            pbc=pbc,
        )
    pos1 = base1 + (h1 + z_offset - float(np.dot(base1, n_hat))) * n_hat
    pos2 = base2 + (h2 + z_offset - float(np.dot(base2, n_hat))) * n_hat
    h_surface = 0.5 * (h1 + h2)

    symbols = adsorbate.get_chemical_symbols()
    frag_radii = tabulated_radii(symbols, kind="covalent")
    frag_delta = pos2 - pos1
    if any(pbc):
        frag_delta = minimum_image_cartesian_delta(frag_delta, cell_arr, pbc)
    min_frag_sep = float(config.connectivity_multiplier) * float(
        frag_radii[0] + frag_radii[1]
    )
    if float(np.linalg.norm(frag_delta)) <= min_frag_sep:
        return None
    result = Atoms(symbols=symbols, positions=[pos1, pos2])
    result.set_cell(slab.get_cell())
    result.set_pbc(pbc)

    fail_reason = _validate_posed_adsorbate(
        result,
        slab,
        config,
        slab_for_sites=slab_for_sites,
        material_type=material_type,
        slab_scratch=slab_scratch,
    )
    if fail_reason is not None:
        return None

    centroid = (pos1 + pos2) / 2.0
    xy_frac_a, xy_frac_b = _optional_slab_xy_frac(centroid, cell_arr)
    pose = PlacementPose(
        conformer_index=int(spec.conformer_index),
        site_index=spec.site_index,
        site_type="hollow",
        placement_index=spec.placement_index,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=float(centroid[0]),
        y_abs=float(centroid[1]),
        z_fraction=spec.z_fraction,
        z_abs=float(centroid[2]),
        orientation_type="dissociative",
        face_flip=False,
        en_atom_index=None,
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
    )
    descriptor = _descriptor_from_placement(
        pose,
        z_offset=z_offset,
        surface_ref=h_surface,
        shape="linear",
        slab_indices=None,
        site_source="dissociative_hollow_pair",
        site_reference_frame=site_reference_frame,
        site_xy_frac_a=xy_frac_a,
        site_xy_frac_b=xy_frac_b,
        z_abs=float(centroid[2]),
        placement_mode_resolved="sites",
        fragment_positions=(
            (float(pos1[0]), float(pos1[1]), float(pos1[2])),
            (float(pos2[0]), float(pos2[1]), float(pos2[2])),
        ),
    )
    return result, descriptor


def _generate_dissociative_placement_from_spec(
    adsorbate: Atoms,
    spec: PlacementSpec,
    slab: Atoms,
    config: AdsorptionConfig,
    slab_for_sites: Atoms | None = None,
    site_context: SiteContext | None = None,
    *,
    slab_scratch: geom._SlabDistanceScratch | None = None,
    material_type: str,
) -> tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]:
    """Place homonuclear-diatomic fragments at two surface sites."""
    if material_type not in ("slab", "nanoparticle", "porous"):
        return None, f"dissociative_not_supported_for_{material_type}"

    if not _is_dissociable_diatomic(adsorbate):
        return None, "not_dissociable_diatomic"

    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)

    syms = adsorbate.get_chemical_symbols()
    existing_ads_pos, _ = bound_existing_adsorbate_cloud(
        sites_slab,
        slab,
        cell=cell_arr,
        pbc=pbc,
        connectivity_multiplier=float(config.connectivity_multiplier),
        material_type=material_type,
    )
    if existing_ads_pos is not None and existing_ads_pos.size == 0:
        existing_ads_pos = None
    pairs = _get_dissociative_site_pairs(
        slab,
        config,
        slab_for_sites=slab_for_sites,
        material_type=material_type,
        existing_adsorbate_positions=existing_ads_pos,
        site_context=site_context,
        adsorbate_symbols=syms,
    )
    if not pairs:
        return None, "no_hollow_site_pairs"

    if spec.site_index < 0 or spec.site_index >= len(pairs):
        return None, "invalid_site_index"

    site_pair = pairs[spec.site_index]

    site_a = Site(
        xyz=np.asarray(site_pair.xyz1, dtype=float),
        normal=np.asarray(site_pair.normal1, dtype=float),
        site_type="hollow",
        slab_indices=tuple(site_pair.indices1),
        material_type=material_type,
        site_source="dissociative_hollow_pair",
        env_fingerprint=((), (), 0),
    )
    site_b = Site(
        xyz=np.asarray(site_pair.xyz2, dtype=float),
        normal=np.asarray(site_pair.normal2, dtype=float),
        site_type="hollow",
        slab_indices=tuple(site_pair.indices2),
        material_type=material_type,
        site_source="dissociative_hollow_pair",
        env_fingerprint=((), (), 0),
    )
    n_hat = geom.unit_normal(
        np.asarray(site_a.normal, dtype=float) + np.asarray(site_b.normal, dtype=float),
        fallback=geom.unit_normal(site_a.normal),
    )
    clear_pos = np.asarray(slab.get_positions(), dtype=float)
    clear_syms = list(slab.get_chemical_symbols())
    n_sub = (
        len(sites_slab)
        if slab_for_sites is not None and len(slab) > len(sites_slab)
        else None
    )
    # Shared gap is the more demanding fragment, bounded by both upper ceilings.
    contact_gaps: list[float] = []
    standoff_gaps: list[float] = []
    upper_gaps: list[float] = []
    site_plane_heights: list[float] = []
    for site in (site_a, site_b):
        interval = _feasible_height_interval(
            np.zeros((1, 3), dtype=float),
            [syms[0]],
            site=site,
            place_normal=n_hat,
            slab_positions=clear_pos,
            slab_symbols=clear_syms,
            cell=cell_arr,
            pbc=pbc,
            config=config,
            n_substrate=n_sub,
        )
        if interval is None:
            return None, "infeasible_pose"
        surface_ref, _ = _resolve_surface_ref(site, sites_slab, material_type)
        plane_h = _height_above_supports(
            site,
            clear_pos,
            n_hat,
            reduce="max",
            fallback=float(surface_ref),
            cell=cell_arr,
            pbc=pbc,
        )
        site_plane_heights.append(float(plane_h))
        contact_gaps.append(float(interval.com_nominal) - float(plane_h))
        upper_gaps.append(float(interval.com_hi) - float(plane_h))
        standoff = _com_height_from_z_fraction(
            _WALL_VDW_Z_FRACTION,
            interval.com_lo,
            interval.com_nominal,
            interval.com_hi,
        )
        standoff_gaps.append(float(standoff) - float(plane_h))
    contact_gap = max(contact_gaps)
    max_allowed_gap = min(upper_gaps)
    if contact_gap > max_allowed_gap + _CONTACT_CLEARANCE_PAD_ANGSTROM:
        return None, "infeasible_pose"
    shared_standoff = max(contact_gap, min(min(standoff_gaps), max_allowed_gap))
    com_hi = min(_com_hi_for_vdw_landing(contact_gap, shared_standoff), max_allowed_gap)
    z_offset = _com_height_from_z_fraction(
        float(spec.z_fraction),
        contact_gap,
        contact_gap,
        com_hi,
    )
    placed = _place_dissociative_two_sites(
        adsorbate,
        [site_a, site_b],
        config=config,
        material_type=material_type,
        spec=spec,
        height_override=float(z_offset),
        slab=slab,
        slab_for_sites=slab_for_sites,
        slab_scratch=slab_scratch,
        shared_normal=n_hat,
        plane_heights=(site_plane_heights[0], site_plane_heights[1]),
    )
    if placed is None:
        return None, "dissociative_validation_failed"
    return placed, None
