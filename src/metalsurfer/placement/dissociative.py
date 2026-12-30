"""Dissociative diatomic placement and hollow site pair enumeration."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from .._geom_pbc import minimum_image_cartesian_delta, slab_normal
from .._utils import cell_has_volume
from ..config import AdsorptionConfig
from ..models import PlacementDescriptor, PlacementSpec
from . import geometry as geom
from ._cache_key import (
    BoundedFifoCache,
    _pack_f64_bytes,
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
    _DISSOCIATIVE_PAIR_WINDOW_SPAN_ANGSTROM,
    _DISSOCIATIVE_SLAB_MAX_ADJACENT_SEP_NN_SCALE,
    _DISTANCE_ZERO_EPS,
    _GRID_AXIS_KEY_DECIMALS,
    _SITE_NEIGHBOR_REL_TOL,
    _SURFACE_COVALENT_RADIUS_FALLBACK,
    _VECTOR_NORM_EPS,
    _WALL_VDW_Z_FRACTION,
    _XYZ_HASH_DECIMALS,
)
from ._material import MATERIAL_PBC, material_aware_pbc
from .cutoffs import tabulated_radii
from .occupancy import (
    _lateral_distances,
    _normalize_existing_positions,
    filter_sites_by_occupancy,
)
from .pose.checks import (
    _ensure_slab_distance_scratch,
    _scratch_all_fixed_syms_and_cov,
    _scratch_all_fixed_vdw,
    _validate_posed_adsorbate,
)
from .pose.context import _PoseBatchCache, default_slab_normal
from .pose.finalize import _optional_slab_xy_frac
from .pose.height import (
    _com_height_from_z_fraction,
    _com_hi_for_vdw_landing,
    _feasible_height_interval,
    _height_above_supports,
    _height_interval_family_key,
)
from .site_context import SiteContext
from .site_coords import (
    mic_nn_distances,
    mic_support_positions,
    top_layer_mask_by_normal,
)
from .site_enumeration import (
    _cluster_equivalent_sites,
    _get_clustered_sites,
    enumeration_options_from_config,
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
    site_type1: str = "hollow"
    site_type2: str = "hollow"

    def __post_init__(self) -> None:
        for name in ("xyz1", "normal1", "xyz2", "normal2"):
            arr = np.asarray(getattr(self, name), dtype=float).reshape(3).copy()
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)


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
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | np.ndarray | None = None,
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
        supp_pos = mic_support_positions(
            np.asarray(site_xyz, dtype=float),
            reference_positions,
            site.slab_indices,
            cell=cell,
            pbc=pbc,
        )
        if len(supp_pos) > 0:
            support_com = np.mean(supp_pos, axis=0)
            outward = geom.unit_normal(
                np.asarray(site_xyz, dtype=float) - support_com, fallback=None
            )
            if np.linalg.norm(outward) > _VECTOR_NORM_EPS:
                return outward
    return np.asarray(slab_normal, dtype=float)


def _sites_signature_hash(sites: Sequence[Site]) -> str:
    """Hash site xyz, normals, types, and support indices for pair-cache keying."""
    hasher = hashlib.sha256()
    for site in sites:
        for vec in (site.xyz, site.normal):
            hasher.update(
                _pack_f64_bytes(
                    np.asarray(vec, dtype=float).reshape(3),
                    decimals=_XYZ_HASH_DECIMALS,
                )
            )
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
    geometry_bytes = pack_atoms_geometry_bytes(slab_for_sites, include_pbc=True)
    cell_bytes = _pack_f64_bytes(cell) if cell is not None else b""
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
    material_type: str | None = None,
) -> list[Site]:
    """Keep substrate wall hollow/bridge sites for dissociative pairing.

    Void sites and ligand sites (support index outside ``[0, n_substrate)``)
    are never dissociation anchors. On slabs, hollow sites are selected
    exclusively when present (falling back to bridges only if no hollows exist).
    """
    wall = [
        s
        for s in sites
        if s.kind == "wall"
        and s.site_type in ("hollow", "bridge")
        and (
            n_substrate is None
            or all(0 <= int(idx) < int(n_substrate) for idx in s.slab_indices)
        )
    ]
    if material_type == "slab":
        hollows = [s for s in wall if s.site_type == "hollow"]
        if hollows:
            return hollows
    return wall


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
        opts = enumeration_options_from_config(config, material_type=material_type)
        site_entries = _get_clustered_sites(sites_slab, opts)

    return _filter_hollow_pore_sites(
        site_entries, n_substrate=n_sub, material_type=material_type
    )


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
    if material_type not in MATERIAL_PBC:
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

    if (
        existing_adsorbate_positions is not None
        and len(existing_adsorbate_positions) > 0
    ):
        occ_arr = np.asarray(existing_adsorbate_positions, dtype=float).reshape(-1, 3)
        occ_tag = hashlib.sha256(
            _pack_f64_bytes(occ_arr, decimals=_XYZ_HASH_DECIMALS)
        ).hexdigest()[:32]
    else:
        occ_tag = "none"
    ads_tag = (
        f"ads={','.join(str(s) for s in adsorbate_symbols)}|"
        f"cm={round(float(config.connectivity_multiplier), _GRID_AXIS_KEY_DECIMALS)}"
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


def _mean_support_radius(
    sites_slab: Atoms,
    site_entries: Sequence[Site],
    cell_arr: np.ndarray,
    material_type: str,
    top_layer_tolerance: float,
) -> float:
    """Mean framework covalent radius of atoms supporting *site_entries*."""
    symbols = sites_slab.get_chemical_symbols()
    n_sites_slab = len(symbols)
    radius_indices = sorted(
        {
            int(idx)
            for s in site_entries
            for idx in s.slab_indices
            if 0 <= int(idx) < n_sites_slab
        }
    )
    if not radius_indices and material_type == "slab":
        top_mask = top_layer_mask_by_normal(
            sites_slab.get_positions(), cell_arr, float(top_layer_tolerance)
        )
        radius_indices = list(np.nonzero(top_mask)[0])
    if not radius_indices:
        radius_indices = list(range(n_sites_slab))
    if not radius_indices:
        return _SURFACE_COVALENT_RADIUS_FALLBACK
    return float(
        np.mean(
            geom.framework_radii_from_symbols([symbols[int(i)] for i in radius_indices])
        )
    )


def _dissociative_separation_window(
    site_entries: Sequence[Site],
    mean_top_radius: float,
    cell_arr: np.ndarray,
    pbc: list[bool],
    config: AdsorptionConfig,
    adsorbate_symbols: Sequence[str] | None,
) -> tuple[float, float]:
    """Compute ``(min_fragment_sep, max_adjacent_sep)`` bounds for site pairing."""
    # Spacing scale comes from the pre-occupancy catalog so pruning cannot drift it.
    hollows = [s for s in site_entries if s.site_type == "hollow"]
    scale_xyz = np.asarray(
        [s.xyz for s in (hollows if len(hollows) >= 2 else site_entries)], dtype=float
    )
    mean_nn_sep = _mean_nn_separation_mic(scale_xyz, cell_arr, pbc)
    atomic_constraint = _DISSOCIATIVE_MIN_FRAGMENT_SEP_RADIUS_SCALE * (
        2.0 * mean_top_radius
    )
    surface_constraint = _DISSOCIATIVE_MIN_FRAGMENT_SEP_NN_SCALE * mean_nn_sep
    min_fragment_sep = max(
        _DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM,
        min(atomic_constraint, surface_constraint),
    )
    nn_scale = (
        _DISSOCIATIVE_SLAB_MAX_ADJACENT_SEP_NN_SCALE
        if pbc[0] and pbc[1] and not pbc[2]
        else _DISSOCIATIVE_MAX_ADJACENT_SEP_NN_SCALE
    )
    max_adjacent_sep = float(
        np.clip(
            nn_scale * mean_nn_sep,
            _DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM,
            _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM,
        )
    )
    # Clear the adsorbate's own covalent fusion cutoff on dense facets.
    if adsorbate_symbols is not None and len(adsorbate_symbols) >= 2:
        frag_r = tabulated_radii(adsorbate_symbols[:2], kind="covalent")
        frag_fuse = float(config.connectivity_multiplier) * float(frag_r[0] + frag_r[1])
        min_fragment_sep = max(
            min_fragment_sep, frag_fuse + _DISSOCIATIVE_PAIR_DIST_MIN_ANGSTROM
        )
    if max_adjacent_sep < min_fragment_sep + _DISSOCIATIVE_PAIR_DIST_TIE_TOL_ANGSTROM:
        max_adjacent_sep = min_fragment_sep + _DISSOCIATIVE_PAIR_WINDOW_SPAN_ANGSTROM
    # Keep hollow-only NP nearest neighbors eligible on large-metal icosahedra.
    if not np.any(pbc) and mean_nn_sep > _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM:
        max_adjacent_sep = max(
            max_adjacent_sep,
            min(
                (1.0 + _SITE_NEIGHBOR_REL_TOL) * mean_nn_sep,
                _DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM,
            ),
        )
    return min_fragment_sep, max_adjacent_sep


def _dissociative_slab_normal(
    ref_positions: np.ndarray, cell_arr: np.ndarray, material_type: str
) -> np.ndarray:
    if material_type == "slab":
        return default_slab_normal(ref_positions, cell_arr)
    if cell_has_volume(cell_arr):
        return slab_normal(cell_arr)
    return np.array([0.0, 0.0, 1.0], dtype=float)


def _shared_pair_normal(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    return geom.unit_normal(
        np.asarray(n1, dtype=float) + np.asarray(n2, dtype=float),
        fallback=geom.unit_normal(n1),
    )


def _build_filtered_site_pairs(
    site_entries: Sequence[Site],
    site_3d: np.ndarray,
    sorted_pairs: Sequence[tuple[tuple[int, int], float]],
    min_sep: float,
    max_sep: float,
    cell_arr: np.ndarray,
    pbc: Sequence[bool],
    material_type: str,
    top_positions: np.ndarray,
) -> list[_DissociativeSitePair]:
    """Filter candidate site pairs by MIC separation and outward-normal alignment."""
    mic_deltas: np.ndarray | None = None
    if np.any(pbc):
        raw_deltas = np.asarray(
            [site_3d[j] - site_3d[i] for (i, j), _ in sorted_pairs], dtype=float
        )
        mic_deltas = np.asarray(
            minimum_image_cartesian_delta(raw_deltas, cell_arr, pbc), dtype=float
        )
    slab_fallback = _dissociative_slab_normal(top_positions, cell_arr, material_type)
    site_normals = [
        _site_outward_normal(
            site_3d[idx],
            site_entries[idx],
            material_type=material_type,
            reference_positions=top_positions,
            slab_normal=slab_fallback,
            cell=cell_arr,
            pbc=pbc,
        )
        for idx in range(len(site_entries))
    ]
    pairs: list[_DissociativeSitePair] = []
    for k, ((i, j), d) in enumerate(sorted_pairs):
        if mic_deltas is not None:
            delta = mic_deltas[k]
            d_gate, xyz2 = float(np.linalg.norm(delta)), site_3d[i] + delta
        else:
            d_gate, xyz2 = float(d), site_3d[j].copy()
        if not (min_sep <= d_gate <= max_sep):
            continue
        normal_i, normal_j = site_normals[i], site_normals[j]
        if float(np.dot(normal_i, normal_j)) <= 0.0:
            continue
        pairs.append(
            _DissociativeSitePair(
                xyz1=site_3d[i].copy(),
                normal1=normal_i,
                xyz2=xyz2,
                normal2=normal_j,
                indices1=tuple(int(idx) for idx in site_entries[i].slab_indices),
                indices2=tuple(int(idx) for idx in site_entries[j].slab_indices),
                site_type1=str(site_entries[i].site_type),
                site_type2=str(site_entries[j].site_type),
            )
        )
    return pairs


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
    if material_type not in MATERIAL_PBC:
        return []

    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    # Calculator copies store [T, T, T]; slab geometry stays open along z.
    pbc = material_aware_pbc(material_type)

    site_entries = (
        list(pre_resolved_sites)
        if pre_resolved_sites is not None
        else _resolve_dissociative_site_entries(
            sites_slab,
            config,
            material_type=material_type,
            raw_sites=raw_sites,
            site_context=site_context,
            cell_arr=cell_arr,
        )
    )
    if len(site_entries) < 2:
        return []

    mean_top_radius = _mean_support_radius(
        sites_slab,
        site_entries,
        cell_arr,
        material_type,
        float(config.top_layer_tolerance),
    )
    min_fragment_sep, max_adjacent_sep = _dissociative_separation_window(
        site_entries, mean_top_radius, cell_arr, pbc, config, adsorbate_symbols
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
        site_entries = list(available)

    site_3d = np.array(
        [np.asarray(s.xyz, dtype=float) for s in site_entries], dtype=float
    )
    pair_distances = geom._pbc_pair_dists_for_points(
        site_3d, max_adjacent_sep, cell_arr, pbc
    )
    # Sorting by origin-index key keeps spec.site_index deterministic.
    sorted_pairs = sorted(pair_distances.items())
    if not sorted_pairs:
        return []
    return _build_filtered_site_pairs(
        site_entries,
        site_3d,
        sorted_pairs,
        min_fragment_sep,
        max_adjacent_sep,
        cell_arr,
        pbc,
        material_type,
        sites_slab.get_positions(),
    )


def _available_dissociative_pair_indices(
    pairs: Sequence[_DissociativeSitePair],
    existing_adsorbate_positions: np.ndarray | None,
    *,
    cell: np.ndarray,
    pbc: Sequence[bool],
    min_separation: float,
) -> list[int]:
    """Return indices of *pairs* whose both endpoints clear *existing_adsorbate_positions*."""
    if not pairs or existing_adsorbate_positions is None:
        return list(range(len(pairs)))
    existing_arr = _normalize_existing_positions(existing_adsorbate_positions)
    if len(existing_arr) == 0:
        return list(range(len(pairs)))
    endpoints = np.array([xyz for p in pairs for xyz in (p.xyz1, p.xyz2)], dtype=float)
    normals = np.array([n for p in pairs for n in (p.normal1, p.normal2)], dtype=float)
    mic_vecs, euclid = geom._mol_slab_pairwise_mic(
        endpoints, existing_arr, cell, list(pbc)
    )
    eff_dists = _lateral_distances(mic_vecs, normals, euclid=euclid)
    clear_endpoints = np.min(eff_dists, axis=1) >= float(min_separation)
    return [
        idx
        for idx in range(len(pairs))
        if bool(clear_endpoints[2 * idx]) and bool(clear_endpoints[2 * idx + 1])
    ]


def _mean_nn_separation_mic(
    site_3d: np.ndarray,
    cell: np.ndarray,
    pbc: list[bool] | np.ndarray,
) -> float:
    """Mean nearest-neighbour separation between distinct sites under MIC.

    Periodic self-images are excluded because dissociative pairing selects two
    distinct catalog sites ``(i, j)`` with ``i != j``.
    """
    pts = np.asarray(site_3d, dtype=float).reshape(-1, 3)
    if len(pts) < 2:
        return _DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM
    nn = mic_nn_distances(
        pts,
        np.asarray(cell, dtype=float),
        np.asarray(pbc, dtype=bool),
        exclude_self_image=True,
    )
    finite = nn[np.isfinite(nn)]
    if len(finite) == 0:
        return _DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM
    return float(np.mean(finite))


def _place_dissociative_two_sites_with_reason(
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
) -> tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]:
    """Place a diatomic at two sites with a shared height offset and failure reason."""
    if len(sites) != 2 or len(adsorbate) != 2:
        return None, "invalid_dissociative_input"
    site1, site2 = sites[0], sites[1]
    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)
    ref_pos = sites_slab.get_positions()
    if shared_normal is not None:
        n_hat = geom.unit_normal(shared_normal)
    else:
        slab_fallback = _dissociative_slab_normal(ref_pos, cell_arr, material_type)
        n1, n2 = (
            _site_outward_normal(
                np.asarray(site.xyz, dtype=float),
                site,
                material_type=material_type,
                reference_positions=ref_pos,
                slab_normal=slab_fallback,
                cell=cell_arr,
                pbc=pbc,
            )
            for site in (site1, site2)
        )
        n_hat = _shared_pair_normal(n1, n2)

    z_offset = float(height_override)
    base1 = np.asarray(site1.xyz, dtype=float)
    base2 = np.asarray(site2.xyz, dtype=float)
    site_reference_frame = "local_site"

    if plane_heights is not None:
        h1, h2 = float(plane_heights[0]), float(plane_heights[1])
    else:
        h1, h2 = (
            _height_above_supports(
                site,
                ref_pos,
                n_hat,
                fallback=float(np.dot(base, n_hat)),
                cell=cell_arr,
                pbc=pbc,
            )
            for site, base in ((site1, base1), (site2, base2))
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
        return None, "fragments_too_close"
    result = adsorbate.copy()
    result.set_positions([pos1, pos2])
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
        return None, fail_reason

    centroid = (pos1 + pos2) / 2.0
    xy_frac_a, xy_frac_b = _optional_slab_xy_frac(centroid, cell_arr)
    descriptor = PlacementDescriptor(
        conformer_index=int(spec.conformer_index),
        orientation_type="dissociative",
        face_flip=False,
        en_atom_index=None,
        site_index=spec.site_index,
        site_type=str(site1.site_type),
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=spec.z_fraction,
        placement_index=spec.placement_index,
        x=float(centroid[0]),
        y=float(centroid[1]),
        z_offset=z_offset,
        x_abs=float(centroid[0]),
        y_abs=float(centroid[1]),
        surface_ref_z_abs=h_surface,
        z_abs=float(centroid[2]),
        shape="linear",
        slab_indices=tuple(dict.fromkeys((*site1.slab_indices, *site2.slab_indices)))
        or None,
        placement_mode_resolved="sites",
        site_source="dissociative_hollow_pair",
        site_reference_frame=site_reference_frame,
        site_xy_frac_a=xy_frac_a,
        site_xy_frac_b=xy_frac_b,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        fragment_positions=(
            (float(pos1[0]), float(pos1[1]), float(pos1[2])),
            (float(pos2[0]), float(pos2[1]), float(pos2[2])),
        ),
    )
    return (result, descriptor), None


def _generate_dissociative_placement_from_spec(
    adsorbate: Atoms,
    spec: PlacementSpec,
    slab: Atoms,
    config: AdsorptionConfig,
    slab_for_sites: Atoms | None = None,
    site_context: SiteContext | None = None,
    *,
    slab_scratch: geom._SlabDistanceScratch | None = None,
    pose_cache: _PoseBatchCache | None = None,
    material_type: str,
    pairs: list[_DissociativeSitePair] | None = None,
) -> tuple[tuple[Atoms, PlacementDescriptor] | None, str | None]:
    """Place homonuclear-diatomic fragments at two surface sites."""
    if material_type not in MATERIAL_PBC:
        return None, f"dissociative_not_supported_for_{material_type}"

    if not _is_dissociable_diatomic(adsorbate):
        return None, "not_dissociable_diatomic"

    sites_slab = slab_for_sites if slab_for_sites is not None else slab
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc = material_aware_pbc(material_type)

    syms = adsorbate.get_chemical_symbols()
    if pairs is None:
        # Resolve against the unfiltered bare-substrate pair catalog so
        # spec.site_index stays invariant to occupancy changes.
        pairs = _get_dissociative_site_pairs(
            slab,
            config,
            slab_for_sites=slab_for_sites,
            material_type=material_type,
            existing_adsorbate_positions=None,
            site_context=site_context,
            adsorbate_symbols=syms,
        )
    if not pairs:
        return None, "no_hollow_site_pairs"

    if not (0 <= spec.site_index < len(pairs)):
        return None, "invalid_site_index"

    site_pair = pairs[spec.site_index]
    site_a, site_b = (
        Site(
            xyz=np.asarray(xyz, dtype=float),
            normal=np.asarray(normal, dtype=float),
            site_type=site_type,
            slab_indices=tuple(indices),
            material_type=material_type,
            site_source="dissociative_hollow_pair",
            env_fingerprint=((), (), 0),
        )
        for xyz, normal, indices, site_type in (
            (
                site_pair.xyz1,
                site_pair.normal1,
                site_pair.indices1,
                site_pair.site_type1,
            ),
            (
                site_pair.xyz2,
                site_pair.normal2,
                site_pair.indices2,
                site_pair.site_type2,
            ),
        )
    )
    n_hat = _shared_pair_normal(site_a.normal, site_b.normal)
    clear_pos = np.asarray(slab.get_positions(), dtype=float)
    n_sub = len(sites_slab) if len(slab) > len(sites_slab) else None
    if slab_scratch is not None:
        _, slab_scratch = _ensure_slab_distance_scratch(
            slab,
            sites_slab,
            material_type,
            slab_scratch,
            include_vdw=bool(config.reject_vdw_overlaps),
        )
        clear_syms, slab_cov_r = _scratch_all_fixed_syms_and_cov(slab_scratch, slab)
        slab_vdw_r = _scratch_all_fixed_vdw(slab_scratch)
    else:
        clear_syms = list(slab.get_chemical_symbols())
        slab_cov_r = None
        slab_vdw_r = None
    mol_cov_r = tabulated_radii([syms[0]], kind="covalent")
    mol_vdw_r = tabulated_radii([syms[0]], kind="vdw")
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
            mol_cov_r=mol_cov_r,
            mol_vdw_r=mol_vdw_r,
            slab_cov_r=slab_cov_r,
            slab_vdw_r=slab_vdw_r,
        )
        if interval is None:
            return None, "infeasible_pose"
        plane_h = _height_above_supports(
            site,
            clear_pos,
            n_hat,
            fallback=float(np.dot(np.asarray(site.xyz, dtype=float), n_hat)),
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
    shared_standoff = max(contact_gap, min(*standoff_gaps, max_allowed_gap))
    com_hi = max(
        contact_gap,
        min(_com_hi_for_vdw_landing(contact_gap, shared_standoff), max_allowed_gap),
    )
    if pose_cache is not None and com_hi <= contact_gap + _DISTANCE_ZERO_EPS:
        with pose_cache.lock:
            pose_cache.degenerate_families.add(_height_interval_family_key(spec))
    z_offset = min(
        _com_height_from_z_fraction(
            float(spec.z_fraction),
            contact_gap,
            contact_gap,
            com_hi,
        ),
        max_allowed_gap,
    )
    return _place_dissociative_two_sites_with_reason(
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
