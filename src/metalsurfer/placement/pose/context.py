"""Shared pose placement context and cache types."""

import dataclasses
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ase import Atoms

from ..._utils import cell_has_volume
from ...models import PlacementPose
from .. import geometry as geom
from .._cache_key import BoundedFifoCache
from ..cutoffs import RadiusKind, radii_or_cached
from ..site_coords import _slab_outward_normal
from ..site_types import Site


def default_slab_normal(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Return vacuum-outward slab normal when *cell* has volume, else ``+z``."""
    return (
        geom.unit_normal(_slab_outward_normal(positions, cell))
        if cell_has_volume(cell)
        else np.array([0.0, 0.0, 1.0], dtype=float)
    )


def no_site_radial_origin(positions: np.ndarray, cell: np.ndarray) -> np.ndarray | None:
    """Return mean coordinate for non-periodic no-site radial offsets, else ``None``."""
    if cell_has_volume(cell):
        return None
    pos = np.asarray(positions, dtype=float)
    if len(pos) == 0:
        return None
    return np.mean(pos, axis=0)


def com_z_offset(
    placement_xyz: np.ndarray,
    *,
    normal: np.ndarray,
    surface_ref: float,
    radial_origin: np.ndarray | None = None,
) -> float:
    """Return COM height above *surface_ref* along *normal* or radially from *radial_origin*."""
    placement = np.asarray(placement_xyz, dtype=float)
    if radial_origin is not None:
        return float(np.linalg.norm(placement - radial_origin) - surface_ref)
    return float(np.dot(placement, geom.unit_normal(normal)) - surface_ref)


@dataclass
class _PlacementContext:
    """Inputs for ``_finalize_placement``: pose, site/material refs, canonical and rotated positions."""

    pose: PlacementPose
    site: Site | None
    mat_type: str
    surface_ref: float
    source: str
    use_sites: bool
    rotated_pos: np.ndarray
    normal: np.ndarray
    z_base_lo: float = 0.0
    z_base_hi: float = 0.0
    shape: str = "round"
    com_lo: float | None = None
    com_nominal: float | None = None
    com_hi: float | None = None
    radial_origin: np.ndarray | None = None


def pose_cache_matches_slab(
    pose_cache: "_PoseBatchCache | None",
    slab: Atoms,
    *,
    full: bool = False,
) -> bool:
    """Return True when *pose_cache* matches *slab* geometry and species."""
    if pose_cache is None or pose_cache.cell is None:
        return False
    if full:
        if pose_cache.full_symbols is None:
            return False
        pos, nums = pose_cache.full_positions, pose_cache.full_numbers
        if len(pose_cache.full_symbols) != len(slab):
            return False
    else:
        pos, nums = pose_cache.positions, pose_cache.slab_numbers
    return (
        pos is not None
        and nums is not None
        and len(pos) == len(slab)
        and np.array_equal(slab.numbers, nums)
        and np.array_equal(slab.cell.array, pose_cache.cell)
        and np.array_equal(slab.positions, pos)
    )


def pose_cache_cell(
    pose_cache: "_PoseBatchCache | None",
    slab: Atoms,
) -> np.ndarray:
    """Return cached cell arrays when matching, else ``slab.get_cell()``."""
    if (
        pose_cache is not None
        and pose_cache.cell is not None
        and np.array_equal(slab.cell.array, pose_cache.cell)
    ):
        return pose_cache.cell
    return np.asarray(slab.get_cell(), dtype=float)


def pose_cache_positions(
    pose_cache: "_PoseBatchCache | None",
    slab: Atoms,
) -> np.ndarray:
    """Return cached positions when *slab* matches, else ``slab.get_positions()``."""
    if pose_cache is not None and pose_cache_matches_slab(pose_cache, slab):
        assert pose_cache.positions is not None
        return pose_cache.positions
    return np.asarray(slab.get_positions(), dtype=float)


def pose_cache_mol_radii(
    pose_cache: "_PoseBatchCache | None",
    conformer_index: int,
    n_atoms: int,
    *,
    kind: Literal["covalent", "vdw"] = "covalent",
) -> np.ndarray | None:
    """Return cached per-atom radii for *conformer_index* when lengths match."""
    if pose_cache is None or n_atoms <= 0:
        return None
    store = pose_cache.mol_cov_r if kind == "covalent" else pose_cache.mol_vdw_r
    with pose_cache.lock:
        cached = store.get(int(conformer_index))
    if cached is not None and len(cached) == n_atoms:
        return cached
    return None


def resolve_pose_cache_mol_radii(
    symbols: Sequence[str],
    pose_cache: "_PoseBatchCache | None",
    conformer_index: int,
    kind: RadiusKind,
    *,
    precomputed: np.ndarray | None = None,
    store: bool = False,
) -> np.ndarray:
    """Return cached or tabulated *kind* radii for *symbols*, optionally caching."""
    ci = int(conformer_index)
    cached = (
        precomputed
        if precomputed is not None
        else pose_cache_mol_radii(pose_cache, ci, len(symbols), kind=kind)
    )
    radii = radii_or_cached(symbols, cached, kind=kind)
    if store and pose_cache is not None and cached is None and radii.size > 0:
        store_dict = (
            pose_cache.mol_cov_r if kind == "covalent" else pose_cache.mol_vdw_r
        )
        with pose_cache.lock:
            store_dict[ci] = radii
    return radii


def canonical_frame_for_conformer(
    adsorbate: Atoms,
    conformer_index: int,
    pose_cache: "_PoseBatchCache | None",
) -> tuple[np.ndarray, str]:
    """Return ``(canonical_pos, shape)`` from *pose_cache* or compute once."""
    ci = int(conformer_index)
    if pose_cache is not None:
        with pose_cache.lock:
            cached = pose_cache.frames.get(ci)
        if cached is not None and len(cached[0]) == len(adsorbate):
            return cached
    canonical = geom.compute_canonical_molecular_frame(
        adsorbate.get_positions(),
        symbols=adsorbate.get_chemical_symbols(),
    )
    shape, _, _ = geom._classify_molecule_shape(canonical)
    result = (canonical, shape)
    if pose_cache is not None:
        with pose_cache.lock:
            pose_cache.frames[ci] = result
    return result


@dataclass
class _PoseBatchCache:
    """Per-batch invariants shared across placements on the same substrate."""

    cell: np.ndarray | None = None
    n_hat: np.ndarray | None = None
    positions: np.ndarray | None = None
    symbols: list[str] | None = None
    slab_numbers: np.ndarray | None = None
    slab_digest: bytes | None = None
    slab_cov_r: np.ndarray | None = None
    slab_vdw_r: np.ndarray | None = None
    full_positions: np.ndarray | None = None
    full_symbols: list[str] | None = None
    full_numbers: np.ndarray | None = None
    full_cov_r: np.ndarray | None = None
    full_vdw_r: np.ndarray | None = None
    slab_suffix_tag: bytes | None = None
    frames: dict[int, tuple[np.ndarray, str]] = dataclasses.field(default_factory=dict)
    mol_cov_r: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    mol_vdw_r: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    inplane_radii: dict[tuple[int, float], float] = dataclasses.field(
        default_factory=dict
    )
    height_intervals: BoundedFifoCache["_HeightInterval | None"] = dataclasses.field(
        default_factory=lambda: BoundedFifoCache(max_entries=4096)
    )
    degenerate_families: set[tuple] = dataclasses.field(default_factory=set)
    lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, repr=False, compare=False
    )


@dataclass(frozen=True)
class _HeightInterval:
    """Feasible COM height along the placement normal for one rigid pose family."""

    com_lo: float
    com_nominal: float
    com_hi: float
    contact_fail_reason: str | None = None
    degenerate: bool = False
