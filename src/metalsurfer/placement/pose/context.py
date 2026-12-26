"""Shared pose placement context and cache types."""

import dataclasses
import threading
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from ...models import PlacementPose
from .. import geometry as geom
from ..site_types import Site


def _require_pose_z_abs(pose: PlacementPose) -> float:
    """Return absolute z; recovery paths must not invent ``0.0`` for missing pose."""
    if pose.z_abs is None:
        raise ValueError("PlacementPose.z_abs is required; no zero fallback")
    return float(pose.z_abs)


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


def pose_cache_cell(
    pose_cache: "_PoseBatchCache | None",
    slab: Atoms,
) -> np.ndarray:
    """Return cached cell arrays, else ``slab.get_cell()``."""
    if pose_cache is not None and pose_cache.cell is not None:
        return pose_cache.cell
    return np.asarray(slab.get_cell(), dtype=float)


def pose_cache_positions(
    pose_cache: "_PoseBatchCache | None",
    slab: Atoms,
) -> np.ndarray:
    """Return cached positions when lengths match, else ``slab.get_positions()``."""
    if (
        pose_cache is not None
        and pose_cache.positions is not None
        and len(pose_cache.positions) == len(slab)
    ):
        return pose_cache.positions
    return np.asarray(slab.get_positions(), dtype=float)


def canonical_frame_for_conformer(
    adsorbate: Atoms,
    conformer_index: int,
    pose_cache: "_PoseBatchCache | None",
) -> tuple[np.ndarray, str]:
    """Return ``(canonical_pos, shape)`` from *pose_cache* or compute once."""
    if pose_cache is not None:
        cached = pose_cache.frames.get(int(conformer_index))
        if cached is not None:
            return cached
    canonical = geom.compute_canonical_molecular_frame(
        adsorbate.get_positions(),
        symbols=adsorbate.get_chemical_symbols(),
    )
    shape, _, _ = geom._classify_molecule_shape(canonical)
    return canonical, shape


@dataclass
class _PoseBatchCache:
    """Per-batch invariants shared across placements on the same substrate."""

    cell: np.ndarray | None = None
    n_hat: np.ndarray | None = None
    positions: np.ndarray | None = None
    symbols: list[str] | None = None
    slab_cov_r: np.ndarray | None = None
    slab_vdw_r: np.ndarray | None = None
    full_slab: Atoms | None = None
    full_positions: np.ndarray | None = None
    full_symbols: list[str] | None = None
    full_cov_r: np.ndarray | None = None
    full_vdw_r: np.ndarray | None = None
    slab_suffix_tag: int | bytes | None = None
    frames: dict[int, tuple[np.ndarray, str]] = dataclasses.field(default_factory=dict)
    mol_cov_r: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    mol_vdw_r: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    inplane_radii: dict[tuple[int, float], float] = dataclasses.field(
        default_factory=dict
    )
    height_intervals: dict[tuple, "_HeightInterval | None"] = dataclasses.field(
        default_factory=dict
    )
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
