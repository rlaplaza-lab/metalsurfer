"""Typed adsorption site records."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .._numeric_defaults import XYZ_HASH_DECIMALS
from ._constants import _VECTOR_NORM_EPS

if TYPE_CHECKING:
    from scipy.spatial import KDTree

__all__ = [
    "Site",
    "SiteCandidateBatch",
    "_rounded_normal_key",
    "concat_candidate_batches",
    "empty_candidate_batch",
    "is_ligand_site",
    "site_kind_from_type_and_supports",
    "site_sort_key",
]


def site_kind_from_type_and_supports(
    site_type: str, slab_indices: tuple[int, ...]
) -> Literal["wall", "void"]:
    """Return ``void`` for pores / empty supports, else ``wall``."""
    if site_type == "pore" or not slab_indices:
        return "void"
    return "wall"


@dataclass(frozen=True, eq=False)
class Site:
    """One adsorption site from any generator plugin.

    ``xyz`` is the catalog identity: support-plane anchor for wall-near sites
    (plugin lift/snap is probe-only) or free-volume centre for pores.
    ``kind`` is ``wall`` (nonempty supports) or ``void`` (pore / empty
    supports); placement height physics switches on this field.
    ``env_fingerprint`` is ``(support_symbols, distance_bins, side_label)``.
    ``tangent_basis`` is always set by shared classify for pose/orientation.
    ``clearance`` and ``nn_distance`` retain accessibility metadata:
    ``clearance`` is the per-element radius-subtracted probe clearance
    ``min(||probe - R_i|| - r_i)`` (Å), which also bounds void height
    intervals during placement, while ``nn_distance`` is the distance from
    the catalog anchor ``xyz`` to the nearest framework atom (0 Å for atop
    sites, centre-to-nearest-atom distance for voids).
    """

    xyz: np.ndarray
    normal: np.ndarray
    site_type: str
    slab_indices: tuple[int, ...]
    material_type: str
    site_source: str
    env_fingerprint: tuple
    nn_distance: float | None = None
    hollow_order: int | None = None
    symmetry_multiplicity: int | None = None
    clearance: float | None = None
    tangent_basis: np.ndarray | None = None
    kind: Literal["wall", "void"] | None = None

    def __post_init__(self) -> None:
        """Coerce array and sequence fields after initialization."""
        object.__setattr__(
            self, "slab_indices", tuple(int(i) for i in self.slab_indices)
        )
        resolved_kind = (
            site_kind_from_type_and_supports(self.site_type, self.slab_indices)
            if self.kind is None
            else self.kind
        )
        object.__setattr__(self, "kind", resolved_kind)
        xyz = np.asarray(self.xyz, dtype=float).reshape(3).copy()
        if not bool(np.all(np.isfinite(xyz))):
            raise ValueError(f"Site.xyz must be finite, got {self.xyz!r}")
        xyz.flags.writeable = False
        object.__setattr__(self, "xyz", xyz)
        normal = np.asarray(self.normal, dtype=float).reshape(3).copy()
        if not bool(np.all(np.isfinite(normal))):
            raise ValueError(f"Site.normal must be finite, got {self.normal!r}")
        nrm = float(np.linalg.norm(normal))
        if nrm > _VECTOR_NORM_EPS:
            normal /= nrm
        elif resolved_kind != "void":
            raise ValueError(
                f"Site.normal must be non-zero for wall sites, got {self.normal!r}"
            )
        normal.flags.writeable = False
        object.__setattr__(self, "normal", normal)
        if self.tangent_basis is not None:
            raw_tb = self.tangent_basis
            if (
                isinstance(raw_tb, np.ndarray)
                and raw_tb.dtype == np.float64
                and raw_tb.shape == (2, 3)
                and not raw_tb.flags.writeable
            ):
                tb = raw_tb
            else:
                tb = np.asarray(raw_tb, dtype=float).reshape(2, 3).copy()
                tb.flags.writeable = False
            object.__setattr__(self, "tangent_basis", tb)

    @property
    def z(self) -> float:
        """Cartesian z of the catalog anchor (support plane or pore centre)."""
        return float(self.xyz[2])


def _rounded_normal_key(normal: np.ndarray) -> tuple[float, float, float]:
    """Stable rounded normal tuple with ``-0.0`` canonicalized to ``+0.0``."""
    arr = np.asarray(normal, dtype=float).reshape(3)
    return (
        round(float(arr[0]), XYZ_HASH_DECIMALS) + 0.0,
        round(float(arr[1]), XYZ_HASH_DECIMALS) + 0.0,
        round(float(arr[2]), XYZ_HASH_DECIMALS) + 0.0,
    )


def site_sort_key(
    site: Site,
) -> tuple[float, float, float, str, float, float, float]:
    """Stable sort key: Cartesian xyz, site type string, then rounded normal."""
    xyz = np.asarray(site.xyz, dtype=float).reshape(3)
    return (
        float(xyz[0]),
        float(xyz[1]),
        float(xyz[2]),
        str(site.site_type),
        *_rounded_normal_key(site.normal),
    )


@dataclass
class SiteCandidateBatch:
    """Pre-anchored candidate sites from a plugin before shared record build.

    Every wall candidate carries exact geometric ``atom_indices`` and validated
    outward ``normals``; void candidates carry empty ``atom_indices`` and
    radius-subtracted ``clearances``. Optional ``support_positions`` stores
    exact shifted support coordinates in the anchor frame so 1×1 and skewed
    periodic cells avoid lossy MIC re-projection. Optional ``nn_distances``
    carries precomputed nearest-framework distances (e.g. from Voronoi).
    """

    vertices: np.ndarray
    source_hints: list[str]
    atom_indices: list[tuple[int, ...]]
    normals: np.ndarray
    clearances: np.ndarray
    accessibility_tree: "KDTree | None" = None
    accessibility_tree_margin: float | None = None
    support_positions: list[np.ndarray] | None = None
    nn_distances: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate parallel array shapes and sequence lengths."""
        self.vertices = np.asarray(self.vertices, dtype=float)
        if self.vertices.ndim == 1 and self.vertices.size == 0:
            self.vertices = self.vertices.reshape(0, 3)
        self.normals = np.asarray(self.normals, dtype=float)
        if self.normals.ndim == 1 and self.normals.size == 0:
            self.normals = self.normals.reshape(0, 3)
        self.clearances = np.asarray(self.clearances, dtype=float)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(
                "SiteCandidateBatch.vertices must have shape (n, 3), "
                f"got {self.vertices.shape}"
            )
        n = int(self.vertices.shape[0])
        if self.normals.shape != (n, 3):
            raise ValueError(
                f"SiteCandidateBatch.normals must have shape ({n}, 3), "
                f"got {self.normals.shape}"
            )
        if self.clearances.shape != (n,):
            raise ValueError(
                f"SiteCandidateBatch.clearances must have shape ({n},), "
                f"got {self.clearances.shape}"
            )
        if self.nn_distances is not None:
            self.nn_distances = np.asarray(self.nn_distances, dtype=float)
            if self.nn_distances.shape != (n,):
                raise ValueError(
                    f"SiteCandidateBatch.nn_distances must have shape ({n},), "
                    f"got {self.nn_distances.shape}"
                )
        for field_name, seq in (
            ("source_hints", self.source_hints),
            ("atom_indices", self.atom_indices),
            ("support_positions", self.support_positions),
        ):
            if seq is not None and len(seq) != n:
                raise ValueError(
                    f"SiteCandidateBatch.{field_name} length {len(seq)} != {n}"
                )


def is_ligand_site(site: Site, n_substrate: int) -> bool:
    """Return True when *site* indexes any pre-adsorbed ligand atom."""
    return any(int(idx) >= n_substrate for idx in site.slab_indices)


def empty_candidate_batch(
    *,
    accessibility_tree: "KDTree | None" = None,
    accessibility_tree_margin: float | None = None,
) -> SiteCandidateBatch:
    """Return an empty candidate batch."""
    return SiteCandidateBatch(
        vertices=np.empty((0, 3), dtype=float),
        source_hints=[],
        atom_indices=[],
        normals=np.empty((0, 3), dtype=float),
        clearances=np.empty(0, dtype=float),
        accessibility_tree=accessibility_tree,
        accessibility_tree_margin=accessibility_tree_margin,
        support_positions=[],
    )


def concat_candidate_batches(
    batches: Sequence[SiteCandidateBatch],
) -> SiteCandidateBatch:
    """Concatenate plugin batches preserving the richest accessibility tree."""
    if len(batches) == 1:
        return batches[0]
    non_empty = [b for b in batches if len(b.vertices) > 0]
    best_tree = None
    best_margin: float | None = None
    best_rank = float("-inf")
    for b in batches:
        if b.accessibility_tree is not None:
            rank = (
                float("-inf")
                if b.accessibility_tree_margin is None
                else float(b.accessibility_tree_margin)
            )
            if best_tree is None or rank > best_rank:
                best_tree = b.accessibility_tree
                best_margin = b.accessibility_tree_margin
                best_rank = rank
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
