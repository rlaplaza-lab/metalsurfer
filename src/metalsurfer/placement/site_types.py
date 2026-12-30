"""Typed adsorption site records."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._constants import _VECTOR_NORM_EPS, _XYZ_HASH_DECIMALS

if TYPE_CHECKING:
    from scipy.spatial import KDTree

__all__ = [
    "Site",
    "SiteCandidateBatch",
    "_rounded_normal_key",
    "empty_candidate_batch",
    "is_ligand_site",
    "site_kind_from_type_and_supports",
    "site_sort_key",
    "with_symmetry",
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
    symmetry_equivalent_sites: tuple | None = None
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
        if self.symmetry_equivalent_sites is not None:
            object.__setattr__(
                self,
                "symmetry_equivalent_sites",
                tuple(self.symmetry_equivalent_sites),
            )
        if self.tangent_basis is not None:
            tb = np.asarray(self.tangent_basis, dtype=float).reshape(2, 3).copy()
            tb.flags.writeable = False
            object.__setattr__(self, "tangent_basis", tb)

    @property
    def xy(self) -> np.ndarray:
        """Cartesian xy of the catalog anchor (support plane or pore centre)."""
        return self.xyz[:2].copy()

    @property
    def z(self) -> float:
        """Cartesian z of the catalog anchor (support plane or pore centre)."""
        return float(self.xyz[2])


def _rounded_normal_key(normal: np.ndarray) -> tuple[float, float, float]:
    """Stable rounded normal tuple with ``-0.0`` canonicalized to ``+0.0``."""
    arr = np.asarray(normal, dtype=float).reshape(3)
    return (
        round(float(arr[0]), _XYZ_HASH_DECIMALS) + 0.0,
        round(float(arr[1]), _XYZ_HASH_DECIMALS) + 0.0,
        round(float(arr[2]), _XYZ_HASH_DECIMALS) + 0.0,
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


def with_symmetry(
    site: Site,
    *,
    symmetry_multiplicity: int,
    symmetry_equivalent_sites: tuple,
) -> Site:
    """Return a copy of *site* with symmetry orbit metadata.

    Parameters
    ----------
    site
        :class:`Site` to copy.
    symmetry_multiplicity
        Multiplicity of the symmetry orbit.
    symmetry_equivalent_sites
        Tuple of equivalent site xyz positions.
    """
    return replace(
        site,
        symmetry_multiplicity=int(symmetry_multiplicity),
        symmetry_equivalent_sites=tuple(symmetry_equivalent_sites),
    )


@dataclass
class SiteCandidateBatch:
    """Pre-anchored candidate sites from a plugin before shared record build.

    Every wall candidate carries exact geometric ``atom_indices`` and validated
    outward ``normals``; void candidates carry empty ``atom_indices`` and
    radius-subtracted ``clearances``. Optional ``support_positions`` stores
    exact shifted support coordinates in the anchor frame so 1×1 and skewed
    periodic cells avoid lossy MIC re-projection.
    """

    vertices: np.ndarray
    source_hints: list[str]
    atom_indices: list[tuple[int, ...]]
    normals: np.ndarray
    clearances: np.ndarray
    accessibility_tree: "KDTree | None" = None
    accessibility_tree_margin: float | None = None
    support_positions: list[np.ndarray] | None = None

    def __post_init__(self) -> None:
        """Validate parallel array shapes and sequence lengths."""
        self.vertices = np.array(self.vertices, dtype=float, copy=True)
        if self.vertices.ndim == 1 and self.vertices.size == 0:
            self.vertices = self.vertices.reshape(0, 3)
        self.normals = np.array(self.normals, dtype=float, copy=True)
        if self.normals.ndim == 1 and self.normals.size == 0:
            self.normals = self.normals.reshape(0, 3)
        self.clearances = np.array(self.clearances, dtype=float, copy=True)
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
