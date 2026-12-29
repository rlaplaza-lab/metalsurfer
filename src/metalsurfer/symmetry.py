"""Equivalent adsorption sites via `spglib` (periodic cell or padded cluster-in-box).

Slab symmetry follows the 3D ASE supercell (not layer groups). `symmetry_tolerance`
is `symprec` for spglib and the Cartesian threshold for site matching.
"""

from __future__ import annotations

import math
import warnings
from itertools import product
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import spglib
from ase import Atoms
from scipy.spatial import KDTree
from threadpoolctl import threadpool_limits

from ._geom_pbc import (
    apply_reduced_basis_mic,
    frac_to_cart,
    project_out_normal,
    reciprocal_plane_spacings,
    resolve_reduced_periodic_basis,
    slab_normal,
    wrap_fractional,
)
from ._numeric_defaults import (
    BOUNDING_BOX_CELL_PAD_ANGSTROM,
    DEFAULT_SYMMETRY_TOLERANCE,
    FRAME_REF_ALIGNMENT_DOT_THRESHOLD,
    PERIODIC_OFFSET_DEDUP_DECIMALS,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
)
from ._utils import cell_has_volume, union_find_cluster

if TYPE_CHECKING:
    from .placement.site_types import Site


def _get_spglib_dataset(cell_tuple: Any, **kwargs: Any) -> Any:
    """Call ``spglib.get_symmetry_dataset`` without mutating global spglib state."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"spglib")
        return spglib.get_symmetry_dataset(cell_tuple, **kwargs)


# Cap peak RAM for the chunked matcher fallback: one float64 (chunk × n × 3) buffer.
_SYMMETRY_PAIR_CHUNK_BYTES = 16 * 1024 * 1024
# Prefer KDTree orbit matching once catalogs exceed this size.
_SYMMETRY_KDTREE_MIN_SITES = 32
_SYMPREC_FLOOR: float = 1e-5
_OH_MAX_POINT_GROUP_ORDER: int = 48
_CLUSTER_BOX_SYMPREC_MARGIN_SCALE: float = 8.0
_INERTIA_DEG_TOL_RADIUS_SCALE: float = 4.0
_CLUSTER_SHELL_PAIR_CAP: int = 24
_CLUSTER_DIR_POOL_CAP: int = 32
_SYMOP_IDENTITY_ATOL: float = 1e-9
_CLUSTER_DIR_COLLINEAR_EPS: float = 1e-3
_CLUSTER_DIR_ORTH_TOL: float = 1e-2
_SYMMETRY_KDTREE_MAX_IMAGE_SHELLS: int = 4


class _SymopKdtreeContext(NamedTuple):
    """Prebuilt reference cartesian coords and KDTree for one type-block."""

    n: int
    cart_ref_full: np.ndarray
    periodic: bool
    tree: KDTree
    b_red: np.ndarray | None = None
    pinv_b: np.ndarray | None = None


SymmetryMode = Literal["periodic", "cluster"]


class SymmetryAnalysisError(RuntimeError):
    """Raised when symmetry data is missing, invalid, or internal checks fail."""


class SymmetryAnalyzer:
    """Equivalent adsorption sites: periodic ASE cell, or cluster-in-box (see module doc)."""

    def __init__(
        self,
        atoms: Atoms,
        symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE,
        mode: SymmetryMode = "periodic",
    ):
        """Instantiate the symmetry analyzer.

        Parameters
        ----------
        atoms
            ASE Atoms object.
        symmetry_tolerance
            Tolerance for symmetry detection.
        mode
            Symmetry mode (``"periodic"`` or ``"cluster"``). Callers pass
            :func:`~metalsurfer.placement._material.symmetry_mode_for_material`;
            mode is never inferred from ``atoms.get_pbc()``.
        """
        if len(atoms) == 0:
            raise ValueError("SymmetryAnalyzer requires a non-empty Atoms object")
        if isinstance(symmetry_tolerance, bool):
            raise ValueError(
                f"symmetry_tolerance must be finite and positive, got {symmetry_tolerance!r}"
            )
        tol = float(symmetry_tolerance)
        if not math.isfinite(tol) or tol <= 0.0:
            raise ValueError(
                f"symmetry_tolerance must be finite and positive, got {symmetry_tolerance!r}"
            )
        self.atoms = atoms
        self.symmetry_tolerance = tol
        self.symprec = max(self.symmetry_tolerance, _SYMPREC_FLOOR)
        self.pbc = atoms.get_pbc()
        self.cell = np.asarray(atoms.get_cell(), dtype=float)
        self.positions = np.asarray(atoms.get_positions(), dtype=float)
        if not np.all(np.isfinite(self.positions)):
            raise ValueError("SymmetryAnalyzer requires finite atomic positions")
        self.numbers = np.array(atoms.get_atomic_numbers(), dtype=int)

        if mode == "cluster":
            self._mode: Literal["periodic", "cluster"] = "cluster"
        elif mode == "periodic":
            self._mode = "periodic"
        else:
            raise ValueError(f"mode must be 'periodic' or 'cluster', got {mode!r}")

        self._lattice: np.ndarray
        self._inv_lattice: np.ndarray
        self._fractional: np.ndarray
        self._cluster_com: np.ndarray | None = None
        self._slab_normal_cache: np.ndarray | None = None
        self._dataset: Any | None = None
        self._operations_frac: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._cart_rot_cache: dict[bytes, np.ndarray] = {}
        self._reduced_basis: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None

        self._prepare_lattice_and_fractional()

    def _prepare_lattice_and_fractional(self) -> None:
        if self._mode == "periodic":
            if not cell_has_volume(self.cell):
                raise ValueError(
                    "Periodic symmetry requires a valid 3x3 cell with non-zero volume"
                )
            self._lattice = self.cell.copy()
            self._inv_lattice = np.linalg.inv(self._lattice)
            self._fractional = self.positions @ self._inv_lattice
            self._reduced_basis = resolve_reduced_periodic_basis(
                self._lattice, self._symmetry_pbc()
            )
            return

        # Cluster: isotropic cubic box so cubic/icosahedral rotations are preserved.
        com = self.positions.mean(axis=0)
        rel = self.positions - com
        margin = max(
            _CLUSTER_BOX_SYMPREC_MARGIN_SCALE * self.symprec,
            BOUNDING_BOX_CELL_PAD_ANGSTROM,
        )
        radii = np.linalg.norm(rel, axis=1)
        half_scalar = float(np.max(radii)) + margin
        half = np.full(3, half_scalar, dtype=float)
        self._cluster_com = com
        self._lattice = np.diag(2.0 * half)
        self._inv_lattice = np.linalg.inv(self._lattice)
        self._fractional = (rel @ self._inv_lattice) + 0.5
        if len(self.positions) >= 2:
            self._maybe_align_rotated_cluster_box(rel, radii, half_scalar)

    def _try_spglib_dataset(
        self, lattice: np.ndarray, fractional: np.ndarray
    ) -> Any | None:
        try:
            return _get_spglib_dataset(
                (lattice, fractional, self.numbers),
                symprec=self.symprec,
            )
        except spglib.SpglibError:
            return None

    def _collect_shell_directions(
        self, shell_pts: np.ndarray, dirs_out: list[np.ndarray]
    ) -> None:
        pool: list[np.ndarray] = []
        if len(shell_pts) >= 2:
            p0 = shell_pts[0]
            others = shell_pts[1:]
            order = np.argsort(np.linalg.norm(others - p0, axis=1), kind="stable")
            for other in others[order[:_CLUSTER_SHELL_PAIR_CAP]]:
                pool.extend((p0 + other, p0 - other))
        pool.extend(shell_pts)
        for v in pool:
            nrm = float(np.linalg.norm(v))
            if nrm <= self.symprec:
                continue
            u = v / nrm
            if any(
                abs(float(np.dot(u, d))) > 1.0 - _CLUSTER_DIR_COLLINEAR_EPS
                for d in dirs_out
            ):
                continue
            dirs_out.append(u)
            if len(dirs_out) >= _CLUSTER_DIR_POOL_CAP:
                break

    @staticmethod
    def _orthonormal_frames_from_directions(
        dirs: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Build candidate right-handed frames from nearly-orthogonal direction pairs."""
        if len(dirs) < 2:
            return []
        mat = np.asarray(dirs, dtype=float)
        dots = np.abs(mat @ mat.T)
        np.fill_diagonal(dots, np.inf)
        orth_mask = np.triu(dots < _CLUSTER_DIR_ORTH_TOL, k=1)
        oi, oj = np.nonzero(orth_mask)
        has_orth = np.any(orth_mask | orth_mask.T, axis=1)
        fb_i = np.nonzero(~has_orth)[0]
        fb_j = (
            np.argmin(dots[fb_i], axis=1) if len(fb_i) > 0 else np.empty(0, dtype=int)
        )
        pair_i = np.concatenate([oi, fb_i])
        pair_j = np.concatenate([oj, fb_j])
        frames: list[np.ndarray] = []
        for i, j in zip(pair_i.tolist(), pair_j.tolist(), strict=True):
            u1, raw_u2 = mat[i], mat[j]
            v2 = raw_u2 - float(np.dot(raw_u2, u1)) * u1
            n2 = float(np.linalg.norm(v2))
            if n2 > _CLUSTER_DIR_COLLINEAR_EPS:
                u2 = v2 / n2
                frames.append(np.column_stack([u1, u2, np.cross(u1, u2)]))
        return frames

    def _cluster_alignment_candidates(
        self, rel: np.ndarray, radii: np.ndarray
    ) -> list[np.ndarray]:
        candidates: list[np.ndarray] = []
        r2 = np.einsum("ij,ij->i", rel, rel)
        inertia = float(np.sum(r2)) * np.eye(3) - rel.T @ rel
        evals, evecs = np.linalg.eigh(inertia)
        r_max = float(np.max(radii))
        evals_norm = evals / max(len(rel), 1)
        deg_tol = max(
            self.symprec, _INERTIA_DEG_TOL_RADIUS_SCALE * r_max * self.symprec
        )
        if float(evals_norm[-1] - evals_norm[0]) > deg_tol:
            q_in = evecs.copy()
            if float(np.linalg.det(q_in)) < 0.0:
                q_in[:, 2] *= -1.0
            candidates.append(q_in)

        has_degeneracy = (
            float(evals_norm[1] - evals_norm[0]) <= deg_tol
            or float(evals_norm[2] - evals_norm[1]) <= deg_tol
        )
        if not (has_degeneracy and r_max > self.symprec):
            return candidates

        dirs: list[np.ndarray] = []
        self._collect_shell_directions(rel[radii >= r_max - self.symprec], dirs)
        if len(dirs) < 2:
            # Prolate symmetric-top clusters can have 1-2 collinear outer atoms:
            # project orthogonal to the unique inertia axis to recover equatorial axes.
            d01 = float(evals_norm[1] - evals_norm[0])
            d12 = float(evals_norm[2] - evals_norm[1])
            u_axis = evecs[:, 2 if d01 <= d12 else 0]
            u_norm = float(np.linalg.norm(u_axis))
            if u_norm > self.symprec:
                u_unit = u_axis / u_norm
                self._collect_shell_directions(u_unit.reshape(1, 3), dirs)
                perp = project_out_normal(rel, u_unit)
                perp_r = np.linalg.norm(perp, axis=1)
                max_pr = float(np.max(perp_r)) if len(perp_r) > 0 else 0.0
                perp_shell = (
                    perp[perp_r >= max_pr - self.symprec]
                    if max_pr > self.symprec
                    else np.empty((0, 3), dtype=float)
                )
                self._collect_shell_directions(perp_shell, dirs)
        candidates.extend(self._orthonormal_frames_from_directions(dirs))
        return candidates

    def _maybe_align_rotated_cluster_box(
        self, rel: np.ndarray, radii: np.ndarray, half_scalar: float
    ) -> None:
        """Align the cubic cluster box with intrinsic axes when an arbitrary rotation hid symmetry."""
        ds_base = self._try_spglib_dataset(self._lattice, self._fractional)
        if ds_base is None:
            return
        self._dataset = ds_base
        best_ops = len(ds_base.rotations)
        if best_ops >= _OH_MAX_POINT_GROUP_ORDER:
            return

        box_len = 2.0 * half_scalar
        for q_mat in self._cluster_alignment_candidates(rel, radii):
            lat_q = box_len * q_mat.T
            inv_q = q_mat / box_len
            frac_q = (rel @ inv_q) + 0.5
            ds_q = self._try_spglib_dataset(lat_q, frac_q)
            if ds_q is None or len(ds_q.rotations) <= best_ops:
                continue
            best_ops = len(ds_q.rotations)
            self._lattice = lat_q
            self._inv_lattice = inv_q
            self._fractional = frac_q
            self._dataset = ds_q
            if best_ops >= _OH_MAX_POINT_GROUP_ORDER:
                break

    def _ensure_dataset(self) -> Any:
        if self._dataset is not None:
            return self._dataset
        cell_tuple = (
            self._lattice,
            self._fractional,
            self.numbers,
        )
        try:
            self._dataset = _get_spglib_dataset(
                cell_tuple,
                symprec=self.symprec,
            )
        except spglib.SpglibError as exc:
            det = float(np.linalg.det(self._lattice))
            raise SymmetryAnalysisError(
                f"spglib.get_symmetry_dataset failed: {exc} "
                f"(mode={self._mode}, n_atoms={len(self.numbers)}, "
                f"pbc={np.asarray(self.pbc, dtype=bool).tolist()}, det={det:.6g}, "
                f"symprec={self.symprec})"
            ) from exc
        if self._dataset is None:
            raise SymmetryAnalysisError("spglib.get_symmetry_dataset returned None")
        return self._dataset

    def _frac_ops_from_dataset(self) -> list[tuple[np.ndarray, np.ndarray]]:
        if self._operations_frac is not None:
            return self._operations_frac
        ds = self._ensure_dataset()
        rots = np.asarray(ds.rotations, dtype=float)
        trans = np.asarray(ds.translations, dtype=float)
        ops: list[tuple[np.ndarray, np.ndarray]] = []
        cluster_center = np.full(3, 0.5, dtype=float)
        for i in range(len(rots)):
            r_i = rots[i]
            t_i = trans[i]
            if self._mode == "cluster":
                # Unwrap spglib's box-origin translation so the point-group op
                # fixes the cluster COM at 0.5 without modular box wrapping.
                t_i = t_i - np.rint(cluster_center @ r_i.T + t_i - cluster_center)
            ops.append((r_i, t_i))
        self._operations_frac = ops
        return self._operations_frac

    def _symmetry_pbc(self) -> np.ndarray:
        """Per-axis periodicity used for site–site MIC folding (3D in periodic, none in cluster)."""
        return np.full(3, self._mode == "periodic", dtype=bool)

    def _cart_to_frac(self, cart: np.ndarray) -> np.ndarray:
        """Convert Cartesian coordinates to fractional in spglib's frame."""
        arr = np.asarray(cart, dtype=float)
        if self._mode == "cluster" and self._cluster_com is not None:
            return ((arr - self._cluster_com) @ self._inv_lattice) + 0.5
        return arr @ self._inv_lattice

    def _wrap_frac(self, frac: np.ndarray) -> np.ndarray:
        """Wrap fractional coordinates into ``[0, 1)`` in periodic mode only."""
        if self._mode == "cluster":
            return np.asarray(frac, dtype=float)
        return wrap_fractional(frac, np.array([True, True, True], dtype=bool))

    def _apply_frac_symop(
        self, frac_row: np.ndarray, R: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Apply r' = r @ R.T + t for row vectors (matches spglib Python examples)."""
        return frac_row @ R.T + t

    def _mic_cart_sep(self, fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
        """Cartesian MIC of *fa* minus *fb* under :meth:`_symmetry_pbc`."""
        delta_cart = frac_to_cart(
            np.asarray(fa, dtype=float) - np.asarray(fb, dtype=float),
            self._lattice,
        )
        if self._reduced_basis is None or delta_cart.size == 0:
            return delta_cart
        if delta_cart.ndim == 1:
            return apply_reduced_basis_mic(
                delta_cart.reshape(1, 3), self._reduced_basis
            )[0]
        return apply_reduced_basis_mic(
            delta_cart.reshape(-1, 3), self._reduced_basis
        ).reshape(delta_cart.shape)

    def _slab_normal(self) -> np.ndarray:
        """Return unit normal from lattice a × b (slab plane)."""
        if self._slab_normal_cache is not None:
            return self._slab_normal_cache
        n_hat = slab_normal(self._lattice)
        self._slab_normal_cache = n_hat
        return n_hat

    def _within_match_tolerance(self, sep: np.ndarray, planar: bool) -> np.ndarray:
        """Return whether *sep* lies inside ``symmetry_tolerance`` (in-plane and normal if planar)."""
        arr = np.asarray(sep, dtype=float)
        tol = self.symmetry_tolerance
        if not planar:
            return np.linalg.norm(arr, axis=-1) < tol
        n = self._slab_normal()
        along = arr @ n
        in_plane = arr - along[..., None] * n
        return (np.linalg.norm(in_plane, axis=-1) < tol) & (np.abs(along) < tol)

    def _apply_cart_rot_to_normals(
        self, normals: np.ndarray, R: np.ndarray
    ) -> np.ndarray:
        """Transform Cartesian row-vector normals under fractional rotation *R*."""
        r_arr = np.asarray(R, dtype=float)
        key = r_arr.tobytes()
        rot_cart_row = self._cart_rot_cache.get(key)
        if rot_cart_row is None:
            rot_cart_row = self._inv_lattice @ r_arr.T @ self._lattice
            self._cart_rot_cache[key] = rot_cart_row
        return np.asarray(normals, dtype=float) @ rot_cart_row

    @staticmethod
    def _normals_compatible(
        rot_normals: np.ndarray, target_normals: np.ndarray
    ) -> np.ndarray:
        """Check normal alignment (dot > 0.95, ~18°) when both sites carry normals."""
        rn_norm = np.linalg.norm(rot_normals, axis=-1)
        tn_norm = np.linalg.norm(target_normals, axis=-1)
        both_valid = (rn_norm > SURFACE_NORMAL_FALLBACK_NORM_EPS) & (
            tn_norm > SURFACE_NORMAL_FALLBACK_NORM_EPS
        )
        dots = np.einsum("...i,...i->...", rot_normals, target_normals)
        denom = np.where(both_valid, rn_norm * tn_norm, 1.0)
        return (~both_valid) | ((dots / denom) > FRAME_REF_ALIGNMENT_DOT_THRESHOLD)

    def _orbit_connectivity(
        self,
        frac_pts: np.ndarray,
        frac_ops: list[tuple[np.ndarray, np.ndarray]],
        source: int,
        targets: list[int],
        planar: bool,
        *,
        normals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return whether each target is an image of *source* under some symmetry op."""
        if not targets or not frac_ops:
            return np.zeros(len(targets), dtype=bool)
        frac_source = np.asarray(frac_pts[source], dtype=float)
        target_idx = np.asarray(targets, dtype=int)
        frac_targets = np.asarray(frac_pts, dtype=float)[target_idx]
        connected = np.zeros(len(targets), dtype=bool)
        src_normal = None if normals is None else normals[source]
        check_normals = (
            src_normal is not None
            and float(np.linalg.norm(src_normal)) > SURFACE_NORMAL_FALLBACK_NORM_EPS
        )
        tgt_normals = (
            normals[target_idx] if check_normals and normals is not None else None
        )
        r_all = np.asarray([op[0] for op in frac_ops], dtype=float)
        t_all = np.asarray([op[1] for op in frac_ops], dtype=float)
        moved_all = (r_all @ frac_source) + t_all
        n_ops = len(frac_ops)
        bytes_per_op = max(len(targets) * 3 * np.dtype(np.float64).itemsize, 1)
        op_chunk = max(1, min(n_ops, _SYMMETRY_PAIR_CHUNK_BYTES // bytes_per_op))
        for m0 in range(0, n_ops, op_chunk):
            m1 = min(n_ops, m0 + op_chunk)
            rem = np.nonzero(~connected)[0]
            sep = self._mic_cart_sep(
                moved_all[m0:m1, None, :], frac_targets[None, rem, :]
            )
            ok_mat = self._within_match_tolerance(sep, planar)
            if check_normals and src_normal is not None and tgt_normals is not None:
                op_hits, rem_hits = np.nonzero(ok_mat)
                if op_hits.size > 0:
                    rem_norms = tgt_normals[rem]
                    for loc_m in np.unique(op_hits):
                        cols = rem_hits[op_hits == loc_m]
                        rot_n = self._apply_cart_rot_to_normals(
                            src_normal, frac_ops[m0 + int(loc_m)][0]
                        )
                        compat = self._normals_compatible(
                            np.broadcast_to(rot_n, (len(cols), 3)), rem_norms[cols]
                        )
                        connected[rem[cols[compat]]] = True
            else:
                connected[rem] |= np.any(ok_mat, axis=0)
            if bool(connected.all()):
                break
        return connected

    def _partition_component_into_orbits(
        self,
        frac_pts: np.ndarray,
        frac_ops: list[tuple[np.ndarray, np.ndarray]],
        comp: list[int],
        planar: bool,
        *,
        normals: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Partition a component into representative-anchored orbits.

        Every member in an emitted orbit maps directly from ``rep = min(orbit)``
        under some symmetry op within position and normal tolerance, preventing
        transitive union-find chaining drift by construction.
        """
        remaining = sorted(comp)
        if len(remaining) < 2:
            return [remaining] if remaining else []
        orbits: list[list[int]] = []
        while remaining:
            rep = remaining[0]
            others = remaining[1:]
            if not others:
                orbits.append([rep])
                break
            connected = self._orbit_connectivity(
                frac_pts, frac_ops, rep, others, planar, normals=normals
            )
            orbit = [rep]
            next_remaining: list[int] = []
            for idx, is_conn in zip(others, connected, strict=True):
                if bool(is_conn):
                    orbit.append(idx)
                else:
                    next_remaining.append(idx)
            orbits.append(orbit)
            remaining = next_remaining
        return orbits

    def _build_orbit_output(
        self,
        sites: list[Site],
        orbits: list[list[int]],
    ) -> list[Site]:
        # Imported lazily: `placement` imports `symmetry` at module scope, so a
        # top-level import here would create a circular import.
        from .placement.site_types import with_symmetry

        out: list[Site] = []
        for idxs in orbits:
            rep = min(idxs)
            equiv_xyz = tuple(tuple(float(v) for v in sites[k].xyz) for k in idxs)
            out.append(
                with_symmetry(
                    sites[rep],
                    symmetry_multiplicity=len(idxs),
                    symmetry_equivalent_sites=equiv_xyz,
                )
            )
        return out

    @staticmethod
    def _non_identity_ops(
        frac_ops: list[tuple[np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Filter out identity ops (modulo integer lattice shifts) in one vectorized pass."""
        if not frac_ops:
            return []
        r_all = np.asarray([op[0] for op in frac_ops], dtype=float)
        t_all = np.asarray([op[1] for op in frac_ops], dtype=float)
        r_id = np.all(
            np.abs(r_all - np.eye(3, dtype=float)) <= _SYMOP_IDENTITY_ATOL, axis=(1, 2)
        )
        t_id = np.all(np.abs(t_all - np.rint(t_all)) <= _SYMOP_IDENTITY_ATOL, axis=1)
        keep = ~(r_id & t_id)
        return [op for op, is_non_id in zip(frac_ops, keep, strict=True) if is_non_id]

    @staticmethod
    def _site_orbit_block_key(site: Site) -> tuple[str, int, tuple[str, ...]]:
        """Block symmetry orbits by site type, hollow order, and support chemistry."""
        fp = site.env_fingerprint
        supp_syms: tuple[str, ...] = (
            tuple(str(x) for x in fp[0])
            if isinstance(fp, tuple) and len(fp) >= 1 and isinstance(fp[0], tuple)
            else ()
        )
        return (str(site.site_type), int(site.hollow_order or 0), supp_syms)

    @staticmethod
    def _site_normals_array(sorted_sites: list[Site]) -> np.ndarray:
        return np.array(
            [
                np.zeros(3, dtype=float)
                if s.kind == "void" or str(s.site_type) == "pore"
                else np.asarray(s.normal, dtype=float).reshape(3)
                for s in sorted_sites
            ],
            dtype=float,
        )

    def _collect_block_merge_pairs(
        self,
        frac_pts: np.ndarray,
        site_normals: np.ndarray,
        non_id_ops: list[tuple[np.ndarray, np.ndarray]],
        block_indices: list[int],
        planar: bool,
    ) -> list[tuple[int, int]]:
        """Find global merge pairs within one site-type block."""
        if len(block_indices) < 2:
            return []
        idx = np.asarray(block_indices, dtype=int)
        sub_frac = frac_pts[idx]
        raw_normals = site_normals[idx]
        sub_normals = raw_normals if bool(np.any(raw_normals)) else None
        kdtree_ctx = (
            self._symop_kdtree_context(sub_frac, planar)
            if len(sub_frac) >= _SYMMETRY_KDTREE_MIN_SITES
            else None
        )
        pairs_out: list[tuple[int, int]] = []
        for R, t in non_id_ops:
            pairs = (
                self._symop_match_pairs_kdtree(
                    sub_frac, R, t, planar, kdtree_ctx=kdtree_ctx, normals=sub_normals
                )
                if kdtree_ctx is not None
                else self._symop_match_pairs_dense(
                    sub_frac, R, t, planar, normals=sub_normals
                )
            )
            pairs_out.extend((int(idx[int(li)]), int(idx[int(lj)])) for li, lj in pairs)
        return pairs_out

    def analyze_site_symmetry(
        self,
        sites: list[Site],
        planar: bool | None = None,
    ) -> list[Site]:
        """Group equivalent adsorption sites using spglib operations and union-find.

        Returned sites carry multiplicity and equivalent-site coordinates.
        Grouping is blocked by ``(site_type, hollow_order, support_species)``;
        ``site_source`` (topology / Voronoi / rolling_probe) does not affect
        orbits. The identity operation never merges distinct sites.

        Parameters
        ----------
        sites
            List of adsorption sites to analyze (typically the clustered catalog).
        planar
            When true, match in the slab plane and still require the
            slab-normal separation to lie inside ``symmetry_tolerance``.
        """
        if not sites:
            return []

        # Cap BLAS/OpenMP workers: after PyTorch/CUDA init, threaded norms on
        # orbit distance buffers can deadlock or thrash.
        from .placement.site_types import site_sort_key

        with threadpool_limits(limits=1):
            sorted_sites = sorted(sites, key=site_sort_key)
            cart_arr = np.asarray([s.xyz for s in sorted_sites], dtype=float).reshape(
                -1, 3
            )
            if not np.all(np.isfinite(cart_arr)):
                raise ValueError("Site coordinates must be finite")
            if planar is None:
                if self._mode == "cluster":
                    planar = False
                else:
                    heights = cart_arr @ self._slab_normal()
                    planar = bool(float(np.ptp(heights)) < self.symmetry_tolerance)
            frac_ops = self._frac_ops_from_dataset()
            non_id_ops = self._non_identity_ops(frac_ops)
            n = len(sorted_sites)
            if not non_id_ops or n < 2:
                return self._build_orbit_output(sorted_sites, [[i] for i in range(n)])

            frac_pts = self._wrap_frac(self._cart_to_frac(cart_arr))
            site_normals = self._site_normals_array(sorted_sites)
            has_any_normals = bool(np.any(site_normals))
            # Block-diagonal by (site_type, hollow_order, support_species).
            blocks: dict[tuple[str, int, tuple[str, ...]], list[int]] = {}
            for i, site in enumerate(sorted_sites):
                blocks.setdefault(self._site_orbit_block_key(site), []).append(i)
            merge_pairs: list[tuple[int, int]] = []
            for block_indices in blocks.values():
                merge_pairs.extend(
                    self._collect_block_merge_pairs(
                        frac_pts, site_normals, non_id_ops, block_indices, bool(planar)
                    )
                )

            components = union_find_cluster(n, merge_pairs)
            orbits: list[list[int]] = []
            orbit_normals = site_normals if has_any_normals else None
            for comp in sorted(components, key=min):
                orbits.extend(
                    self._partition_component_into_orbits(
                        frac_pts,
                        non_id_ops,
                        comp,
                        bool(planar),
                        normals=orbit_normals,
                    )
                )
            orbits.sort(key=min)
            return self._build_orbit_output(sorted_sites, orbits)

    def _symop_kdtree_context(
        self, frac_pts: np.ndarray, planar: bool
    ) -> _SymopKdtreeContext | None:
        """Build cartesian reference frames and a KDTree once per type-block."""
        n = int(len(frac_pts))
        n_hat = self._slab_normal() if planar else None
        cart_ref_full = frac_to_cart(frac_pts, self._lattice)
        basis_entry = self._reduced_basis
        if basis_entry is None:
            cart_ref = (
                project_out_normal(cart_ref_full, n_hat)
                if n_hat is not None
                else cart_ref_full
            )
            return _SymopKdtreeContext(n, cart_ref_full, False, KDTree(cart_ref))

        b_red, pinv_b, corr_cart, _ = basis_entry
        cart_ref = cart_ref_full - np.floor(cart_ref_full @ pinv_b) @ b_red
        if n_hat is not None:
            cart_ref = project_out_normal(cart_ref, n_hat)
        tol_3d = max(0.0, float(self.symmetry_tolerance)) * (
            float(np.sqrt(2.0)) if planar else 1.0
        )
        spacings = reciprocal_plane_spacings(b_red)
        if np.all(tol_3d <= spacings):
            offsets = corr_cart
        else:
            n_imgs = [
                max(1, int(math.ceil(tol_3d / float(sp))))
                if np.isfinite(sp) and sp > 0.0
                else 1
                for sp in spacings
            ]
            if max(n_imgs, default=0) > _SYMMETRY_KDTREE_MAX_IMAGE_SHELLS:
                return None
            offsets = (
                np.asarray(list(product(*(range(-k, k + 1) for k in n_imgs))), float)
                @ b_red
            )
        if n_hat is not None:
            offsets = project_out_normal(offsets, n_hat)
            _, uniq_idx = np.unique(
                np.round(offsets, decimals=PERIODIC_OFFSET_DEDUP_DECIMALS) + 0.0,
                axis=0,
                return_index=True,
            )
            offsets = offsets[np.sort(uniq_idx)]
        return _SymopKdtreeContext(
            n,
            cart_ref_full,
            True,
            KDTree((cart_ref[None, :, :] + offsets[:, None, :]).reshape(-1, 3)),
            b_red,
            pinv_b,
        )

    def _symop_match_pairs_kdtree(
        self,
        frac_pts: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        planar: bool,
        *,
        kdtree_ctx: _SymopKdtreeContext | None = None,
        normals: np.ndarray | None = None,
    ) -> list[tuple[int, int]]:
        """KDTree matching of transformed sites onto the catalog."""
        if kdtree_ctx is None:
            kdtree_ctx = self._symop_kdtree_context(frac_pts, planar)
            if kdtree_ctx is None:
                return self._symop_match_pairs_dense(
                    frac_pts, R, t, planar, normals=normals
                )
        n = kdtree_ctx.n
        tol = float(self.symmetry_tolerance)
        cart_ref_full = kdtree_ctx.cart_ref_full
        tree = kdtree_ctx.tree
        transformed = self._apply_frac_symop(frac_pts, R, t)
        cart_query_full = frac_to_cart(transformed, self._lattice)
        cart_query = (
            cart_query_full
            - np.floor(cart_query_full @ kdtree_ctx.pinv_b) @ kdtree_ctx.b_red
            if kdtree_ctx.b_red is not None and kdtree_ctx.pinv_b is not None
            else cart_query_full
        )
        if planar:
            cart_query = project_out_normal(cart_query, self._slab_normal())

        hits = tree.query_ball_point(cart_query, r=tol)
        cand_pairs = [
            (i, j)
            for i, js in enumerate(hits)
            for j in {int(h) % n for h in js}
            if j != i
        ]
        if not cand_pairs:
            return []
        pair_arr = np.asarray(cand_pairs, dtype=int)
        idx_i, idx_j = pair_arr[:, 0], pair_arr[:, 1]
        if kdtree_ctx.periodic:
            sep = self._mic_cart_sep(transformed[idx_i], frac_pts[idx_j])
        else:
            sep = cart_query_full[idx_i] - cart_ref_full[idx_j]
        keep = np.asarray(self._within_match_tolerance(sep, planar), dtype=bool)
        if normals is not None:
            rot_n = self._apply_cart_rot_to_normals(normals[idx_i], R)
            keep &= self._normals_compatible(rot_n, normals[idx_j])
        return [cand_pairs[k] for k in np.nonzero(keep)[0].tolist()]

    def _symop_match_pairs_dense(
        self,
        frac_pts: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        planar: bool,
        *,
        normals: np.ndarray | None = None,
    ) -> list[tuple[int, int]]:
        """Row-chunked dense MIC matcher for small catalogs."""
        n = int(len(frac_pts))
        if n < 2:
            return []
        per_col = n * 3 * np.dtype(np.float64).itemsize
        chunk = max(1, min(n, _SYMMETRY_PAIR_CHUNK_BYTES // max(per_col, 1)))
        transformed = self._apply_frac_symop(frac_pts, R, t)
        rot_n = None if normals is None else self._apply_cart_rot_to_normals(normals, R)
        pairs: list[tuple[int, int]] = []
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            sep = self._mic_cart_sep(transformed[i0:i1, None, :], frac_pts[None, :, :])
            match = self._within_match_tolerance(sep, planar)
            if rot_n is not None and normals is not None:
                match &= self._normals_compatible(
                    rot_n[i0:i1, None, :], normals[None, :, :]
                )
            rows, cols = np.nonzero(match)
            pairs.extend(
                (i0 + r_off, j)
                for r_off, j in zip(rows.tolist(), cols.tolist(), strict=True)
                if i0 + r_off != j
            )
        return pairs
