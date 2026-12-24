"""Equivalent adsorption sites via `spglib` (periodic cell or padded cluster-in-box).

Slab symmetry follows the 3D ASE supercell (not layer groups). `symmetry_tolerance`
is `symprec` for spglib and the Cartesian threshold for site matching.
"""

from __future__ import annotations

import hashlib
import math
from itertools import product
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import spglib
import spglib.error as _spglib_error_module
from ase import Atoms
from scipy.spatial import KDTree
from threadpoolctl import threadpool_limits

from ._geom_pbc import (
    _cached_reduced_periodic_basis,
    frac_to_cart,
    minimum_image_cartesian_delta,
    project_out_normal,
    reciprocal_plane_spacings,
    slab_normal,
    wrap_fractional,
)
from ._numeric_defaults import (
    BOUNDING_BOX_CELL_PAD_ANGSTROM,
    DEFAULT_SYMMETRY_TOLERANCE,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
    XYZ_HASH_DECIMALS,
)
from ._utils import cell_has_volume, union_find_cluster

if TYPE_CHECKING:
    from .placement.site_types import Site

# Opt into the new spglib error handling (raises SpglibError instead of
# returning None) and suppress the DeprecationWarning it would emit otherwise.
_spglib_error_module.OLD_ERROR_HANDLING = False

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
_NORMAL_COMPAT_DOT_MIN: float = 0.95
_CLUSTER_DIR_COLLINEAR_EPS: float = 1e-3
_CLUSTER_DIR_ORTH_TOL: float = 1e-2
_SYMMETRY_KDTREE_MAX_IMAGE_SHELLS: int = 4
_SYMMETRY_OFFSET_DEDUP_DECIMALS: int = 9
_INTRINSIC_TRANS_ATOL: float = 1e-6
_MAX_CRYSTALLOGRAPHIC_ORDER: int = 6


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
        *,
        angle_tolerance: float | None = None,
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
        angle_tolerance
            Optional angle tolerance.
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
        self._angle_tolerance = angle_tolerance
        self.pbc = atoms.get_pbc()
        self.cell = np.asarray(atoms.get_cell(), dtype=float)
        self.positions = np.asarray(atoms.get_positions(), dtype=float)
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
        self._cluster_half: np.ndarray | None = None
        self._slab_normal_cache: np.ndarray | None = None
        self._dataset: Any | None = None
        self._operations_frac: list[tuple[np.ndarray, np.ndarray]] | None = None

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
        self._cluster_half = half
        self._lattice = np.diag(2.0 * half)
        self._inv_lattice = np.linalg.inv(self._lattice)
        self._fractional = (rel @ self._inv_lattice) + 0.5
        if len(self.positions) >= 4:
            self._maybe_align_rotated_cluster_box(rel, radii, half_scalar)

    def _maybe_align_rotated_cluster_box(
        self, rel: np.ndarray, radii: np.ndarray, half_scalar: float
    ) -> None:
        """Align the cubic cluster box with intrinsic axes when an arbitrary rotation hid symmetry."""
        try:
            ds_base = spglib.get_symmetry_dataset(
                (self._lattice, self._fractional, self.numbers),  # type: ignore[arg-type]
                **self._spglib_kwargs(),
            )
        except spglib.SpglibError:
            return
        if ds_base is None:
            return
        self._dataset = ds_base
        best_ops = len(ds_base.rotations)
        if best_ops >= _OH_MAX_POINT_GROUP_ORDER:
            return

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

        def _collect_shell_directions(
            shell_pts: np.ndarray, dirs_out: list[np.ndarray]
        ) -> None:
            pool: list[np.ndarray] = []
            if len(shell_pts) >= 2:
                p0 = shell_pts[0]
                others = shell_pts[1:]
                order = np.argsort(np.linalg.norm(others - p0, axis=1), kind="stable")
                for other in others[order[:_CLUSTER_SHELL_PAIR_CAP]]:
                    pool.append(p0 + other)
                    pool.append(p0 - other)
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

        if has_degeneracy and r_max > self.symprec:
            outer = rel[radii >= r_max - self.symprec]
            dirs: list[np.ndarray] = []
            _collect_shell_directions(outer, dirs)
            if len(dirs) < 2:
                # Prolate symmetric-top clusters can have 1-2 collinear outer
                # atoms (e.g. elongated D4h bipyramid / tall C4v pyramid).
                # Project orthogonal to the unique inertia axis to recover
                # equatorial directions.
                d01 = float(evals_norm[1] - evals_norm[0])
                d12 = float(evals_norm[2] - evals_norm[1])
                unique_col = 2 if d01 <= d12 else 0
                u_axis = evecs[:, unique_col]
                u_norm = float(np.linalg.norm(u_axis))
                if u_norm > self.symprec:
                    u_axis = u_axis / u_norm
                    if not any(
                        abs(float(np.dot(u_axis, d))) > 1.0 - _CLUSTER_DIR_COLLINEAR_EPS
                        for d in dirs
                    ):
                        dirs.append(u_axis)
                    perp = rel - np.outer(rel @ u_axis, u_axis)
                    perp_r = np.linalg.norm(perp, axis=1)
                    max_pr = float(np.max(perp_r)) if len(perp_r) > 0 else 0.0
                    if max_pr > self.symprec:
                        _collect_shell_directions(
                            perp[perp_r >= max_pr - self.symprec], dirs
                        )
            if len(dirs) >= 2:
                orth_pairs: list[tuple[np.ndarray, np.ndarray]] = []
                has_orth = [False] * len(dirs)
                for i, u1 in enumerate(dirs):
                    for j in range(i + 1, len(dirs)):
                        u2 = dirs[j]
                        if abs(float(np.dot(u1, u2))) < _CLUSTER_DIR_ORTH_TOL:
                            orth_pairs.append((u1, u2))
                            has_orth[i] = True
                            has_orth[j] = True
                fallback_pairs: list[tuple[np.ndarray, np.ndarray]] = []
                for i, u1 in enumerate(dirs):
                    if not has_orth[i]:
                        rest = dirs[:i] + dirs[i + 1 :]
                        orth = min(rest, key=lambda d: abs(float(np.dot(d, u1))))
                        fallback_pairs.append((u1, orth))
                for u1, raw_u2 in orth_pairs + fallback_pairs:
                    v2 = raw_u2 - float(np.dot(raw_u2, u1)) * u1
                    n2 = float(np.linalg.norm(v2))
                    if n2 > _CLUSTER_DIR_COLLINEAR_EPS:
                        u2 = v2 / n2
                        u3 = np.cross(u1, u2)
                        candidates.append(np.column_stack([u1, u2, u3]))

        box_len = 2.0 * half_scalar
        for q_mat in candidates:
            lat_q = box_len * q_mat.T
            inv_q = q_mat / box_len
            frac_q = (rel @ inv_q) + 0.5
            try:
                ds_q = spglib.get_symmetry_dataset(
                    (lat_q, frac_q, self.numbers),  # type: ignore[arg-type]
                    **self._spglib_kwargs(),
                )
            except spglib.SpglibError:
                continue
            if ds_q is not None and len(ds_q.rotations) > best_ops:
                best_ops = len(ds_q.rotations)
                self._lattice = lat_q
                self._inv_lattice = inv_q
                self._fractional = frac_q
                self._dataset = ds_q
                if best_ops >= _OH_MAX_POINT_GROUP_ORDER:
                    break

    def _spglib_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {"symprec": self.symprec}
        if self._angle_tolerance is not None:
            kw["angle_tolerance"] = float(self._angle_tolerance)
        return kw

    def _ensure_dataset(self) -> Any:
        if self._dataset is not None:
            return self._dataset
        cell_tuple = (
            self._lattice,
            self._fractional,
            self.numbers,
        )
        try:
            self._dataset = spglib.get_symmetry_dataset(
                cell_tuple,  # type: ignore[arg-type]
                **self._spglib_kwargs(),
            )
        except spglib.SpglibError as exc:
            det = float(np.linalg.det(self._lattice))
            raise SymmetryAnalysisError(
                f"spglib.get_symmetry_dataset failed: {exc} "
                f"(mode={self._mode}, n_atoms={len(self.numbers)}, "
                f"pbc={np.asarray(self.pbc, dtype=bool).tolist()}, det={det:.6g}, "
                f"symprec={self.symprec}, angle_tolerance={self._angle_tolerance})"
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
        for i in range(len(rots)):
            ops.append((rots[i], trans[i]))
        self._operations_frac = ops
        return self._operations_frac

    def _symmetry_pbc(self) -> np.ndarray:
        """Per-axis periodicity used for **site–site** minimum-image folding.

        Periodic mode hands spglib a genuine 3D lattice, so all three axes fold.
        Cluster mode builds a *padded box* around a finite object: that box has
        no physical periodicity, and MIC-folding site–site deltas across it
        would merge antipodal sites of any cluster wider than roughly twice the
        padding margin. Transformed fractional coordinates after a symop are
        wrapped separately via :meth:`_wrap_frac` so origin-centred point-group
        ops still map sites onto each other.
        """
        if self._mode == "periodic":
            return np.array([True, True, True], dtype=bool)
        return np.array([False, False, False], dtype=bool)

    def _cart_to_frac(self, cart: np.ndarray) -> np.ndarray:
        """Cartesian → fractional in the *same* frame spglib was given.

        Cluster mode re-applies the centre-of-mass shift and half-box offset
        used by :meth:`_prepare_lattice_and_fractional`; without it, site
        fractional coordinates live in a different origin than the atomic ones
        and the orbit assignment depends on where the cluster happens to sit in
        absolute Cartesian space.
        """
        arr = np.asarray(cart, dtype=float)
        if self._mode == "cluster" and self._cluster_com is not None:
            return ((arr - self._cluster_com) @ self._inv_lattice) + 0.5
        return arr @ self._inv_lattice

    def _wrap_frac(self, frac: np.ndarray) -> np.ndarray:
        """Wrap fractional coordinates after a symmetry operation.

        Periodic mode wraps on the true lattice. Cluster mode wraps into the
        padded orthorhombic box so spglib rotations about the box origin land
        back on partner sites; site–site deltas still use
        :meth:`_symmetry_pbc` (no MIC) so unrelated antipodes are not merged.
        """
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
        return minimum_image_cartesian_delta(
            delta_cart, self._lattice, self._symmetry_pbc()
        )

    def _slab_normal(self) -> np.ndarray:
        """Return unit normal from lattice a × b (slab plane)."""
        if self._slab_normal_cache is not None:
            return self._slab_normal_cache
        n_hat = slab_normal(self._lattice)
        self._slab_normal_cache = n_hat
        return n_hat

    def _separation_norms(self, sep: np.ndarray, planar: bool) -> np.ndarray:
        """Cartesian separation norms; when *planar*, drop the slab-normal component."""
        arr = np.asarray(sep, dtype=float)
        if planar:
            n = self._slab_normal()
            arr = project_out_normal(arr, n)
        return np.linalg.norm(arr, axis=-1)

    def _within_match_tolerance(self, sep: np.ndarray, planar: bool) -> np.ndarray:
        """Return where *sep* lies inside ``symmetry_tolerance``.

        Planar matches also require the slab-normal gap inside that tolerance.
        """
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
        rot_cart_row = self._inv_lattice @ R.T @ self._lattice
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
        return (~both_valid) | ((dots / denom) > _NORMAL_COMPAT_DOT_MIN)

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
        """Return whether each target is an image of *source* under some symmetry op.

        Batched over targets, looping over operations, with an early exit once
        every target is accounted for.
        """
        if not targets:
            return np.zeros(0, dtype=bool)
        frac_source = np.asarray(frac_pts[source], dtype=float)
        target_idx = np.asarray(targets, dtype=int)
        frac_targets = np.asarray(frac_pts, dtype=float)[target_idx]
        connected = np.zeros(len(targets), dtype=bool)
        src_normal = None if normals is None else normals[source]
        tgt_normals = None if normals is None else normals[target_idx]
        for R, t in frac_ops:
            rem = np.nonzero(~connected)[0]
            moved = self._wrap_frac(self._apply_frac_symop(frac_source, R, t))
            sep = self._mic_cart_sep(moved, frac_targets[rem])
            ok = self._within_match_tolerance(sep, planar)
            if src_normal is not None and tgt_normals is not None:
                rot_n = self._apply_cart_rot_to_normals(src_normal, R)
                rem_norms = tgt_normals[rem]
                ok = ok & self._normals_compatible(
                    np.broadcast_to(rot_n, rem_norms.shape), rem_norms
                )
            connected[rem] |= ok
            if bool(connected.all()):
                break
        return connected

    def _verify_site_orbits(
        self,
        frac_pts: np.ndarray,
        frac_ops: list[tuple[np.ndarray, np.ndarray]],
        planar: bool,
        orbits: list[list[int]],
        *,
        normals: np.ndarray | None = None,
    ) -> None:
        """Every member of an orbit must be related to its representative by a symmetry operation.

        Verifying only representative→member (rather than every pair) catches the
        same failure mode at O(k) instead of O(k²). Union-find merges through
        transitive chains, so this is a genuine independent check.
        """
        for idxs in orbits:
            if len(idxs) < 2:
                continue
            rep = min(idxs)
            members = [j for j in idxs if j != rep]
            connected = self._orbit_connectivity(
                frac_pts, frac_ops, rep, members, planar, normals=normals
            )
            if not bool(connected.all()):
                bad = members[int(np.argmin(connected))]
                raise SymmetryAnalysisError(
                    "site orbit failed verification: no symmetry operation "
                    f"maps site {rep} to site {bad} within tolerance"
                )

    def _site_3d_cart(self, site: Site) -> np.ndarray:
        return np.asarray(site.xyz, dtype=float).reshape(3).copy()

    def _site_sort_key(
        self, site: Site
    ) -> tuple[float, float, float, str, float, float, float]:
        from .placement.site_types import site_sort_key

        return site_sort_key(site)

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
    def _is_identity_op(R: np.ndarray, t: np.ndarray) -> bool:
        """Return True when ``(R, t)`` is the identity modulo integer lattice shifts."""
        if not np.allclose(R, np.eye(3, dtype=float), atol=_SYMOP_IDENTITY_ATOL):
            return False
        t_arr = np.asarray(t, dtype=float).reshape(3)
        return bool(np.allclose(t_arr - np.rint(t_arr), 0.0, atol=_SYMOP_IDENTITY_ATOL))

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

        if planar is None:
            n_hat = self._slab_normal()
            heights = (
                np.asarray([self._site_3d_cart(s) for s in sites], dtype=float) @ n_hat
            )
            planar = bool(float(np.ptp(heights)) < self.symmetry_tolerance)

        # Cap BLAS/OpenMP workers: after PyTorch/CUDA init, threaded norms on
        # orbit distance buffers can deadlock or thrash.
        with threadpool_limits(limits=1):
            sorted_sites = sorted(sites, key=self._site_sort_key)
            frac_ops = self._frac_ops_from_dataset()
            non_id_ops = [(R, t) for R, t in frac_ops if not self._is_identity_op(R, t)]
            n = len(sorted_sites)
            if not non_id_ops or n < 2:
                return self._build_orbit_output(sorted_sites, [[i] for i in range(n)])
            cart_pts = [self._site_3d_cart(s) for s in sorted_sites]
            block_keys = [self._site_orbit_block_key(s) for s in sorted_sites]

            frac_pts = wrap_fractional(
                self._cart_to_frac(np.asarray(cart_pts, dtype=float)),
                self._symmetry_pbc(),
            )
            site_normals = np.array(
                [
                    np.zeros(3, dtype=float)
                    if s.kind == "void" or str(s.site_type) == "pore"
                    else np.asarray(s.normal, dtype=float).reshape(3)
                    for s in sorted_sites
                ],
                dtype=float,
            )
            block_index = {key: k for k, key in enumerate(dict.fromkeys(block_keys))}
            block_codes = np.array([block_index[key] for key in block_keys], dtype=int)
            merge_pairs: list[tuple[int, int]] = []
            # Block-diagonal by (site_type, hollow_order, support_species).
            for block_code in range(len(block_index)):
                idx = np.nonzero(block_codes == block_code)[0]
                if len(idx) < 2:
                    continue
                sub_frac = frac_pts[idx]
                sub_normals = site_normals[idx]
                kdtree_ctx: _SymopKdtreeContext | None = None
                if len(sub_frac) >= _SYMMETRY_KDTREE_MIN_SITES:
                    kdtree_ctx = self._symop_kdtree_context(sub_frac, bool(planar))
                for R, t in non_id_ops:
                    for li, lj in self._symop_match_pairs(
                        sub_frac,
                        R,
                        t,
                        bool(planar),
                        kdtree_ctx=kdtree_ctx,
                        normals=sub_normals,
                    ):
                        merge_pairs.append((int(idx[int(li)]), int(idx[int(lj)])))

            components = union_find_cluster(n, merge_pairs)
            orbits = [sorted(comp) for comp in sorted(components, key=min)]
            self._verify_site_orbits(
                frac_pts, frac_ops, planar, orbits, normals=site_normals
            )
            return self._build_orbit_output(sorted_sites, orbits)

    def _symop_kdtree_context(
        self, frac_pts: np.ndarray, planar: bool
    ) -> _SymopKdtreeContext:
        """Build cartesian reference frames and a KDTree once per type-block."""
        n = int(len(frac_pts))
        pbc = self._symmetry_pbc()
        n_hat = self._slab_normal() if planar else None
        cart_ref_full = frac_to_cart(wrap_fractional(frac_pts, pbc), self._lattice)
        basis_entry = (
            _cached_reduced_periodic_basis(self._lattice, pbc)
            if np.any(pbc) and cell_has_volume(self._lattice)
            else None
        )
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
                min(
                    _SYMMETRY_KDTREE_MAX_IMAGE_SHELLS,
                    max(1, int(np.ceil(tol_3d / float(sp)))),
                )
                if np.isfinite(sp) and sp > 0.0
                else 1
                for sp in spacings
            ]
            offsets = (
                np.asarray(list(product(*(range(-k, k + 1) for k in n_imgs))), float)
                @ b_red
            )
        if n_hat is not None:
            offsets = project_out_normal(offsets, n_hat)
            _, uniq_idx = np.unique(
                np.round(offsets, decimals=_SYMMETRY_OFFSET_DEDUP_DECIMALS) + 0.0,
                axis=0,
                return_index=True,
            )
            offsets = offsets[np.sort(uniq_idx)]
        return _SymopKdtreeContext(
            n,
            cart_ref_full,
            True,
            KDTree(np.vstack([cart_ref + off for off in offsets])),
            b_red,
            pinv_b,
        )

    def _symop_match_pairs(
        self,
        frac_pts: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        planar: bool,
        *,
        kdtree_ctx: _SymopKdtreeContext | None = None,
        normals: np.ndarray | None = None,
    ) -> list[tuple[int, int]]:
        """Local ``(i, j)`` pairs where ``op(site_i)`` lands on ``site_j`` within tol.

        Dense catalogs use KDTree nearest-neighbour queries (O(n log n) per
        symop). Small catalogs keep a row-chunked dense matcher so peak RAM
        stays near :data:`_SYMMETRY_PAIR_CHUNK_BYTES`.
        """
        n = int(len(frac_pts))
        if n < 2:
            return []
        if n >= _SYMMETRY_KDTREE_MIN_SITES:
            return self._symop_match_pairs_kdtree(
                frac_pts, R, t, planar, kdtree_ctx=kdtree_ctx, normals=normals
            )
        return self._symop_match_pairs_dense(frac_pts, R, t, planar, normals=normals)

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
        n = kdtree_ctx.n
        tol = float(self.symmetry_tolerance)
        cart_ref_full = kdtree_ctx.cart_ref_full
        tree = kdtree_ctx.tree
        transformed = self._wrap_frac(self._apply_frac_symop(frac_pts, R, t))
        cart_query_full = frac_to_cart(transformed, self._lattice)
        cart_query = (
            cart_query_full
            - np.floor(cart_query_full @ kdtree_ctx.pinv_b) @ kdtree_ctx.b_red
            if (
                kdtree_ctx.periodic
                and kdtree_ctx.b_red is not None
                and kdtree_ctx.pinv_b is not None
            )
            else cart_query_full
        )
        n_hat = self._slab_normal() if planar else None
        if n_hat is not None:
            cart_query = project_out_normal(cart_query, n_hat)

        hits = tree.query_ball_point(cart_query, r=tol)
        cand_i: list[int] = []
        cand_j: list[int] = []
        for i, js in enumerate(hits):
            if not js:
                continue
            seen: set[int] = set()
            for h in js:
                j = int(h) % n if kdtree_ctx.periodic else int(h)
                if j != i and j not in seen:
                    seen.add(j)
                    cand_i.append(i)
                    cand_j.append(j)

        if not cand_i:
            return []
        idx_i = np.asarray(cand_i, dtype=int)
        idx_j = np.asarray(cand_j, dtype=int)
        if kdtree_ctx.periodic:
            sep = self._mic_cart_sep(transformed[idx_i], frac_pts[idx_j])
        else:
            sep = cart_query_full[idx_i] - cart_ref_full[idx_j]
        keep = np.asarray(self._within_match_tolerance(sep, planar), dtype=bool)
        if normals is not None:
            rot_n = self._apply_cart_rot_to_normals(normals[idx_i], R)
            keep &= self._normals_compatible(rot_n, normals[idx_j])
        kept = np.nonzero(keep)[0]
        return [(cand_i[k], cand_j[k]) for k in kept.tolist()]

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
        transformed = self._wrap_frac(self._apply_frac_symop(frac_pts, R, t))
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
            for r_off, j in zip(rows.tolist(), cols.tolist(), strict=True):
                i = i0 + r_off
                if i != j:
                    pairs.append((i, j))
        return pairs

    def detect_symmetry_breaking(
        self,
        reference_atoms: Atoms,
        *,
        reference_analyzer: SymmetryAnalyzer | None = None,
    ) -> bool:
        """Check whether space group or symmetry operation set differs from reference.

        Parameters
        ----------
        reference_atoms
            ASE Atoms to compare against.
        reference_analyzer
            Optional pre-built analyzer for *reference_atoms* (avoids re-running
            spglib on an unchanging clean reference).
        """
        ref = reference_analyzer or SymmetryAnalyzer(
            reference_atoms,
            self.symmetry_tolerance,
            mode=self._mode,
            angle_tolerance=self._angle_tolerance,
        )
        ds_cur = self._ensure_dataset()
        ds_ref = ref._ensure_dataset()

        if int(ds_ref.number) != int(ds_cur.number):
            return True

        fp_ref = self._operations_fingerprint(ref)
        fp_cur = self._operations_fingerprint(self)
        return fp_ref != fp_cur

    @staticmethod
    def _intrinsic_translation(
        rotation: np.ndarray, translation: np.ndarray
    ) -> np.ndarray:
        """Origin- and wrap-invariant translation invariant ``(sum_{k<m} R^k) t mod 1``.

        For a crystallographic rotation ``R`` of order ``m`` (``R^m = I``),
        ``S = sum_{k=0}^{m-1} R^k`` satisfies both ``S (I - R) = I - R^m = 0``
        (invariant to any rigid origin shift ``d``) and ``S n in Z^3`` for any
        integer lattice vector ``n`` (invariant to spglib ``t mod 1`` wrapping).
        For pure translations ``R = I`` (``m = 1``), this preserves ``t mod 1``
        verbatim (capturing supercell centering/sublattice translations).
        """
        r_mat = np.asarray(rotation, dtype=float)
        eye = np.eye(3, dtype=float)
        power = eye.copy()
        op_sum = np.zeros((3, 3), dtype=float)
        for _ in range(_MAX_CRYSTALLOGRAPHIC_ORDER):
            op_sum += power
            power = power @ r_mat
            if np.allclose(power, eye, atol=_INTRINSIC_TRANS_ATOL):
                break
        else:
            return np.zeros(3, dtype=float)
        t_intr = (op_sum @ np.asarray(translation, dtype=float)) % 1.0
        t_intr = np.where(
            np.isclose(t_intr, 1.0, atol=_INTRINSIC_TRANS_ATOL), 0.0, t_intr
        )
        return np.round(t_intr, decimals=XYZ_HASH_DECIMALS) + 0.0

    def _operations_fingerprint(self, analyzer: SymmetryAnalyzer) -> str:
        keyed = sorted(
            (np.round(rotation, decimals=XYZ_HASH_DECIMALS) + 0.0).tobytes()
            + self._intrinsic_translation(rotation, translation).tobytes()
            for rotation, translation in analyzer._frac_ops_from_dataset()
        )
        return hashlib.sha256(b"".join(keyed)).hexdigest()
