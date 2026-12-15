"""Equivalent adsorption sites via `spglib` (periodic cell or padded cluster-in-box).

Slab symmetry follows the 3D ASE supercell (not layer groups). `symmetry_tolerance`
is `symprec` for spglib and the Cartesian threshold for site matching.
"""

from __future__ import annotations

import hashlib
from itertools import product
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import spglib
import spglib.error as _spglib_error_module
from ase import Atoms
from scipy.spatial import KDTree
from threadpoolctl import threadpool_limits

from ._geom_pbc import (
    _mic_corrections_for_pbc,
    frac_to_cart,
    minimum_image_cartesian_delta,
    project_out_normal,
    reciprocal_plane_spacings,
    slab_normal,
    wrap_fractional,
)
from ._numeric_defaults import DEFAULT_SYMMETRY_TOLERANCE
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


class _SymopKdtreeContext(NamedTuple):
    """Prebuilt reference cartesian coords and KDTree for one type-block."""

    n: int
    cart_ref_full: np.ndarray
    periodic: bool
    tree: KDTree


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
        self.atoms = atoms
        self.symmetry_tolerance = float(symmetry_tolerance)
        self.symprec = max(self.symmetry_tolerance, 1e-5)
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

        self._prepare_lattice_and_fractional()

        self._dataset: Any | None = None
        self._operations_frac: list[tuple[np.ndarray, np.ndarray]] | None = None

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
        margin = max(8.0 * self.symprec, 5.0)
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
        if ds_base is None or len(ds_base.rotations) > 1:
            self._dataset = ds_base
            return

        candidates: list[np.ndarray] = []
        r2 = np.einsum("ij,ij->i", rel, rel)
        inertia = float(np.sum(r2)) * np.eye(3) - rel.T @ rel
        evals, evecs = np.linalg.eigh(inertia)
        if float(evals[-1] - evals[0]) > self.symprec:
            q_in = evecs.copy()
            if float(np.linalg.det(q_in)) < 0.0:
                q_in[:, 2] *= -1.0
            candidates.append(q_in)

        r_max = float(np.max(radii))
        if r_max > self.symprec:
            outer = rel[radii >= r_max - self.symprec]
            pool = list(outer)
            if 2 <= len(outer) <= 24:
                p0 = outer[0]
                pool.extend(p0 + other for other in outer[1:])
            dirs = [
                v / float(np.linalg.norm(v))
                for v in pool
                if float(np.linalg.norm(v)) > self.symprec
            ]
            if len(dirs) >= 2:
                u1 = dirs[0]
                orth = min(dirs[1:], key=lambda d: abs(float(np.dot(d, u1))))
                v2 = orth - float(np.dot(orth, u1)) * u1
                n2 = float(np.linalg.norm(v2))
                if n2 > 1e-3:
                    u2 = v2 / n2
                    u3 = np.cross(u1, u2)
                    candidates.append(np.column_stack([u1, u2, u3]))

        best_ops = 1
        for q_mat in candidates:
            lat_q = (2.0 * half_scalar) * q_mat.T
            inv_q = np.linalg.inv(lat_q)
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
        along = arr @ self._slab_normal()
        return (self._separation_norms(arr, True) < tol) & (np.abs(along) < tol)

    def _orbit_connectivity(
        self,
        frac_pts: np.ndarray,
        frac_ops: list[tuple[np.ndarray, np.ndarray]],
        source: int,
        targets: list[int],
        planar: bool,
    ) -> np.ndarray:
        """Return whether each target is an image of *source* under some symmetry op.

        Batched over targets, looping over operations, with an early exit once
        every target is accounted for.
        """
        if not targets:
            return np.zeros(0, dtype=bool)
        frac_source = np.asarray(frac_pts[source], dtype=float)
        frac_targets = np.asarray(frac_pts, dtype=float)[np.asarray(targets, dtype=int)]
        connected = np.zeros(len(targets), dtype=bool)
        for R, t in frac_ops:
            moved = self._wrap_frac(self._apply_frac_symop(frac_source, R, t))
            sep = self._mic_cart_sep(moved, frac_targets)
            connected |= self._within_match_tolerance(sep, planar)
            if bool(connected.all()):
                break
        return connected

    def _verify_site_orbits(
        self,
        frac_pts: np.ndarray,
        frac_ops: list[tuple[np.ndarray, np.ndarray]],
        planar: bool,
        orbits: list[list[int]],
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
                frac_pts, frac_ops, rep, members, planar
            )
            if not bool(connected.all()):
                bad = members[int(np.argmin(connected))]
                raise SymmetryAnalysisError(
                    "site orbit failed verification: no symmetry operation "
                    f"maps site {rep} to site {bad} within tolerance"
                )

    def _site_3d_cart(self, site: Site) -> np.ndarray:
        return np.asarray(site.xyz, dtype=float).reshape(3).copy()

    def _site_sort_key(self, site: Site) -> tuple[float, float, float, str]:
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
            rep = min(idxs, key=lambda i: self._site_sort_key(sites[i]))
            equiv_xyz = tuple(tuple(float(v) for v in sites[k].xyz) for k in idxs)
            out.append(
                with_symmetry(
                    sites[rep],
                    symmetry_multiplicity=len(idxs),
                    symmetry_equivalent_sites=equiv_xyz,
                )
            )
        return out

    def analyze_site_symmetry(
        self,
        sites: list[Site],
        planar: bool | None = None,
    ) -> list[Site]:
        """Group equivalent adsorption sites using spglib operations and union-find.

        Returned sites carry multiplicity and equivalent-site coordinates.
        Grouping is blocked by classified ``site_type`` only; ``site_source``
        (topology / Voronoi / atop injection) does not affect orbits.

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
            n = len(sorted_sites)
            cart_pts = [self._site_3d_cart(s) for s in sorted_sites]
            site_types = [str(s.site_type) for s in sorted_sites]

            frac_pts = wrap_fractional(
                self._cart_to_frac(np.asarray(cart_pts, dtype=float)),
                self._symmetry_pbc(),
            )
            type_index = {name: k for k, name in enumerate(dict.fromkeys(site_types))}
            type_codes = np.array([type_index[s] for s in site_types], dtype=int)
            merge_pairs: list[tuple[int, int]] = []
            # Block-diagonal by site_type; chunked MIC pairs avoid a full n×n×3.
            for type_code in range(len(type_index)):
                idx = np.nonzero(type_codes == type_code)[0]
                if len(idx) < 2:
                    continue
                sub_frac = frac_pts[idx]
                kdtree_ctx: _SymopKdtreeContext | None = None
                if len(sub_frac) >= _SYMMETRY_KDTREE_MIN_SITES:
                    kdtree_ctx = self._symop_kdtree_context(sub_frac, bool(planar))
                for R, t in frac_ops:
                    for li, lj in self._symop_match_pairs(
                        sub_frac, R, t, bool(planar), kdtree_ctx=kdtree_ctx
                    ):
                        merge_pairs.append((int(idx[int(li)]), int(idx[int(lj)])))

            components = union_find_cluster(n, merge_pairs)
            orbits = [sorted(comp) for comp in sorted(components, key=min)]
            self._verify_site_orbits(frac_pts, frac_ops, planar, orbits)
            return self._build_orbit_output(sorted_sites, orbits)

    def _symop_kdtree_context(
        self, frac_pts: np.ndarray, planar: bool
    ) -> _SymopKdtreeContext:
        """Build cartesian reference frames and a KDTree once per type-block."""
        n = int(len(frac_pts))
        pbc = self._symmetry_pbc()
        n_hat = self._slab_normal() if planar else None

        wrapped_frac = wrap_fractional(frac_pts, pbc)
        cart_ref_full = frac_to_cart(wrapped_frac, self._lattice)
        cart_ref = (
            project_out_normal(cart_ref_full, n_hat)
            if n_hat is not None
            else cart_ref_full
        )

        if np.any(pbc) and cell_has_volume(self._lattice):
            spacings = reciprocal_plane_spacings(self._lattice)
            tol = max(0.0, float(self.symmetry_tolerance))
            if np.all(
                [not bool(pbc[dim]) or tol <= float(spacings[dim]) for dim in range(3)]
            ):
                frac_shifts = _mic_corrections_for_pbc(pbc)
            else:
                ranges: list[tuple[int, ...]] = []
                for dim in range(3):
                    if bool(pbc[dim]):
                        sp = float(spacings[dim])
                        n_img = (
                            min(4, max(1, int(np.ceil(tol / sp))))
                            if np.isfinite(sp) and sp > 0.0
                            else 1
                        )
                        ranges.append(tuple(range(-n_img, n_img + 1)))
                    else:
                        ranges.append((0,))
                frac_shifts = np.asarray(list(product(*ranges)), dtype=float)
            offsets = frac_to_cart(frac_shifts, self._lattice)
            if n_hat is not None:
                offsets = project_out_normal(offsets, n_hat)
                _, uniq_idx = np.unique(
                    np.round(offsets, decimals=9) + 0.0,
                    axis=0,
                    return_index=True,
                )
                offsets = offsets[np.sort(uniq_idx)]
            expanded = np.vstack([cart_ref + off for off in offsets])
            return _SymopKdtreeContext(
                n=n,
                cart_ref_full=cart_ref_full,
                periodic=True,
                tree=KDTree(expanded),
            )

        return _SymopKdtreeContext(
            n=n,
            cart_ref_full=cart_ref_full,
            periodic=False,
            tree=KDTree(cart_ref),
        )

    def _symop_match_pairs(
        self,
        frac_pts: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        planar: bool,
        *,
        kdtree_ctx: _SymopKdtreeContext | None = None,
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
                frac_pts, R, t, planar, kdtree_ctx=kdtree_ctx
            )
        return self._symop_match_pairs_dense(frac_pts, R, t, planar)

    def _symop_match_pairs_kdtree(
        self,
        frac_pts: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        planar: bool,
        *,
        kdtree_ctx: _SymopKdtreeContext | None = None,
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
        cart_query = cart_query_full
        n_hat = self._slab_normal() if planar else None
        if n_hat is not None:
            cart_query = project_out_normal(cart_query_full, n_hat)

        hits = tree.query_ball_point(cart_query, r=tol)
        cand_i: list[int] = []
        cand_j: list[int] = []
        if kdtree_ctx.periodic:
            for i, js in enumerate(hits):
                if not js:
                    continue
                seen: set[int] = set()
                for h in js:
                    j = int(h) % n
                    if j == i or j in seen:
                        continue
                    seen.add(j)
                    cand_i.append(i)
                    cand_j.append(j)
        else:
            for i, js in enumerate(hits):
                for j in js:
                    j_int = int(j)
                    if j_int != i:
                        cand_i.append(i)
                        cand_j.append(j_int)

        if not cand_i:
            return []
        idx_i = np.asarray(cand_i, dtype=int)
        idx_j = np.asarray(cand_j, dtype=int)
        if kdtree_ctx.periodic:
            sep = self._mic_cart_sep(transformed[idx_i], frac_pts[idx_j])
        else:
            sep = cart_query_full[idx_i] - cart_ref_full[idx_j]
        keep = np.asarray(self._within_match_tolerance(sep, planar), dtype=bool)
        return [(cand_i[k], cand_j[k]) for k in np.nonzero(keep)[0].tolist()]

    def _symop_match_pairs_dense(
        self,
        frac_pts: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        planar: bool,
    ) -> list[tuple[int, int]]:
        """Row-chunked dense MIC matcher for small catalogs."""
        n = int(len(frac_pts))
        if n < 2:
            return []
        per_col = n * 3 * 8
        chunk = max(1, min(n, _SYMMETRY_PAIR_CHUNK_BYTES // max(per_col, 1)))
        transformed = self._wrap_frac(self._apply_frac_symop(frac_pts, R, t))
        pairs: list[tuple[int, int]] = []
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            sep = self._mic_cart_sep(transformed[i0:i1, None, :], frac_pts[None, :, :])
            match = self._within_match_tolerance(sep, planar)
            for local_row, i in enumerate(range(i0, i1)):
                match[local_row, i] = False
            li, lj = np.nonzero(match)
            for a, b in zip(li.tolist(), lj.tolist(), strict=True):
                pairs.append((i0 + int(a), int(b)))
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

    def _operations_fingerprint(self, analyzer: SymmetryAnalyzer) -> str:
        keyed = sorted(
            (np.round(rotation, decimals=6) + 0.0).tobytes()
            for rotation, _translation in analyzer._frac_ops_from_dataset()
        )
        return hashlib.sha256(b"".join(keyed)).hexdigest()
