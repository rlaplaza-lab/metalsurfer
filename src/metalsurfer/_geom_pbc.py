"""Cell-frame geometry: fractional/Cartesian conversion, wrapping, MIC, slab frame.

Private, dependency-light module (numpy only, plus ``_numeric_defaults``): it is a
top-level sibling of :mod:`metalsurfer.symmetry` on purpose. Importing any
``metalsurfer.placement`` submodule executes ``placement/__init__.py``, which loads
``placement.site_enumeration`` and therefore ``metalsurfer.symmetry``; hosting these
helpers under ``placement`` would make a module-scope import from ``symmetry`` a
circular import. ``metalsurfer.placement.site_coords`` re-exports selected helpers from here
under their historical underscore aliases.

All routines use the ASE row-vector cell convention: ``r_cart = r_frac @ cell``,
with ``cell[0]``/``cell[1]``/``cell[2]`` the lattice vectors a/b/c as rows.
"""

import logging
import threading
from collections.abc import Sequence
from itertools import product

import numpy as np

from ._numeric_defaults import (
    AXIS_ALIGNMENT_SWITCH_DOT,
    CELL_DET_EPS,
    FRAC_WRAP_EPS,
    SLAB_VACUUM_FACE_MARGIN_ANG,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
)
from ._utils import cell_has_volume
from .exceptions import GeometryValidationError

logger = logging.getLogger(__name__)


# Precomputed read-only {-1, 0, 1}^d shifts keyed by periodic dimension (1..3).
def _build_mic_dim_corrections() -> dict[int, np.ndarray]:
    table: dict[int, np.ndarray] = {}
    for dim in (1, 2, 3):
        arr = np.asarray(list(product((-1, 0, 1), repeat=dim)), dtype=float)
        arr.flags.writeable = False
        table[dim] = arr
    return table


_MIC_DIM_CORRECTIONS: dict[int, np.ndarray] = _build_mic_dim_corrections()
_UNIT_CUBE_CORNERS: np.ndarray = np.asarray(
    list(product((0.0, 1.0), repeat=3)), dtype=float
)
_UNIT_CUBE_CORNERS.flags.writeable = False
# Bounded cache of Gauss-reduced periodic subspaces:
# key = (periodic_rows_bytes, pbc_tuple) -> (b_red, pinv_b, corr_cart, corr_norm_sq) or None.
_REDUCED_BASIS_MAX_ENTRIES: int = 64
_REDUCED_BASIS_CACHE: dict[
    tuple[bytes, tuple[bool, bool, bool]],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
] = {}
_REDUCED_BASIS_LOCK = threading.Lock()
_GAUSS_REDUCE_MAX_ITERS: int = 32
_MINKOWSKI_REL_TOL: float = 1e-12


def _reduce_periodic_basis(basis: np.ndarray) -> np.ndarray:
    """Return a Gauss/Minkowski-reduced basis for 1..3 periodic row vectors in R^3."""
    b = np.asarray(basis, dtype=float).copy()
    d = b.shape[0]
    if d <= 1:
        return b
    body_signs = (
        (1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, 1.0, 1.0),
    )
    for _ in range(_GAUSS_REDUCE_MAX_ITERS):
        norms_sq = np.einsum("ij,ij->i", b, b)
        order = np.argsort(norms_sq, kind="stable")
        b = b[order]
        norms_sq = norms_sq[order]
        changed = False
        for i in range(d):
            if norms_sq[i] <= CELL_DET_EPS:
                continue
            for j in range(i + 1, d):
                mu = float(np.rint(np.dot(b[j], b[i]) / norms_sq[i]))
                if mu != 0.0:
                    b[j] = b[j] - mu * b[i]
                    norms_sq[j] = float(np.dot(b[j], b[j]))
                    changed = True
        if d == 3 and not changed:
            # 3D Minkowski body-diagonal step: replace the longest vector if
            # b0 ± b1 ± b2 is strictly shorter (necessary for obtuse triclinic cells).
            best_vec: np.ndarray | None = None
            best_n2 = float(norms_sq[2]) * (1.0 - _MINKOWSKI_REL_TOL)
            for s0, s1, s2 in body_signs:
                cand = s0 * b[0] + s1 * b[1] + s2 * b[2]
                c_n2 = float(np.dot(cand, cand))
                if c_n2 < best_n2:
                    best_n2 = c_n2
                    best_vec = cand
            if best_vec is not None:
                b[2] = best_vec
                changed = True
        if not changed:
            break
    return b


def _invert_gram(rows: np.ndarray) -> np.ndarray | None:
    """Return ``inv(rows @ rows.T)`` when well-conditioned, else ``None``."""
    gram = rows @ rows.T
    det_g = float(np.linalg.det(gram))
    diag_prod = float(np.prod(np.diag(gram)))
    if not np.isfinite(det_g) or det_g <= CELL_DET_EPS * max(diag_prod, 1.0):
        return None
    return np.linalg.inv(gram)


def _wrap_unit_interval(values: np.ndarray) -> np.ndarray:
    """Wrap scalar or array coordinates into ``[0, 1)`` with ``FRAC_WRAP_EPS`` guard."""
    col = values - np.floor(values)
    return np.where(col >= 1.0 - FRAC_WRAP_EPS, 0.0, col)


def _require_finite_cell(cell: np.ndarray, caller: str) -> np.ndarray:
    """Return *cell* as a validated finite ``(3, 3)`` float64 array."""
    cell_arr = np.asarray(cell, dtype=float)
    if cell_arr.shape != (3, 3) or not bool(np.all(np.isfinite(cell_arr))):
        raise GeometryValidationError(
            f"{caller}: cell must be a finite (3, 3) array, got shape {cell_arr.shape}"
        )
    return cell_arr


def _cached_reduced_periodic_basis(
    cell_arr: np.ndarray,
    pbc_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return cached ``(b_red, pinv_b, corr_cart, corr_norm_sq)`` via Gram inverse."""
    pbc_key = (bool(pbc_arr[0]), bool(pbc_arr[1]), bool(pbc_arr[2]))
    cell_c = np.ascontiguousarray(cell_arr, dtype=np.float64) + 0.0
    periodic_rows = np.ascontiguousarray(cell_c[np.asarray(pbc_key, dtype=bool)])
    key = (periodic_rows.tobytes(), pbc_key)
    with _REDUCED_BASIS_LOCK:
        if key in _REDUCED_BASIS_CACHE:
            return _REDUCED_BASIS_CACHE[key]

    n_periodic = int(periodic_rows.shape[0])
    b_red = _reduce_periodic_basis(periodic_rows)
    valid_rows = np.einsum("ij,ij->i", b_red, b_red) > CELL_DET_EPS
    b_red = b_red[valid_rows]
    d = int(b_red.shape[0])
    result: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    if d == 0 or d < n_periodic:
        result = None
    else:
        inv_gram = _invert_gram(b_red)
        if inv_gram is None:
            result = None
        else:
            pinv_b = b_red.T @ inv_gram
            corr_cart = _MIC_DIM_CORRECTIONS[d] @ b_red
            corr_norm_sq = np.einsum("ij,ij->i", corr_cart, corr_cart)
            result = (b_red, pinv_b, corr_cart, corr_norm_sq)

    if result is not None:
        for arr in result:
            arr.flags.writeable = False

    with _REDUCED_BASIS_LOCK:
        if (
            key not in _REDUCED_BASIS_CACHE
            and len(_REDUCED_BASIS_CACHE) >= _REDUCED_BASIS_MAX_ENTRIES
        ):
            _REDUCED_BASIS_CACHE.pop(next(iter(_REDUCED_BASIS_CACHE)))
        _REDUCED_BASIS_CACHE[key] = result
    return result


def resolve_reduced_periodic_basis(
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return cached reduced periodic basis for *cell* and *pbc*, or ``None``."""
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    cell_arr = np.asarray(cell, dtype=float)
    if (
        not np.any(pbc_arr)
        or cell_arr.shape != (3, 3)
        or not np.all(np.isfinite(cell_arr))
    ):
        return None
    return _cached_reduced_periodic_basis(cell_arr, pbc_arr)


def project_out_normal(vectors: np.ndarray, n_hat: np.ndarray) -> np.ndarray:
    """Remove the component of *vectors* along unit normal *n_hat*."""
    arr = np.asarray(vectors, dtype=float)
    n = np.asarray(n_hat, dtype=float).reshape(3)
    return arr - (arr @ n)[..., None] * n


def cart_to_frac(
    points: np.ndarray,
    cell: np.ndarray,
    *,
    inv_cell: np.ndarray | None = None,
) -> np.ndarray:
    """Convert Cartesian row-vectors to fractional coordinates for ASE cells.

    Parameters
    ----------
    points
        Cartesian coordinates, shape (..., 3).
    cell
        3x3 cell matrix with lattice vectors as rows.
    inv_cell
        Optional precomputed ``inv(cell)``; when provided, skips the invert.
    """
    arr = np.asarray(points, dtype=float)
    if inv_cell is not None:
        inv = _require_finite_cell(inv_cell, "cart_to_frac(inv_cell)")
    else:
        cell_arr = _require_finite_cell(cell, "cart_to_frac")
        try:
            inv = np.linalg.inv(cell_arr)
        except np.linalg.LinAlgError as exc:
            raise GeometryValidationError(
                f"cart_to_frac: singular cell matrix (det={float(np.linalg.det(cell_arr)):.2e})"
            ) from exc
    return arr @ inv


def frac_to_cart(points_frac: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Convert fractional row-vectors to Cartesian coordinates.

    Parameters
    ----------
    points_frac
        Fractional coordinates, shape (..., 3).
    cell
        3x3 cell matrix with lattice vectors as rows.
    """
    return np.asarray(points_frac, dtype=float) @ _require_finite_cell(
        cell, "frac_to_cart"
    )


def wrap_fractional(frac: np.ndarray, pbc: Sequence[bool] | np.ndarray) -> np.ndarray:
    """Wrap fractional coordinates to [0, 1) on periodic axes only.

    Parameters
    ----------
    frac
        Fractional coordinates.
    pbc
        Boolean periodic-boundary flags for each axis.
    """
    wrapped = np.asarray(frac, dtype=float).copy()
    for dim in range(3):
        if bool(pbc[dim]):
            wrapped[..., dim] = _wrap_unit_interval(wrapped[..., dim])
    return wrapped


def wrap_cartesian(
    points: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
    *,
    inv_cell: np.ndarray | None = None,
) -> np.ndarray:
    """Wrap Cartesian points into the reference cell along periodic axes.

    Parameters
    ----------
    points
        Cartesian coordinates.
    cell
        3x3 cell matrix.
    pbc
        Boolean periodic-boundary flags for each axis.
    inv_cell
        Optional precomputed ``inv(cell)`` shared with :func:`cart_to_frac`.
    """
    pts = np.asarray(points, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    if not np.any(pbc_arr):
        return pts.copy()
    cell_arr = _require_finite_cell(cell, "wrap_cartesian")
    if not bool(np.all(pbc_arr)):
        # Project orthogonally onto the periodic subspace so a tilted
        # non-periodic axis (e.g. tilted slab c-vector) never shifts in-plane
        # coordinates as a function of height.
        periodic_rows = cell_arr[pbc_arr]
        inv_gram = _invert_gram(periodic_rows)
        if inv_gram is None:
            raise GeometryValidationError(
                "wrap_cartesian: singular periodic cell subspace"
            )
        pinv_p = periodic_rows.T @ inv_gram
        frac_p = pts @ pinv_p
        in_cell_p = np.all((frac_p >= 0.0) & (frac_p < 1.0 - FRAC_WRAP_EPS), axis=-1)
        if bool(np.all(in_cell_p)):
            return pts.copy()
        wrapped_p = _wrap_unit_interval(frac_p)
        if len(periodic_rows) == 2:
            n_vec = np.cross(periodic_rows[0], periodic_rows[1])
            n_hat = n_vec / float(np.linalg.norm(n_vec))
            pts_perp = (pts @ n_hat)[..., None] * n_hat
            wrapped = pts_perp + wrapped_p @ periodic_rows
        else:
            a_hat = periodic_rows[0] / float(np.linalg.norm(periodic_rows[0]))
            axis_idx = int(np.argmin(np.abs(a_hat)))
            trial = np.zeros(3, dtype=float)
            trial[axis_idx] = 1.0
            u1_raw = trial - float(np.dot(trial, a_hat)) * a_hat
            u1 = u1_raw / float(np.linalg.norm(u1_raw))
            u2 = np.cross(a_hat, u1)
            pts_perp = (pts @ u1)[..., None] * u1 + (pts @ u2)[..., None] * u2
            wrapped = pts_perp + wrapped_p @ periodic_rows
        if bool(np.any(in_cell_p)):
            return np.where(in_cell_p[..., None], pts, wrapped)
        return wrapped
    frac = cart_to_frac(pts, cell_arr, inv_cell=inv_cell)
    in_cell = np.all((frac >= 0.0) & (frac < 1.0 - FRAC_WRAP_EPS), axis=-1)
    if bool(np.all(in_cell)):
        return pts.copy()
    wrapped = frac_to_cart(_wrap_unit_interval(frac), cell_arr)
    if bool(np.any(in_cell)):
        return np.where(in_cell[..., None], pts, wrapped)
    return wrapped


def fold_to_reduced_basis(
    points: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Fold Cartesian points into the reduced periodic basis fundamental cell.

    Parameters
    ----------
    points
        Cartesian coordinates, shape ``(..., 3)``.
    basis
        Reduced periodic basis tuple from :func:`resolve_reduced_periodic_basis`.
    """
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return arr.copy()
    b_red, pinv_b, _, _ = basis
    return arr - np.floor(arr @ pinv_b) @ b_red


def apply_reduced_basis_mic(
    flat: np.ndarray,
    basis: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Fold ``(N, 3)`` Cartesian deltas using a precomputed reduced periodic basis."""
    b_red, pinv_b, corr_cart, corr_norm_sq = basis
    rem_cart = flat - np.rint(flat @ pinv_b) @ b_red
    best = np.argmin(corr_norm_sq[None, :] - 2.0 * (rem_cart @ corr_cart.T), axis=1)
    return rem_cart - corr_cart[best]


def minimum_image_cartesian_delta(
    delta: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Return the shortest Cartesian image of *delta* under general PBC.

    Extracts only the periodic lattice vectors, caches their Gauss/Lagrange
    basis reduction and closed-form Gram pseudoinverse in ``R^3``, projects
    orthogonally onto the periodic subspace (preventing a tilted non-periodic
    ``c`` vector from polluting in-plane slab fractional coordinates), and
    searches ``{-1, 0, 1}^d`` around the rounded reduced coordinates.

    Parameters
    ----------
    delta
        Cartesian displacement, shape ``(3,)`` or ``(..., 3)``.
    cell
        3x3 cell matrix with lattice vectors as rows.
    pbc
        Boolean periodic-boundary flags for each axis.
    """
    arr = np.asarray(delta, dtype=float)
    if arr.size == 0:
        return arr.copy()
    basis_entry = resolve_reduced_periodic_basis(cell, pbc)
    if basis_entry is None:
        return arr.copy()

    single = arr.ndim == 1
    out = apply_reduced_basis_mic(arr.reshape(-1, 3), basis_entry)
    return out[0] if single else out.reshape(arr.shape)


def mic_pairwise_deltas_and_distances(
    coords: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric pairwise MIC delta ``(n, n, 3)`` and distance ``(n, n)`` arrays."""
    arr = np.asarray(coords, dtype=float)
    n = len(arr)
    deltas = np.zeros((n, n, 3), dtype=float)
    dists = np.zeros((n, n), dtype=float)
    if n <= 1:
        return deltas, dists
    iu, ju = np.triu_indices(n, k=1)
    pair_deltas = minimum_image_cartesian_delta(arr[ju] - arr[iu], cell, pbc)
    pair_dists = np.linalg.norm(pair_deltas, axis=1)
    deltas[iu, ju] = pair_deltas
    deltas[ju, iu] = -pair_deltas
    dists[iu, ju] = pair_dists
    dists[ju, iu] = pair_dists
    return deltas, dists


def mic_unwrapped_positions(
    pos: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Unwrap *pos* contiguously via Prim's Minimum Spanning Tree over MIC edges."""
    coords = np.asarray(pos, dtype=float)
    n = len(coords)
    if n <= 1 or not any(bool(x) for x in pbc):
        return coords.copy()

    deltas, dists = mic_pairwise_deltas_and_distances(coords, cell, pbc)

    unwrapped = np.empty_like(coords)
    unwrapped[0] = coords[0]
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best_parent = np.zeros(n, dtype=int)
    best_dist = dists[0].copy()
    best_dist[0] = np.inf

    for _ in range(n - 1):
        next_node = int(np.argmin(best_dist))
        parent = int(best_parent[next_node])
        unwrapped[next_node] = unwrapped[parent] + deltas[parent, next_node]
        in_tree[next_node] = True
        best_dist[next_node] = np.inf
        improved = (~in_tree) & (dists[next_node] < best_dist)
        best_dist[improved] = dists[next_node, improved]
        best_parent[improved] = next_node

    return unwrapped


def reciprocal_plane_spacings(cell: np.ndarray) -> np.ndarray:
    """Distance between adjacent lattice planes normal to each basis vector.

    Parameters
    ----------
    cell
        3x3 cell matrix or ``(d, 3)`` reduced periodic basis (``1 <= d <= 3``).
    """
    arr = np.asarray(cell, dtype=float)
    if arr.shape == (3, 3):
        if not cell_has_volume(arr):
            return np.full(3, np.inf, dtype=float)
        try:
            norms = np.linalg.norm(np.linalg.inv(arr), axis=0)
        except np.linalg.LinAlgError:
            return np.full(3, np.inf, dtype=float)
        return 1.0 / norms
    if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] in (1, 2):
        d = arr.shape[0]
        if not bool(np.all(np.isfinite(arr))):
            return np.full(d, np.inf, dtype=float)
        inv_gram = _invert_gram(arr)
        if inv_gram is None:
            return np.full(d, np.inf, dtype=float)
        diag = np.diag(inv_gram)
        if bool(np.any(~np.isfinite(diag))) or bool(np.any(diag <= 0.0)):
            return np.full(d, np.inf, dtype=float)
        return 1.0 / np.sqrt(diag)
    return np.full(3, np.inf, dtype=float)


def _slab_ortho_basis(cell: np.ndarray) -> np.ndarray:
    """Return a (2, 3) orthonormal basis spanning cell[0] and cell[1]."""
    a = np.asarray(cell[0], dtype=float)
    b = np.asarray(cell[1], dtype=float)
    norm_a = float(np.linalg.norm(a))
    if not np.isfinite(norm_a) or norm_a < SURFACE_NORMAL_FALLBACK_NORM_EPS:
        logger.warning(
            "_slab_ortho_basis: degenerate or non-finite cell[0] (norm=%s); "
            "falling back to [1, 0, 0]",
            norm_a,
        )
        e1 = np.array([1.0, 0.0, 0.0])
    else:
        e1 = a / norm_a

    b_perp = b - np.dot(b, e1) * e1
    norm_b_perp = float(np.linalg.norm(b_perp))
    if not np.isfinite(norm_b_perp) or norm_b_perp < SURFACE_NORMAL_FALLBACK_NORM_EPS:
        logger.warning(
            "_slab_ortho_basis: degenerate or collinear cell[1] (perp norm=%s); "
            "falling back to orthogonal Cartesian trial axis",
            norm_b_perp,
        )
        trial = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(trial, e1)) > AXIS_ALIGNMENT_SWITCH_DOT:
            trial = np.array([0.0, 1.0, 0.0])
        b_perp = trial - np.dot(trial, e1) * e1
        norm_b_perp = float(np.linalg.norm(b_perp))
    e2 = b_perp / max(norm_b_perp, SURFACE_NORMAL_FALLBACK_NORM_EPS)
    return np.vstack([e1, e2])


def slab_plane_projectors(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return projectors for slab-plane coordinates.

    Parameters
    ----------
    cell
        3x3 cell matrix.

    Returns
    -------
    (pinv_ab_T, ortho_basis)
        pinv_ab_T : (3, 2) array
            Right-multiplier for least-squares coordinates in the span of a/b.
            For Cartesian row vectors r, in-plane coordinates are r @ pinv_ab_T.
        ortho_basis : (2, 3) array
            Two orthonormal basis vectors spanning the same plane.
    """
    cell_arr = _require_finite_cell(cell, "slab_plane_projectors")
    a = cell_arr[0]
    b = cell_arr[1]
    ab = np.column_stack([a, b])
    pinv_ab_T = np.linalg.pinv(ab).T
    return pinv_ab_T, _slab_ortho_basis(cell_arr)


def slab_normal(cell: np.ndarray) -> np.ndarray:
    """Return unit normal to the slab plane spanned by cell a and b.

    Parameters
    ----------
    cell
        3x3 cell matrix.
    """
    a = np.asarray(cell[0], dtype=float)
    b = np.asarray(cell[1], dtype=float)
    n = np.cross(a, b)
    norm_n = float(np.linalg.norm(n))
    if not np.isfinite(norm_n) or norm_n < SURFACE_NORMAL_FALLBACK_NORM_EPS:
        logger.warning(
            "slab_normal: degenerate or non-finite cell a x b (norm=%s); "
            "falling back to [0, 0, 1]",
            norm_n,
        )
        return np.array([0.0, 0.0, 1.0])
    return n / norm_n


_SLAB_DENSE_LAYER_TOL_ANG: float = 0.5


def cluster_heights(heights: np.ndarray, gap_tol: float) -> list[np.ndarray]:
    """Group atom indices into ascending-height clusters split at gaps ``> gap_tol``.

    Parameters
    ----------
    heights
        1D array of scalar heights along an axis (e.g. slab normal).
    gap_tol
        Maximum consecutive height gap within a single cluster.

    Returns
    -------
    list[np.ndarray]
        Index arrays ordered by ascending height, each holding original atom
        indices belonging to one cluster.
    """
    h = np.asarray(heights, dtype=float).ravel()
    if h.size == 0:
        return []
    order = np.argsort(h, kind="stable")
    sorted_h = h[order]
    splits = np.flatnonzero(np.diff(sorted_h) > float(gap_tol)) + 1
    return [np.asarray(chunk, dtype=int) for chunk in np.split(order, splits)]


def _slab_dense_height_bounds(
    heights: np.ndarray, *, layer_tol: float = _SLAB_DENSE_LAYER_TOL_ANG
) -> tuple[float, float]:
    """Return ``(h_lo, h_hi)`` after peeling sparse outermost decoration clusters.

    Clusters atoms along the slab normal (gap ``> layer_tol``) and peels
    outermost clusters holding at most half the median cluster population
    (e.g. isolated adatoms or sparse decorations) while keeping at least half
    of all atoms. Large planar adsorbates or merged oxide sub-layers cannot
    raise the threshold and disqualify bulk layers.
    """
    h = np.asarray(heights, dtype=float).ravel()
    if h.size == 0:
        return 0.0, 0.0
    clusters = cluster_heights(h, gap_tol=layer_tol)
    if len(clusters) < 2:
        return float(h[clusters[0][0]]), float(h[clusters[0][-1]])
    counts = [len(c) for c in clusters]
    sparse_max = 0.5 * float(np.median(counts))
    lo, hi = 0, len(clusters) - 1
    kept_atoms = h.size
    min_atoms = max(1, (h.size + 1) // 2)
    while hi > lo and counts[hi] <= sparse_max and kept_atoms - counts[hi] >= min_atoms:
        kept_atoms -= counts[hi]
        hi -= 1
    while hi > lo and counts[lo] <= sparse_max and kept_atoms - counts[lo] >= min_atoms:
        kept_atoms -= counts[lo]
        lo += 1
    return float(h[clusters[lo][0]]), float(h[clusters[hi][-1]])


def _vacuum_gaps_with_normal(
    positions: np.ndarray,
    cell_arr: np.ndarray,
    n_hat: np.ndarray,
    *,
    robust_core: bool = False,
) -> tuple[float, float]:
    """Return ``(vac_minus, vac_plus)`` along *n_hat* using unit-cell corner bounds."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if pos.size == 0:
        return 0.0, 0.0
    heights = pos @ n_hat
    h_lo, h_hi = (
        _slab_dense_height_bounds(heights)
        if robust_core
        else (float(np.min(heights)), float(np.max(heights)))
    )
    c = (_UNIT_CUBE_CORNERS @ cell_arr) @ n_hat
    vac_plus = float(np.max(c)) - h_hi
    vac_minus = h_lo - float(np.min(c))
    return vac_minus, vac_plus


def _face_sign_from_gaps(vac_minus: float, vac_plus: float) -> float:
    return -1.0 if vac_minus > vac_plus + SLAB_VACUUM_FACE_MARGIN_ANG else 1.0


def _face_sign_for_height_bounds(
    h_lo: float, h_hi: float, cell_arr: np.ndarray, n_hat: np.ndarray
) -> float:
    c = (_UNIT_CUBE_CORNERS @ cell_arr) @ n_hat
    return _face_sign_from_gaps(h_lo - float(np.min(c)), float(np.max(c)) - h_hi)


def _vacuum_face_sign_with_normal(
    positions: np.ndarray, cell_arr: np.ndarray, n_hat: np.ndarray
) -> float:
    vac_minus, vac_plus = _vacuum_gaps_with_normal(
        positions, cell_arr, n_hat, robust_core=True
    )
    return _face_sign_from_gaps(vac_minus, vac_plus)


def slab_vacuum_face_sign(positions: np.ndarray, cell: np.ndarray) -> float:
    """Return ``+1`` if more vacuum lies toward ``+slab_normal``, else ``-1``.

    Gaps are atomic height vs cell extent along ``a×b``. The lower face wins
    only when its vacuum exceeds the upper by ``SLAB_VACUUM_FACE_MARGIN_ANG``.
    """
    cell_arr = np.asarray(cell, dtype=float)
    n_hat = slab_normal(cell_arr)
    return _vacuum_face_sign_with_normal(positions, cell_arr, n_hat)


def slab_outward_normal(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Return the unit normal pointing toward the vacuum-richer slab face."""
    cell_arr = np.asarray(cell, dtype=float)
    n_hat = slab_normal(cell_arr)
    return _vacuum_face_sign_with_normal(positions, cell_arr, n_hat) * n_hat


def height_along_slab_normal(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Signed coordinate of points along the slab normal.

    Parameters
    ----------
    points
        Cartesian coordinates.
    cell
        3x3 cell matrix.
    """
    n = slab_normal(cell)
    arr = np.asarray(points, dtype=float)
    return arr @ n


def oriented_slab_heights(
    positions: np.ndarray,
    cell: np.ndarray,
    *,
    face_sign: float | None = None,
) -> tuple[np.ndarray, float]:
    """Return ``(heights, face_sign)`` along the vacuum-facing slab normal.

    Computes :func:`slab_normal` once, resolves the vacuum-face sign when
    *face_sign* is ``None``, and projects *positions* onto ``n * sign``.

    Parameters
    ----------
    positions
        Cartesian atom positions, shape ``(N, 3)``.
    cell
        3x3 cell matrix.
    face_sign
        Optional precomputed face sign (``+1.0`` or ``-1.0``).
    """
    pos = np.asarray(positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    n = slab_normal(cell_arr)
    if pos.size == 0:
        sign = float(face_sign) if face_sign is not None else 1.0
        return np.empty((0,), dtype=float), sign
    pos_2d = pos.reshape(-1, 3)
    sign = (
        float(face_sign)
        if face_sign is not None
        else _vacuum_face_sign_with_normal(pos_2d, cell_arr, n)
    )
    return pos_2d @ (n * sign), sign


def _canonicalize_right_handed_axes(eigvecs: np.ndarray) -> np.ndarray:
    """Canonicalize orthonormal column frame: ``z -> y -> x > 0`` on cols 0..1, ``det = +1``."""
    vecs = np.asarray(eigvecs, dtype=float).copy()
    for col in (0, 1):
        v = vecs[:, col]
        for comp in (2, 1, 0):
            if abs(float(v[comp])) > 1e-12:
                if v[comp] < 0.0:
                    vecs[:, col] = -v
                break
    if float(np.linalg.det(vecs)) < 0.0:
        vecs[:, 2] = -vecs[:, 2]
    return vecs


def principal_axes(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending scatter eigenvalues and deterministic right-handed principal axes.

    Centers *positions*, computes the scatter matrix ``C = centered.T @ centered``,
    diagonalizes with :func:`numpy.linalg.eigh`, and canonicalizes column signs
    (``z -> y -> x > 0`` on columns 0 and 1, right-handed ``det = +1`` via column 2).

    Parameters
    ----------
    positions
        Cartesian coordinates, shape ``(N, 3)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(evals, eigvecs)`` with ascending eigenvalues (shape ``(3,)``) and
        orthonormal right-handed eigenvector columns (shape ``(3, 3)``).
    """
    pos = np.asarray(positions, dtype=float)
    if pos.size == 0:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)
    pos_2d = pos.reshape(-1, 3)
    centered = pos_2d - np.mean(pos_2d, axis=0)
    scatter = centered.T @ centered
    evals, eigvecs = np.linalg.eigh(scatter)
    return evals, _canonicalize_right_handed_axes(eigvecs)


def inertia_principal_axes(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending inertia eigenvalues and deterministic right-handed principal axes.

    Derived from :func:`principal_axes` via ``I = tr(C) * I_3 - C``.

    Parameters
    ----------
    positions
        Cartesian coordinates, shape ``(N, 3)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(evals, eigvecs)`` with ascending inertia eigenvalues (shape ``(3,)``)
        and right-handed orthonormal eigenvector columns (shape ``(3, 3)``).
    """
    pos = np.asarray(positions, dtype=float)
    if pos.size == 0:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)
    scatter_evals, scatter_vecs = principal_axes(pos)
    trace = float(np.sum(scatter_evals))
    inertia_evals = np.maximum(0.0, trace - scatter_evals[::-1])
    inertia_vecs = _canonicalize_right_handed_axes(scatter_vecs[:, ::-1])
    return inertia_evals, inertia_vecs


def project_to_slab_plane(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Project Cartesian points to a 2D orthonormal basis spanning a/b.

    Parameters
    ----------
    points
        Cartesian coordinates.
    cell
        3x3 cell matrix.
    """
    ortho_basis = _slab_ortho_basis(cell)
    arr = np.asarray(points, dtype=float)
    return arr @ ortho_basis.T
