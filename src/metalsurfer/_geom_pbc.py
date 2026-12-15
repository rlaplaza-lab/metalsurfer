"""Cell-frame geometry: fractional/Cartesian conversion, wrapping, MIC, slab frame.

Private, dependency-light module (numpy only, plus ``_numeric_defaults``): it is a
top-level sibling of :mod:`metalsurfer.symmetry` on purpose. Importing any
``metalsurfer.placement`` submodule executes ``placement/__init__.py``, which loads
``placement.site_enumeration`` and therefore ``metalsurfer.symmetry``; hosting these
helpers under ``placement`` would make a module-scope import from ``symmetry`` a
circular import. ``metalsurfer.placement.site_coords`` re-exports every name here
under its historical underscore alias.

All routines use the ASE row-vector cell convention: ``r_cart = r_frac @ cell``,
with ``cell[0]``/``cell[1]``/``cell[2]`` the lattice vectors a/b/c as rows.
"""

import threading
from collections.abc import Sequence
from itertools import product

import numpy as np

from ._numeric_defaults import (
    AXIS_ALIGNMENT_SWITCH_DOT,
    SLAB_VACUUM_FACE_MARGIN_ANG,
    SURFACE_NORMAL_FALLBACK_NORM_EPS,
)
from ._utils import CELL_DET_EPS, cell_has_volume

# Corrections for minimum_image_cartesian_delta, keyed by periodic dimension / mask.
_MIC_CORRECTIONS_CACHE: dict[tuple[bool, ...], np.ndarray] = {}
_MIC_DIM_CORRECTIONS_CACHE: dict[int, np.ndarray] = {}
_UNIT_CUBE_CORNERS: np.ndarray = np.asarray(
    list(product((0.0, 1.0), repeat=3)), dtype=float
)
# Bounded cache of Gauss-reduced periodic subspaces:
# key = (cell_bytes, pbc_tuple) -> (b_red, pinv_b, corr_cart) or None (degenerate).
_REDUCED_BASIS_MAX_ENTRIES: int = 64
_REDUCED_BASIS_CACHE: dict[
    tuple[bytes, tuple[bool, bool, bool]],
    tuple[np.ndarray, np.ndarray, np.ndarray] | None,
] = {}
_REDUCED_BASIS_LOCK = threading.Lock()
# Allow float32 TorchSim cell round-trip drift (~1e-5) on 60° hexagonal cells.
_WELL_REDUCED_DOT_RATIO: float = 0.5 + 1e-4
_GAUSS_REDUCE_MAX_ITERS: int = 32


def _mic_corrections_for_dim(dim: int) -> np.ndarray:
    cached = _MIC_DIM_CORRECTIONS_CACHE.get(dim)
    if cached is not None:
        return cached
    corrections = np.asarray(list(product((-1, 0, 1), repeat=dim)), dtype=float)
    _MIC_DIM_CORRECTIONS_CACHE[dim] = corrections
    return corrections


def _reduce_periodic_basis(basis: np.ndarray) -> np.ndarray:
    """Return a Gauss/Lagrange-reduced basis for 1..3 periodic row vectors in R^3."""
    b = np.asarray(basis, dtype=float).copy()
    d = b.shape[0]
    if d <= 1:
        return b
    for _ in range(_GAUSS_REDUCE_MAX_ITERS):
        norms_sq = np.einsum("ij,ij->i", b, b)
        order = np.argsort(norms_sq)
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
        if not changed:
            break
    return b


def _is_well_reduced_3d(cell_arr: np.ndarray) -> bool:
    """Return True if all 3 rows satisfy pairwise |b_i·b_j| <= (0.5 + tol)||b_i||^2."""
    norms_sq = np.einsum("ij,ij->i", cell_arr, cell_arr)
    if np.any(norms_sq <= CELL_DET_EPS):
        return False
    for i in range(3):
        for j in range(3):
            if i != j and abs(float(np.dot(cell_arr[i], cell_arr[j]))) > (
                _WELL_REDUCED_DOT_RATIO * float(norms_sq[i])
            ):
                return False
    return True


def _mic_corrections_for_pbc(pbc_arr: np.ndarray) -> np.ndarray:
    key = tuple(bool(p) for p in pbc_arr)
    cached = _MIC_CORRECTIONS_CACHE.get(key)
    if cached is not None:
        return cached
    options = [(-1, 0, 1) if p else (0,) for p in key]
    corrections = np.asarray(list(product(*options)), dtype=float)
    _MIC_CORRECTIONS_CACHE[key] = corrections
    return corrections


def _cached_reduced_periodic_basis(
    cell_arr: np.ndarray,
    pbc_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return cached ``(b_red, pinv_b, corr_cart)`` via closed-form Gram inverse."""
    pbc_key = (bool(pbc_arr[0]), bool(pbc_arr[1]), bool(pbc_arr[2]))
    cell_c = np.ascontiguousarray(cell_arr, dtype=np.float64) + 0.0
    key = (cell_c.tobytes(), pbc_key)
    with _REDUCED_BASIS_LOCK:
        if key in _REDUCED_BASIS_CACHE:
            return _REDUCED_BASIS_CACHE[key]

    periodic_rows = cell_c[np.asarray(pbc_key, dtype=bool)]
    b_red = _reduce_periodic_basis(periodic_rows)
    valid_rows = np.einsum("ij,ij->i", b_red, b_red) > CELL_DET_EPS
    b_red = b_red[valid_rows]
    d = int(b_red.shape[0])
    result: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    if d == 0:
        result = None
    elif d == 1:
        norm_sq = float(np.dot(b_red[0], b_red[0]))
        pinv_b = (b_red.T / norm_sq).astype(np.float64)
        result = (b_red, pinv_b, _mic_corrections_for_dim(1) @ b_red)
    else:
        gram = b_red @ b_red.T
        det_g = float(np.linalg.det(gram))
        diag_prod = float(np.prod(np.diag(gram)))
        if not np.isfinite(det_g) or det_g <= CELL_DET_EPS * max(diag_prod, 1.0):
            result = None
        else:
            pinv_b = b_red.T @ np.linalg.inv(gram)
            result = (b_red, pinv_b, _mic_corrections_for_dim(d) @ b_red)

    with _REDUCED_BASIS_LOCK:
        if len(_REDUCED_BASIS_CACHE) >= _REDUCED_BASIS_MAX_ENTRIES:
            _REDUCED_BASIS_CACHE.pop(next(iter(_REDUCED_BASIS_CACHE)))
        _REDUCED_BASIS_CACHE[key] = result
    return result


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
    inv = (
        np.asarray(inv_cell, dtype=float)
        if inv_cell is not None
        else np.linalg.inv(cell)
    )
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
    return np.asarray(points_frac, dtype=float) @ cell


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
            col = wrapped[..., dim] - np.floor(wrapped[..., dim])
            wrapped[..., dim] = np.where((col >= 1.0 - 1e-12) | (col < 0.0), 0.0, col)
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
    if not np.any(pbc):
        return np.asarray(points, dtype=float).copy()
    frac = cart_to_frac(points, cell, inv_cell=inv_cell)
    return frac_to_cart(wrap_fractional(frac, pbc), cell)


def minimum_image_cartesian_delta(
    delta: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
    *,
    inv_cell: np.ndarray | None = None,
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
    inv_cell
        Optional precomputed ``inv(cell)`` (used on the 3D-PBC fast path when
        the cell is already pairwise Gauss-reduced).
    """
    arr = np.asarray(delta, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    cell_arr = np.asarray(cell, dtype=float)
    if (
        not np.any(pbc_arr)
        or cell_arr.shape != (3, 3)
        or not np.all(np.isfinite(cell_arr))
    ):
        return arr.copy()
    if arr.size == 0:
        return arr.copy()

    single = arr.ndim == 1
    flat = arr.reshape(-1, 3)

    # Fast path for 3D PBC with an already-reduced cell when inv_cell is given.
    if inv_cell is not None and bool(np.all(pbc_arr)) and _is_well_reduced_3d(cell_arr):
        inv = np.asarray(inv_cell, dtype=float)
        corr_cart = _mic_corrections_for_pbc(pbc_arr) @ cell_arr
        rem_cart = flat - np.rint(flat @ inv) @ cell_arr
        shifts = rem_cart[:, None, :] - corr_cart[None, :, :]
    else:
        basis_entry = _cached_reduced_periodic_basis(cell_arr, pbc_arr)
        if basis_entry is None:
            return arr.copy()
        b_red, pinv_b, corr_cart = basis_entry
        rem_cart = flat - np.rint(flat @ pinv_b) @ b_red
        shifts = rem_cart[:, None, :] - corr_cart[None, :, :]

    norms_sq = np.einsum("ijk,ijk->ij", shifts, shifts)
    best = np.argmin(norms_sq, axis=1)
    out = shifts[np.arange(shifts.shape[0]), best]

    if single:
        return out[0]
    return out.reshape(arr.shape)


def mic_point_distance(
    a: np.ndarray,
    b: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] | np.ndarray,
) -> float:
    """Minimum-image Euclidean distance between two Cartesian points.

    When *cell* has volume and any axis is periodic, the displacement is folded
    with :func:`minimum_image_cartesian_delta`; otherwise the ordinary Euclidean
    norm is returned.
    """
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    if np.any(pbc_arr) and cell_has_volume(cell):
        delta = minimum_image_cartesian_delta(delta, cell, pbc_arr)
    return float(np.linalg.norm(delta))


def reciprocal_plane_spacings(cell: np.ndarray) -> np.ndarray:
    """Distance between adjacent lattice planes normal to each cell vector.

    Parameters
    ----------
    cell
        3x3 cell matrix.
    """
    if not cell_has_volume(cell):
        return np.full(3, np.inf, dtype=float)
    inv_cell = np.linalg.inv(cell)
    norms = np.linalg.norm(inv_cell, axis=0)
    return 1.0 / norms


def _slab_ortho_basis(cell: np.ndarray) -> np.ndarray:
    """Return a (2, 3) orthonormal basis spanning cell[0] and cell[1]."""
    a = np.asarray(cell[0], dtype=float)
    b = np.asarray(cell[1], dtype=float)
    norm_a = float(np.linalg.norm(a))
    if norm_a < SURFACE_NORMAL_FALLBACK_NORM_EPS:
        e1 = np.array([1.0, 0.0, 0.0])
    else:
        e1 = a / norm_a

    b_perp = b - np.dot(b, e1) * e1
    norm_b_perp = float(np.linalg.norm(b_perp))
    if norm_b_perp < SURFACE_NORMAL_FALLBACK_NORM_EPS:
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
    a = np.asarray(cell[0], dtype=float)
    b = np.asarray(cell[1], dtype=float)
    ab = np.column_stack([a, b])
    pinv_ab_T = np.linalg.pinv(ab).T
    return pinv_ab_T, _slab_ortho_basis(cell)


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
    if norm_n < SURFACE_NORMAL_FALLBACK_NORM_EPS:
        return np.array([0.0, 0.0, 1.0])
    return n / norm_n


def _vacuum_face_sign_with_normal(
    positions: np.ndarray, cell_arr: np.ndarray, n_hat: np.ndarray
) -> float:
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if pos.size == 0:
        return 1.0
    heights = pos @ n_hat
    corners = _UNIT_CUBE_CORNERS @ cell_arr
    c = corners @ n_hat
    vac_plus = float(np.max(c)) - float(np.max(heights))
    vac_minus = float(np.min(heights)) - float(np.min(c))
    if vac_minus > vac_plus + SLAB_VACUUM_FACE_MARGIN_ANG:
        return -1.0
    return 1.0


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
