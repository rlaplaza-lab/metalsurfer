"""Sklearn estimators and pose-metric scaling for BO surrogates."""

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .._numeric_defaults import (
    DEFAULT_BO_N_ESTIMATORS,
    DEFAULT_HGB_LEARNING_RATE,
    DEFAULT_HGB_MAX_DEPTH,
    DEFAULT_HGB_MIN_SAMPLES_LEAF,
    DEFAULT_N_JOBS,
    DEFAULT_RIDGE_ALPHA,
    DEFAULT_SEED,
    DEFAULT_TREE_MIN_SAMPLES_LEAF,
    POSE_SCALER_STD_FLOOR,
    SMALL_N_LEAF_DIVISOR,
)
from .._utils import check_non_negative
from ..placement.geometry import normalize_quaternions
from .features import _QUAT_FEATURE_NAMES, FEATURE_NAMES

ModelType = Literal["ridge", "gradient_boost"]
TreeSurrogateKind = Literal["random_forest", "extra_trees"]

_QUAT_UNIT_NORM_ATOL = 1e-2
_SCALER_FLOOR_MIN = 1e-12
_CONSTANT_FEATURE_STD_EPS = 1e-8
_CONSTANT_FEATURE_TRANSITION_HI = 1e-3
_CONSTANT_FEATURE_EPS_SCALE = 0.1


def _sanitize_bool_mask(
    mask: Any,
    n: int,
    *,
    name: str = "is_penalty",
    target_name: str = "y",
) -> np.ndarray | None:
    """Validate optional 1-D boolean mask length against *n*."""
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool).ravel()
    if arr.shape[0] != n:
        raise ValueError(
            f"{name} length ({arr.shape[0]}) must match {target_name} ({n})"
        )
    return arr


def _sanitize_groups(
    groups: Any,
    n: int,
    *,
    target_name: str = "y",
) -> np.ndarray | None:
    """Validate optional 1-D CV group array length against *n*."""
    if groups is None:
        return None
    arr = np.asarray(groups).ravel()
    if arr.shape[0] != n:
        raise ValueError(
            f"groups length ({arr.shape[0]}) must match {target_name} ({n})"
        )
    return arr


def _kdtree_nn_distances_finite(tree: Any, points: np.ndarray) -> np.ndarray:
    """Query 1-NN distances from *tree*, returning NaN for rows with non-finite entries."""
    finite = np.all(np.isfinite(points), axis=1)
    if bool(np.all(finite)):
        return np.asarray(tree.query(points, k=1)[0], dtype=float).ravel()
    out = np.full(points.shape[0], np.nan, dtype=float)
    if bool(np.any(finite)):
        out[finite] = np.asarray(
            tree.query(points[finite], k=1)[0], dtype=float
        ).ravel()
    return out


def _column_mean_std_safe(
    values: np.ndarray, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute column-wise mean and std without squaring overflow on huge values."""
    max_abs = np.max(np.abs(values), axis=0)
    safe_scale = np.where(max_abs > 0.0, max_abs, 1.0)
    normed = values / safe_scale
    if weights is not None:
        w_max = float(np.max(weights))
        w_norm = weights / w_max if w_max > 0.0 else weights
        mean_n = np.average(normed, axis=0, weights=w_norm)
        var_n = np.average(np.square(normed - mean_n), axis=0, weights=w_norm)
        std_n = np.sqrt(np.maximum(var_n, 0.0))
    else:
        mean_n = np.mean(normed, axis=0)
        std_n = np.std(normed, axis=0)
    return mean_n * safe_scale, std_n * safe_scale


def _sanitize_sample_weight(
    sample_weight: Any,
    n: int,
) -> np.ndarray | None:
    """Validate finite sample weights, clip negatives, and return ``None`` if absent/zero."""
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, dtype=float).ravel()
    if w.shape[0] != n:
        raise ValueError(
            f"sample_weight length ({w.shape[0]}) must match expected ({n})"
        )
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("sample_weight must contain finite values")
    w = np.clip(w, 0.0, None)
    if float(np.sum(w)) <= 0.0:
        return None
    return w


_ROTMAT_FLAT_DIM: int = 9


def _quat_to_half_rotmat_vec(quats: np.ndarray) -> np.ndarray:
    """Map ``(N, 4)`` quaternions ``(w, x, y, z)`` to ``0.5 * vec(R(q))`` in ``R^9``."""
    arr = np.asarray(quats, dtype=float)
    finite_rows = np.all(np.isfinite(arr), axis=1)
    q = np.full_like(arr, np.nan, dtype=float)
    if bool(np.any(finite_rows)):
        q[finite_rows] = normalize_quaternions(arr[finite_rows], require_nonzero=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return 0.5 * np.column_stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ]
    )


class _PoseMetricScaler(BaseEstimator, TransformerMixin):
    """Z-score spatial/conformer columns and embed pose quaternions as ``R(q)/2``.

    Non-quaternion features use variance-floored standardization with a smooth
    ``C^1`` transition in log-std from unit scale ``1.0`` (for constant /
    machine-epsilon columns) to ``max(std, scale_floor)`` for physical
    variation. Pose quaternion columns ``[quat_w, quat_x, quat_y, quat_z]`` are
    embedded as ``0.5 * vec(R(q))`` in ``R^9`` (appended after the z-scored
    non-quaternion columns) without column-wise z-scoring so Euclidean distance
    equals the antipodal-invariant chordal metric ``sqrt(2) * sin(theta / 2)``
    on ``SO(3)``.

    For :class:`pandas.DataFrame` inputs, quaternion columns are detected by
    name at any column position. For raw :class:`numpy.ndarray` inputs, pose
    embedding activates heuristically only when ``X`` has ``len(FEATURE_NAMES)``
    columns (8), column 3 (``conformer_index``) holds non-negative integers,
    and the trailing 4 columns have unit norm within tolerance; callers with
    generic 8-column arrays or custom column order should pass a DataFrame.
    Non-pose feature matrices fall back to variance-floored z-scoring across
    all columns.
    """

    def __init__(
        self,
        scale_floor: float = POSE_SCALER_STD_FLOOR,
    ) -> None:
        """Initialize the pose-metric scaler.

        Parameters
        ----------
        scale_floor
            Target minimum standard deviation for non-constant features (near-
            constant columns smoothly blend toward unit scale ``1.0`` in
            log-std to avoid a discontinuity at machine epsilon).
        """
        self.scale_floor = scale_floor

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        sample_weight: np.ndarray | None = None,
    ) -> "_PoseMetricScaler":
        """Fit leading-column mean and variance-floored scale from *X*.

        Detects pose quaternion columns by name for DataFrames (at any column
        position) or by the 8-column ``FEATURE_NAMES`` unit-norm/conformer-index
        heuristic for ndarrays. Leading non-quaternion column moments respect
        finite rows and optional positive ``sample_weight``.

        Parameters
        ----------
        X
            Input 2-D feature table or array.
        y
            Ignored target placeholder for sklearn pipeline compatibility.
        sample_weight
            Optional non-negative per-row weights for leading-column moments.

        Returns
        -------
        _PoseMetricScaler
            Fitted scaler instance.
        """
        del y
        if isinstance(X, pd.DataFrame) and X.columns.has_duplicates:
            raise ValueError("X must not contain duplicate column names")
        arr = (
            X.to_numpy(dtype=float)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=float)
        )
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("X must be a non-empty 2-D feature matrix")
        self.n_features_in_ = int(arr.shape[1])
        lead_idx: list[int]
        quat_idx: list[int] | None = None
        n_quat = len(_QUAT_FEATURE_NAMES)
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        if isinstance(X, pd.DataFrame):
            col_to_pos = {col: i for i, col in enumerate(X.columns)}
            if self.n_features_in_ >= n_quat and all(
                q in col_to_pos for q in _QUAT_FEATURE_NAMES
            ):
                quat_idx = [col_to_pos[q] for q in _QUAT_FEATURE_NAMES]
                quat_set = set(quat_idx)
                lead_idx = [i for i in range(self.n_features_in_) if i not in quat_set]
                self.has_pose_quat_ = True
            else:
                lead_idx = list(range(self.n_features_in_))
                self.has_pose_quat_ = False
        else:
            if self.n_features_in_ == len(FEATURE_NAMES):
                q_block = arr[:, -n_quat:]
                finite_q = np.all(np.isfinite(q_block), axis=1)
                if bool(np.any(finite_q)):
                    q_fin = q_block[finite_q]
                    max_abs_q = float(np.max(np.abs(q_fin)))
                    conf_col = arr[finite_q, FEATURE_NAMES.index("conformer_index")]
                    conf_fin = conf_col[np.isfinite(conf_col)]
                    conf_valid = bool(
                        conf_fin.size > 0
                        and np.all(conf_fin >= 0.0)
                        and np.all(np.floor(conf_fin) == conf_fin)
                    )
                    self.has_pose_quat_ = bool(
                        conf_valid
                        and max_abs_q <= 1.0 + _QUAT_UNIT_NORM_ATOL
                        and np.allclose(
                            np.linalg.norm(q_fin, axis=1),
                            1.0,
                            atol=_QUAT_UNIT_NORM_ATOL,
                        )
                    )
                else:
                    self.has_pose_quat_ = False
            else:
                self.has_pose_quat_ = False
            if self.has_pose_quat_:
                lead_idx = list(range(self.n_features_in_ - n_quat))
                quat_idx = list(
                    range(self.n_features_in_ - n_quat, self.n_features_in_)
                )
            else:
                lead_idx = list(range(self.n_features_in_))

        self.lead_col_indices_: tuple[int, ...] = tuple(lead_idx)
        self.quat_col_indices_: tuple[int, ...] | None = (
            tuple(quat_idx) if quat_idx is not None else None
        )
        n_lead = len(lead_idx)
        weights = _sanitize_sample_weight(sample_weight, arr.shape[0])
        if n_lead > 0:
            lead = arr[:, lead_idx]
            finite_rows = np.all(np.isfinite(lead), axis=1)
            if weights is not None:
                active = finite_rows & (weights > 0.0)
                if np.any(active):
                    mean, std = _column_mean_std_safe(lead[active], weights[active])
                else:
                    mean = np.zeros(n_lead, dtype=float)
                    std = np.zeros(n_lead, dtype=float)
            else:
                if np.any(finite_rows):
                    mean, std = _column_mean_std_safe(lead[finite_rows])
                else:
                    mean = np.zeros(n_lead, dtype=float)
                    std = np.zeros(n_lead, dtype=float)
            self.mean_ = np.where(np.isfinite(mean), mean, 0.0)
            threshold = max(
                check_non_negative("scale_floor", self.scale_floor), _SCALER_FLOOR_MIN
            )
            # Smooth C1 transition in log-std from unit scale (1.0) for constant
            # / machine-epsilon features to max(std, threshold) for physical
            # variation, eliminating any step cliff at std = 1e-8.
            eps = min(
                _CONSTANT_FEATURE_STD_EPS, _CONSTANT_FEATURE_EPS_SCALE * threshold
            )
            hi = min(_CONSTANT_FEATURE_TRANSITION_HI, threshold)
            pos_finite = np.isfinite(std) & (std > 0.0)
            safe_std = np.where(pos_finite, std, 1.0)
            log_eps = float(np.log10(eps))
            log_hi = float(np.log10(hi))
            t = np.clip((np.log10(safe_std) - log_eps) / (log_hi - log_eps), 0.0, 1.0)
            smooth_t = t * t * (3.0 - 2.0 * t)
            blended_floor = np.power(threshold, smooth_t)
            self.scale_ = np.where(
                pos_finite,
                np.maximum(std, blended_floor),
                1.0,
            )
        else:
            self.mean_ = np.empty(0, dtype=float)
            self.scale_ = np.empty(0, dtype=float)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Transform *X* into scaled Euclidean pose-metric coordinates.

        Parameters
        ----------
        X
            Input 2-D feature table or array matching ``n_features_in_``.

        Returns
        -------
        np.ndarray
            Transformed 2-D float array (13-D for 8-D pose inputs).
        """
        if not hasattr(self, "mean_"):
            raise RuntimeError("_PoseMetricScaler is not fitted")
        if isinstance(X, pd.DataFrame):
            if X.columns.has_duplicates:
                raise ValueError("X must not contain duplicate column names")
            if hasattr(self, "feature_names_in_"):
                expected = list(self.feature_names_in_)
                missing = [col for col in expected if col not in X.columns]
                if missing:
                    raise ValueError(
                        f"Missing required feature columns: {', '.join(map(str, missing))}"
                    )
                if len(X.columns) != len(expected):
                    raise ValueError(
                        f"Expected {len(expected)} feature columns ({expected}), "
                        f"got {len(X.columns)} ({list(X.columns)})"
                    )
                arr = X.loc[:, expected].to_numpy(dtype=float)
            else:
                cols = list(X.columns)
                if (
                    self.has_pose_quat_
                    and self.quat_col_indices_ is not None
                    and all(q in X.columns for q in _QUAT_FEATURE_NAMES)
                ):
                    actual_q = tuple(cols.index(q) for q in _QUAT_FEATURE_NAMES)
                    if actual_q != self.quat_col_indices_:
                        raise ValueError(
                            "DataFrame quaternion column positions "
                            f"{actual_q} do not match ndarray-fitted scaler "
                            f"quaternion indices {self.quat_col_indices_}"
                        )
                if set(cols) == set(FEATURE_NAMES) and cols != list(FEATURE_NAMES):
                    raise ValueError(
                        "DataFrame pose feature columns are out of canonical order "
                        f"for an ndarray-fitted scaler: got {cols}"
                    )
                arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2-D array with {self.n_features_in_} features, "
                f"got shape {arr.shape}"
            )
        n_lead = len(self.mean_)
        if arr.shape[0] == 0:
            n_out = n_lead + (_ROTMAT_FLAT_DIM if self.has_pose_quat_ else 0)
            return np.empty((0, n_out), dtype=float)
        parts: list[np.ndarray] = []
        if n_lead > 0:
            lead_sel: slice | list[int] = (
                slice(0, n_lead)
                if self.lead_col_indices_ == tuple(range(n_lead))
                else list(self.lead_col_indices_)
            )
            parts.append((arr[:, lead_sel] - self.mean_) / self.scale_)
        if self.has_pose_quat_ and self.quat_col_indices_ is not None:
            q_start = self.quat_col_indices_[0]
            q_end = q_start + len(self.quat_col_indices_)
            quat_sel: slice | list[int] = (
                slice(q_start, q_end)
                if self.quat_col_indices_ == tuple(range(q_start, q_end))
                else list(self.quat_col_indices_)
            )
            parts.append(_quat_to_half_rotmat_vec(arr[:, quat_sel]))
        return parts[0] if len(parts) == 1 else np.hstack(parts)


def _wrap_surrogate_pipeline(reg: Any, *, include_scaler: bool = True) -> Pipeline:
    """Wrap *reg* in a scikit-learn Pipeline with an optional :class:`_PoseMetricScaler`."""
    steps: list[tuple[str, Any]] = (
        [("scaler", _PoseMetricScaler()), ("regressor", reg)]
        if include_scaler
        else [("regressor", reg)]
    )
    return Pipeline(steps)


def clamp_tree_min_samples_leaf(n_samples: int, default_leaf: int) -> int:
    """Clamp tree ``min_samples_leaf`` for small-*N* BO rounds.

    Parameters
    ----------
    n_samples
        Number of training samples available for fitting.
    default_leaf
        Nominal ``min_samples_leaf`` for large training sets.

    Returns
    -------
    int
        ``min(default_leaf, max(1, n_samples // 3))``.
    """
    return min(int(default_leaf), max(1, int(n_samples) // SMALL_N_LEAF_DIVISOR))


def tree_regressor_for_bayesian_surrogate(
    kind: TreeSurrogateKind,
    *,
    n_estimators: int,
    random_state: int | None,
    n_jobs: int | None = DEFAULT_N_JOBS,
    n_samples: int | None = None,
) -> RandomForestRegressor | ExtraTreesRegressor:
    """Build a tree ensemble regressor for BO surrogates (scaled via :class:`_PoseMetricScaler`)."""
    leaf = (
        clamp_tree_min_samples_leaf(n_samples, DEFAULT_TREE_MIN_SAMPLES_LEAF)
        if n_samples is not None
        else DEFAULT_TREE_MIN_SAMPLES_LEAF
    )
    tree_cls: type[RandomForestRegressor] | type[ExtraTreesRegressor]
    if kind == "random_forest":
        tree_cls = RandomForestRegressor
    elif kind == "extra_trees":
        tree_cls = ExtraTreesRegressor
    else:
        raise ValueError(
            f"Unknown tree surrogate kind {kind!r}; "
            "expected 'random_forest' or 'extra_trees'"
        )
    return tree_cls(
        n_estimators=n_estimators,
        min_samples_leaf=leaf,
        random_state=random_state,
        n_jobs=None if n_jobs is None else int(n_jobs),
    )


def _build_estimator(
    model_type: ModelType,
    random_state: int | None = DEFAULT_SEED,
    *,
    max_iter: int = DEFAULT_BO_N_ESTIMATORS,
    n_samples: int | None = None,
    include_scaler: bool = True,
) -> Pipeline:
    """Build a scikit-learn pipeline for the selected regressor."""
    est: Ridge | HistGradientBoostingRegressor
    if model_type == "ridge":
        est = Ridge(alpha=DEFAULT_RIDGE_ALPHA, random_state=random_state)
    elif model_type == "gradient_boost":
        leaf = (
            clamp_tree_min_samples_leaf(n_samples, DEFAULT_HGB_MIN_SAMPLES_LEAF)
            if n_samples is not None
            else DEFAULT_HGB_MIN_SAMPLES_LEAF
        )
        est = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=DEFAULT_HGB_MAX_DEPTH,
            learning_rate=DEFAULT_HGB_LEARNING_RATE,
            min_samples_leaf=leaf,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
    return _wrap_surrogate_pipeline(est, include_scaler=include_scaler)
