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
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
    POSE_SCALER_STD_FLOOR,
)
from ..placement._constants import _QUATERNION_NORM_EPS
from .features import _QUAT_FEATURE_NAMES, FEATURE_NAMES

ModelType = Literal["ridge", "gradient_boost"]
TreeSurrogateKind = Literal["random_forest", "extra_trees"]

_QUAT_UNIT_NORM_ATOL = 1e-2
_SCALER_FLOOR_MIN = 1e-12
_CONSTANT_FEATURE_STD_EPS = 1e-8
_SMALL_N_LEAF_DIVISOR = 3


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


def _sanitize_sample_weight(
    sample_weight: Any,
    n: int,
    *,
    name: str = "sample_weight",
) -> np.ndarray | None:
    """Validate finite sample weights, clip negatives, and return ``None`` if absent/zero."""
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, dtype=float).ravel()
    if w.shape[0] != n:
        raise ValueError(f"{name} length ({w.shape[0]}) must match expected ({n})")
    if not bool(np.all(np.isfinite(w))):
        raise ValueError(f"{name} must contain finite values")
    w = np.clip(w, 0.0, None)
    if float(np.sum(w)) <= 0.0:
        return None
    return w


_ROTMAT_FLAT_DIM: int = 9


def _quat_to_half_rotmat_vec(quats: np.ndarray) -> np.ndarray:
    """Map ``(N, 4)`` quaternions ``(w, x, y, z)`` to ``0.5 * vec(R(q))`` in ``R^9``."""
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    if bool(np.any(norms < _QUATERNION_NORM_EPS)):
        raise ValueError("Quaternion must have non-zero norm; no identity fallback")
    q = quats / norms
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

    Leading non-quaternion features use variance-floored standardization
    (``std >= scale_floor``), while trailing ``[quat_w, quat_x, quat_y, quat_z]``
    columns map to ``0.5 * vec(R(q))`` without column-wise z-scoring so
    Euclidean distance equals the antipodal-invariant chordal metric
    ``sqrt(2) * sin(theta / 2)`` on ``SO(3)``. Non-pose feature matrices fall
    back to variance-floored z-scoring across all columns.
    """

    def __init__(self, scale_floor: float = POSE_SCALER_STD_FLOOR) -> None:
        """Initialize the pose-metric scaler.

        Parameters
        ----------
        scale_floor
            Minimum standard deviation before substituting unit scale ``1.0``.
        """
        self.scale_floor = scale_floor

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Any = None,
        sample_weight: np.ndarray | None = None,
    ) -> "_PoseMetricScaler":
        """Fit leading-column mean and variance-floored scale from *X*.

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
            if hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
            if self.n_features_in_ == len(FEATURE_NAMES):
                q_norms = np.linalg.norm(arr[:, -n_quat:], axis=1)
                finite_q = np.isfinite(q_norms)
                self.has_pose_quat_ = bool(
                    np.any(finite_q)
                    and np.allclose(q_norms[finite_q], 1.0, atol=_QUAT_UNIT_NORM_ATOL)
                )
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
                    mean = np.average(lead[active], axis=0, weights=weights[active])
                    var = np.average(
                        np.square(lead[active] - mean),
                        axis=0,
                        weights=weights[active],
                    )
                    std = np.sqrt(np.maximum(var, 0.0))
                else:
                    mean = np.zeros(n_lead, dtype=float)
                    std = np.zeros(n_lead, dtype=float)
            else:
                if np.any(finite_rows):
                    mean = np.mean(lead[finite_rows], axis=0)
                    std = np.std(lead[finite_rows], axis=0)
                else:
                    mean = np.zeros(n_lead, dtype=float)
                    std = np.zeros(n_lead, dtype=float)
            self.mean_ = np.where(np.isfinite(mean), mean, 0.0)
            threshold = max(float(self.scale_floor), _SCALER_FLOOR_MIN)
            # Constant / machine-epsilon features keep unit scale (1.0), while
            # small physical variations taper smoothly via max(std, floor)
            # instead of jumping 100x across the threshold.
            self.scale_ = np.where(
                np.isfinite(std) & (std >= _CONSTANT_FEATURE_STD_EPS),
                np.maximum(std, threshold),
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
            parts.append(
                (arr[:, list(self.lead_col_indices_)] - self.mean_) / self.scale_
            )
        if self.has_pose_quat_ and self.quat_col_indices_ is not None:
            parts.append(_quat_to_half_rotmat_vec(arr[:, list(self.quat_col_indices_)]))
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
    return min(int(default_leaf), max(1, int(n_samples) // _SMALL_N_LEAF_DIVISOR))


_DEFAULT_TREE_MIN_SAMPLES_LEAF: int = 2
_DEFAULT_RIDGE_ALPHA: float = 1.0
_DEFAULT_HGB_MAX_DEPTH: int = 4
_DEFAULT_HGB_LEARNING_RATE: float = 0.1
_DEFAULT_HGB_MIN_SAMPLES_LEAF: int = 5


def tree_regressor_for_bayesian_surrogate(
    kind: TreeSurrogateKind,
    *,
    n_estimators: int,
    random_state: int,
    n_jobs: int = DEFAULT_N_JOBS,
    min_samples_leaf: int = _DEFAULT_TREE_MIN_SAMPLES_LEAF,
    max_depth: int | None = None,
    n_samples: int | None = None,
) -> RandomForestRegressor | ExtraTreesRegressor:
    """Build a tree ensemble regressor for BO surrogates (scaled via :class:`_PoseMetricScaler`).

    Parameters
    ----------
    kind
        Type of tree regressor to build.
    n_estimators
        Number of estimators in the ensemble.
    random_state
        Random seed for reproducibility.
    n_jobs
        Parallel workers for fitting/predicting the forest (joblib convention;
        default matches :data:`~metalsurfer._numeric_defaults.DEFAULT_N_JOBS`).
    min_samples_leaf
        Nominal minimum samples per leaf (clamped when *n_samples* is small).
    max_depth
        Optional maximum tree depth.
    n_samples
        Optional training sample count for dynamic small-*N* leaf clamping.

    Returns
    -------
    RandomForestRegressor or ExtraTreesRegressor
        Configured forest estimator.
    """
    leaf = (
        clamp_tree_min_samples_leaf(n_samples, min_samples_leaf)
        if n_samples is not None
        else int(min_samples_leaf)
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
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=int(n_jobs),
    )


def _build_estimator(
    model_type: ModelType,
    random_state: int = DEFAULT_SEED,
    *,
    alpha: float = _DEFAULT_RIDGE_ALPHA,
    max_iter: int = DEFAULT_BO_N_ESTIMATORS,
    max_depth: int | None = _DEFAULT_HGB_MAX_DEPTH,
    learning_rate: float = _DEFAULT_HGB_LEARNING_RATE,
    min_samples_leaf: int = _DEFAULT_HGB_MIN_SAMPLES_LEAF,
    n_samples: int | None = None,
    include_scaler: bool = True,
) -> Pipeline:
    """Build a scikit-learn pipeline for the selected regressor.

    Parameters
    ----------
    model_type
        ``"ridge"`` or ``"gradient_boost"``.
    random_state
        Random seed for reproducibility.
    alpha
        L2 regularization parameter for ``"ridge"``.
    max_iter
        Maximum boosting iterations for ``"gradient_boost"``.
    max_depth
        Maximum tree depth for ``"gradient_boost"``.
    learning_rate
        Boosting shrinkage rate for ``"gradient_boost"``.
    min_samples_leaf
        Nominal minimum samples per leaf for ``"gradient_boost"``.
    n_samples
        Optional training sample count for dynamic small-*N* leaf clamping.
    include_scaler
        Whether to prepend a :class:`_PoseMetricScaler` step.

    Returns
    -------
    Pipeline
        Configured scikit-learn pipeline.
    """
    est: Ridge | HistGradientBoostingRegressor
    if model_type == "ridge":
        est = Ridge(alpha=alpha, random_state=random_state)
    elif model_type == "gradient_boost":
        leaf = (
            clamp_tree_min_samples_leaf(n_samples, min_samples_leaf)
            if n_samples is not None
            else int(min_samples_leaf)
        )
        est = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=leaf,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
    return _wrap_surrogate_pipeline(est, include_scaler=include_scaler)
