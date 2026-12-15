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
)
from ..placement._constants import _QUATERNION_NORM_EPS
from .features import _QUAT_FEATURE_NAMES, FEATURE_NAMES

ModelType = Literal["ridge", "gradient_boost"]
TreeSurrogateKind = Literal["random_forest", "extra_trees"]

_POSE_SCALER_STD_FLOOR = 1e-2


def _quat_to_half_rotmat_vec(quats: np.ndarray) -> np.ndarray:
    """Map ``(N, 4)`` quaternions ``(w, x, y, z)`` to ``0.5 * vec(R(q))`` in ``R^9``."""
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    zero_mask = norms < _QUATERNION_NORM_EPS
    safe_norms = np.where(zero_mask, 1.0, norms)
    q = np.where(zero_mask, np.array([[1.0, 0.0, 0.0, 0.0]]), quats / safe_norms)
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

    def __init__(self, scale_floor: float = _POSE_SCALER_STD_FLOOR) -> None:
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
        if isinstance(X, pd.DataFrame):
            self.has_pose_quat_ = (
                self.n_features_in_ >= 4
                and tuple(X.columns[-4:]) == _QUAT_FEATURE_NAMES
            )
        elif self.n_features_in_ == len(FEATURE_NAMES):
            q_norms = np.linalg.norm(arr[:, -4:], axis=1)
            self.has_pose_quat_ = bool(
                np.all(np.isfinite(q_norms)) and np.allclose(q_norms, 1.0, atol=1e-2)
            )
        else:
            self.has_pose_quat_ = False

        n_lead = self.n_features_in_ - 4 if self.has_pose_quat_ else self.n_features_in_
        if n_lead > 0:
            lead = arr[:, :n_lead]
            weights: np.ndarray | None = None
            if sample_weight is not None:
                w_cand = np.clip(
                    np.asarray(sample_weight, dtype=float).ravel(), 0.0, None
                )
                if w_cand.shape[0] != arr.shape[0]:
                    raise ValueError(
                        f"sample_weight length ({w_cand.shape[0]}) must match X ({arr.shape[0]})"
                    )
                if float(np.sum(w_cand)) > 0.0:
                    weights = w_cand
            if weights is not None:
                mean = np.average(lead, axis=0, weights=weights)
                var = np.average(np.square(lead - mean), axis=0, weights=weights)
                std = np.sqrt(np.maximum(var, 0.0))
            else:
                mean = np.mean(lead, axis=0)
                std = np.std(lead, axis=0)
            self.mean_ = np.where(np.isfinite(mean), mean, 0.0)
            self.scale_ = np.where(
                np.isfinite(std) & (std > 0.0),
                np.maximum(std, float(self.scale_floor)),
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
        arr = (
            X.to_numpy(dtype=float)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=float)
        )
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2-D array with {self.n_features_in_} features, "
                f"got shape {arr.shape}"
            )
        n_lead = len(self.mean_)
        if arr.shape[0] == 0:
            n_out = n_lead + (9 if self.has_pose_quat_ else 0)
            return np.empty((0, n_out), dtype=float)
        parts: list[np.ndarray] = []
        if n_lead > 0:
            parts.append((arr[:, :n_lead] - self.mean_) / self.scale_)
        if self.has_pose_quat_:
            parts.append(_quat_to_half_rotmat_vec(arr[:, -4:]))
        return parts[0] if len(parts) == 1 else np.hstack(parts)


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
    return min(int(default_leaf), max(1, int(n_samples) // 3))


def tree_regressor_for_bayesian_surrogate(
    kind: TreeSurrogateKind,
    *,
    n_estimators: int,
    random_state: int,
    n_jobs: int = DEFAULT_N_JOBS,
    min_samples_leaf: int = 2,
    max_depth: int | None = None,
    n_samples: int | None = None,
) -> RandomForestRegressor | ExtraTreesRegressor:
    """Unscaled tree ensemble for BO surrogates on native 8-D features.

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
    if kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=leaf,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=int(n_jobs),
        )
    return ExtraTreesRegressor(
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
    alpha: float = 1.0,
    max_iter: int = DEFAULT_BO_N_ESTIMATORS,
    max_depth: int | None = 4,
    learning_rate: float = 0.1,
    min_samples_leaf: int = 5,
    n_samples: int | None = None,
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

    Returns
    -------
    Pipeline
        Configured scikit-learn pipeline.
    """
    if model_type == "ridge":
        ridge = Ridge(alpha=alpha, random_state=random_state)
        return Pipeline([("scaler", _PoseMetricScaler()), ("regressor", ridge)])
    if model_type == "gradient_boost":
        leaf = (
            clamp_tree_min_samples_leaf(n_samples, min_samples_leaf)
            if n_samples is not None
            else int(min_samples_leaf)
        )
        hgb = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=leaf,
            random_state=random_state,
        )
        return Pipeline([("scaler", _PoseMetricScaler()), ("regressor", hgb)])
    raise ValueError(f"Unknown model_type: {model_type!r}")
