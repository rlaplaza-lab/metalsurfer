"""Surrogate training, ensembles, and uncertainty prediction."""

import logging
import math
import warnings
from collections.abc import Sequence
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble._forest import BaseForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline

from ..._numeric_defaults import (
    DEFAULT_BO_N_ESTIMATORS,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
    GP_CONSTANT_BOUNDS,
    GP_LENGTH_SCALE_BOUNDS,
    GP_MATERN_NU,
    GP_N_RESTARTS_OPTIMIZER,
    GP_PENALTY_ALPHA,
    GP_PHYSICAL_ALPHA,
    NN_LENGTHSCALE_FLOOR,
    RESIDUAL_ANCHOR_WEIGHT_FRACTION,
    RESIDUAL_OOF_MAX_FOLDS,
    RESIDUAL_OOF_MIN_SAMPLES,
    RESIDUAL_SIGMA_DISTANCE_TEMPER,
    RESIDUAL_SIGMA_MAX_INFLATION,
    RESIDUAL_STD_FLOOR,
    RESIDUAL_STD_RELATIVE_FLOOR,
)
from ..._utils import check_non_negative_int
from ..regression import (
    TreeSurrogateKind,
    _build_estimator,
    _kdtree_nn_distances_finite,
    _PoseMetricScaler,
    _sanitize_bool_mask,
    _sanitize_groups,
    _sanitize_sample_weight,
    _wrap_surrogate_pipeline,
    clamp_tree_min_samples_leaf,
    tree_regressor_for_bayesian_surrogate,
)
from .types import DEFAULT_ENSEMBLE_MEMBERS, SurrogateType

logger = logging.getLogger(__name__)

_PARALLEL_TREE_PREDICT_MIN_WORK = 250_000


def matern_length_scale_for_n_features(n_features: int) -> float:
    """Characteristic length scale for BO GP: sqrt(number of features).

    Parameters
    ----------
    n_features
        Number of features.
    """
    if n_features < 1:
        raise ValueError(f"n_features must be >= 1, got {n_features}")
    return float(np.sqrt(n_features))


def _gaussian_process_regressor(
    n_features: int,
    random_state: int | None,
    *,
    alpha: float | np.ndarray = GP_PHYSICAL_ALPHA,
) -> GaussianProcessRegressor:
    """Matern GP with marginal-likelihood-tuned length scale.

    Initialized at ``sqrt(n_features)`` from the intrinsic pose feature count;
    the length scale is optimized within ``GP_LENGTH_SCALE_BOUNDS`` during ``fit``.
    """
    length_scale = matern_length_scale_for_n_features(n_features)
    kernel = ConstantKernel(1.0, constant_value_bounds=GP_CONSTANT_BOUNDS) * Matern(
        length_scale=length_scale,
        length_scale_bounds=GP_LENGTH_SCALE_BOUNDS,
        nu=GP_MATERN_NU,
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha,
        normalize_y=True,
        random_state=random_state,
        n_restarts_optimizer=GP_N_RESTARTS_OPTIMIZER,
    )


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """Average several BO surrogates; combine mean and disagreement as uncertainty.

    Each member reports ``sigma`` with different semantics (inter-tree std for
    forests, OOF residual RMSE for ridge/HGB, GP posterior std for
    ``gaussian_process``). :meth:`predict_with_uncertainty` combines them as
    ``sqrt(mean(sigma^2) + var(mu))`` — a heuristic exploration signal, not a
    calibrated predictive variance. When ``sample_weight`` is provided (e.g.
    transfer BO), ``gaussian_process`` is excluded automatically because
    scikit-learn's GP does not accept per-sample weights.
    """

    def __init__(
        self,
        member_surrogates: tuple[str, ...] = DEFAULT_ENSEMBLE_MEMBERS,
        n_estimators: int = DEFAULT_BO_N_ESTIMATORS,
        random_state: int | None = DEFAULT_SEED,
        n_jobs: int | None = DEFAULT_N_JOBS,
    ) -> None:
        """Instantiate the ensemble regressor.

        Parameters
        ----------
        member_surrogates
            Tuple of surrogate model identifiers.
        n_estimators
            Number of estimators per member.
        random_state
            Random seed for reproducibility.
        n_jobs
            Parallel workers forwarded to tree members and per-tree
            uncertainty prediction (joblib convention; default matches
            :data:`~metalsurfer._numeric_defaults.DEFAULT_N_JOBS`).
        """
        self.member_surrogates = member_surrogates
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        attach_uncertainty: bool = True,
        is_penalty: Sequence[bool] | np.ndarray | None = None,
        precomputed_oof_residuals: np.ndarray | None = None,
        groups: Sequence[int] | np.ndarray | None = None,
    ) -> "EnsembleRegressor":
        """Fit each ensemble member.

        Parameters
        ----------
        X
            Feature matrix.
        y
            Target values.
        sample_weight
            Optional per-sample weights. Excludes ``"gaussian_process"`` when
            provided.
        attach_uncertainty
            Whether to attach residual uncertainty on deterministic members.
        is_penalty
            Optional boolean mask marking synthetic failure-penalty rows.
        precomputed_oof_residuals
            Optional held-out residuals forwarded to deterministic members so
            redundant K-fold CV is skipped when transfer OOF already ran.
        groups
            Optional integer group labels for leak-free grouped OOF residual
            estimation.

        Returns
        -------
        EnsembleRegressor
            Fitted self.
        """
        self.members_: list[Pipeline] = []
        self.bo_oof_failed_: bool = False
        if not self.member_surrogates:
            raise ValueError("member_surrogates must not be empty")
        for spec in self.member_surrogates:
            if spec == "ensemble":
                raise ValueError("EnsembleRegressor cannot nest another ensemble")
        base_seed = (
            None
            if self.random_state is None
            else check_non_negative_int("random_state", self.random_state)
        )
        w_arr = _sanitize_sample_weight(sample_weight, len(X))
        if sample_weight is not None:
            active_specs = tuple(
                s for s in self.member_surrogates if s != "gaussian_process"
            )
            if not active_specs:
                raise ValueError(
                    "sample_weight is not supported when gaussian_process is the "
                    "only ensemble member"
                )
            if len(active_specs) < len(self.member_surrogates):
                logger.log(
                    logging.WARNING if attach_uncertainty else logging.DEBUG,
                    "EnsembleRegressor: excluding 'gaussian_process' member because "
                    "sample_weight was provided; using %s",
                    active_specs,
                )
        else:
            active_specs = tuple(self.member_surrogates)
        self.active_member_surrogates_: tuple[str, ...] = active_specs

        X_fit, y_fit, w_fit, pen_fit, oof_fit, grp_fit = _drop_zero_weight_rows(
            X, y, w_arr, is_penalty, precomputed_oof_residuals, groups
        )
        self.scaler_ = _PoseMetricScaler()
        X_scaled = self.scaler_.fit_transform(X_fit, sample_weight=w_fit)
        n_intrinsic_features = self.scaler_.n_features_in_

        for idx, spec in enumerate(active_specs):
            member_seed = None if base_seed is None else (base_seed + idx) % (2**32)
            self.members_.append(
                train_surrogate(
                    X_scaled,
                    y_fit,
                    surrogate=cast(SurrogateType, spec),
                    n_estimators=self.n_estimators,
                    random_state=member_seed,
                    sample_weight=w_fit,
                    attach_uncertainty=attach_uncertainty,
                    n_jobs=self.n_jobs,
                    precomputed_oof_residuals=oof_fit,
                    is_penalty=pen_fit,
                    groups=grp_fit,
                    _pre_scaled=True,
                    _n_intrinsic_features=n_intrinsic_features,
                    _oof_X=X_fit,
                )
            )
        self.bo_oof_failed_ = any(m.bo_oof_failed_ for m in self.members_)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict mean values directly without computing member uncertainties.

        Parameters
        ----------
        X
            Feature matrix.

        Returns
        -------
        np.ndarray
            Predicted means.
        """
        if not getattr(self, "members_", None):
            raise RuntimeError("EnsembleRegressor is not fitted")
        X_scaled = self.scaler_.transform(X)
        if len(X_scaled) == 0:
            return np.empty(0, dtype=float)
        preds = [
            np.asarray(member.predict(X_scaled), dtype=float).ravel()
            for member in self.members_
        ]
        return np.mean(np.vstack(preds), axis=0)

    def predict_with_uncertainty(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        n_jobs: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict with uncertainty estimates.

        Combines member ``(mu, sigma)`` pairs as
        ``sqrt(mean(sigma^2) + var(mu))``. Member sigmas are not harmonized to
        a single uncertainty semantics; the result is a heuristic, not a
        calibrated predictive variance.

        Parameters
        ----------
        X
            Feature matrix.
        n_jobs
            Optional override for per-tree parallel prediction workers.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (mean, standard deviation) per sample.
        """
        if not getattr(self, "members_", None):
            raise RuntimeError("EnsembleRegressor is not fitted")
        X_scaled = self.scaler_.transform(X)
        if len(X_scaled) == 0:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)
        effective_jobs = self.n_jobs if n_jobs is None else int(n_jobs)
        mus: list[np.ndarray] = []
        sigmas: list[np.ndarray] = []
        for member in self.members_:
            mu_i, sigma_i = predict_with_uncertainty(
                member, X_scaled, n_jobs=effective_jobs
            )
            mus.append(np.asarray(mu_i, dtype=float).ravel())
            sigmas.append(np.asarray(sigma_i, dtype=float).ravel())
        mus_arr = np.vstack(mus)
        mu_ens = mus_arr.mean(axis=0)
        sigmas_arr = np.vstack(sigmas)
        aleatoric = np.mean(np.square(sigmas_arr), axis=0)
        epistemic = np.var(mus_arr, axis=0)
        sigma_ens = np.sqrt(np.maximum(aleatoric + epistemic, 0.0))
        return mu_ens, sigma_ens


def _pipeline_fit_kwargs(
    pipeline: Pipeline,
    sample_weight: np.ndarray | None,
) -> dict[str, Any]:
    if sample_weight is None:
        return {}
    weights = np.asarray(sample_weight, dtype=float)
    kwargs: dict[str, Any] = {"regressor__sample_weight": weights}
    if "scaler" in pipeline.named_steps and isinstance(
        pipeline.named_steps["scaler"], _PoseMetricScaler
    ):
        kwargs["scaler__sample_weight"] = weights
    return kwargs


def _residual_oof_kfold(
    n: int,
    random_state: int | None,
    groups: Sequence[int] | np.ndarray | None = None,
) -> KFold | GroupKFold:
    """Shuffled K-fold (or GroupKFold when *groups* has duplicates) for OOF estimation."""
    n_splits = min(RESIDUAL_OOF_MAX_FOLDS, n)
    grp_arr = _sanitize_groups(groups, n, target_name="n")
    if grp_arr is not None:
        n_unique = int(np.unique(grp_arr).size)
        if n_unique < 2:
            raise ValueError(
                f"Need at least 2 unique groups for grouped OOF CV, got {n_unique}"
            )
        if n_unique < n:
            return GroupKFold(n_splits=min(n_splits, n_unique))
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _median_nn_lengthscale(
    points: np.ndarray,
    *,
    kdtree: KDTree | None = None,
) -> float:
    """Median 1-NN separation across distinct finite rows; ``1.0`` if fewer than two."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 2:
        return 1.0
    finite_mask = np.all(np.isfinite(arr), axis=1)
    if not bool(np.all(finite_mask)):
        arr = arr[finite_mask]
        kdtree = None
    if len(arr) < 2:
        return 1.0
    tree = kdtree if kdtree is not None else KDTree(arr)
    nn_dist = np.asarray(cast(Any, tree).query(arr, k=2)[0], dtype=float)[:, 1]
    if bool(np.any(nn_dist == 0.0)):
        unique_arr = np.unique(arr, axis=0)
        if len(unique_arr) < 2:
            return 1.0
        nn_dist = np.asarray(
            cast(Any, KDTree(unique_arr)).query(unique_arr, k=2)[0],
            dtype=float,
        )[:, 1]
    pos = nn_dist[np.isfinite(nn_dist) & (nn_dist > 0.0)]
    if pos.size == 0:
        return 1.0
    return max(float(np.median(pos)), NN_LENGTHSCALE_FLOOR)


def _format_residual_std(pipeline: Pipeline) -> str:
    """Render the attached residual std for logging, or "n/a" when skipped."""
    value = getattr(pipeline.named_steps["regressor"], "bo_residual_std_", None)
    return "n/a" if value is None else f"{float(value):.4f}"


def _slice_rows(
    X: pd.DataFrame | np.ndarray, indices: np.ndarray
) -> pd.DataFrame | np.ndarray:
    """Slice rows of *X* while preserving DataFrame column metadata."""
    if isinstance(X, pd.DataFrame):
        return X.iloc[indices]
    return np.asarray(X)[indices]


def _sanitize_oof_residuals(
    oof_residuals: np.ndarray | None,
    n_samples: int,
) -> np.ndarray | None:
    """Convert optional *oof_residuals* to a 1-D float array matching *n_samples*."""
    if oof_residuals is None:
        return None
    oof_arr = np.asarray(oof_residuals, dtype=float).ravel()
    if oof_arr.size != n_samples:
        raise ValueError(
            f"precomputed_oof_residuals length ({oof_arr.size}) must match "
            f"y ({n_samples})"
        )
    return oof_arr


def _drop_zero_weight_rows(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    w_arr: np.ndarray | None,
    is_penalty: Sequence[bool] | np.ndarray | None,
    oof_residuals: np.ndarray | None = None,
    groups: Sequence[int] | np.ndarray | None = None,
) -> tuple[
    pd.DataFrame | np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Drop zero-weight rows before fitting so tree/ensemble models cannot emit NaN."""
    y_arr = np.asarray(y, dtype=float).ravel()
    if len(X) != len(y_arr):
        raise ValueError(
            f"X ({len(X)}) and y ({len(y_arr)}) must have the same number of rows"
        )
    pen_arr = _sanitize_bool_mask(is_penalty, len(y_arr))
    grp_arr = _sanitize_groups(groups, len(y_arr), target_name="y")
    oof_arr = _sanitize_oof_residuals(oof_residuals, len(y_arr))
    if w_arr is None:
        return X, y_arr, None, pen_arr, oof_arr, grp_arr
    pos = w_arr > 0.0
    if bool(np.all(pos)):
        return X, y_arr, w_arr, pen_arr, oof_arr, grp_arr
    idx = np.flatnonzero(pos)
    return (
        _slice_rows(X, idx),
        y_arr[idx],
        w_arr[idx],
        None if pen_arr is None else pen_arr[idx],
        None if oof_arr is None else oof_arr[idx],
        None if grp_arr is None else grp_arr[idx],
    )


def _subset_weights(
    weights: np.ndarray | None,
    selector: np.ndarray,
) -> np.ndarray | None:
    """Slice *weights* by *selector*, returning None when empty or zero-sum."""
    if weights is None:
        return None
    sub = weights[selector]
    return sub if float(np.sum(sub)) > 0.0 else None


def _weighted_rms(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Return weighted (or unweighted) root-mean-square of *values*."""
    sq = np.square(values)
    if weights is not None:
        w_max = float(np.max(weights))
        w_norm = weights / w_max if w_max > 0.0 else weights
        return float(np.sqrt(np.average(sq, weights=w_norm)))
    return float(np.sqrt(np.mean(sq)))


def _oof_splits(
    n_samples: int,
    random_state: int | None,
    groups: Sequence[int] | np.ndarray | None,
    *,
    target_name: str = "y",
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Validate optional *groups* and return K-fold/GroupKFold index splits, or ``None``."""
    grp_arr = _sanitize_groups(groups, n_samples, target_name=target_name)
    if grp_arr is not None and int(np.unique(grp_arr).size) < 2:
        return None
    cv = _residual_oof_kfold(n_samples, random_state, groups=grp_arr)
    split_groups = None if isinstance(cv, KFold) else grp_arr
    return list(cv.split(np.arange(n_samples), groups=split_groups))


def _out_of_fold_residual_std(
    pipeline: Pipeline,
    X: pd.DataFrame | np.ndarray,
    y_arr: np.ndarray,
    *,
    random_state: int | None,
    sample_weight: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
    groups: Sequence[int] | np.ndarray | None = None,
    _failure_flag: list[bool] | None = None,
) -> float | None:
    """Return cross-validated residual RMSE, or None when not estimable.

    Invoked by :func:`_attach_residual_uncertainty` for Ridge,
    HistGradientBoostingRegressor, and interpolating learners when no
    precomputed OOF residuals were supplied.
    """
    n_raw = int(y_arr.size)
    w_arr = _sanitize_sample_weight(sample_weight, n_raw)
    grp_arr = _sanitize_groups(groups, n_raw, target_name="y")
    if w_arr is not None:
        pos = w_arr > 0.0
        if not bool(np.all(pos)):
            pos_idx = np.flatnonzero(pos)
            X = _slice_rows(X, pos_idx)
            y_arr = y_arr[pos_idx]
            w_arr = w_arr[pos_idx]
            if eval_mask is not None:
                eval_mask = eval_mask[pos_idx]
            if grp_arr is not None:
                grp_arr = grp_arr[pos_idx]
    n = int(y_arr.size)
    if n < RESIDUAL_OOF_MIN_SAMPLES:
        return None
    if eval_mask is not None and not bool(np.any(eval_mask)):
        return None
    oof = np.empty(n, dtype=float)
    try:
        splits = _oof_splits(n, random_state, grp_arr, target_name="y")
        if splits is None:
            return None
        for train_idx, test_idx in splits:
            w_tr = _subset_weights(w_arr, train_idx)
            if w_arr is not None and w_tr is None:
                return None
            fold_pipe = clone(pipeline)
            fold_reg = fold_pipe.named_steps.get("regressor")
            if (
                fold_reg is not None
                and hasattr(fold_reg, "min_samples_leaf")
                and isinstance(fold_reg.min_samples_leaf, int)
            ):
                fold_reg.min_samples_leaf = clamp_tree_min_samples_leaf(
                    len(train_idx), fold_reg.min_samples_leaf
                )
            X_tr = _slice_rows(X, train_idx)
            X_te = _slice_rows(X, test_idx)
            fold_pipe.fit(
                X_tr,
                y_arr[train_idx],
                **_pipeline_fit_kwargs(fold_pipe, w_tr),
            )
            oof[test_idx] = np.asarray(fold_pipe.predict(X_te), dtype=float).ravel()
    except (ValueError, RuntimeError) as exc:
        logger.warning(
            "Out-of-fold residual estimation failed (%s); "
            "falling back to in-sample residual floor",
            exc,
        )
        if _failure_flag is not None:
            _failure_flag.append(True)
        return None
    resid = y_arr - oof
    w_eval = w_arr
    if eval_mask is not None:
        resid = resid[eval_mask]
        w_eval = _subset_weights(w_arr, eval_mask)
        if resid.size == 0 or (w_arr is not None and w_eval is None):
            return None
    if not np.all(np.isfinite(resid)):
        logger.warning(
            "Out-of-fold residual estimation produced non-finite residuals; "
            "falling back to in-sample residual floor"
        )
        if _failure_flag is not None:
            _failure_flag.append(True)
        return None
    return _weighted_rms(resid, w_eval)


def _attach_residual_uncertainty(
    pipeline: Pipeline,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    random_state: int | None = DEFAULT_SEED,
    sample_weight: np.ndarray | None = None,
    precomputed_oof_residuals: np.ndarray | None = None,
    is_penalty: Sequence[bool] | np.ndarray | None = None,
    groups: Sequence[int] | np.ndarray | None = None,
    pre_scaled: bool = False,
    oof_X: pd.DataFrame | np.ndarray | None = None,
) -> None:
    """Store residual RMSE and scaled training features for distance-aware σ.

    Deterministic surrogates (ridge / HGB) have no epistemic σ from the
    estimator itself. Using residual RMSE plus nearest-neighbour distance in
    the training-fitted ``_PoseMetricScaler`` space restores usable EI/PI/LCB
    without changing the mean predictor. This training-fitted anchor space
    (which includes ``conformer_index`` and weights substantial-weight rows
    ``w >= 0.5 * max(w)``) is intentionally separate from the pool-fitted
    diversity metric space in ``acquisition.py`` and the joint prior+current
    non-conformer transfer similarity space in ``transfer.py``.

    When *sample_weight* is provided, residual variance and target spread are
    weighted so downweighted prior-step rows cannot inflate ``bo_residual_std_``,
    and the 1-NN KDTree is built from substantial-weight rows
    (``w >= 0.5 * max(w)``).
    """
    regressor = pipeline.named_steps["regressor"]
    y_arr = np.asarray(y, dtype=float).ravel()
    pipe_scaler = None if pre_scaled else pipeline.named_steps.get("scaler")
    X_scaled: np.ndarray | None = None
    if isinstance(pipe_scaler, _PoseMetricScaler):
        X_scaled = np.asarray(pipe_scaler.transform(X), dtype=np.float64)
        pred = regressor.predict(X_scaled)
    else:
        pred = pipeline.predict(X)
    resid = y_arr - np.asarray(pred, dtype=float).ravel()
    n = int(resid.size)

    w_arr = _sanitize_sample_weight(sample_weight, n)

    eval_mask: np.ndarray | None = None
    y_eval, resid_eval, w_eval = y_arr, resid, w_arr
    pen = _sanitize_bool_mask(is_penalty, n)
    if pen is not None and int(np.count_nonzero(~pen)) >= 2:
        eval_mask = ~pen
        y_eval = y_arr[eval_mask]
        resid_eval = resid[eval_mask]
        w_eval = _subset_weights(w_arr, eval_mask)

    if len(y_eval) <= 1:
        spread = 0.0
    elif w_eval is not None:
        y_mean = float(np.average(y_eval, weights=w_eval))
        spread = _weighted_rms(y_eval - y_mean, w_eval)
    else:
        spread = float(np.std(y_eval))

    if w_eval is not None:
        w_max_eval = float(np.max(w_eval))
        w_norm = w_eval / w_max_eval if w_max_eval > 0.0 else w_eval
        w_sum = float(np.sum(w_norm))
        w_sq_sum = float(np.sum(np.square(w_norm)))
        n_eff = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 1.0
        bessel = n_eff / max(n_eff - 1.0, 1.0)
        weighted_mse = float(np.average(np.square(resid_eval), weights=w_norm))
        in_sample_std = float(np.sqrt(weighted_mse * bessel))
    else:
        in_sample_std = float(
            np.sqrt(np.sum(np.square(resid_eval)) / max(int(resid_eval.size) - 1, 1))
        )

    floor = max(RESIDUAL_STD_FLOOR, RESIDUAL_STD_RELATIVE_FLOOR * spread)
    residual_std = in_sample_std
    oof_std: float | None = None
    oof_failed: list[bool] = []
    oof_arr = _sanitize_oof_residuals(precomputed_oof_residuals, n)
    if oof_arr is not None:
        oof_mask = np.isfinite(oof_arr)
        if eval_mask is not None:
            oof_mask = oof_mask & eval_mask
        n_finite_oof = int(np.count_nonzero(oof_mask))
        if n_finite_oof >= 2:
            oof_vals = oof_arr[oof_mask]
            oof_weights = _subset_weights(w_arr, oof_mask)
            if w_arr is None or oof_weights is not None:
                oof_std = _weighted_rms(oof_vals, oof_weights)
            else:
                logger.warning(
                    "Ignoring invalid precomputed_oof_residuals with zero total "
                    "weight on %d finite eval rows; recomputing OOF residuals",
                    n_finite_oof,
                )
        else:
            logger.warning(
                "Ignoring invalid precomputed_oof_residuals (finite_eval=%d < 2, "
                "total=%d); recomputing OOF residuals",
                n_finite_oof,
                oof_arr.size,
            )
    if oof_std is None and (
        in_sample_std <= floor
        or isinstance(regressor, (HistGradientBoostingRegressor, Ridge))
    ):
        oof_pipe = pipeline
        oof_input = X
        if pre_scaled and oof_X is not None:
            oof_pipe = _wrap_surrogate_pipeline(clone(regressor), include_scaler=True)
            oof_input = oof_X
        oof_std = _out_of_fold_residual_std(
            oof_pipe,
            oof_input,
            y_arr,
            random_state=random_state,
            sample_weight=w_arr,
            eval_mask=eval_mask,
            groups=groups,
            _failure_flag=oof_failed,
        )
    if oof_std is not None:
        residual_std = oof_std

    regressor.bo_oof_failed_ = bool(oof_failed)
    pipeline.bo_oof_failed_ = bool(oof_failed)
    regressor.bo_residual_std_ = (
        max(residual_std, floor) if math.isfinite(residual_std) else floor
    )

    anchor_idx: np.ndarray | None = None
    if w_arr is not None:
        w_max = float(np.max(w_arr))
        anchor_mask = w_arr >= RESIDUAL_ANCHOR_WEIGHT_FRACTION * w_max
        anchor_idx = np.flatnonzero(anchor_mask)

    if pre_scaled:
        regressor.bo_sigma_scaler_ = None
        X_anchor = _slice_rows(X, anchor_idx) if anchor_idx is not None else X
        X_anchor_scaled = np.asarray(X_anchor, dtype=np.float64)
    elif X_scaled is not None:
        regressor.bo_sigma_scaler_ = pipe_scaler
        X_anchor_scaled = X_scaled[anchor_idx] if anchor_idx is not None else X_scaled
    else:
        sigma_scaler = _PoseMetricScaler().fit(X, sample_weight=w_arr)
        regressor.bo_sigma_scaler_ = sigma_scaler
        X_anchor = _slice_rows(X, anchor_idx) if anchor_idx is not None else X
        X_anchor_scaled = np.asarray(sigma_scaler.transform(X_anchor), dtype=np.float64)

    finite_anchors = X_anchor_scaled[np.all(np.isfinite(X_anchor_scaled), axis=1)]
    regressor.bo_X_train_scaled_ = finite_anchors
    kdtree = KDTree(finite_anchors) if len(finite_anchors) > 0 else None
    regressor.bo_X_train_kdtree_ = kdtree
    regressor.bo_lengthscale_ = _median_nn_lengthscale(finite_anchors, kdtree=kdtree)


def _sigma_from_residual(
    regressor: Any,
    X_eval: pd.DataFrame | np.ndarray,
    mu: np.ndarray,
    *,
    X_scaled: np.ndarray | None = None,
) -> np.ndarray:
    """Build per-candidate σ from attached residual stats, else zeros.

    Uses residual RMSE with mild nearest-neighbour inflation, capped at
    ``2 * residual_std`` so EI/PI do not chase arbitrarily far pool points.
    """
    residual_std = getattr(regressor, "bo_residual_std_", None)
    if residual_std is None or not np.isfinite(residual_std) or residual_std <= 0:
        return np.zeros_like(mu)
    base = float(residual_std)
    X_train = getattr(regressor, "bo_X_train_scaled_", None)
    if X_train is None or len(X_train) == 0:
        return np.full_like(mu, base)
    if X_scaled is not None:
        X_e = np.asarray(X_scaled, dtype=np.float64)
    else:
        sigma_scaler = getattr(regressor, "bo_sigma_scaler_", None)
        if sigma_scaler is not None:
            X_e = np.asarray(sigma_scaler.transform(X_eval), dtype=np.float64)
        else:
            X_e = np.asarray(X_eval, dtype=np.float64)
    X_train_arr = np.asarray(X_train, dtype=np.float64)
    if X_train_arr.shape[1] != X_e.shape[1]:
        raise ValueError(
            f"Evaluation feature dimension ({X_e.shape[1]}) does not match "
            f"training feature dimension ({X_train_arr.shape[1]})"
        )
    kdtree = getattr(regressor, "bo_X_train_kdtree_", None)
    if kdtree is None or getattr(kdtree, "m", None) != X_train_arr.shape[1]:
        kdtree = KDTree(X_train_arr)
    d = _kdtree_nn_distances_finite(kdtree, X_e)
    lengthscale = getattr(regressor, "bo_lengthscale_", None)
    if lengthscale is None or not np.isfinite(lengthscale) or lengthscale <= 0:
        lengthscale = _median_nn_lengthscale(X_train_arr)
    else:
        lengthscale = float(lengthscale)
    sigma = base * (1.0 + RESIDUAL_SIGMA_DISTANCE_TEMPER * (d / lengthscale))
    return np.minimum(sigma, RESIDUAL_SIGMA_MAX_INFLATION * base)


def train_surrogate(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    surrogate: SurrogateType = "random_forest",
    n_estimators: int = DEFAULT_BO_N_ESTIMATORS,
    random_state: int | None = DEFAULT_SEED,
    sample_weight: np.ndarray | None = None,
    attach_uncertainty: bool = True,
    n_jobs: int | None = DEFAULT_N_JOBS,
    *,
    precomputed_oof_residuals: np.ndarray | None = None,
    is_penalty: Sequence[bool] | np.ndarray | None = None,
    groups: Sequence[int] | np.ndarray | None = None,
    _pre_scaled: bool = False,
    _n_intrinsic_features: int | None = None,
    _oof_X: pd.DataFrame | np.ndarray | None = None,
) -> Pipeline:
    """Fit a surrogate on observed placement data.

    All surrogates scale inputs through
    :class:`~metalsurfer.ml.regression._PoseMetricScaler` so orientation uses
    antipodal-invariant ``0.5 * vec(R(q))`` coordinates. Tree ensembles
    (``random_forest``, ``extra_trees``) and ``gradient_boost`` also apply
    dynamic small-*N* leaf clamping. Per-sample ``sample_weight`` is supported
    for tree ensembles, ``ridge``, ``gradient_boost``, and ``ensemble``.

    Parameters
    ----------
    X
        Feature matrix.
    y
        Target values.
    surrogate
        Surrogate model type to train.
    n_estimators
        Number of estimators for tree-based surrogates.
    random_state
        Random seed for reproducibility.
    sample_weight
        Optional per-sample weights.
    attach_uncertainty
        Whether to attach residual uncertainty for deterministic models.
    n_jobs
        CPU workers for tree-ensemble fitting (joblib convention; default
        matches :data:`~metalsurfer._numeric_defaults.DEFAULT_N_JOBS`; ignored
        by surrogates without native parallelism).
    precomputed_oof_residuals
        Optional full-length, row-aligned held-out residuals (``len == len(y)``,
        with ``np.nan`` for masked or prior rows) reused from the transfer OOF
        trust gate to avoid running a redundant cross-validation pass.
    is_penalty
        Optional boolean mask marking synthetic failure-penalty observations so
        target spread floors are calibrated on physical energies.
    groups
        Optional integer group labels for leak-free grouped OOF residual
        estimation on deterministic surrogates.
    """
    _sanitize_oof_residuals(precomputed_oof_residuals, len(np.asarray(y).ravel()))
    if surrogate == "ensemble":
        ens_reg = EnsembleRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        pipeline = Pipeline([("regressor", ens_reg)])
        fit_kwargs = _pipeline_fit_kwargs(pipeline, sample_weight)
        fit_kwargs["regressor__attach_uncertainty"] = attach_uncertainty
        fit_kwargs["regressor__is_penalty"] = is_penalty
        fit_kwargs["regressor__precomputed_oof_residuals"] = precomputed_oof_residuals
        fit_kwargs["regressor__groups"] = groups
        pipeline.fit(X, y, **fit_kwargs)
        pipeline.bo_oof_failed_ = bool(ens_reg.bo_oof_failed_)
        logger.info(
            "Trained ensemble surrogate on %d samples (%d members: %s)",
            len(np.asarray(y)),
            len(ens_reg.members_),
            ", ".join(ens_reg.active_member_surrogates_),
        )
        return pipeline
    n_samples = len(X)
    if surrogate in ("random_forest", "extra_trees"):
        if _pre_scaled:
            X_fit, y_fit, w_fit = X, y, sample_weight
        else:
            w_arr = _sanitize_sample_weight(sample_weight, n_samples)
            X_fit, y_fit, w_fit, _, _, _ = _drop_zero_weight_rows(
                X, y, w_arr, is_penalty
            )
        n_fit = len(y_fit)
        tree_kind: TreeSurrogateKind = (
            "random_forest" if surrogate == "random_forest" else "extra_trees"
        )
        reg = tree_regressor_for_bayesian_surrogate(
            tree_kind,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
            n_samples=n_fit,
        )
        pipeline = _wrap_surrogate_pipeline(reg, include_scaler=not _pre_scaled)
        pipeline.fit(X_fit, y_fit, **_pipeline_fit_kwargs(pipeline, w_fit))
        logger.info(
            "Trained %s surrogate on %d samples (%d trees)",
            surrogate,
            n_fit,
            n_estimators,
        )
    elif surrogate in ("ridge", "gradient_boost"):
        if _pre_scaled:
            X_fit, y_fit, w_fit, pen_fit, oof_fit, grp_fit = (
                X,
                y,
                sample_weight,
                is_penalty,
                precomputed_oof_residuals,
                groups,
            )
        else:
            w_arr = _sanitize_sample_weight(sample_weight, n_samples)
            X_fit, y_fit, w_fit, pen_fit, oof_fit, grp_fit = _drop_zero_weight_rows(
                X, y, w_arr, is_penalty, precomputed_oof_residuals, groups
            )
        n_fit = len(y_fit)
        pipeline = _build_estimator(
            surrogate,
            random_state=random_state,
            max_iter=n_estimators,
            n_samples=n_fit,
            include_scaler=not _pre_scaled,
        )
        pipeline.fit(X_fit, y_fit, **_pipeline_fit_kwargs(pipeline, w_fit))
        if attach_uncertainty:
            _attach_residual_uncertainty(
                pipeline,
                X_fit,
                y_fit,
                random_state=random_state,
                sample_weight=w_fit,
                precomputed_oof_residuals=oof_fit,
                is_penalty=pen_fit,
                groups=grp_fit,
                pre_scaled=_pre_scaled,
                oof_X=_oof_X,
            )
        logger.info(
            "Trained %s surrogate on %d samples (residual_std=%s)",
            surrogate,
            n_fit,
            _format_residual_std(pipeline),
        )
    elif surrogate == "gaussian_process":
        if sample_weight is not None:
            raise ValueError(
                "sample_weight is only supported for tree surrogates, ridge, "
                f"gradient_boost, and ensemble, not {surrogate!r}"
            )
        n_features = (
            int(np.asarray(X).shape[1])
            if _n_intrinsic_features is None
            else int(_n_intrinsic_features)
        )
        gp_alpha: float | np.ndarray = GP_PHYSICAL_ALPHA
        pen = _sanitize_bool_mask(is_penalty, n_samples)
        if pen is not None and np.any(pen):
            gp_alpha = np.where(pen, GP_PENALTY_ALPHA, GP_PHYSICAL_ALPHA)
        gp_reg = _gaussian_process_regressor(n_features, random_state, alpha=gp_alpha)
        pipeline = _wrap_surrogate_pipeline(gp_reg, include_scaler=not _pre_scaled)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(X, y)
        for warn_item in caught:
            if issubclass(warn_item.category, ConvergenceWarning):
                logger.debug("GP fit ConvergenceWarning: %s", warn_item.message)
            else:
                warnings.warn_explicit(
                    warn_item.message,
                    warn_item.category,
                    warn_item.filename,
                    warn_item.lineno,
                )
        fitted_ls = float(
            pipeline.named_steps["regressor"].kernel_.get_params()["k2__length_scale"]
        )
        logger.info(
            "Trained gaussian_process surrogate on %d samples "
            "(Matern length_scale=%.4f, init=sqrt(%d)=%.4f)",
            len(np.asarray(y)),
            fitted_ls,
            n_features,
            matern_length_scale_for_n_features(n_features),
        )
    else:
        raise ValueError(f"Unknown surrogate: {surrogate!r}")
    if not hasattr(pipeline, "bo_oof_failed_"):
        pipeline.named_steps["regressor"].bo_oof_failed_ = False
        pipeline.bo_oof_failed_ = False
    return pipeline


def predict_with_uncertainty(
    model: Pipeline,
    X: pd.DataFrame | np.ndarray,
    *,
    n_jobs: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean, sigma)`` for minimisation.

    Tree ensembles: ``sigma`` is std dev across ``estimators_``. Ridge / HGB:
    ``sigma`` is residual RMSE with mild nearest-neighbour inflation in
    pose-metric feature space (see :func:`_attach_residual_uncertainty`).
    GP: ``sigma`` is the posterior standard deviation. For
    :class:`EnsembleRegressor`, member sigmas are combined heuristically (see
    that class). Plain linear models without attached residual stats still
    return σ=0; EI/PI then rank by ``-mu``.

    Parameters
    ----------
    model
        Fitted sklearn Pipeline with a regressor step.
    X
        Feature matrix for prediction.
    n_jobs
        CPU workers for per-tree uncertainty prediction (joblib convention).
        ``None`` falls back to the estimator's own ``n_jobs``, else
        :data:`~metalsurfer._numeric_defaults.DEFAULT_N_JOBS`.
    """
    regressor = model.named_steps["regressor"]
    if "scaler" in model.named_steps:
        X_eval = model.named_steps["scaler"].transform(X)
    else:
        X_eval = X

    if isinstance(regressor, EnsembleRegressor):
        return regressor.predict_with_uncertainty(X_eval, n_jobs=n_jobs)
    if len(X_eval) == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    if isinstance(regressor, GaussianProcessRegressor):
        mu, sigma = regressor.predict(X_eval, return_std=True)
        return (
            np.asarray(mu, dtype=float).ravel(),
            np.asarray(sigma, dtype=float).ravel(),
        )

    if isinstance(regressor, BaseForest) and hasattr(regressor, "estimators_"):
        X_tree = np.asarray(X_eval)
        estimators = list(regressor.estimators_)
        reg_jobs = getattr(regressor, "n_jobs", None)
        workers = int(
            n_jobs
            if n_jobs is not None
            else (reg_jobs if reg_jobs is not None else DEFAULT_N_JOBS)
        )
        expected_n_features = getattr(regressor, "n_features_in_", None)
        can_fast_tree = (
            X_tree.ndim == 2
            and bool(estimators)
            and all(hasattr(t, "tree_") for t in estimators)
            and (
                expected_n_features is None
                or X_tree.shape[1] == int(expected_n_features)
            )
            and bool(np.all(np.isfinite(X_tree)))
        )
        if can_fast_tree:
            X_f32 = np.ascontiguousarray(X_tree, dtype=np.float32)
            use_fast_tree = bool(np.all(np.isfinite(X_f32)))
            X_in = X_f32 if use_fast_tree else X_tree
        else:
            use_fast_tree = False
            X_in = X_tree
        pred_fn = (
            (lambda tr: tr.tree_.predict(X_in).ravel())
            if use_fast_tree
            else (lambda tr: tr.predict(X_in))
        )
        if (
            len(estimators) > 1
            and workers not in (0, 1)
            and len(X_in) * len(estimators) >= _PARALLEL_TREE_PREDICT_MIN_WORK
        ):
            pred_iter = joblib.Parallel(
                n_jobs=workers, backend="threading", return_as="generator"
            )(joblib.delayed(pred_fn)(t) for t in estimators)
        else:
            pred_iter = (pred_fn(t) for t in estimators)
        mu = np.zeros(len(X_in), dtype=float)
        m2 = np.zeros(len(X_in), dtype=float)
        count = 0
        for pred in pred_iter:
            count += 1
            p_arr = np.asarray(pred, dtype=float)
            delta = p_arr - mu
            mu += delta / count
            m2 += delta * (p_arr - mu)
        sigma = np.sqrt(np.maximum(m2 / max(count, 1), 0.0))
    else:
        mu = np.asarray(regressor.predict(X_eval)).ravel()
        pipe_scaler = model.named_steps.get("scaler")
        pre_scaled = (
            np.asarray(X_eval, dtype=np.float64)
            if pipe_scaler is not None
            and getattr(regressor, "bo_sigma_scaler_", None) is pipe_scaler
            else None
        )
        sigma = _sigma_from_residual(regressor, X, mu, X_scaled=pre_scaled)

    return mu, sigma
