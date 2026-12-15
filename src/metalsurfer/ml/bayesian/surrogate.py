"""Surrogate training, ensembles, and uncertainty prediction."""

import logging
from collections.abc import Sequence
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from ..._numeric_defaults import (
    DEFAULT_BO_N_ESTIMATORS,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
    RESIDUAL_SIGMA_DISTANCE_TEMPER,
)
from ..regression import (
    TreeSurrogateKind,
    _build_estimator,
    _PoseMetricScaler,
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
    random_state: int,
) -> GaussianProcessRegressor:
    """Matern GP with marginal-likelihood-tuned length scale.

    Initialized at ``sqrt(n_features)`` from the intrinsic pose feature count;
    the length scale is optimized within ``(1e-2, 1e2)`` during ``fit``.
    """
    length_scale = matern_length_scale_for_n_features(n_features)
    kernel = ConstantKernel(1.0, constant_value_bounds=(1e-2, 1e2)) * Matern(
        length_scale=length_scale,
        length_scale_bounds=(1e-2, 1e2),
        nu=2.5,
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-5,
        normalize_y=True,
        random_state=random_state,
        n_restarts_optimizer=2,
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
        random_state: int = DEFAULT_SEED,
        n_jobs: int = DEFAULT_N_JOBS,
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
        self.n_jobs = int(n_jobs)
        self.members_: list[Pipeline] = []
        self.active_member_surrogates_: tuple[str, ...] = ()

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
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

        Returns
        -------
        EnsembleRegressor
            Fitted self.
        """
        self.members_ = []
        for spec in self.member_surrogates:
            if spec == "ensemble":
                raise ValueError("EnsembleRegressor cannot nest another ensemble")
        if sample_weight is not None:
            active_specs = tuple(
                s for s in self.member_surrogates if s != "gaussian_process"
            )
            if not active_specs:
                raise ValueError(
                    "sample_weight is not supported when gaussian_process is the "
                    "only ensemble member"
                )
        else:
            active_specs = tuple(self.member_surrogates)
        self.active_member_surrogates_ = active_specs

        for spec in active_specs:
            self.members_.append(
                train_surrogate(
                    X,
                    y,
                    surrogate=cast(SurrogateType, spec),
                    n_estimators=self.n_estimators,
                    random_state=self.random_state,
                    sample_weight=sample_weight,
                    n_jobs=self.n_jobs,
                )
            )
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
        if not self.members_:
            raise RuntimeError("EnsembleRegressor is not fitted")
        preds = [
            np.asarray(member.predict(X), dtype=float).ravel()
            for member in self.members_
        ]
        return np.mean(np.vstack(preds), axis=0)

    def predict_with_uncertainty(
        self, X: pd.DataFrame | np.ndarray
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

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (mean, standard deviation) per sample.
        """
        if not self.members_:
            raise RuntimeError("EnsembleRegressor is not fitted")
        mus: list[np.ndarray] = []
        sigmas: list[np.ndarray] = []
        for member in self.members_:
            mu_i, sigma_i = predict_with_uncertainty(member, X, n_jobs=self.n_jobs)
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


_RESIDUAL_STD_FLOOR = 1e-3

# Lower bound on the median-NN lengthscale (distinct from the residual-σ floor).
_NN_LENGTHSCALE_FLOOR = 1e-3

_RESIDUAL_STD_RELATIVE_FLOOR = 0.05

_RESIDUAL_OOF_MIN_SAMPLES = 4

_RESIDUAL_OOF_MAX_FOLDS = 3


def _residual_oof_kfold(n: int, random_state: int) -> KFold:
    """Shuffled K-fold splitter capped for residual out-of-fold estimation."""
    n_splits = min(_RESIDUAL_OOF_MAX_FOLDS, n)
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _median_nn_lengthscale(
    points: np.ndarray,
    *,
    use_kdtree: bool = False,
    kdtree: KDTree | None = None,
) -> float:
    """Median 1-NN separation; ``1.0`` if fewer than two rows."""
    arr = np.asarray(points, dtype=float)
    if len(arr) < 2:
        return 1.0
    if kdtree is not None or use_kdtree:
        query = np.asarray(arr, dtype=np.float64)
        tree = kdtree if kdtree is not None else KDTree(query)
        nn_dist = np.asarray(cast(Any, tree).query(query, k=2)[0])[:, 1]
    else:
        nn_dist, _ = NearestNeighbors(n_neighbors=2).fit(arr).kneighbors(arr)
        nn_dist = nn_dist[:, 1]
    return max(float(np.median(nn_dist)), _NN_LENGTHSCALE_FLOOR)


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


def _out_of_fold_residual_std(
    pipeline: Pipeline,
    X: pd.DataFrame | np.ndarray,
    y_arr: np.ndarray,
    *,
    random_state: int,
    sample_weight: np.ndarray | None = None,
) -> float | None:
    """Return cross-validated residual RMSE, or None when not estimable.

    Only invoked by :func:`_attach_residual_uncertainty` when the cheap
    in-sample dof-corrected residual is at or below the sigma floor (the
    interpolating-learner case) and no precomputed OOF residuals were supplied.
    """
    n = int(y_arr.size)
    if n < _RESIDUAL_OOF_MIN_SAMPLES:
        return None
    w_arr: np.ndarray | None = None
    if sample_weight is not None:
        w_arr = np.clip(np.asarray(sample_weight, dtype=float).ravel(), 0.0, None)
        if w_arr.shape[0] != n or float(np.sum(w_arr)) <= 0.0:
            w_arr = None
    cv = _residual_oof_kfold(n, random_state)
    oof = np.empty(n, dtype=float)
    try:
        for train_idx, test_idx in cv.split(np.arange(n)):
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
            w_tr = None if w_arr is None else w_arr[train_idx]
            if w_tr is not None and float(np.sum(w_tr)) <= 0.0:
                w_tr = None
            fold_pipe.fit(
                X_tr,
                y_arr[train_idx],
                **_pipeline_fit_kwargs(fold_pipe, w_tr),
            )
            oof[test_idx] = np.asarray(fold_pipe.predict(X_te), dtype=float).ravel()
    except (ValueError, RuntimeError) as exc:
        logger.debug("Out-of-fold residual estimation failed (%s)", exc)
        return None
    resid = y_arr - oof
    if not np.all(np.isfinite(resid)):
        return None
    if w_arr is not None:
        return float(np.sqrt(np.average(np.square(resid), weights=w_arr)))
    return float(np.sqrt(np.mean(np.square(resid))))


def _attach_residual_uncertainty(
    pipeline: Pipeline,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    random_state: int = DEFAULT_SEED,
    sample_weight: np.ndarray | None = None,
    precomputed_oof_residuals: np.ndarray | None = None,
    is_penalty: Sequence[bool] | np.ndarray | None = None,
) -> None:
    """Store residual RMSE and scaled training features for distance-aware σ.

    Deterministic surrogates (ridge / HGB) have no epistemic σ from the
    estimator itself. Using residual RMSE plus nearest-neighbour distance in
    pose-metric space restores usable EI/PI/LCB without changing the mean
    predictor.

    When *sample_weight* is provided, residual variance and target spread are
    weighted so downweighted prior-step rows cannot inflate ``bo_residual_std_``,
    and the 1-NN KDTree is built from current/substantial-weight rows
    (``w >= 0.5 * max(w)``, falling back to ``w > 0``).
    """
    regressor = pipeline.named_steps["regressor"]
    y_arr = np.asarray(y, dtype=float).ravel()
    resid = y_arr - np.asarray(pipeline.predict(X), dtype=float).ravel()
    n = int(resid.size)

    w_arr: np.ndarray | None = None
    if sample_weight is not None:
        w_cand = np.clip(np.asarray(sample_weight, dtype=float).ravel(), 0.0, None)
        if w_cand.shape[0] != n:
            raise ValueError(
                f"sample_weight length ({w_cand.shape[0]}) must match y ({n})"
            )
        if float(np.sum(w_cand)) > 0.0:
            w_arr = w_cand

    y_sp, w_sp = y_arr, w_arr
    if is_penalty is not None:
        pen = np.asarray(is_penalty, dtype=bool).ravel()
        if pen.shape[0] == n and int(np.count_nonzero(~pen)) >= 2:
            y_sp = y_arr[~pen]
            w_sp = (
                w_arr[~pen]
                if w_arr is not None and float(np.sum(w_arr[~pen])) > 0.0
                else None
            )

    if len(y_sp) <= 1:
        spread = 0.0
    elif w_sp is not None:
        y_mean = float(np.average(y_sp, weights=w_sp))
        spread = float(np.sqrt(np.average(np.square(y_sp - y_mean), weights=w_sp)))
    else:
        spread = float(np.std(y_sp))

    if w_arr is not None:
        w_sum = float(np.sum(w_arr))
        w_sq_sum = float(np.sum(np.square(w_arr)))
        n_eff = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 1.0
        bessel = n_eff / max(n_eff - 1.0, 1.0)
        weighted_mse = float(np.average(np.square(resid), weights=w_arr))
        in_sample_std = float(np.sqrt(weighted_mse * bessel))
    else:
        in_sample_std = float(np.sqrt(np.sum(np.square(resid)) / max(n - 1, 1)))

    floor = max(_RESIDUAL_STD_FLOOR, _RESIDUAL_STD_RELATIVE_FLOOR * spread)
    residual_std = in_sample_std
    oof_std: float | None = None
    if precomputed_oof_residuals is not None:
        oof_arr = np.asarray(precomputed_oof_residuals, dtype=float).ravel()
        if oof_arr.size > 0 and np.all(np.isfinite(oof_arr)):
            oof_std = float(np.sqrt(np.mean(np.square(oof_arr))))
    if oof_std is None and (
        in_sample_std <= floor or isinstance(regressor, HistGradientBoostingRegressor)
    ):
        oof_std = _out_of_fold_residual_std(
            pipeline,
            X,
            y_arr,
            random_state=random_state,
            sample_weight=w_arr,
        )
    if oof_std is not None:
        residual_std = oof_std

    regressor.bo_residual_std_ = max(residual_std, floor)

    pipe_scaler = pipeline.named_steps.get("scaler")
    sigma_scaler = (
        pipe_scaler
        if isinstance(pipe_scaler, _PoseMetricScaler)
        else _PoseMetricScaler().fit(X, sample_weight=w_arr)
    )
    regressor.bo_sigma_scaler_ = sigma_scaler

    if w_arr is not None:
        w_max = float(np.max(w_arr))
        anchor_mask = w_arr >= 0.5 * w_max
        if not np.any(anchor_mask):
            anchor_mask = w_arr > 0.0
        anchor_idx = np.flatnonzero(anchor_mask)
        X_anchor = _slice_rows(X, anchor_idx)
    else:
        X_anchor = X

    X_anchor_scaled = np.asarray(sigma_scaler.transform(X_anchor), dtype=np.float64)
    regressor.bo_X_train_scaled_ = X_anchor_scaled
    kdtree = KDTree(X_anchor_scaled) if len(X_anchor_scaled) > 0 else None
    regressor.bo_X_train_kdtree_ = kdtree
    regressor.bo_lengthscale_ = _median_nn_lengthscale(
        X_anchor_scaled, use_kdtree=True, kdtree=kdtree
    )


def _sigma_from_residual(
    regressor: Any,
    X_eval: pd.DataFrame | np.ndarray,
    mu: np.ndarray,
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
    sigma_scaler = getattr(regressor, "bo_sigma_scaler_", None)
    if sigma_scaler is not None:
        X_e = np.asarray(sigma_scaler.transform(X_eval), dtype=np.float64)
    else:
        X_e = np.asarray(X_eval, dtype=np.float64)
    X_train_arr = np.asarray(X_train, dtype=np.float64)
    kdtree = getattr(regressor, "bo_X_train_kdtree_", None)
    if kdtree is not None and X_train_arr.shape[1] == X_e.shape[1]:
        d = np.asarray(cast(Any, kdtree).query(X_e, k=1)[0], dtype=float).ravel()
    else:
        d = cdist(X_e, X_train_arr).min(axis=1)
    lengthscale = getattr(regressor, "bo_lengthscale_", None)
    if lengthscale is None or not np.isfinite(lengthscale) or lengthscale <= 0:
        lengthscale = _median_nn_lengthscale(X_train_arr, use_kdtree=True)
    else:
        lengthscale = float(lengthscale)
    sigma = base * (1.0 + RESIDUAL_SIGMA_DISTANCE_TEMPER * (d / lengthscale))
    return np.minimum(sigma, 2.0 * base)


def train_surrogate(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    surrogate: SurrogateType = "random_forest",
    n_estimators: int = DEFAULT_BO_N_ESTIMATORS,
    random_state: int = DEFAULT_SEED,
    sample_weight: np.ndarray | None = None,
    attach_uncertainty: bool = True,
    n_jobs: int = DEFAULT_N_JOBS,
    *,
    precomputed_oof_residuals: np.ndarray | None = None,
    is_penalty: Sequence[bool] | np.ndarray | None = None,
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
        Optional held-out current-step residuals reused from the transfer OOF
        trust gate to avoid running a redundant cross-validation pass.
    is_penalty
        Optional boolean mask marking synthetic failure-penalty observations so
        target spread floors are calibrated on physical energies.
    """
    n_samples = len(X)
    if surrogate in ("random_forest", "extra_trees"):
        tree_kind: TreeSurrogateKind = (
            "random_forest" if surrogate == "random_forest" else "extra_trees"
        )
        reg = tree_regressor_for_bayesian_surrogate(
            tree_kind,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
            n_samples=n_samples,
        )
        pipeline = Pipeline([("scaler", _PoseMetricScaler()), ("regressor", reg)])
        pipeline.fit(X, y, **_pipeline_fit_kwargs(pipeline, sample_weight))
        logger.info(
            "Trained %s surrogate on %d samples (%d trees)",
            surrogate,
            len(np.asarray(y)),
            n_estimators,
        )
        return pipeline
    if surrogate in ("ridge", "gradient_boost"):
        pipeline = _build_estimator(
            surrogate,
            random_state=random_state,
            max_iter=n_estimators,
            n_samples=n_samples,
        )
        pipeline.fit(X, y, **_pipeline_fit_kwargs(pipeline, sample_weight))
        if attach_uncertainty:
            _attach_residual_uncertainty(
                pipeline,
                X,
                y,
                random_state=random_state,
                sample_weight=sample_weight,
                precomputed_oof_residuals=precomputed_oof_residuals,
                is_penalty=is_penalty,
            )
        logger.info(
            "Trained %s surrogate on %d samples (residual_std=%s)",
            surrogate,
            len(np.asarray(y)),
            _format_residual_std(pipeline),
        )
        return pipeline
    if surrogate == "gaussian_process":
        if sample_weight is not None:
            raise ValueError(
                "sample_weight is only supported for tree surrogates, ridge, "
                f"gradient_boost, and ensemble, not {surrogate!r}"
            )
        n_features = int(X.shape[1])
        gp_reg = _gaussian_process_regressor(n_features, random_state)
        pipeline = Pipeline([("scaler", _PoseMetricScaler()), ("regressor", gp_reg)])
        pipeline.fit(X, y)
        fitted_reg = pipeline.named_steps["regressor"]
        fitted_ls = float(fitted_reg.kernel_.get_params()["k2__length_scale"])
        logger.info(
            "Trained gaussian_process surrogate on %d samples "
            "(Matern length_scale=%.4f, init=sqrt(%d)=%.4f)",
            len(np.asarray(y)),
            fitted_ls,
            n_features,
            matern_length_scale_for_n_features(n_features),
        )
        return pipeline
    if surrogate == "ensemble":
        ens_reg = EnsembleRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        pipeline = Pipeline([("regressor", ens_reg)])
        pipeline.fit(X, y, **_pipeline_fit_kwargs(pipeline, sample_weight))
        logger.info(
            "Trained ensemble surrogate on %d samples (%d members: %s)",
            len(np.asarray(y)),
            len(ens_reg.members_),
            ", ".join(ens_reg.active_member_surrogates_),
        )
        return pipeline
    raise ValueError(f"Unknown surrogate: {surrogate!r}")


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
        return regressor.predict_with_uncertainty(X)
    if isinstance(regressor, GaussianProcessRegressor):
        mu, sigma = regressor.predict(X_eval, return_std=True)
        return (
            np.asarray(mu, dtype=float).ravel(),
            np.asarray(sigma, dtype=float).ravel(),
        )

    if hasattr(regressor, "estimators_"):
        X_tree = np.asarray(X_eval)
        estimators = list(regressor.estimators_)
        workers = (
            int(n_jobs)
            if n_jobs is not None
            else int(getattr(regressor, "n_jobs", DEFAULT_N_JOBS))
        )
        use_fast_tree = (
            X_tree.ndim == 2
            and bool(estimators)
            and all(hasattr(t, "tree_") for t in estimators)
        )
        X_in = (
            np.ascontiguousarray(X_tree, dtype=np.float32) if use_fast_tree else X_tree
        )
        pred_fn = (
            (lambda tr: tr.tree_.predict(X_in).ravel())
            if use_fast_tree
            else (lambda tr: tr.predict(X_in))
        )
        if (
            len(estimators) > 1
            and workers != 1
            and len(X_in) * len(estimators) >= _PARALLEL_TREE_PREDICT_MIN_WORK
        ):
            tree_preds = np.asarray(
                joblib.Parallel(n_jobs=workers, backend="threading")(
                    joblib.delayed(pred_fn)(t) for t in estimators
                ),
                dtype=float,
            )
        else:
            tree_preds = np.asarray([pred_fn(t) for t in estimators], dtype=float)
        mu = tree_preds.mean(axis=0)
        sigma = tree_preds.std(axis=0)
    else:
        mu = np.asarray(regressor.predict(X_eval)).ravel()
        sigma = _sigma_from_residual(regressor, X, mu)

    return mu, sigma
