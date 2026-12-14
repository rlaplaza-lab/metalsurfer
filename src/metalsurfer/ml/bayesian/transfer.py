"""Transfer-learning surrogates and prior weighting for BO."""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..._numeric_defaults import (
    BO_CUMULATIVE_REFIT_PROXIMITY_FLOOR_DEFAULT,
    BO_CUMULATIVE_REFIT_WEIGHT_CAP_DEFAULT,
    BO_TRANSFER_MAE_TOLERANCE_DEFAULT,
    BO_TRANSFER_MIN_SIMILARITY_DEFAULT,
    BO_TRANSFER_RECENCY_LENGTHSCALE_DEFAULT,
    BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    BO_TRANSFER_WEIGHT_CAP_DEFAULT,
    DEFAULT_BO_SIMILARITY_LENGTHSCALE,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
)
from ...config import require_transfer_capable_surrogate
from ...placement._constants import _DISTANCE_ZERO_EPS
from .surrogate import (
    _RESIDUAL_OOF_MIN_SAMPLES,
    _residual_oof_kfold,
    train_surrogate,
)
from .types import SurrogateType, TransferCapableSurrogateType

logger = logging.getLogger(__name__)

_TRANSFER_METRIC_SCALE_FLOOR = 0.1


def _require_positive_lengthscale(
    lengthscale: float, name: str = "lengthscale"
) -> float:
    """Validate that a kernel lengthscale is finite and strictly positive."""
    if isinstance(lengthscale, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive float, got {lengthscale!r}")
    val = float(lengthscale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {lengthscale!r}")
    return val


def _capped_prior_weights(
    raw: np.ndarray, *, n_current: int, weight_cap: float
) -> np.ndarray:
    """Scale *raw* so prior mass is ``weight_cap`` of prior + ``n_current``."""
    raw_arr = np.asarray(raw, dtype=float)
    total = float(np.sum(raw_arr))
    if total <= 0.0:
        return np.zeros(len(raw_arr), dtype=float)
    scale = n_current * weight_cap / max(1.0 - weight_cap, 1e-8)
    return raw_arr * (scale / total)


@dataclass
class TransferSurrogateResult:
    """Outcome of one BO round's transfer-augmented surrogate training."""

    surrogate: Pipeline
    transfer_used_this_round: bool = False
    transfer_weight_share: float = 0.0
    transfer_mae_delta: float | None = None
    transfer_bad_rounds: int = 0
    transfer_disabled: bool = False
    transfer_disabled_reason: str | None = None


def _min_feature_distances(
    X_prior: pd.DataFrame,
    X_ref: pd.DataFrame,
    *,
    exclude_self: bool = False,
) -> np.ndarray:
    """Minimum Euclidean distance in standardized pose space from each prior row to X_ref.

    Discrete ``conformer_index`` is excluded from the kernel metric (it remains a
    surrogate training feature). Remaining columns (Cartesian COM ``x``/``y``/``z``
    and unit quaternion) are z-scored on the concatenated prior+ref matrix with
    a ``0.1`` scale floor so Å positions and orientation share a common scale
    without 2-row slices or ``1e-17`` quaternion noise blowing up distances.
    """
    if len(X_prior) == 0 or len(X_ref) == 0:
        return np.array([], dtype=float)
    cols = [c for c in X_ref.columns if c != "conformer_index"]
    p_arr = X_prior.reindex(columns=cols, fill_value=0.0).to_numpy(dtype=float)
    r_arr = X_ref.reindex(columns=cols, fill_value=0.0).to_numpy(dtype=float)
    combined = np.vstack([p_arr, r_arr])
    if combined.shape[0] >= 2 and combined.shape[1] > 0:
        scaler = StandardScaler().fit(combined)
        mean = np.where(np.isfinite(scaler.mean_), scaler.mean_, 0.0)
        safe_scale = np.where(
            np.isfinite(scaler.scale_),
            np.maximum(scaler.scale_, _TRANSFER_METRIC_SCALE_FLOOR),
            1.0,
        )
        scaled = (combined - mean) / safe_scale
        p_arr = scaled[: len(p_arr)]
        r_arr = scaled[len(p_arr) :]
    dists: np.ndarray = cdist(p_arr, r_arr)
    if exclude_self:
        dists = np.where(dists <= _DISTANCE_ZERO_EPS, np.inf, dists)
    return np.min(dists, axis=1)


def _align_to_columns(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Reindex ``df`` to ``ref``'s columns, padding missing features with 0.0."""
    return df.reindex(columns=ref.columns, fill_value=0.0)


_TransferWeightBuilder = Callable[
    [pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    tuple[pd.DataFrame, np.ndarray, np.ndarray, float] | None,
]


def prior_similarity_to_current(
    X_prior: pd.DataFrame,
    X_current: pd.DataFrame,
    *,
    lengthscale: float,
) -> np.ndarray:
    """Similarity of each prior row to the nearest current-step placement.

    Distances use standardized pose features (see :func:`_min_feature_distances`);
    ``lengthscale`` is in those standardized units.

    Parameters
    ----------
    X_prior
        Prior feature matrix.
    X_current
        Current feature matrix.
    lengthscale
        Length scale for the exponential similarity kernel.
    """
    ls = _require_positive_lengthscale(lengthscale)
    min_dist = _min_feature_distances(X_prior, X_current)
    if len(min_dist) == 0:
        return np.array([], dtype=float)
    safe_dist = np.where(np.isfinite(min_dist), min_dist, 0.0)
    return np.where(np.isfinite(min_dist), np.exp(-safe_dist / ls), 0.0)


def prior_recency_weights(
    step_ages: np.ndarray | list[int],
    *,
    lengthscale: float,
) -> np.ndarray:
    """Exponential decay for older saturation-step observations (age 0 = most recent).

    Parameters
    ----------
    step_ages
        Ages of prior observations (0 = most recent).
    lengthscale
        Decay length scale.
    """
    ls = _require_positive_lengthscale(lengthscale)
    ages = np.asarray(step_ages, dtype=float)
    if ages.size == 0:
        return np.array([], dtype=float)
    return np.exp(-ages / ls)


def prior_proximity_weights(
    X_prior: pd.DataFrame,
    X_anchor: pd.DataFrame,
    *,
    lengthscale: float,
    floor: float = 0.0,
) -> np.ndarray:
    """Weight prior observations by exponential proximity to anchor placements.

    Prior rows close to *X_anchor* receive weights near ``1.0``, while distant
    or non-finite rows decay toward *floor*.

    Parameters
    ----------
    X_prior
        Prior feature matrix.
    X_anchor
        Anchor feature matrix (e.g. current placements).
    lengthscale
        Length scale for the exponential distance kernel.
    floor
        Minimum weight value.
    """
    ls = _require_positive_lengthscale(lengthscale)
    if len(X_prior) == 0 or len(X_anchor) == 0:
        return np.array([], dtype=float)
    min_dist = _min_feature_distances(X_prior, X_anchor, exclude_self=False)
    safe_dist = np.where(np.isfinite(min_dist), min_dist, 0.0)
    proximity = np.where(np.isfinite(min_dist), np.exp(-safe_dist / ls), 0.0)
    return np.maximum(float(floor), proximity)


def cumulative_refit_training_set(
    X_prior: pd.DataFrame,
    y_prior: np.ndarray,
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    *,
    weight_cap: float,
    proximity_lengthscale: float,
    proximity_floor: float = 0.0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Assemble the cumulative-refit training set as ``(X, y, sample_weight)``.

    Rows are ordered prior-first, then current. Current observations get weight
    1.0; prior observations are proximity-to-current, then renormalised so their
    total mass is ``weight_cap`` of the combined mass.

    Parameters
    ----------
    X_prior
        Prior-step feature matrix.
    y_prior
        Prior-step target values.
    X_current
        Current-step feature matrix.
    y_current
        Current-step target values.
    weight_cap
        Fraction of total weight allocated to prior observations.
    proximity_lengthscale
        Length scale for proximity-based weighting toward current observations.
    proximity_floor
        Minimum proximity weight value.
    """
    if len(X_prior) != len(y_prior):
        raise ValueError(
            f"X_prior/y_prior length mismatch: {len(X_prior)} vs {len(y_prior)}"
        )
    if len(X_current) != len(y_current):
        raise ValueError(
            f"X_current/y_current length mismatch: {len(X_current)} vs {len(y_current)}"
        )

    n_current = len(X_current)
    n_prior = len(X_prior)
    current_weights = np.ones(n_current, dtype=float)
    if n_prior == 0:
        return X_current.reset_index(drop=True), np.asarray(y_current), current_weights

    prox = prior_proximity_weights(
        X_prior,
        X_current,
        lengthscale=proximity_lengthscale,
        floor=proximity_floor,
    )
    total_mod = float(np.sum(prox))
    prior_weights: np.ndarray = np.zeros(n_prior, dtype=float)
    if total_mod > 0.0:
        prior_weights = _capped_prior_weights(
            prox, n_current=n_current, weight_cap=weight_cap
        )

    X_combined = pd.concat([X_prior, X_current], ignore_index=True)
    y_combined = np.concatenate([np.asarray(y_prior), np.asarray(y_current)])
    weights = np.concatenate([prior_weights, current_weights])
    return X_combined, y_combined, weights


def _transfer_trust_gate(
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    X_prev: pd.DataFrame,
    y_prev: np.ndarray,
    transfer_weights: np.ndarray,
    *,
    fit_baseline: Callable[[], Any],
    surrogate: SurrogateType,
    n_estimators: int,
    random_state: int,
    mae_tolerance: float = 0.0,
    n_jobs: int = DEFAULT_N_JOBS,
    build_fold_transfer_weights: _TransferWeightBuilder,
    X_prev_raw: pd.DataFrame,
    y_prev_raw: np.ndarray,
) -> tuple[float, float, Pipeline | None, bool]:
    """Compare baseline vs transfer MAE; fit the full transfer model only if useful.

    Returns ``(base_mae, transfer_mae, transfer_model, out_of_sample)``.
    ``transfer_model`` is ``None`` when out-of-fold MAE already rejects transfer
    (``transfer_mae > base_mae + mae_tolerance``), so the caller can skip the
    full-data fit.
    """
    n_current = len(X_current)
    baseline: Any | None = None

    def _get_baseline() -> Any:
        nonlocal baseline
        if baseline is None:
            baseline = fit_baseline()
        return baseline

    def _fit_full_transfer(oof_residuals: np.ndarray) -> Pipeline:
        sample_weight = np.concatenate(
            [np.ones(n_current, dtype=float), transfer_weights], axis=0
        )
        return train_surrogate(
            pd.concat([X_current, X_prev], ignore_index=True),
            np.concatenate([y_current, y_prev], axis=0),
            surrogate=surrogate,
            n_estimators=n_estimators,
            random_state=random_state,
            sample_weight=sample_weight,
            n_jobs=n_jobs,
            precomputed_oof_residuals=oof_residuals,
        )

    if n_current < _RESIDUAL_OOF_MIN_SAMPLES:
        # Tiny current sets make in-sample MAE untrustworthy; skip transfer.
        base = _get_baseline()
        base_mae = float(np.mean(np.abs(base.predict(X_current) - y_current)))
        return base_mae, base_mae, None, False

    cv = _residual_oof_kfold(n_current, random_state)
    base_pred = np.empty(n_current, dtype=float)
    transfer_pred = np.empty(n_current, dtype=float)
    try:
        for train_idx, test_idx in cv.split(np.arange(n_current)):
            X_tr = X_current.iloc[train_idx]
            y_tr = y_current[train_idx]
            X_te = X_current.iloc[test_idx]

            base_fold = train_surrogate(
                X_tr,
                y_tr,
                surrogate=surrogate,
                n_estimators=n_estimators,
                random_state=random_state,
                attach_uncertainty=False,
                n_jobs=n_jobs,
            )
            base_pred[test_idx] = np.asarray(base_fold.predict(X_te)).ravel()

            fold_weighted = build_fold_transfer_weights(
                X_prev_raw, y_prev_raw, X_tr, y_tr
            )
            if fold_weighted is None:
                transfer_pred[test_idx] = base_pred[test_idx]
                continue
            X_prev_fold, y_prev_fold, fold_prior_weights, _ = fold_weighted
            fold_weight = np.concatenate(
                [np.ones(len(train_idx), dtype=float), fold_prior_weights],
                axis=0,
            )
            transfer_fold = train_surrogate(
                pd.concat([X_tr, X_prev_fold], ignore_index=True),
                np.concatenate([y_tr, y_prev_fold], axis=0),
                surrogate=surrogate,
                n_estimators=n_estimators,
                random_state=random_state,
                sample_weight=fold_weight,
                attach_uncertainty=False,
                n_jobs=n_jobs,
            )
            transfer_pred[test_idx] = np.asarray(transfer_fold.predict(X_te)).ravel()
    except (ValueError, RuntimeError) as exc:
        logger.warning(
            "Out-of-fold transfer trust gate failed (%s); rejecting transfer",
            exc,
        )
        base = _get_baseline()
        base_mae = float(np.mean(np.abs(base.predict(X_current) - y_current)))
        return base_mae, base_mae, None, False

    base_mae = float(np.mean(np.abs(base_pred - y_current)))
    transfer_mae = float(np.mean(np.abs(transfer_pred - y_current)))
    if transfer_mae > base_mae + mae_tolerance:
        return base_mae, transfer_mae, None, True
    return base_mae, transfer_mae, _fit_full_transfer(y_current - transfer_pred), True


def _no_transfer(baseline: Any, transfer_bad_rounds: int) -> TransferSurrogateResult:
    return TransferSurrogateResult(
        surrogate=baseline,
        transfer_bad_rounds=int(transfer_bad_rounds),
    )


def _finalize_transfer_trust(
    *,
    fit_baseline: Callable[[], Any],
    transfer_model: Pipeline | None,
    transfer_weight_share: float,
    mae_delta: float,
    mae_tolerance: float,
    transfer_bad_rounds: int,
    trust_patience: int,
    gate_out_of_sample: bool,
) -> TransferSurrogateResult:
    """Apply patience / OOF outcomes shared by similarity and cumulative transfer."""
    bad_rounds = int(transfer_bad_rounds)
    if mae_delta > mae_tolerance:
        bad_rounds += 1
    elif transfer_model is not None:
        bad_rounds = 0

    if bad_rounds >= trust_patience:
        return TransferSurrogateResult(
            surrogate=fit_baseline(),
            transfer_weight_share=0.0,
            transfer_mae_delta=mae_delta,
            transfer_bad_rounds=bad_rounds,
            transfer_disabled=True,
            transfer_disabled_reason=(
                "trust_degraded_on_current_step_residuals"
                if gate_out_of_sample
                else "trust_degraded_on_current_step_residuals_in_sample"
            ),
        )
    if transfer_model is None:
        return TransferSurrogateResult(
            surrogate=fit_baseline(),
            transfer_weight_share=0.0,
            transfer_mae_delta=mae_delta,
            transfer_bad_rounds=bad_rounds,
        )
    return TransferSurrogateResult(
        surrogate=transfer_model,
        transfer_used_this_round=True,
        transfer_weight_share=transfer_weight_share,
        transfer_mae_delta=mae_delta,
        transfer_bad_rounds=bad_rounds,
    )


def _similarity_transfer_weights(
    X_prior: pd.DataFrame,
    y_prior: np.ndarray,
    X_current: pd.DataFrame,
    _y_current: np.ndarray,
    *,
    similarity_lengthscale: float,
    min_similarity: float,
    weight_cap: float,
    prior_step_ages: list[int] | None,
    recency_lengthscale: float | None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float] | None:
    """Similarity-gate prior rows, then build capped recency-modulated weights."""
    recency_ls = (
        float(similarity_lengthscale)
        if recency_lengthscale is None
        else float(recency_lengthscale)
    )
    step_ages_arr: np.ndarray | None = None
    if prior_step_ages is not None:
        step_ages_arr = np.asarray(prior_step_ages, dtype=int)
        if len(step_ages_arr) != len(X_prior):
            raise ValueError(
                f"prior_step_ages length ({len(step_ages_arr)}) must match "
                f"X_prior ({len(X_prior)})"
            )
    similarity = prior_similarity_to_current(
        X_prior,
        X_current,
        lengthscale=float(similarity_lengthscale),
    )
    mask = similarity >= min_similarity
    if step_ages_arr is not None:
        step_ages_arr = step_ages_arr[mask]
    keep = np.flatnonzero(mask)
    X_prior = X_prior.iloc[keep].reset_index(drop=True)
    y_prior = y_prior[keep]
    similarity = similarity[keep]

    if len(X_prior) == 0:
        return None

    recency = (
        prior_recency_weights(step_ages_arr, lengthscale=recency_ls)
        if step_ages_arr is not None
        else np.ones(len(X_prior), dtype=float)
    )
    if float(np.sum(recency)) <= 0.0:
        return None

    n_current = len(X_current)
    transfer_weights = _capped_prior_weights(
        similarity * recency, n_current=n_current, weight_cap=weight_cap
    )
    transfer_weight_share = float(
        np.sum(transfer_weights) / (np.sum(transfer_weights) + float(n_current))
    )
    return X_prior, y_prior, transfer_weights, transfer_weight_share


def _cumulative_refit_weights(
    X_prior: pd.DataFrame,
    y_prior: np.ndarray,
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    *,
    weight_cap: float,
    proximity_lengthscale: float,
    proximity_floor: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Proximity-weight the cumulative prior+current training set."""
    _, _, refit_weights = cumulative_refit_training_set(
        X_prior,
        y_prior,
        X_current,
        y_current,
        weight_cap=weight_cap,
        proximity_lengthscale=proximity_lengthscale,
        proximity_floor=proximity_floor,
    )
    n_prior = len(X_prior)
    prior_weights = np.asarray(refit_weights[:n_prior], dtype=float)
    prior_weight_sum = float(np.sum(prior_weights))
    total_weight_sum = float(np.sum(refit_weights))
    transfer_weight_share = (
        prior_weight_sum / total_weight_sum if total_weight_sum > 0.0 else 0.0
    )
    return X_prior, y_prior, prior_weights, transfer_weight_share


def _run_transfer_round(
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    observed_X_prev: pd.DataFrame | list[dict[str, float]],
    observed_y_prev: np.ndarray | list[float],
    *,
    surrogate: TransferCapableSurrogateType,
    n_estimators: int,
    random_state: int,
    mae_tolerance: float,
    transfer_bad_rounds: int,
    trust_patience: int,
    n_jobs: int,
    build_transfer_weights: _TransferWeightBuilder,
    prior_step_ages: list[int] | None = None,
    warn_on_column_mismatch: bool = True,
) -> TransferSurrogateResult:
    """Validate, align, weight, gate, and finalize one transfer round.

    *build_transfer_weights* returns ``(X_prior_used, y_prior_used, weights,
    weight_share)``; ``None`` means the prior is unusable and the baseline is
    returned unchanged.
    """
    require_transfer_capable_surrogate(surrogate)
    y_current_arr = np.asarray(y_current, dtype=float).ravel()
    if len(X_current) != len(y_current_arr):
        raise ValueError(
            f"X_current/y_current length mismatch: {len(X_current)} vs "
            f"{len(y_current_arr)}"
        )

    n_prev_x = len(observed_X_prev)
    y_prev = np.asarray(observed_y_prev, dtype=float).ravel()
    if n_prev_x != len(y_prev):
        raise ValueError(
            f"observed_X_prev/observed_y_prev length mismatch: {n_prev_x} vs "
            f"{len(y_prev)}"
        )
    if prior_step_ages is not None and len(prior_step_ages) != n_prev_x:
        raise ValueError(
            f"prior_step_ages length ({len(prior_step_ages)}) must match "
            f"observed_X_prev ({n_prev_x})"
        )

    baseline: Any | None = None

    def _fit_baseline() -> Any:
        nonlocal baseline
        if baseline is None:
            baseline = train_surrogate(
                X_current,
                y_current_arr,
                surrogate=surrogate,
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        return baseline

    if n_prev_x == 0:
        return _no_transfer(_fit_baseline(), transfer_bad_rounds)

    X_prev = (
        pd.DataFrame(observed_X_prev)
        if not isinstance(observed_X_prev, pd.DataFrame)
        else observed_X_prev.copy()
    )
    if warn_on_column_mismatch:
        raw_columns = set(X_prev.columns)
    X_prev = _align_to_columns(X_prev, X_current)
    if warn_on_column_mismatch:
        current_columns = set(X_current.columns)
        if raw_columns != current_columns:
            logger.warning(
                "Transfer surrogate: prior feature columns {%s} differ from current {%s}; "
                "missing columns zero-padded",
                ", ".join(sorted(raw_columns - current_columns)),
                ", ".join(sorted(current_columns - raw_columns)),
            )

    X_prev_raw = X_prev
    y_prev_raw = y_prev
    weighted = build_transfer_weights(X_prev, y_prev, X_current, y_current_arr)
    if weighted is None:
        return _no_transfer(_fit_baseline(), transfer_bad_rounds)
    X_prev, y_prev, transfer_weights, transfer_weight_share = weighted

    base_mae, transfer_mae, transfer_model, gate_out_of_sample = _transfer_trust_gate(
        X_current,
        y_current_arr,
        X_prev,
        y_prev,
        transfer_weights,
        fit_baseline=_fit_baseline,
        surrogate=surrogate,
        n_estimators=n_estimators,
        random_state=random_state,
        mae_tolerance=mae_tolerance,
        n_jobs=n_jobs,
        build_fold_transfer_weights=build_transfer_weights,
        X_prev_raw=X_prev_raw,
        y_prev_raw=y_prev_raw,
    )
    return _finalize_transfer_trust(
        fit_baseline=_fit_baseline,
        transfer_model=transfer_model,
        transfer_weight_share=transfer_weight_share,
        mae_delta=transfer_mae - base_mae,
        mae_tolerance=mae_tolerance,
        transfer_bad_rounds=transfer_bad_rounds,
        trust_patience=trust_patience,
        gate_out_of_sample=gate_out_of_sample,
    )


def build_transfer_surrogate(
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    observed_X_prev: pd.DataFrame | list[dict[str, float]],
    observed_y_prev: np.ndarray | list[float],
    *,
    surrogate: TransferCapableSurrogateType = "random_forest",
    n_estimators: int = 100,
    random_state: int = DEFAULT_SEED,
    weight_cap: float = BO_TRANSFER_WEIGHT_CAP_DEFAULT,
    similarity_lengthscale: float = DEFAULT_BO_SIMILARITY_LENGTHSCALE,
    min_similarity: float = BO_TRANSFER_MIN_SIMILARITY_DEFAULT,
    mae_tolerance: float = BO_TRANSFER_MAE_TOLERANCE_DEFAULT,
    transfer_bad_rounds: int = 0,
    trust_patience: int = BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    prior_step_ages: list[int] | None = None,
    recency_lengthscale: float | None = BO_TRANSFER_RECENCY_LENGTHSCALE_DEFAULT,
    n_jobs: int = DEFAULT_N_JOBS,
) -> TransferSurrogateResult:
    """Train baseline or transfer-weighted surrogate with production trust gating.

    Mirrors the transfer block in :func:`workflow.bayesian.process_molecule_bayesian`.
    Only surrogates in ``BO_TRANSFER_CAPABLE_SURROGATES`` are accepted.

    Parameters
    ----------
    X_current
        Current-step feature matrix.
    y_current
        Current-step target values.
    observed_X_prev
        Prior-step observed features.
    observed_y_prev
        Prior-step observed targets.
    surrogate
        Surrogate model type to train.
    n_estimators
        Number of estimators for tree-based surrogates.
    random_state
        Random seed for reproducibility.
    weight_cap
        Fraction of total weight allocated to prior observations.
    similarity_lengthscale
        Length scale for feature-space similarity.
    min_similarity
        Minimum similarity threshold for transfer.
    mae_tolerance
        MAE delta tolerance for trust gating.
    transfer_bad_rounds
        Number of consecutive bad transfer rounds so far.
    trust_patience
        Maximum allowed consecutive bad rounds before disabling transfer.
    prior_step_ages
        Ages of prior observations for recency decay.
    recency_lengthscale
        Length scale for recency decay.
    n_jobs
        CPU workers forwarded to every surrogate fit (joblib convention).
    """
    weight_builder = partial(
        _similarity_transfer_weights,
        similarity_lengthscale=similarity_lengthscale,
        min_similarity=min_similarity,
        weight_cap=weight_cap,
        prior_step_ages=prior_step_ages,
        recency_lengthscale=recency_lengthscale,
    )
    return _run_transfer_round(
        X_current,
        y_current,
        observed_X_prev,
        observed_y_prev,
        surrogate=surrogate,
        n_estimators=n_estimators,
        random_state=random_state,
        mae_tolerance=mae_tolerance,
        transfer_bad_rounds=transfer_bad_rounds,
        trust_patience=trust_patience,
        n_jobs=n_jobs,
        build_transfer_weights=weight_builder,
        prior_step_ages=prior_step_ages,
    )


def build_cumulative_refit_surrogate(
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    observed_X_prev: pd.DataFrame | list[dict[str, float]],
    observed_y_prev: np.ndarray | list[float],
    *,
    surrogate: TransferCapableSurrogateType,
    n_estimators: int = 100,
    random_state: int = DEFAULT_SEED,
    weight_cap: float = BO_CUMULATIVE_REFIT_WEIGHT_CAP_DEFAULT,
    proximity_lengthscale: float = 1.0,
    proximity_floor: float = BO_CUMULATIVE_REFIT_PROXIMITY_FLOOR_DEFAULT,
    mae_tolerance: float = BO_TRANSFER_MAE_TOLERANCE_DEFAULT,
    transfer_bad_rounds: int = 0,
    trust_patience: int = BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    n_jobs: int = DEFAULT_N_JOBS,
) -> TransferSurrogateResult:
    """Proximity-weighted cumulative refit with the shared OOF trust gate.

    Mirrors :func:`build_transfer_surrogate` but concatenates prior + current
    with proximity weights instead of similarity-gated prior rows.
    """
    weight_builder = partial(
        _cumulative_refit_weights,
        weight_cap=weight_cap,
        proximity_lengthscale=proximity_lengthscale,
        proximity_floor=proximity_floor,
    )
    result = _run_transfer_round(
        X_current,
        y_current,
        observed_X_prev,
        observed_y_prev,
        surrogate=surrogate,
        n_estimators=n_estimators,
        random_state=random_state,
        mae_tolerance=mae_tolerance,
        transfer_bad_rounds=transfer_bad_rounds,
        trust_patience=trust_patience,
        n_jobs=n_jobs,
        build_transfer_weights=weight_builder,
        warn_on_column_mismatch=False,
    )
    if result.transfer_disabled:
        logger.warning(
            "BO cumulative_refit transfer disabled after %d degraded rounds "
            "(last MAE delta %.4f)",
            result.transfer_bad_rounds,
            result.transfer_mae_delta,
        )
    return result
