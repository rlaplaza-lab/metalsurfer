"""Transfer-learning surrogates and prior weighting for BO."""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from sklearn.pipeline import Pipeline

from ..._numeric_defaults import (
    BO_TRANSFER_MAE_TOLERANCE_DEFAULT,
    BO_TRANSFER_MIN_SIMILARITY_DEFAULT,
    BO_TRANSFER_PROXIMITY_FLOOR_DEFAULT,
    BO_TRANSFER_RECENCY_LENGTHSCALE_DEFAULT,
    BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    BO_TRANSFER_WEIGHT_CAP_DEFAULT,
    DEFAULT_BO_N_ESTIMATORS,
    DEFAULT_BO_PROXIMITY_LENGTHSCALE,
    DEFAULT_BO_SIMILARITY_LENGTHSCALE,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
    POSE_SCALER_STD_FLOOR,
    RESIDUAL_OOF_MIN_SAMPLES,
)
from ..._utils import is_finite_number
from ...config import require_transfer_capable_surrogate
from ...placement._constants import _QUATERNION_NORM_EPS
from ..features import _QUAT_FEATURE_NAMES
from ..regression import _PoseMetricScaler
from .surrogate import (
    _residual_oof_kfold,
    train_surrogate,
)
from .types import SurrogateType, TransferCapableSurrogateType

logger = logging.getLogger(__name__)

_WEIGHT_CAP_DENOM_FLOOR = 1e-8


def _require_positive_lengthscale(
    lengthscale: float, name: str = "lengthscale"
) -> float:
    """Validate that a kernel lengthscale is finite and strictly positive."""
    if not is_finite_number(lengthscale) or float(lengthscale) <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {lengthscale!r}")
    return float(lengthscale)


def _capped_prior_weights(
    raw: np.ndarray, *, n_current: int, weight_cap: float
) -> np.ndarray:
    """Cap *raw* prior weights so prior mass never exceeds *weight_cap* of total.

    When total raw mass is already at or below the cap, weights are returned
    unscaled so small prior pools are never amplified above their raw values
    and uniform recency/proximity decay is preserved.
    """
    if isinstance(n_current, (bool, np.bool_)) or int(n_current) < 0:
        raise ValueError(f"n_current must be >= 0, got {n_current!r}")
    if not is_finite_number(weight_cap):
        raise ValueError(f"weight_cap must be in [0.0, 1.0), got {weight_cap!r}")
    cap = float(weight_cap)
    if cap < 0.0 or cap >= 1.0:
        raise ValueError(f"weight_cap must be in [0.0, 1.0), got {weight_cap!r}")
    raw_arr = np.asarray(raw, dtype=float).ravel()
    if raw_arr.size == 0:
        return np.zeros(0, dtype=float)
    if not bool(np.all(np.isfinite(raw_arr))) or bool(np.any(raw_arr < 0.0)):
        raise ValueError("raw prior weights must be finite and >= 0")
    total = float(np.sum(raw_arr))
    if total <= 0.0 or cap == 0.0 or int(n_current) == 0:
        return np.zeros(len(raw_arr), dtype=float)
    scale = int(n_current) * cap / max(1.0 - cap, _WEIGHT_CAP_DENOM_FLOOR)
    if total > scale:
        return raw_arr * (scale / total)
    return raw_arr.copy()


def _finalize_prior_weights(
    raw: np.ndarray, *, n_current: int, weight_cap: float
) -> tuple[np.ndarray, float] | None:
    """Cap *raw* prior weights and return ``(weights, share)`` or ``None`` if zero."""
    weights = _capped_prior_weights(raw, n_current=n_current, weight_cap=weight_cap)
    prior_sum = float(np.sum(weights))
    if prior_sum <= 0.0:
        return None
    return weights, prior_sum / (prior_sum + float(n_current))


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


def _valid_pose_rows_mask(df: pd.DataFrame) -> np.ndarray:
    """Return mask of rows with finite features and non-zero quaternion norm."""
    mask = np.all(np.isfinite(df.to_numpy(dtype=float)), axis=1)
    if all(col in df.columns for col in _QUAT_FEATURE_NAMES):
        q = df[list(_QUAT_FEATURE_NAMES)].to_numpy(dtype=float)
        mask &= np.linalg.norm(q, axis=1) >= _QUATERNION_NORM_EPS
    return mask


def _min_feature_distances(
    X_prior: pd.DataFrame,
    X_ref: pd.DataFrame,
) -> np.ndarray:
    """Minimum Euclidean distance in pose-metric space from each prior row to *X_ref*.

    Discrete ``conformer_index`` is excluded from the kernel metric (it remains a
    surrogate training feature). Remaining spatial columns are z-scored on the
    concatenated prior+ref matrix with ``POSE_SCALER_STD_FLOOR`` and pose
    quaternions map to antipodal-invariant ``0.5 * vec(R(q))`` coordinates.
    """
    if len(X_prior) == 0:
        return np.array([], dtype=float)
    if len(X_ref) == 0:
        return np.full(len(X_prior), np.nan, dtype=float)
    cols = [c for c in X_ref.columns if c != "conformer_index"]
    if not cols:
        return np.zeros(len(X_prior), dtype=float)
    n_prior = len(X_prior)
    p_df = X_prior.reindex(columns=cols, fill_value=0.0)
    r_df = X_ref.reindex(columns=cols, fill_value=0.0)
    combined = pd.concat([p_df, r_df], ignore_index=True)
    valid_mask = _valid_pose_rows_mask(combined)
    valid_r = valid_mask[n_prior:]
    if not np.any(valid_r):
        return np.full(n_prior, np.nan, dtype=float)
    valid_idx = np.flatnonzero(valid_mask)
    scaled_valid = _PoseMetricScaler(scale_floor=POSE_SCALER_STD_FLOOR).fit_transform(
        combined.iloc[valid_idx]
    )
    valid_p = valid_mask[:n_prior]
    n_valid_p = int(np.sum(valid_p))
    p_valid_arr = scaled_valid[:n_valid_p]
    r_valid_arr = scaled_valid[n_valid_p:]
    tree = KDTree(r_valid_arr)
    if n_valid_p == n_prior:
        return np.asarray(
            cast(Any, tree).query(p_valid_arr, k=1)[0], dtype=float
        ).ravel()
    out = np.full(n_prior, np.nan, dtype=float)
    if n_valid_p > 0:
        out[valid_p] = np.asarray(
            cast(Any, tree).query(p_valid_arr, k=1)[0], dtype=float
        ).ravel()
    return out


def _align_to_columns(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Reindex ``df`` to ``ref``'s columns, padding missing features with 0.0."""
    return df.reindex(columns=ref.columns, fill_value=0.0)


_TransferWeightResult = tuple[
    pd.DataFrame, np.ndarray, np.ndarray, float, np.ndarray | None
]
_TransferWeightBuilder = Callable[
    [pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray | None],
    _TransferWeightResult | None,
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
    if not bool(np.all(np.isfinite(ages))) or bool(np.any(ages < 0.0)):
        raise ValueError("step_ages must contain finite non-negative values")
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
        Minimum weight value in ``[0.0, 1.0]``.
    """
    if not is_finite_number(floor):
        raise ValueError(f"floor must be in [0.0, 1.0], got {floor!r}")
    floor_val = float(floor)
    if floor_val < 0.0 or floor_val > 1.0:
        raise ValueError(f"floor must be in [0.0, 1.0], got {floor!r}")
    proximity = prior_similarity_to_current(X_prior, X_anchor, lengthscale=lengthscale)
    if len(proximity) == 0:
        return proximity
    return np.maximum(floor_val, proximity)


def _cumulative_prior_weights(
    X_prior: pd.DataFrame,
    X_current: pd.DataFrame,
    *,
    weight_cap: float,
    proximity_lengthscale: float,
    proximity_floor: float = 0.0,
) -> np.ndarray:
    """Compute capped proximity weights for prior rows relative to *X_current*."""
    if len(X_prior) == 0:
        return np.zeros(0, dtype=float)
    prox = prior_proximity_weights(
        X_prior,
        X_current,
        lengthscale=proximity_lengthscale,
        floor=proximity_floor,
    )
    return _capped_prior_weights(prox, n_current=len(X_current), weight_cap=weight_cap)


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
    1.0; prior observations use proximity-to-current weights, capped so their
    total mass never exceeds ``weight_cap`` of the combined mass (small prior
    pools are not amplified).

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
    current_weights = np.ones(n_current, dtype=float)
    if len(X_prior) == 0:
        return X_current.reset_index(drop=True), np.asarray(y_current), current_weights

    X_prior_aligned = _align_to_columns(X_prior, X_current)
    prior_weights = _cumulative_prior_weights(
        X_prior_aligned,
        X_current,
        weight_cap=weight_cap,
        proximity_lengthscale=proximity_lengthscale,
        proximity_floor=proximity_floor,
    )
    if n_current == 0:
        return (
            X_prior_aligned.reset_index(drop=True),
            np.asarray(y_prior),
            prior_weights,
        )
    X_combined = pd.concat([X_prior_aligned, X_current], ignore_index=True)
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
    surrogate: SurrogateType,
    n_estimators: int,
    random_state: int,
    mae_tolerance: float = 0.0,
    n_jobs: int = DEFAULT_N_JOBS,
    build_fold_transfer_weights: _TransferWeightBuilder,
    X_prev_raw: pd.DataFrame,
    y_prev_raw: np.ndarray,
    prior_recency: np.ndarray | None = None,
    current_is_penalty: np.ndarray | None = None,
    prior_is_penalty: np.ndarray | None = None,
) -> tuple[float, float, Pipeline | None, np.ndarray | None, bool]:
    """Compare baseline vs transfer MAE; fit the full transfer model only if useful.

    Returns ``(base_mae, transfer_mae, transfer_model, base_oof_residuals,
    evaluated_transfer)``. ``transfer_model`` is ``None`` when out-of-fold MAE
    rejects transfer or when no CV fold produced usable transfer weights.
    """
    n_current = len(X_current)

    def _fit_full_transfer(oof_residuals: np.ndarray) -> Pipeline:
        sample_weight = np.concatenate(
            [np.ones(n_current, dtype=float), transfer_weights], axis=0
        )
        combined_pen: np.ndarray | None = None
        if current_is_penalty is not None or prior_is_penalty is not None:
            cur_pen = (
                current_is_penalty
                if current_is_penalty is not None
                else np.zeros(n_current, dtype=bool)
            )
            prev_pen = (
                prior_is_penalty
                if prior_is_penalty is not None and len(prior_is_penalty) == len(y_prev)
                else np.zeros(len(y_prev), dtype=bool)
            )
            combined_pen = np.concatenate([cur_pen, prev_pen], axis=0)
        return train_surrogate(
            pd.concat([X_current, X_prev], ignore_index=True),
            np.concatenate([y_current, y_prev], axis=0),
            surrogate=surrogate,
            n_estimators=n_estimators,
            random_state=random_state,
            sample_weight=sample_weight,
            n_jobs=n_jobs,
            precomputed_oof_residuals=oof_residuals,
            is_penalty=combined_pen,
        )

    eval_mask: np.ndarray | slice = (
        ~current_is_penalty
        if current_is_penalty is not None and np.any(~current_is_penalty)
        else slice(None)
    )

    cv = _residual_oof_kfold(n_current, random_state)
    base_pred = np.empty(n_current, dtype=float)
    transfer_pred = np.empty(n_current, dtype=float)
    transfer_fold_mask = np.zeros(n_current, dtype=bool)
    n_transfer_folds = 0
    try:
        for train_idx, test_idx in cv.split(np.arange(n_current)):
            X_tr = X_current.iloc[train_idx]
            y_tr = y_current[train_idx]
            X_te = X_current.iloc[test_idx]

            # Compare against the deployable baseline (unweighted, including GP
            # for ensemble) so transfer is accepted only when it beats what
            # would actually be deployed on rejection.
            base_fold = train_surrogate(
                X_tr,
                y_tr,
                surrogate=surrogate,
                n_estimators=n_estimators,
                random_state=random_state,
                sample_weight=None,
                attach_uncertainty=False,
                n_jobs=n_jobs,
                is_penalty=(
                    None
                    if current_is_penalty is None
                    else current_is_penalty[train_idx]
                ),
            )
            base_pred[test_idx] = np.asarray(base_fold.predict(X_te)).ravel()

            fold_weighted = build_fold_transfer_weights(
                X_prev_raw, y_prev_raw, X_tr, y_tr, prior_recency
            )
            if fold_weighted is None:
                transfer_pred[test_idx] = base_pred[test_idx]
                continue
            X_prev_fold, y_prev_fold, fold_prior_weights, _, _ = fold_weighted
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
            transfer_fold_mask[test_idx] = True
            n_transfer_folds += 1
    except (ValueError, RuntimeError) as exc:
        logger.warning(
            "Out-of-fold transfer trust gate failed (%s); rejecting transfer",
            exc,
        )
        return float("nan"), float("nan"), None, None, True

    base_oof_resid = (y_current - base_pred)[eval_mask]
    safe_base_oof = base_oof_resid if np.all(np.isfinite(base_oof_resid)) else None
    if n_transfer_folds == 0:
        base_mae = float(np.mean(np.abs(base_oof_resid)))
        return base_mae, base_mae, None, safe_base_oof, False

    eval_bool = (
        np.ones(n_current, dtype=bool)
        if isinstance(eval_mask, slice)
        else np.asarray(eval_mask, dtype=bool)
    )
    active_eval = eval_bool & transfer_fold_mask
    if not np.any(active_eval):
        base_mae = float(np.mean(np.abs(base_oof_resid)))
        return base_mae, base_mae, None, safe_base_oof, False

    base_mae = float(np.mean(np.abs((y_current - base_pred)[active_eval])))
    transfer_oof_resid = (y_current - transfer_pred)[active_eval]
    transfer_mae = float(np.mean(np.abs(transfer_oof_resid)))
    if (
        not (math.isfinite(base_mae) and math.isfinite(transfer_mae))
        or transfer_mae > base_mae + mae_tolerance
    ):
        return base_mae, transfer_mae, None, safe_base_oof, True
    return (
        base_mae,
        transfer_mae,
        _fit_full_transfer(transfer_oof_resid),
        safe_base_oof,
        True,
    )


def _no_transfer(baseline: Any, transfer_bad_rounds: int) -> TransferSurrogateResult:
    return TransferSurrogateResult(
        surrogate=baseline,
        transfer_bad_rounds=int(transfer_bad_rounds),
    )


def _finalize_transfer_trust(
    *,
    fit_baseline: Callable[[np.ndarray | None], Any],
    transfer_model: Pipeline | None,
    transfer_weight_share: float,
    mae_delta: float,
    mae_tolerance: float,
    transfer_bad_rounds: int,
    trust_patience: int,
    base_oof_residuals: np.ndarray | None,
) -> TransferSurrogateResult:
    """Apply patience / OOF outcomes shared by similarity and cumulative transfer."""
    bad_rounds = int(transfer_bad_rounds)
    if not math.isfinite(mae_delta) or mae_delta > mae_tolerance:
        bad_rounds += 1
    elif transfer_model is not None:
        bad_rounds = 0

    if bad_rounds >= trust_patience:
        return TransferSurrogateResult(
            surrogate=fit_baseline(base_oof_residuals),
            transfer_weight_share=0.0,
            transfer_mae_delta=mae_delta,
            transfer_bad_rounds=bad_rounds,
            transfer_disabled=True,
            transfer_disabled_reason="trust_degraded_on_current_step_residuals",
        )
    if transfer_model is None:
        return TransferSurrogateResult(
            surrogate=fit_baseline(base_oof_residuals),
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
    prior_recency: np.ndarray | None = None,
    similarity_lengthscale: float,
    min_similarity: float,
    weight_cap: float,
) -> _TransferWeightResult | None:
    """Similarity-gate prior rows, then build capped recency-modulated weights."""
    recency_all = (
        prior_recency
        if prior_recency is not None and len(prior_recency) == len(X_prior)
        else None
    )

    similarity = prior_similarity_to_current(
        X_prior,
        X_current,
        lengthscale=float(similarity_lengthscale),
    )
    keep = np.flatnonzero(similarity >= min_similarity)
    if keep.size == 0:
        return None

    X_kept = X_prior.iloc[keep].reset_index(drop=True)
    y_kept = y_prior[keep]
    sim_kept = similarity[keep]
    recency = (
        recency_all[keep]
        if recency_all is not None
        else np.ones(len(X_kept), dtype=float)
    )
    finalized = _finalize_prior_weights(
        sim_kept * recency, n_current=len(X_current), weight_cap=weight_cap
    )
    if finalized is None:
        return None
    transfer_weights, transfer_weight_share = finalized
    return X_kept, y_kept, transfer_weights, transfer_weight_share, keep


def _cumulative_refit_weights(
    X_prior: pd.DataFrame,
    y_prior: np.ndarray,
    X_current: pd.DataFrame,
    *,
    weight_cap: float,
    proximity_lengthscale: float,
    proximity_floor: float,
) -> _TransferWeightResult | None:
    """Proximity-weight the cumulative prior+current training set."""
    if len(X_prior) == 0:
        return None
    prox = prior_proximity_weights(
        X_prior,
        X_current,
        lengthscale=proximity_lengthscale,
        floor=proximity_floor,
    )
    finalized = _finalize_prior_weights(
        prox, n_current=len(X_current), weight_cap=weight_cap
    )
    if finalized is None:
        return None
    prior_weights, transfer_weight_share = finalized
    return X_prior, y_prior, prior_weights, transfer_weight_share, None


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
    prior_recency: np.ndarray | None = None,
    current_is_penalty: Sequence[bool] | np.ndarray | None = None,
    prior_is_penalty: Sequence[bool] | np.ndarray | None = None,
) -> TransferSurrogateResult:
    """Validate, align, weight, gate, and finalize one transfer round.

    *build_transfer_weights* returns ``(X_prior_used, y_prior_used, weights,
    weight_share, keep_idx)``; ``None`` means the prior is unusable and the
    baseline is returned unchanged.
    """
    require_transfer_capable_surrogate(surrogate)
    y_current_arr = np.asarray(y_current, dtype=float).ravel()
    if len(X_current) != len(y_current_arr):
        raise ValueError(
            f"X_current/y_current length mismatch: {len(X_current)} vs "
            f"{len(y_current_arr)}"
        )
    pen_arr: np.ndarray | None = None
    if current_is_penalty is not None:
        pen_cand = np.asarray(current_is_penalty, dtype=bool).ravel()
        if len(pen_cand) != len(y_current_arr):
            raise ValueError(
                f"current_is_penalty length ({len(pen_cand)}) must match "
                f"y_current ({len(y_current_arr)})"
            )
        pen_arr = pen_cand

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
    prior_pen_arr: np.ndarray | None = None
    if prior_is_penalty is not None:
        prior_pen_cand = np.asarray(prior_is_penalty, dtype=bool).ravel()
        if len(prior_pen_cand) != n_prev_x:
            raise ValueError(
                f"prior_is_penalty length ({len(prior_pen_cand)}) must match "
                f"observed_y_prev ({n_prev_x})"
            )
        prior_pen_arr = prior_pen_cand

    baseline: Any | None = None

    def _fit_baseline(oof_residuals: np.ndarray | None = None) -> Any:
        nonlocal baseline
        if baseline is None:
            baseline = train_surrogate(
                X_current,
                y_current_arr,
                surrogate=surrogate,
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=n_jobs,
                precomputed_oof_residuals=oof_residuals,
                is_penalty=pen_arr,
            )
        return baseline

    if trust_patience <= 0:
        result = TransferSurrogateResult(
            surrogate=_fit_baseline(),
            transfer_bad_rounds=int(transfer_bad_rounds),
            transfer_disabled=True,
            transfer_disabled_reason="trust_patience_non_positive",
        )
        logger.warning(
            "BO transfer disabled immediately (trust_patience=%d <= 0)",
            trust_patience,
        )
        return result

    if n_prev_x == 0 or len(X_current) < RESIDUAL_OOF_MIN_SAMPLES:
        return _no_transfer(_fit_baseline(), transfer_bad_rounds)

    X_prev = (
        pd.DataFrame(observed_X_prev)
        if not isinstance(observed_X_prev, pd.DataFrame)
        else observed_X_prev.copy()
    )
    raw_columns = set(X_prev.columns)
    X_prev = _align_to_columns(X_prev, X_current)
    current_columns = set(X_current.columns)
    if raw_columns != current_columns:
        logger.warning(
            "Transfer surrogate: prior feature columns differ from current "
            "(extra_in_prior={%s}, zero_padded_missing={%s})",
            ", ".join(sorted(raw_columns - current_columns)),
            ", ".join(sorted(current_columns - raw_columns)),
        )

    # Drop any non-finite or zero-quaternion prior rows before weighting/scaling
    # so 0*NaN or zero-padded missing quaternion columns cannot crash _PoseMetricScaler.
    finite_prior = np.isfinite(y_prev) & _valid_pose_rows_mask(X_prev)
    recency_arr = prior_recency
    if not bool(np.all(finite_prior)):
        keep_finite = np.flatnonzero(finite_prior)
        if keep_finite.size == 0:
            return _no_transfer(_fit_baseline(), transfer_bad_rounds)
        X_prev = X_prev.iloc[keep_finite].reset_index(drop=True)
        y_prev = y_prev[keep_finite]
        if prior_pen_arr is not None:
            prior_pen_arr = prior_pen_arr[keep_finite]
        if recency_arr is not None and len(recency_arr) == len(finite_prior):
            recency_arr = recency_arr[keep_finite]

    X_prev_raw = X_prev
    y_prev_raw = y_prev
    weighted = build_transfer_weights(
        X_prev, y_prev, X_current, y_current_arr, recency_arr
    )
    if weighted is None:
        return _no_transfer(_fit_baseline(), transfer_bad_rounds)
    X_prev, y_prev, transfer_weights, transfer_weight_share, prior_keep_idx = weighted
    prior_pen_used: np.ndarray | None = None
    if prior_pen_arr is not None:
        if prior_keep_idx is not None:
            prior_pen_used = prior_pen_arr[prior_keep_idx]
        elif len(prior_pen_arr) == len(y_prev):
            prior_pen_used = prior_pen_arr

    (
        base_mae,
        transfer_mae,
        transfer_model,
        base_oof_residuals,
        evaluated_transfer,
    ) = _transfer_trust_gate(
        X_current,
        y_current_arr,
        X_prev,
        y_prev,
        transfer_weights,
        surrogate=surrogate,
        n_estimators=n_estimators,
        random_state=random_state,
        mae_tolerance=mae_tolerance,
        n_jobs=n_jobs,
        build_fold_transfer_weights=build_transfer_weights,
        X_prev_raw=X_prev_raw,
        y_prev_raw=y_prev_raw,
        prior_recency=recency_arr,
        current_is_penalty=pen_arr,
        prior_is_penalty=prior_pen_used,
    )
    if not evaluated_transfer:
        return _no_transfer(_fit_baseline(base_oof_residuals), transfer_bad_rounds)
    result = _finalize_transfer_trust(
        fit_baseline=_fit_baseline,
        transfer_model=transfer_model,
        transfer_weight_share=transfer_weight_share,
        mae_delta=transfer_mae - base_mae,
        mae_tolerance=mae_tolerance,
        transfer_bad_rounds=transfer_bad_rounds,
        trust_patience=trust_patience,
        base_oof_residuals=base_oof_residuals,
    )
    if result.transfer_disabled:
        delta_str = (
            "n/a"
            if result.transfer_mae_delta is None
            else f"{result.transfer_mae_delta:.4f}"
        )
        logger.warning(
            "BO transfer disabled after %d degraded rounds (last MAE delta %s)",
            result.transfer_bad_rounds,
            delta_str,
        )
    return result


def build_transfer_surrogate(
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    observed_X_prev: pd.DataFrame | list[dict[str, float]],
    observed_y_prev: np.ndarray | list[float],
    *,
    surrogate: TransferCapableSurrogateType = "random_forest",
    n_estimators: int = DEFAULT_BO_N_ESTIMATORS,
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
    current_is_penalty: Sequence[bool] | np.ndarray | None = None,
    prior_is_penalty: Sequence[bool] | np.ndarray | None = None,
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
    current_is_penalty
        Optional boolean mask marking failure-penalty pseudo-labels in
        *y_current* so OOF MAE trust gating evaluates physical observations.
    """
    precomputed_recency: np.ndarray | None = None
    if prior_step_ages is not None and len(prior_step_ages) == len(observed_X_prev):
        recency_ls = (
            float(similarity_lengthscale)
            if recency_lengthscale is None
            else float(recency_lengthscale)
        )
        precomputed_recency = prior_recency_weights(
            prior_step_ages, lengthscale=recency_ls
        )

    def _weight_builder(
        X_p: pd.DataFrame,
        y_p: np.ndarray,
        X_c: pd.DataFrame,
        y_c: np.ndarray,
        rec: np.ndarray | None,
    ) -> _TransferWeightResult | None:
        return _similarity_transfer_weights(
            X_p,
            y_p,
            X_c,
            y_c,
            prior_recency=rec,
            similarity_lengthscale=similarity_lengthscale,
            min_similarity=min_similarity,
            weight_cap=weight_cap,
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
        build_transfer_weights=_weight_builder,
        prior_step_ages=prior_step_ages,
        prior_recency=precomputed_recency,
        current_is_penalty=current_is_penalty,
        prior_is_penalty=prior_is_penalty,
    )


def build_cumulative_refit_surrogate(
    X_current: pd.DataFrame,
    y_current: np.ndarray,
    observed_X_prev: pd.DataFrame | list[dict[str, float]],
    observed_y_prev: np.ndarray | list[float],
    *,
    surrogate: TransferCapableSurrogateType,
    n_estimators: int = DEFAULT_BO_N_ESTIMATORS,
    random_state: int = DEFAULT_SEED,
    weight_cap: float = BO_TRANSFER_WEIGHT_CAP_DEFAULT,
    proximity_lengthscale: float = DEFAULT_BO_PROXIMITY_LENGTHSCALE,
    proximity_floor: float = BO_TRANSFER_PROXIMITY_FLOOR_DEFAULT,
    mae_tolerance: float = BO_TRANSFER_MAE_TOLERANCE_DEFAULT,
    transfer_bad_rounds: int = 0,
    trust_patience: int = BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    n_jobs: int = DEFAULT_N_JOBS,
    current_is_penalty: Sequence[bool] | np.ndarray | None = None,
    prior_is_penalty: Sequence[bool] | np.ndarray | None = None,
) -> TransferSurrogateResult:
    """Proximity-weighted cumulative refit with the shared OOF trust gate.

    Mirrors :func:`build_transfer_surrogate` but concatenates prior + current
    with proximity weights instead of similarity-gated prior rows.
    """

    def _weight_builder(
        X_p: pd.DataFrame,
        y_p: np.ndarray,
        X_c: pd.DataFrame,
        _y_c: np.ndarray,
        _rec: np.ndarray | None,
    ) -> _TransferWeightResult | None:
        return _cumulative_refit_weights(
            X_p,
            y_p,
            X_c,
            weight_cap=weight_cap,
            proximity_lengthscale=proximity_lengthscale,
            proximity_floor=proximity_floor,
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
        build_transfer_weights=_weight_builder,
        current_is_penalty=current_is_penalty,
        prior_is_penalty=prior_is_penalty,
    )
