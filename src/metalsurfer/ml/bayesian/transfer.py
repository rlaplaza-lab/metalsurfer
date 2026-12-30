"""Transfer-learning surrogates and prior weighting for BO."""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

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
    BO_TRANSFER_UNIT_INTERVAL_BOUNDS,
    BO_TRANSFER_WEIGHT_CAP_DEFAULT,
    DEFAULT_BO_N_ESTIMATORS,
    DEFAULT_BO_PROXIMITY_LENGTHSCALE,
    DEFAULT_BO_SIMILARITY_LENGTHSCALE,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
    RESIDUAL_OOF_MIN_SAMPLES,
)
from ..._utils import check_in_range, check_non_negative, check_positive
from ...config import require_transfer_capable_surrogate
from ..features import _QUAT_FEATURE_NAMES, FEATURE_ABS_COLUMNS
from ..regression import (
    _kdtree_nn_distances_finite,
    _PoseMetricScaler,
    _sanitize_bool_mask,
    _sanitize_groups,
)
from ..schema import valid_quaternion_norms_mask
from .surrogate import (
    _oof_splits,
    train_surrogate,
)
from .types import SurrogateType, TransferCapableSurrogateType

logger = logging.getLogger(__name__)

_WEIGHT_CAP_DENOM_FLOOR = 1e-8
_POSE_REQUIRED_COLUMNS: frozenset[str] = frozenset(FEATURE_ABS_COLUMNS) | frozenset(
    _QUAT_FEATURE_NAMES
)


def _capped_prior_weights(
    raw: np.ndarray, *, n_current: int, weight_cap: float
) -> np.ndarray:
    """Cap *raw* prior weights so prior mass never exceeds *weight_cap* of total.

    When total raw mass is already at or below the cap, weights are returned
    unscaled so small prior pools are never amplified above their raw values
    and uniform recency/proximity decay is preserved.
    """
    if (
        isinstance(n_current, (bool, np.bool_))
        or not isinstance(n_current, (int, np.integer))
        or int(n_current) < 0
    ):
        raise ValueError(f"n_current must be an integer >= 0, got {n_current!r}")
    cap = check_in_range(
        "weight_cap",
        weight_cap,
        *BO_TRANSFER_UNIT_INTERVAL_BOUNDS,
        high_inclusive=False,
    )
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
        mask &= valid_quaternion_norms_mask(q)
    return mask


def _min_feature_distances(
    X_prior: pd.DataFrame,
    X_ref: pd.DataFrame,
) -> np.ndarray:
    """Minimum Euclidean distance in pose-metric space from each prior row to *X_ref*.

    Discrete ``conformer_index`` is excluded from the transfer similarity metric
    (it remains a surrogate training feature). Distances are computed over shared
    non-conformer columns present in both *X_prior* and *X_ref*, z-scored on the
    concatenated prior+ref matrix via :class:`_PoseMetricScaler` (with pose
    quaternions embedded as antipodal-invariant ``0.5 * vec(R(q))``). This
    joint prior+ref non-conformer space is intentionally distinct from the
    pool-fitted diversity space in ``acquisition.py`` and the training-fitted
    surrogate residual-sigma space in ``surrogate.py``.
    """
    if len(X_prior) == 0:
        return np.array([], dtype=float)
    if len(X_ref) == 0:
        return np.full(len(X_prior), np.nan, dtype=float)
    cols = [c for c in X_ref.columns if c != "conformer_index"]
    if not cols:
        return np.zeros(len(X_prior), dtype=float)
    if any(c in _POSE_REQUIRED_COLUMNS and c not in X_prior.columns for c in cols):
        return np.full(len(X_prior), np.nan, dtype=float)
    shared_cols = [c for c in cols if c in X_prior.columns]
    if not shared_cols:
        return np.full(len(X_prior), np.nan, dtype=float)
    n_prior = len(X_prior)
    p_df = X_prior[shared_cols]
    r_df = X_ref[shared_cols]
    combined = pd.concat([p_df, r_df], ignore_index=True)
    valid_mask = _valid_pose_rows_mask(combined)
    valid_r = valid_mask[n_prior:]
    if not np.any(valid_r):
        return np.full(n_prior, np.nan, dtype=float)
    valid_idx = np.flatnonzero(valid_mask)
    scaled_valid = _PoseMetricScaler().fit_transform(combined.iloc[valid_idx])
    valid_p = valid_mask[:n_prior]
    n_valid_p = int(np.sum(valid_p))
    p_valid_arr = scaled_valid[:n_valid_p]
    r_valid_arr = scaled_valid[n_valid_p:]
    tree = KDTree(r_valid_arr)
    if n_valid_p == n_prior:
        return _kdtree_nn_distances_finite(tree, p_valid_arr)
    out = np.full(n_prior, np.nan, dtype=float)
    if n_valid_p > 0:
        out[valid_p] = _kdtree_nn_distances_finite(tree, p_valid_arr)
    return out


def _align_to_columns(
    df: pd.DataFrame,
    ref: pd.DataFrame,
) -> pd.DataFrame:
    """Reindex ``df`` to ``ref``'s columns, filling missing non-pose columns neutrally.

    Missing non-pose columns are filled with the finite median of ``ref[col]``
    (or the nearest observed integer conformer index to the median for
    ``conformer_index``, falling back to ``0.0`` when no finite values exist)
    so prior rows stay neutral after downstream z-scoring. Missing required
    pose/quaternion columns remain zero-filled so pose validation never
    synthesizes fake orientations.
    """
    out = df.reindex(columns=ref.columns)
    for col in ref.columns:
        if col in df.columns:
            continue
        if col in _POSE_REQUIRED_COLUMNS:
            out[col] = 0.0
            continue
        ref_vals = pd.to_numeric(ref[col], errors="coerce").to_numpy(dtype=float)
        finite_vals = ref_vals[np.isfinite(ref_vals)]
        if finite_vals.size == 0:
            fill = 0.0
        elif col == "conformer_index":
            nearest = finite_vals[
                int(np.argmin(np.abs(finite_vals - np.median(finite_vals))))
            ]
            fill = float(int(round(float(nearest))))
        else:
            fill = float(np.median(finite_vals))
        out[col] = fill
    return out


_TransferWeightResult = tuple[
    pd.DataFrame, np.ndarray, np.ndarray, float, np.ndarray | None
]
_TransferWeightBuilder = Callable[
    [pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray | None],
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
    ls = check_positive("lengthscale", lengthscale)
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
    ls = check_positive("lengthscale", lengthscale)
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
    floor_val = check_in_range("floor", floor, *BO_TRANSFER_UNIT_INTERVAL_BOUNDS)
    proximity = prior_similarity_to_current(X_prior, X_anchor, lengthscale=lengthscale)
    if len(proximity) == 0:
        return proximity
    return np.maximum(floor_val, proximity)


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
    groups: Sequence[int] | np.ndarray | None = None,
) -> tuple[float, float, Pipeline | None, np.ndarray | None, bool]:
    """Compare baseline vs transfer MAE; fit the full transfer model only if useful.

    Returns ``(base_mae, transfer_mae, transfer_model, base_oof_residuals,
    evaluated_transfer)``. ``transfer_model`` is ``None`` when out-of-fold MAE
    rejects transfer or when no CV fold produced usable transfer weights.
    """
    n_current = len(X_current)

    def _fit_full_transfer(oof_residuals: np.ndarray | None) -> Pipeline:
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
        combined_groups: np.ndarray | None = None
        cur_groups = _sanitize_groups(groups, n_current, target_name="y_current")
        if cur_groups is not None:
            n_prev = len(y_prev)
            if np.issubdtype(cur_groups.dtype, np.integer):
                i64 = np.iinfo(np.int64)
                min_g = int(cur_groups.min()) if cur_groups.size else 0
                max_g = int(cur_groups.max()) if cur_groups.size else 0
                if min_g >= int(i64.min) + n_prev and max_g <= int(i64.max):
                    cur_int = cur_groups.astype(np.int64, copy=False)
                    if n_prev > 0:
                        base = np.int64(min_g - 1)
                        prev_groups = base - np.arange(n_prev, dtype=np.int64)
                        combined_groups = np.concatenate([cur_int, prev_groups], axis=0)
                    else:
                        combined_groups = cur_int
                else:
                    combined_groups = np.array(
                        [int(g) for g in cur_groups]
                        + [min_g - 1 - i for i in range(n_prev)],
                        dtype=object,
                    )
            else:
                cur_obj = np.array([f"cur:{g}" for g in cur_groups], dtype=object)
                prev_obj = np.array([f"prior:{i}" for i in range(n_prev)], dtype=object)
                combined_groups = np.concatenate([cur_obj, prev_obj], axis=0)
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
            groups=combined_groups,
        )

    if (
        current_is_penalty is not None
        and int(np.count_nonzero(~current_is_penalty)) < 2
    ):
        return float("nan"), float("nan"), None, None, False
    eval_mask: np.ndarray | slice = (
        ~current_is_penalty if current_is_penalty is not None else slice(None)
    )

    base_pred = np.empty(n_current, dtype=float)
    transfer_pred = np.empty(n_current, dtype=float)
    transfer_fold_mask = np.zeros(n_current, dtype=bool)
    n_transfer_folds = 0
    try:
        splits = _oof_splits(n_current, random_state, groups, target_name="y_current")
    except (ValueError, RuntimeError) as exc:
        logger.warning(
            "Out-of-fold transfer trust gate split failed (%s); rejecting transfer",
            exc,
        )
        return float("nan"), float("nan"), None, None, True
    if splits is None:
        return float("nan"), float("nan"), None, None, False
    for train_idx, test_idx in splits:
        X_tr = X_current.iloc[train_idx]
        y_tr = y_current[train_idx]
        X_te = X_current.iloc[test_idx]
        train_pen = (
            None if current_is_penalty is None else current_is_penalty[train_idx]
        )

        # Compare against the deployable baseline (unweighted, including GP
        # for ensemble) so transfer is accepted only when it beats what
        # would actually be deployed on rejection.
        try:
            base_fold = train_surrogate(
                X_tr,
                y_tr,
                surrogate=surrogate,
                n_estimators=n_estimators,
                random_state=random_state,
                sample_weight=None,
                attach_uncertainty=False,
                n_jobs=n_jobs,
                is_penalty=train_pen,
            )
            base_pred[test_idx] = np.asarray(base_fold.predict(X_te)).ravel()
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                "Out-of-fold baseline fit failed (%s); rejecting transfer",
                exc,
            )
            return float("nan"), float("nan"), None, None, True

        try:
            fold_weighted = build_fold_transfer_weights(
                X_prev_raw, y_prev_raw, X_tr, prior_recency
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

    eval_bool = (
        np.ones(n_current, dtype=bool)
        if isinstance(eval_mask, slice)
        else np.asarray(eval_mask, dtype=bool)
    )

    def _build_full_oof(
        pred: np.ndarray, mask: np.ndarray, total_len: int
    ) -> np.ndarray | None:
        resid_sel = (y_current - pred)[mask]
        if resid_sel.size < 2 or not bool(np.all(np.isfinite(resid_sel))):
            return None
        full = np.full(total_len, np.nan, dtype=float)
        full[:n_current][mask] = resid_sel
        return full

    base_oof_resid = (y_current - base_pred)[eval_bool]
    safe_base_oof = _build_full_oof(base_pred, eval_bool, n_current)
    if n_transfer_folds == 0:
        base_mae = float(np.mean(np.abs(base_oof_resid)))
        return base_mae, base_mae, None, safe_base_oof, False

    active_eval = eval_bool & transfer_fold_mask
    if not np.any(active_eval):
        base_mae = float(np.mean(np.abs(base_oof_resid)))
        return base_mae, base_mae, None, safe_base_oof, False

    base_mae = float(np.mean(np.abs((y_current - base_pred)[active_eval])))
    transfer_oof_resid = (y_current - transfer_pred)[active_eval]
    transfer_mae = float(np.mean(np.abs(transfer_oof_resid)))
    mae_delta = transfer_mae - base_mae
    if not math.isfinite(mae_delta) or mae_delta > mae_tolerance:
        return base_mae, transfer_mae, None, safe_base_oof, True
    safe_transfer_oof = _build_full_oof(
        transfer_pred, active_eval, n_current + len(y_prev)
    )
    return (
        base_mae,
        transfer_mae,
        _fit_full_transfer(safe_transfer_oof),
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


def _pack_positive_prior_weights(
    X_prior: pd.DataFrame,
    y_prior: np.ndarray,
    raw_weights: np.ndarray,
    *,
    n_current: int,
    weight_cap: float,
    keep_idx: np.ndarray | None = None,
) -> _TransferWeightResult | None:
    """Cap *raw_weights* and slice out zero-weight prior rows."""
    finalized = _finalize_prior_weights(
        raw_weights, n_current=n_current, weight_cap=weight_cap
    )
    if finalized is None:
        return None
    weights, weight_share = finalized
    pos = weights > 0.0
    if not bool(np.all(pos)):
        pos_idx = np.flatnonzero(pos)
        return (
            X_prior.iloc[pos_idx].reset_index(drop=True),
            y_prior[pos_idx],
            weights[pos_idx],
            weight_share,
            pos_idx if keep_idx is None else keep_idx[pos_idx],
        )
    return X_prior, y_prior, weights, weight_share, keep_idx


def _similarity_transfer_weights(
    X_prior: pd.DataFrame,
    y_prior: np.ndarray,
    X_current: pd.DataFrame,
    *,
    prior_recency: np.ndarray | None = None,
    similarity_lengthscale: float,
    min_similarity: float,
    weight_cap: float,
) -> _TransferWeightResult | None:
    """Similarity-gate prior rows, then build capped recency-modulated weights."""
    min_sim = check_in_range(
        "min_similarity", min_similarity, *BO_TRANSFER_UNIT_INTERVAL_BOUNDS
    )
    if prior_recency is not None and len(prior_recency) != len(X_prior):
        raise ValueError(
            f"prior_recency length ({len(prior_recency)}) must match X_prior ({len(X_prior)})"
        )

    similarity = prior_similarity_to_current(
        X_prior,
        X_current,
        lengthscale=similarity_lengthscale,
    )
    keep = np.flatnonzero(similarity >= min_sim)
    if keep.size == 0:
        return None

    X_kept = X_prior.iloc[keep].reset_index(drop=True)
    y_kept = y_prior[keep]
    sim_kept = similarity[keep]
    recency = (
        prior_recency[keep]
        if prior_recency is not None
        else np.ones(len(X_kept), dtype=float)
    )
    return _pack_positive_prior_weights(
        X_kept,
        y_kept,
        sim_kept * recency,
        n_current=len(X_current),
        weight_cap=weight_cap,
        keep_idx=keep,
    )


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
    return _pack_positive_prior_weights(
        X_prior,
        y_prior,
        prox,
        n_current=len(X_current),
        weight_cap=weight_cap,
    )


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
    prior_recency: np.ndarray | None = None,
    current_is_penalty: Sequence[bool] | np.ndarray | None = None,
    prior_is_penalty: Sequence[bool] | np.ndarray | None = None,
    groups: Sequence[int] | np.ndarray | None = None,
) -> TransferSurrogateResult:
    """Validate, align, weight, gate, and finalize one transfer round.

    *build_transfer_weights* returns ``(X_prior_used, y_prior_used, weights,
    weight_share, keep_idx)``; ``None`` means the prior is unusable and the
    baseline is returned unchanged.
    """
    check_non_negative("mae_tolerance", mae_tolerance)
    y_current_arr = np.asarray(y_current, dtype=float).ravel()
    if len(X_current) != len(y_current_arr):
        raise ValueError(
            f"X_current/y_current length mismatch: {len(X_current)} vs "
            f"{len(y_current_arr)}"
        )
    pen_arr = _sanitize_bool_mask(
        current_is_penalty,
        len(y_current_arr),
        name="current_is_penalty",
        target_name="y_current",
    )
    groups_arr = _sanitize_groups(groups, len(y_current_arr), target_name="y_current")

    n_prev_x = len(observed_X_prev)
    y_prev = np.asarray(observed_y_prev, dtype=float).ravel()
    if n_prev_x != len(y_prev):
        raise ValueError(
            f"observed_X_prev/observed_y_prev length mismatch: {n_prev_x} vs "
            f"{len(y_prev)}"
        )
    prior_pen_arr = _sanitize_bool_mask(
        prior_is_penalty,
        n_prev_x,
        name="prior_is_penalty",
        target_name="observed_y_prev",
    )
    if prior_recency is not None and len(prior_recency) != n_prev_x:
        raise ValueError(
            f"prior_recency length ({len(prior_recency)}) must match "
            f"observed_X_prev ({n_prev_x})"
        )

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
                groups=groups_arr,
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

    if (
        n_prev_x == 0
        or len(X_current) < RESIDUAL_OOF_MIN_SAMPLES
        or (groups_arr is not None and int(np.unique(groups_arr).size) < 2)
    ):
        return _no_transfer(_fit_baseline(), transfer_bad_rounds)

    X_prev = (
        pd.DataFrame(observed_X_prev)
        if not isinstance(observed_X_prev, pd.DataFrame)
        else observed_X_prev.copy()
    )
    raw_columns = set(X_prev.columns)
    current_columns = set(X_current.columns)
    missing_pose_cols = sorted((current_columns & _POSE_REQUIRED_COLUMNS) - raw_columns)
    if missing_pose_cols:
        logger.warning(
            "Transfer surrogate: prior feature columns missing required "
            "pose/quaternion columns (%s); rejecting transfer for this round",
            ", ".join(missing_pose_cols),
        )
        return _no_transfer(_fit_baseline(), transfer_bad_rounds)
    X_prev = _align_to_columns(X_prev, X_current)
    if raw_columns != current_columns:
        logger.warning(
            "Transfer surrogate: prior feature columns differ from current "
            "(extra_in_prior={%s}, median_filled_missing={%s})",
            ", ".join(sorted(raw_columns - current_columns)),
            ", ".join(sorted(current_columns - raw_columns)),
        )

    # Drop any non-finite or zero-norm quaternion prior rows before weighting/scaling
    # so degenerate orientations cannot fail in _PoseMetricScaler.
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
        if recency_arr is not None:
            recency_arr = recency_arr[keep_finite]

    X_prev_raw = X_prev
    y_prev_raw = y_prev
    weighted = build_transfer_weights(X_prev, y_prev, X_current, recency_arr)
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
        groups=groups_arr,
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
    groups: Sequence[int] | np.ndarray | None = None,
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
    groups
        Optional group identifiers aligned with *X_current* so rows sharing a
        group (e.g. identical ``trial_id``) are never split across OOF folds.
    """
    require_transfer_capable_surrogate(surrogate)
    check_in_range(
        "weight_cap",
        weight_cap,
        *BO_TRANSFER_UNIT_INTERVAL_BOUNDS,
        high_inclusive=False,
    )
    check_positive("lengthscale", similarity_lengthscale)
    check_in_range("min_similarity", min_similarity, *BO_TRANSFER_UNIT_INTERVAL_BOUNDS)
    if recency_lengthscale is not None:
        check_positive("lengthscale", recency_lengthscale)
    precomputed_recency: np.ndarray | None = None
    if prior_step_ages is not None:
        if len(prior_step_ages) != len(observed_X_prev):
            raise ValueError(
                f"prior_step_ages length ({len(prior_step_ages)}) must match "
                f"observed_X_prev ({len(observed_X_prev)})"
            )
        recency_ls = (
            similarity_lengthscale
            if recency_lengthscale is None
            else recency_lengthscale
        )
        precomputed_recency = prior_recency_weights(
            prior_step_ages, lengthscale=recency_ls
        )

    def _weight_builder(
        X_p: pd.DataFrame,
        y_p: np.ndarray,
        X_c: pd.DataFrame,
        rec: np.ndarray | None,
    ) -> _TransferWeightResult | None:
        return _similarity_transfer_weights(
            X_p,
            y_p,
            X_c,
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
        prior_recency=precomputed_recency,
        current_is_penalty=current_is_penalty,
        prior_is_penalty=prior_is_penalty,
        groups=groups,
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
    groups: Sequence[int] | np.ndarray | None = None,
) -> TransferSurrogateResult:
    """Proximity-weighted cumulative refit with the shared OOF trust gate.

    Mirrors :func:`build_transfer_surrogate` but concatenates prior + current
    with proximity weights instead of similarity-gated prior rows.
    """
    require_transfer_capable_surrogate(surrogate)
    check_in_range(
        "weight_cap",
        weight_cap,
        *BO_TRANSFER_UNIT_INTERVAL_BOUNDS,
        high_inclusive=False,
    )
    check_positive("lengthscale", proximity_lengthscale)
    check_in_range("floor", proximity_floor, *BO_TRANSFER_UNIT_INTERVAL_BOUNDS)

    def _weight_builder(
        X_p: pd.DataFrame,
        y_p: np.ndarray,
        X_c: pd.DataFrame,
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
        groups=groups,
    )
