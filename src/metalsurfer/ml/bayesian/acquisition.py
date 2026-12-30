"""Acquisition scoring and candidate selection for Bayesian optimisation."""

import logging
import math

import numpy as np
import pandas as pd
from ase import Atoms
from scipy import special
from scipy.spatial.distance import cdist
from sklearn.pipeline import Pipeline

from ..._numeric_defaults import (
    ACQUISITION_SIGMA_FLOOR,
    ACQUISITION_XI_DEFAULT,
    DEFAULT_SEED,
    DEFAULT_UCB_KAPPA,
)
from ..._utils import require_finite_float
from ...config import (
    BO_INITIAL_SAMPLING_OPTIONS,
    AdsorptionConfig,
)
from ...models import PlacementDescriptor, PlacementSpec
from ...placement import generators as placement_generators
from ...placement.pose import build_pose_batch_cache
from ...placement.site_context import SiteContext
from ...placement.spec_height_policy import (
    _height_interval_family_key,
    _round_grid_float,
)
from ..features import FEATURE_ABS_COLUMNS, FEATURE_NAMES, extract_descriptor_features
from ..regression import _PoseMetricScaler
from .surrogate import _median_nn_lengthscale, predict_with_uncertainty
from .types import AcquisitionType, InitialSamplingType

# Below this z, EI uses the asymptotic Mills-ratio expansion instead of
# imp*Phi(z) + sigma*phi(z), which cancels catastrophically in float64.
_EI_MILLS_TAIL_Z: float = -20.0
_NORM_PDF_ZERO_Z: float = 40.0
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_TAIL_SPAN_MAX: float = 1e150
_LOG_TAIL_RESCALE_FACTOR: float = 1e6
_LOG_TAIL_FLOOR_REL_STEP: float = 1e-6
_LOG_TAIL_UPPER_BOUND: float = -1.0
_LOG_TAIL_MIN_STEP: float = 1.0
_LOG_TAIL_MIXED_BASE_SCALE: float = 2.0
_LOG_TAIL_MIXED_BASE_CAP: float = 1e300
_LOG_TAIL_MIXED_SPAN_FRAC: float = 0.1
_LOG_TAIL_MIXED_INF_SCALE: float = 1.15
_LOG_TAIL_MIXED_ZERO_SCALE: float = 1.2
_PENALTY_POSITIVE_FALLBACK_FRACTION: float = 0.5

logger = logging.getLogger(__name__)


def _resolve_scaled_features(
    features: pd.DataFrame | np.ndarray,
    scaled_features: np.ndarray | None = None,
) -> np.ndarray:
    """Validate precomputed *scaled_features* or fit ``_PoseMetricScaler``.

    Pool diversity operates in this pool-fitted ``_PoseMetricScaler`` space
    (fitted on the full candidate pool, including ``conformer_index`` so picks
    spread across conformers as well as Cartesian/orientation coordinates).
    This metric space is intentionally distinct from the training-fitted
    surrogate residual-sigma space (``surrogate._attach_residual_uncertainty``)
    and the joint prior+current transfer similarity space
    (``transfer._min_feature_distances``, which excludes ``conformer_index``).
    """
    n_pool = len(features)
    if scaled_features is not None:
        scaled = np.asarray(scaled_features, dtype=float)
        if (
            scaled.ndim != 2
            or scaled.shape[0] != n_pool
            or (n_pool > 0 and scaled.shape[1] == 0)
        ):
            raise ValueError(
                f"scaled_features shape {scaled.shape} incompatible with pool size {n_pool}"
            )
        return scaled
    if n_pool == 0:
        if isinstance(features, pd.DataFrame):
            n_cols = features.shape[1]
        else:
            arr = np.asarray(features, dtype=float)
            if arr.ndim != 2:
                raise ValueError(f"features must be a 2-D array, got shape {arr.shape}")
            n_cols = arr.shape[1]
        return np.empty((0, n_cols), dtype=float)
    return _PoseMetricScaler().fit_transform(features)


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    """Evaluate standard normal PDF, zeroing ``|z| >= 40`` to avoid overflow in ``z * z``."""
    active = np.abs(z) < _NORM_PDF_ZERO_Z
    safe = np.where(active, z, 0.0)
    return np.where(active, _INV_SQRT_2PI * np.exp(-0.5 * safe * safe), 0.0)


def _finite_sigma_z(
    numer: np.ndarray, sigma: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """``numer / sigma`` where *mask* is True; else 0."""
    return np.divide(
        numer,
        sigma,
        out=np.zeros_like(numer, dtype=float),
        where=mask,
    )


def _validate_mu_sigma(
    mu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten ``(mu, sigma)``, verify matching shapes, and return finite/non-negative mask."""
    mu_raw = np.asarray(mu, dtype=float)
    sigma_raw = np.asarray(sigma, dtype=float)
    if mu_raw.shape != sigma_raw.shape:
        raise ValueError(
            f"mu shape {mu_raw.shape} must match sigma shape {sigma_raw.shape}"
        )
    mu_arr = mu_raw.ravel()
    sigma_arr = sigma_raw.ravel()
    valid = np.isfinite(mu_arr) & np.isfinite(sigma_arr) & (sigma_arr >= 0.0)
    return mu_arr, sigma_arr, valid


def lcb_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    kappa: float = DEFAULT_UCB_KAPPA,
) -> np.ndarray:
    """Lower confidence bound for minimisation: mu - kappa * sigma.

    Lower scores are better (more promising candidates). Non-finite ``mu`` /
    ``sigma`` or negative ``sigma`` entries map to ``NaN``.

    Parameters
    ----------
    mu
        Predicted mean values.
    sigma
        Predicted standard deviations.
    kappa
        Exploration-exploitation trade-off parameter.
    """
    kappa_val = require_finite_float(kappa, "kappa")
    if kappa_val < 0.0:
        raise ValueError(f"kappa must be >= 0, got {kappa!r}")
    mu_arr, sigma_arr, valid = _validate_mu_sigma(mu, sigma)
    safe_mu = np.where(valid, mu_arr, 0.0)
    safe_sigma = np.where(valid, sigma_arr, 0.0)
    return np.where(valid, safe_mu - kappa_val * safe_sigma, np.nan)


def _apply_log_tail_fallback(
    scores: np.ndarray,
    log_underflow: np.ndarray,
    underflow_mask: np.ndarray,
    zero_sigma_zero_mask: np.ndarray,
) -> np.ndarray:
    """Replace underflowed finite-sigma zeros with strictly ordered negative log scores.

    Positive linear scores (> 0) keep their values. When positive linear scores
    coexist with underflowed deep-tail rows, underflowed scores are compressed
    monotonically into a bounded negative interval ``(-1.2 * L, -L]`` with
    ``L = max(1.0, 2 * max_pos)`` so Popoviciu's inequality guarantees
    ``std(scores) < L`` and positive-EI candidates cannot be outranked by
    deep-tail rows even under unflagged local penalization. When all finite
    scores underflow, shifted log-space units ``(-inf, -1.0]`` are preserved.
    """
    out = scores.copy()
    finite_pos = scores[np.isfinite(scores) & (scores > 0.0)]
    has_positive = finite_pos.size > 0
    finite_logs = log_underflow[np.isfinite(log_underflow)]
    if has_positive:
        max_pos = float(np.max(finite_pos))
        base = min(
            max(1.0, _LOG_TAIL_MIXED_BASE_SCALE * max_pos), _LOG_TAIL_MIXED_BASE_CAP
        )
        if finite_logs.size == 0:
            out[underflow_mask] = -base
            if np.any(zero_sigma_zero_mask):
                out[zero_sigma_zero_mask] = -_LOG_TAIL_MIXED_ZERO_SCALE * base
            return out
        max_log = float(np.max(finite_logs))
        is_fin_log = np.isfinite(log_underflow)
        delta = np.where(is_fin_log, np.maximum(max_log - log_underflow, 0.0), 0.0)
        log_d = np.log1p(delta)
        frac = log_d / (1.0 + log_d)
        shifted = np.where(
            is_fin_log,
            -base - _LOG_TAIL_MIXED_SPAN_FRAC * base * frac,
            -_LOG_TAIL_MIXED_INF_SCALE * base,
        )
        out[underflow_mask] = shifted
        if np.any(zero_sigma_zero_mask):
            out[zero_sigma_zero_mask] = -_LOG_TAIL_MIXED_ZERO_SCALE * base
        return out

    if finite_logs.size == 0:
        out[underflow_mask] = _LOG_TAIL_UPPER_BOUND
        if np.any(zero_sigma_zero_mask):
            out[zero_sigma_zero_mask] = _LOG_TAIL_UPPER_BOUND - _LOG_TAIL_MIN_STEP
        return out
    max_log = float(np.max(finite_logs))
    min_log = float(np.min(finite_logs))
    span = max_log - min_log
    if not math.isfinite(span) or span > _LOG_TAIL_SPAN_MAX:
        scale = max(abs(max_log), abs(min_log), 1.0)
        u_max = max_log / scale
        shifted = np.where(
            np.isfinite(log_underflow),
            _LOG_TAIL_UPPER_BOUND
            + ((log_underflow / scale) - u_max) * _LOG_TAIL_RESCALE_FACTOR,
            -np.inf,
        )
    else:
        shifted = log_underflow - max_log + _LOG_TAIL_UPPER_BOUND
    finite_shifted = shifted[np.isfinite(shifted)]
    min_finite = float(np.min(finite_shifted))
    step = max(_LOG_TAIL_MIN_STEP, abs(min_finite) * _LOG_TAIL_FLOOR_REL_STEP)
    neg_inf_mask = np.isneginf(shifted)
    if np.any(neg_inf_mask):
        inf_floor = min_finite - step
        shifted = np.where(neg_inf_mask, inf_floor, shifted)
        zero_floor = inf_floor - max(
            _LOG_TAIL_MIN_STEP, abs(inf_floor) * _LOG_TAIL_FLOOR_REL_STEP
        )
    else:
        zero_floor = min_finite - step
    out[underflow_mask] = shifted
    if np.any(zero_sigma_zero_mask):
        out[zero_sigma_zero_mask] = zero_floor
    return out


def _prepare_improvement_inputs(
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Validate EI/PI inputs and build ``(valid, pos_sigma, zero_sigma)`` masks."""
    f_best_val = require_finite_float(f_best, "f_best")
    xi_val = require_finite_float(xi, "xi")
    if xi_val < 0.0:
        raise ValueError(f"xi must be >= 0, got {xi!r}")
    mu_arr, sigma_arr, valid = _validate_mu_sigma(mu, sigma)
    pos_sigma = valid & (sigma_arr > ACQUISITION_SIGMA_FLOOR)
    return mu_arr, sigma_arr, f_best_val, xi_val, valid, pos_sigma, valid & ~pos_sigma


def _improvement_scores(
    kind: str,
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float,
) -> tuple[np.ndarray, bool]:
    """Compute EI or PI scores plus a flag indicating whether log-tail fallback ran."""
    mu, sigma, f_best_val, xi_val, valid, pos_sigma, zero_sigma = (
        _prepare_improvement_inputs(mu, sigma, f_best, xi)
    )
    if mu.size == 0:
        return np.array([], dtype=float), False
    if not np.any(pos_sigma):
        return np.where(valid, -mu, np.nan), False
    imp = f_best_val - mu - xi_val
    z = _finite_sigma_z(imp, sigma, pos_sigma)
    if kind == "ei":
        linear = np.zeros_like(mu)
        deep_tail = pos_sigma & (z < _EI_MILLS_TAIL_Z)
        regular = pos_sigma & ~deep_tail
        if np.any(regular):
            zr = z[regular]
            linear[regular] = np.maximum(
                imp[regular] * special.ndtr(zr) + sigma[regular] * _norm_pdf(zr),
                0.0,
            )
        if np.any(deep_tail):
            zd = z[deep_tail]
            inv_z = 1.0 / zd
            inv_z2 = inv_z * inv_z
            mills = inv_z2 * (1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2)
            linear[deep_tail] = np.maximum(
                sigma[deep_tail] * _norm_pdf(zd) * mills, 0.0
            )
        deg = np.maximum(imp, 0.0)
    else:
        linear = special.ndtr(z)
        deg = np.where(mu < f_best_val - xi_val, 1.0, 0.0)
    scores = np.where(pos_sigma, linear, np.where(zero_sigma, deg, np.nan))
    underflow = pos_sigma & (scores == 0.0)
    if not np.any(underflow):
        return scores, False
    zu = z[underflow]
    if kind == "ei":
        neg_z = np.maximum(-zu, 1.0)
        inv_nz = 1.0 / neg_z
        inv_nz2 = inv_nz * inv_nz
        log_u = (
            np.log(sigma[underflow])
            + special.log_ndtr(zu)
            - np.log(neg_z)
            + np.log1p(-2.0 * inv_nz2 / (1.0 + 3.0 * inv_nz2))
        )
    else:
        log_u = special.log_ndtr(zu)
    return (
        _apply_log_tail_fallback(
            scores, log_u, underflow, zero_sigma & (scores == 0.0)
        ),
        True,
    )


def ei_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float = ACQUISITION_XI_DEFAULT,
) -> np.ndarray:
    """Compute expected improvement scores for minimisation.

    EI = E[max(0, f_best - Y)] under Gaussian Y ~ N(mu, sigma^2). Higher EI is better.
    When *every* ``sigma`` is (near) zero, ranks by ``-mu`` so the pool does not
    collapse to an arbitrary tied ordering of zeros. In a mixed-``sigma`` pool,
    zero-``sigma`` rows use the analytic limit ``max(f_best - mu - xi, 0)``.
    When linear EI underflows to ``0.0`` across all positive-``sigma``
    candidates in the extreme lower tail (with no strictly improving
    zero-``sigma`` rows), falls back to shifted asymptotic log-EI via
    :func:`scipy.special.log_ndtr` so candidates remain strictly ordered.

    Parameters
    ----------
    mu
        Predicted mean values.
    sigma
        Predicted standard deviations.
    f_best
        Best observed function value so far (must be finite).
    xi
        Small jitter to encourage exploration.
    """
    return _improvement_scores("ei", mu, sigma, f_best=f_best, xi=xi)[0]


def pi_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float = ACQUISITION_XI_DEFAULT,
) -> np.ndarray:
    """Probability of Improvement for minimisation: P(Y < f_best - xi).

    Higher PI is better. When every ``sigma`` is zero, ranks by ``-mu`` (same
    rationale as EI). In a mixed-``sigma`` pool, zero-``sigma`` rows use the
    analytic step ``1`` if ``mu < f_best - xi`` else ``0``. When linear PI
    underflows to ``0.0`` across all positive-``sigma`` candidates (with no
    strictly improving zero-``sigma`` rows), falls back to shifted log-space
    :func:`scipy.special.log_ndtr` scores so deep-tail candidates remain
    strictly ordered without ties.

    Parameters
    ----------
    mu
        Predicted mean values.
    sigma
        Predicted standard deviations.
    f_best
        Best observed function value so far (must be finite).
    xi
        Small jitter to encourage exploration.
    """
    return _improvement_scores("pi", mu, sigma, f_best=f_best, xi=xi)[0]


def _greedy_farthest_fill(
    scaled: np.ndarray,
    chosen: list[int],
    n_pick: int,
    rng: np.random.RandomState,
) -> list[int]:
    """Extend *chosen* up to *n_pick* indices via greedy farthest-point sampling."""
    chosen = list(chosen)
    n_pool = scaled.shape[0]
    target = min(n_pick, n_pool)
    if len(chosen) >= target:
        return chosen
    finite_rows = np.all(np.isfinite(scaled), axis=1)
    min_dists = np.where(finite_rows, np.inf, -1.0)
    finite_chosen = [idx for idx in chosen if bool(finite_rows[idx])]
    if len(finite_chosen) == 1:
        d0 = np.linalg.norm(scaled - scaled[finite_chosen[0]], axis=1)
        min_dists = np.where(finite_rows, np.where(np.isfinite(d0), d0, np.inf), -1.0)
    elif len(finite_chosen) > 1:
        d0 = cdist(scaled, scaled[finite_chosen]).min(axis=1)
        min_dists = np.where(finite_rows, np.where(np.isfinite(d0), d0, np.inf), -1.0)
    min_dists[chosen] = -1.0
    chosen_set = set(chosen)
    while len(chosen) < target:
        finite_avail_dists = min_dists[min_dists >= 0.0]
        if finite_avail_dists.size == 0 or bool(np.all(np.isinf(finite_avail_dists))):
            avail = [
                idx
                for idx in range(n_pool)
                if idx not in chosen_set and bool(finite_rows[idx])
            ]
            if not avail:
                avail = [idx for idx in range(n_pool) if idx not in chosen_set]
            if not avail:
                break
            nxt = int(avail[int(rng.randint(len(avail)))])
        else:
            nxt = int(np.argmax(min_dists))
        chosen.append(nxt)
        chosen_set.add(nxt)
        min_dists[nxt] = -1.0
        if len(chosen) < target and bool(finite_rows[nxt]):
            d_new = np.linalg.norm(scaled - scaled[nxt], axis=1)
            valid_d = finite_rows & np.isfinite(d_new) & (min_dists >= 0.0)
            min_dists = np.where(valid_d, np.minimum(min_dists, d_new), min_dists)
    return chosen


def _farthest_point_indices(
    features: pd.DataFrame | np.ndarray,
    n_pick: int,
    rng: np.random.RandomState,
    *,
    scaled_features: np.ndarray | None = None,
) -> list[int]:
    """Greedy farthest-point sampling in pose-metric feature space."""
    scaled = _resolve_scaled_features(features, scaled_features)
    return _greedy_farthest_fill(scaled, [], n_pick, rng)


def _stratified_conformer_indices(
    features: pd.DataFrame,
    n_pick: int,
    rng: np.random.RandomState,
    *,
    scaled_features: np.ndarray | None = None,
) -> list[int]:
    """Pick one seed per conformer stratum, then farthest-point spread-fill remainder."""
    if "conformer_index" not in features.columns:
        return _farthest_point_indices(
            features, n_pick, rng, scaled_features=scaled_features
        )

    groups: dict[int, list[int]] = {}
    conf_vals = pd.to_numeric(features["conformer_index"], errors="coerce").to_numpy(
        dtype=float
    )
    for i, value in enumerate(conf_vals):
        if np.isfinite(value):
            groups.setdefault(int(value), []).append(i)
    keys = list(groups.keys())
    rng.shuffle(keys)

    chosen: list[int] = []
    for key in keys[:n_pick]:
        members = groups[key]
        pick = members[int(rng.randint(len(members)))]
        chosen.append(int(pick))

    if len(chosen) < n_pick and len(chosen) < len(features):
        scaled = _resolve_scaled_features(features, scaled_features)
        return _greedy_farthest_fill(scaled, chosen, n_pick, rng)
    return chosen


def select_initial_bo_indices(
    candidate_features: pd.DataFrame,
    n_initial: int,
    *,
    sampling: InitialSamplingType = "spread_xyz",
    random_state: int = DEFAULT_SEED,
    scaled_features: np.ndarray | None = None,
) -> list[int]:
    """Pick initial BO pool positions before any energy evaluations.

    Strategies:
    - ``random``: uniform without replacement
    - ``spread``: farthest-point on all geometry-aware features
    - ``spread_xyz``: farthest-point on Cartesian COM columns (``x``, ``y``,
      ``z`` from ``x_abs``/``y_abs``/``z_abs``) only
    - ``stratified``: one pick per conformer_index stratum, then spread-fill

    Parameters
    ----------
    candidate_features
        DataFrame of candidate placement features (FEATURE_NAMES columns).
    n_initial
        Number of initial samples to select.
    sampling
        Sampling strategy name.
    random_state
        Random seed for reproducibility.
    scaled_features
        Optional pre-standardized full-feature pool matrix. Used for
        ``spread`` and ``stratified`` (ignored for ``spread_xyz``, which uses
        raw isotropic Cartesian coordinates).
    """
    if sampling not in BO_INITIAL_SAMPLING_OPTIONS:
        allowed = ", ".join(repr(item) for item in BO_INITIAL_SAMPLING_OPTIONS)
        raise ValueError(f"sampling must be one of {allowed}, got {sampling!r}")
    n_pool = len(candidate_features)
    n_pick = min(int(n_initial), n_pool)
    if n_pick <= 0:
        return []
    if n_pick >= n_pool:
        return list(range(n_pool))
    rng = np.random.RandomState(random_state)
    if sampling == "random":
        return rng.choice(n_pool, size=n_pick, replace=False).tolist()
    if sampling == "spread":
        return _farthest_point_indices(
            candidate_features,
            n_pick,
            rng,
            scaled_features=scaled_features,
        )
    if sampling == "spread_xyz":
        position_cols = [
            c for c in FEATURE_ABS_COLUMNS if c in candidate_features.columns
        ]
        if position_cols:
            raw_xyz = candidate_features[position_cols].to_numpy(dtype=float)
            return _greedy_farthest_fill(raw_xyz, [], n_pick, rng)
        return _farthest_point_indices(
            candidate_features,
            n_pick,
            rng,
            scaled_features=scaled_features,
        )
    return _stratified_conformer_indices(
        candidate_features,
        n_pick,
        rng,
        scaled_features=scaled_features,
    )


def select_candidates(
    scores: np.ndarray,
    batch_size: int,
    evaluated_indices: set[int] | None = None,
    *,
    higher_is_better: bool = False,
) -> list[int]:
    """Return up to *batch_size* best candidate indices by rank order.

    For minimisation objectives (default), ranks by ascending *scores*.
    For *higher_is_better* (e.g. EI, PI), ranks by descending *scores*.
    ``NaN`` scores are always ranked last. Indices in *evaluated_indices*
    are excluded.

    Parameters
    ----------
    scores
        Acquisition scores for each candidate.
    batch_size
        Number of candidates to select.
    evaluated_indices
        Set of already-evaluated indices to exclude.
    higher_is_better
        If True, rank by descending scores.
    """
    if batch_size <= 0:
        return []
    s = np.asarray(scores, dtype=float).ravel()
    is_nan = np.isnan(s)
    if higher_is_better:
        safe = np.where(is_nan, -np.inf, s)
        order = np.lexsort((-safe, is_nan))
    else:
        safe = np.where(is_nan, np.inf, s)
        order = np.lexsort((safe, is_nan))
    selected: list[int] = []
    for idx in order:
        if evaluated_indices is not None and int(idx) in evaluated_indices:
            continue
        selected.append(int(idx))
        if len(selected) >= batch_size:
            break
    return selected


def _safe_penalty_strength(
    values: np.ndarray,
    *,
    positive_fallback: bool = False,
) -> float:
    """Overflow-safe standard deviation for local penalization strength.

    Uses max-abs scaling so extreme ranges (>1e154) cannot overflow ``np.std``
    to ``inf``, and avoids hardcoded floors that would swamp tiny EI/PI scores.
    """
    if values.size == 0:
        return 1.0
    max_abs = float(np.max(np.abs(values)))
    if not math.isfinite(max_abs) or max_abs == 0.0:
        return 1.0
    if values.size > 1:
        normed = values / max_abs
        std_val = float(np.std(normed)) * max_abs
        if math.isfinite(std_val) and std_val > 0.0:
            return std_val
    if positive_fallback:
        mean_val = float(np.mean(values))
        if math.isfinite(mean_val) and mean_val > 0.0:
            return _PENALTY_POSITIVE_FALLBACK_FRACTION * mean_val
    return 1.0


def select_candidates_batch_diverse(
    scores: np.ndarray,
    features: pd.DataFrame | np.ndarray,
    batch_size: int,
    evaluated_indices: set[int] | None = None,
    *,
    higher_is_better: bool = False,
    scaled_features: np.ndarray | None = None,
    mixed_log_tail: bool = False,
    diversity_lengthscale: float | None = None,
) -> list[int]:
    """Greedy batch selection with soft local penalization in feature space.

    Picks the best remaining score, then down-weights (or up-penalizes for
    minimisation) candidates near the chosen point so a single batch does not
    collapse onto a tight cluster of near-duplicates. ``NaN`` scores are
    ranked last behind all finite candidates. Distances use the pool-fitted
    metric space documented on :func:`_resolve_scaled_features`.

    Parameters
    ----------
    scores
        Acquisition scores for each candidate.
    features
        Feature matrix for diversity computation.
    batch_size
        Number of candidates to select.
    evaluated_indices
        Set of already-evaluated indices to exclude.
    higher_is_better
        If True, rank by descending scores.
    scaled_features
        Optional pre-standardized feature matrix (same row order as *features*).
        When provided, skips re-fitting ``_PoseMetricScaler`` every round.
    mixed_log_tail
        Explicit contract set by callers when *scores* mixes linear positive
        EI/PI values with shifted negative log-tail fallback entries. Keeps
        positive and negative regimes scaled separately without guessing from
        score magnitudes (preventing discontinuous cliffs on ``-mu`` fallbacks).
    """
    s = np.asarray(scores, dtype=float).ravel()
    n = len(s)
    n_rows = len(features)
    if n_rows != n:
        raise ValueError(f"features rows ({n_rows}) must match scores length ({n})")
    blocked: set[int] = set(evaluated_indices or ())
    available = [i for i in range(n) if i not in blocked]
    if not available or batch_size <= 0:
        return []
    if scaled_features is not None:
        scaled = _resolve_scaled_features(features, scaled_features)
    else:
        scaled = None
    if diversity_lengthscale is not None:
        lengthscale = require_finite_float(
            diversity_lengthscale, "diversity_lengthscale"
        )
        if lengthscale <= 0.0:
            raise ValueError(
                f"diversity_lengthscale must be > 0, got {diversity_lengthscale!r}"
            )
    else:
        lengthscale = None
    if batch_size == 1 or len(available) == 1:
        return select_candidates(
            s,
            batch_size,
            evaluated_indices=blocked,
            higher_is_better=higher_is_better,
        )

    if scaled is None:
        scaled = _resolve_scaled_features(features, None)
    if lengthscale is None:
        scaled_avail = scaled if not blocked else scaled[available]
        lengthscale = _median_nn_lengthscale(scaled_avail)
    s_avail = s[available]
    finite_avail = s_avail[np.isfinite(s_avail)]
    pos_vals = finite_avail[finite_avail > 0.0]
    neg_vals = finite_avail[finite_avail < 0.0]
    is_mixed_log_tail = (
        bool(mixed_log_tail)
        and higher_is_better
        and pos_vals.size > 0
        and neg_vals.size > 0
    )
    if is_mixed_log_tail:
        pos_strength = _safe_penalty_strength(pos_vals, positive_fallback=True)
        neg_strength = _safe_penalty_strength(neg_vals, positive_fallback=False)
        strength = pos_strength
    else:
        strength = _safe_penalty_strength(
            finite_avail,
            positive_fallback=bool(
                higher_is_better
                and finite_avail.size > 0
                and np.all(finite_avail > 0.0)
            ),
        )
        pos_strength = strength
        neg_strength = strength
    pos_floor = float(np.nextafter(0.0, 1.0))

    chosen: list[int] = []
    rem = np.asarray(available, dtype=np.intp)
    is_nan = np.isnan(s)
    nan_sentinel = -np.inf if higher_is_better else np.inf
    working = np.where(is_nan, nan_sentinel, s)
    for _ in range(min(batch_size, len(available))):
        rem_valid = np.flatnonzero(~is_nan[rem])
        if rem_valid.size > 0:
            vals = working[rem[rem_valid]]
            best_pos = int(
                rem_valid[int(np.argmax(vals) if higher_is_better else np.argmin(vals))]
            )
        else:
            best_pos = 0
        pick = int(rem[best_pos])
        chosen.append(pick)
        rem = np.delete(rem, best_pos)
        if rem.size == 0:
            break
        diff = scaled[rem] - scaled[pick]
        with np.errstate(over="ignore", invalid="ignore"):
            scaled_diff = diff / lengthscale
            scaled_dist_sq = np.einsum("ij,ij->i", scaled_diff, scaled_diff)
        coincident = np.all(diff == 0.0, axis=1)
        near = np.where(
            coincident,
            1.0,
            np.where(
                np.all(np.isfinite(diff), axis=1),
                np.exp(-0.5 * scaled_dist_sq),
                0.0,
            ),
        )
        if higher_is_better:
            if is_mixed_log_tail:
                working[rem] = np.where(
                    working[rem] > 0.0,
                    np.maximum(working[rem] - pos_strength * near, pos_floor),
                    working[rem] - neg_strength * near,
                )
            else:
                working[rem] -= strength * near
        else:
            working[rem] += strength * near
    return chosen


def build_spec_features_geometry_aware(
    specs: list[PlacementSpec],
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    smiles: str | None = None,
    site_context: SiteContext | None = None,
    slab_for_sites: Atoms | None = None,
    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]] | None = None,
) -> tuple[pd.DataFrame, list[int]]:
    """Extract geometry-aware features from specs via resolved deterministic poses.

    Returns ``(features_df, valid_indices)`` where *valid_indices* maps each
    row in the DataFrame back to the position of the corresponding spec in
    *specs*.  Specs that cannot produce a valid placement are skipped; a single
    INFO line summarizes how many were skipped when that count is positive.

    When *materialization_cache* is provided, successful
    ``(adsorbate, descriptor)`` pairs are stored under ``placement_index`` for
    reuse by evaluate paths.

    Parameters
    ----------
    specs
        List of placement specifications.
    conformers
        List of conformer structures.
    slab
        Surface slab atoms.
    config
        Adsorption configuration.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    smiles
        Optional SMILES string for the molecule.
    site_context
        Optional site context for placement.
    slab_for_sites
        Optional alternate slab for site detection.
    materialization_cache
        Optional cache for materialized placements.
    """
    rows: list[dict[str, float]] = []
    valid_indices: list[int] = []
    if not conformers:
        raise ValueError(
            "build_spec_features_geometry_aware requires at least one conformer"
        )
    if not specs:
        return pd.DataFrame(rows, columns=FEATURE_NAMES), valid_indices

    placement_ref = slab_for_sites if slab_for_sites is not None else slab
    full_slab = slab if slab_for_sites is not None else None
    pose_cache = build_pose_batch_cache(placement_ref, conformers, full_slab=full_slab)
    generated = placement_generators.generate_placements_from_specs(
        specs,
        conformers,
        slab,
        config,
        material_type=material_type,
        smiles=smiles,
        site_context=site_context,
        slab_for_sites=slab_for_sites,
        materialization_cache=materialization_cache,
        pose_cache=pose_cache,
    )
    with pose_cache.lock:
        degenerate_fams = frozenset(pose_cache.degenerate_families)
    seen_degen_families: set[tuple] = set()
    seen_dissoc_heights: set[tuple[int, int, float]] = set()
    for i, (spec, (result, _fail_reason)) in enumerate(
        zip(specs, generated, strict=True)
    ):
        if result is None:
            logger.debug(
                "Skipping spec placement_index=%d: no valid placement",
                spec.placement_index,
            )
            continue
        adsorbate, descriptor = result
        if degenerate_fams:
            fam = _height_interval_family_key(spec)
            if fam in degenerate_fams:
                if fam in seen_degen_families:
                    logger.debug(
                        "Skipping duplicate degenerate-family spec placement_index=%d",
                        spec.placement_index,
                    )
                    continue
                seen_degen_families.add(fam)
        if descriptor.orientation_type == "dissociative":
            dissoc_key = (
                int(descriptor.conformer_index),
                int(descriptor.site_index),
                _round_grid_float(descriptor.z_offset),
            )
            if dissoc_key in seen_dissoc_heights:
                logger.debug(
                    "Skipping duplicate dissociative-height spec placement_index=%d",
                    spec.placement_index,
                )
                continue
            seen_dissoc_heights.add(dissoc_key)
        if (
            materialization_cache is not None
            and int(descriptor.placement_index) not in materialization_cache
        ):
            materialization_cache[int(descriptor.placement_index)] = (
                adsorbate,
                descriptor,
            )
        rows.append(extract_descriptor_features(descriptor))
        valid_indices.append(i)

    n_skip = len(specs) - len(rows)
    if n_skip > 0:
        logger.info(
            "Build_spec_features_geometry_aware: skipped %d/%d specs (no valid placement)",
            n_skip,
            len(specs),
        )
    return pd.DataFrame(rows, columns=FEATURE_NAMES), valid_indices


def score_and_select(
    model: Pipeline,
    candidate_features: pd.DataFrame,
    batch_size: int,
    kappa: float = DEFAULT_UCB_KAPPA,
    evaluated_indices: set[int] | None = None,
    acquisition: AcquisitionType = "lcb",
    f_best: float | None = None,
    scaled_features: np.ndarray | None = None,
    n_jobs: int | None = None,
    sigma_scale: np.ndarray | None = None,
    xi: float = ACQUISITION_XI_DEFAULT,
    diversity_lengthscale: float | None = None,
) -> list[int]:
    """Score candidates with the given acquisition and select the top batch.

    For ``acquisition="lcb"`` uses LCB (mu - kappa * sigma); lower is better.
    For ``acquisition="ei"`` and ``acquisition="pi"`` uses EI or PI; higher is better.
    ``f_best`` is required for EI and PI (current best observed value for minimisation).
    With near-zero ``sigma`` (unfitted linear models), EI/PI fall back to
    ranking by ``-mu`` so the pool does not collapse to an arbitrary tie.
    Batches use soft local penalization in feature space so picks are diverse.

    Parameters
    ----------
    model
        Fitted surrogate pipeline.
    candidate_features
        DataFrame of candidate placement features.
    batch_size
        Number of candidates to select.
    kappa
        Exploration parameter for LCB acquisition.
    evaluated_indices
        Set of already-evaluated indices to exclude.
    acquisition
        Acquisition function type ("lcb", "ei", or "pi").
    f_best
        Best observed value (required for EI and PI).
    scaled_features
        Optional pre-standardized pool matrix for diversity (avoids re-scaling
        every acquisition round).
    n_jobs
        CPU workers for per-tree uncertainty prediction (joblib convention);
        forwarded to :func:`predict_with_uncertainty`. ``None`` inherits the
        regressor's ``n_jobs`` or :data:`~metalsurfer._numeric_defaults.DEFAULT_N_JOBS`.
    sigma_scale
        Optional per-candidate multiplier on predictive ``sigma`` (e.g.
        occupancy inflation near committed adsorbates). Must match the number
        of candidate rows and be finite and non-negative when set.
    xi
        Exploration jitter forwarded to :func:`ei_scores` and :func:`pi_scores`.
    """
    if acquisition not in ("lcb", "ei", "pi"):
        raise ValueError(f"Unknown acquisition: {acquisition!r}")
    f_best_val: float = 0.0
    if acquisition == "lcb":
        if require_finite_float(kappa, "kappa") < 0.0:
            raise ValueError(f"kappa must be >= 0, got {kappa!r}")
    else:
        if f_best is None:
            raise ValueError("f_best is required for EI and PI acquisition")
        f_best_val = require_finite_float(f_best, "f_best")
        if require_finite_float(xi, "xi") < 0.0:
            raise ValueError(f"xi must be >= 0, got {xi!r}")

    n_pool = len(candidate_features)
    sigma_scale_arr: np.ndarray | None = None
    if sigma_scale is not None:
        sigma_scale_arr = np.asarray(sigma_scale, dtype=float).ravel()
        if sigma_scale_arr.shape[0] != n_pool:
            raise ValueError(
                f"sigma_scale length ({sigma_scale_arr.shape[0]}) must "
                f"match candidate_features rows ({n_pool})"
            )
        if not np.all(np.isfinite(sigma_scale_arr)) or np.any(sigma_scale_arr < 0.0):
            raise ValueError("sigma_scale must contain non-negative finite values")

    scaled_arr: np.ndarray | None = None
    if scaled_features is not None:
        scaled_arr = _resolve_scaled_features(candidate_features, scaled_features)

    evaluated = set(evaluated_indices or ())
    unevaluated = [i for i in range(n_pool) if i not in evaluated]
    if not unevaluated or batch_size <= 0:
        return []

    uneval_features = candidate_features.iloc[unevaluated]
    uneval_scaled = None if scaled_arr is None else scaled_arr[unevaluated]
    uneval_sigma_scale = (
        None if sigma_scale_arr is None else sigma_scale_arr[unevaluated]
    )

    mu, sigma = predict_with_uncertainty(model, uneval_features, n_jobs=n_jobs)
    if uneval_sigma_scale is not None:
        sigma = sigma * uneval_sigma_scale
    used_log_tail = False
    if acquisition == "lcb":
        scores = lcb_scores(mu, sigma, kappa=kappa)
        higher_is_better = False
    else:
        scores, used_log_tail = _improvement_scores(
            acquisition, mu, sigma, f_best=f_best_val, xi=xi
        )
        higher_is_better = True
    mixed_log_tail = used_log_tail and bool(
        np.any(np.isfinite(scores) & (scores > 0.0))
    )
    local_picks = select_candidates_batch_diverse(
        scores,
        uneval_features,
        batch_size,
        evaluated_indices=None,
        higher_is_better=higher_is_better,
        scaled_features=uneval_scaled,
        mixed_log_tail=mixed_log_tail,
        diversity_lengthscale=diversity_lengthscale,
    )
    return [unevaluated[i] for i in local_picks]


def splice_exploration_picks(
    rng: np.random.RandomState,
    chosen: list[int],
    *,
    pool_size: int,
    evaluated_indices: set[int] | None = None,
    exploration_fraction: float = 0.0,
) -> list[int]:
    """Replace the tail of an acquisition batch with random unevaluated picks.

    Single source of truth for the exploration splice used by both the
    production BO loop and offline replay/benchmarks: ``ceil(len(chosen) *
    fraction)`` random draws from pool positions that are neither evaluated nor
    already picked, appended after (at least one) acquisition pick so a batch
    of size 1 never goes fully random.

    Returns a new list; *chosen* is not modified.
    """
    frac = require_finite_float(exploration_fraction, "exploration_fraction")
    if frac < 0.0 or frac > 1.0:
        raise ValueError(
            f"exploration_fraction must be in [0.0, 1.0], got {exploration_fraction!r}"
        )
    if frac == 0.0 or not chosen:
        return list(chosen)
    blocked = set(evaluated_indices or ())
    chosen_set = set(chosen)
    explore_n = int(np.ceil(len(chosen) * frac))
    available = [
        i for i in range(int(pool_size)) if i not in blocked and i not in chosen_set
    ]
    if not available:
        return list(chosen)
    # Leave >=1 acquisition pick.
    explore_n = min(explore_n, len(available), max(0, len(chosen) - 1))
    if explore_n <= 0:
        return list(chosen)
    random_picks = rng.choice(available, size=explore_n, replace=False).tolist()
    return chosen[: len(chosen) - explore_n] + random_picks
