"""Acquisition scoring and candidate selection for Bayesian optimisation."""

import logging
import math

import numpy as np
import pandas as pd
from ase import Atoms
from scipy import special, stats
from scipy.spatial.distance import cdist
from sklearn.pipeline import Pipeline

from ..._numeric_defaults import (
    ACQUISITION_SIGMA_FLOOR,
    ACQUISITION_XI_DEFAULT,
    DEFAULT_SEED,
    DEFAULT_UCB_KAPPA,
)
from ...config import (
    BO_INITIAL_SAMPLING_OPTIONS,
    AdsorptionConfig,
)
from ...models import PlacementDescriptor, PlacementSpec
from ...placement import generators as placement_generators
from ...placement.site_context import SiteContext
from ..features import FEATURE_ABS_COLUMNS, FEATURE_NAMES, extract_descriptor_features
from ..regression import _PoseMetricScaler
from .surrogate import _median_nn_lengthscale, predict_with_uncertainty
from .types import AcquisitionType, InitialSamplingType

# Below this z, EI uses the asymptotic Mills-ratio expansion instead of
# imp*Phi(z) + sigma*phi(z), which cancels catastrophically in float64.
_EI_MILLS_TAIL_Z: float = -20.0

logger = logging.getLogger(__name__)


def _as_feature_matrix(features: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Coerce a feature table or array to a 2-D float matrix."""
    if isinstance(features, pd.DataFrame):
        return features.to_numpy(dtype=float)
    return np.asarray(features, dtype=float)


def _as_scaled_matrix(
    features: pd.DataFrame | np.ndarray,
    scaled_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(raw_matrix, scaled_matrix)``, fitting ``_PoseMetricScaler`` when needed."""
    matrix = _as_feature_matrix(features)
    n_pool = matrix.shape[0]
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
        return matrix, scaled
    if n_pool == 0:
        return matrix, np.empty((0, matrix.shape[1]), dtype=float)
    return matrix, _PoseMetricScaler().fit_transform(features)


def _finite_sigma_z(numer: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``numer / sigma`` where sigma is above the acquisition floor; else 0."""
    return np.divide(
        numer,
        sigma,
        out=np.zeros_like(numer, dtype=float),
        where=sigma > ACQUISITION_SIGMA_FLOOR,
    )


def _require_finite_scalar(value: float, name: str) -> float:
    """Validate that a scalar hyperparameter is a finite non-boolean float."""
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def lcb_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    kappa: float = DEFAULT_UCB_KAPPA,
) -> np.ndarray:
    """Lower confidence bound for minimisation: mu - kappa * sigma.

    Lower scores are better (more promising candidates).

    Parameters
    ----------
    mu
        Predicted mean values.
    sigma
        Predicted standard deviations.
    kappa
        Exploration-exploitation trade-off parameter.
    """
    kappa_val = _require_finite_scalar(kappa, "kappa")
    mu_arr = np.asarray(mu, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    if mu_arr.shape != sigma_arr.shape:
        raise ValueError(
            f"mu shape {mu_arr.shape} must match sigma shape {sigma_arr.shape}"
        )
    return mu_arr - kappa_val * sigma_arr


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
    When linear EI underflows to ``0.0`` across all candidates in the extreme
    lower tail, falls back to shifted asymptotic log-EI via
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
    f_best_val = _require_finite_scalar(f_best, "f_best")
    xi_val = _require_finite_scalar(xi, "xi")
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    if mu.shape != sigma.shape:
        raise ValueError(f"mu shape {mu.shape} must match sigma shape {sigma.shape}")
    if mu.size == 0:
        return np.array([], dtype=float)
    imp = f_best_val - mu - xi_val
    finite = sigma > ACQUISITION_SIGMA_FLOOR
    if not np.any(finite):
        return -mu
    z = _finite_sigma_z(imp, sigma)
    # Use asymptotic Mills-ratio expansion where z < _EI_MILLS_TAIL_Z to avoid
    # cancellation between imp * cdf(z) and sigma * pdf(z) before underflow.
    linear_ei = np.empty_like(mu)
    deep_tail = finite & (z < _EI_MILLS_TAIL_Z)
    regular = finite & ~deep_tail
    if np.any(regular):
        zr = z[regular]
        linear_ei[regular] = np.maximum(
            imp[regular] * special.ndtr(zr) + sigma[regular] * stats.norm.pdf(zr),
            0.0,
        )
    if np.any(deep_tail):
        zd = z[deep_tail]
        zd2 = zd * zd
        # z*Phi(z) + phi(z) = phi(z)/z^2 * (1 - 3/z^2 + 15/z^4 - ...)
        mills_factor = (1.0 - 3.0 / zd2 + 15.0 / (zd2 * zd2)) / zd2
        linear_ei[deep_tail] = np.maximum(
            sigma[deep_tail] * stats.norm.pdf(zd) * mills_factor,
            0.0,
        )
    scores = np.where(finite, linear_ei, np.maximum(imp, 0.0))
    if np.all(scores == 0.0):
        zf = z[finite]
        neg_z = np.maximum(-zf, 1.0)
        log_ei_finite = (
            np.log(sigma[finite])
            + special.log_ndtr(zf)
            - np.log(neg_z)
            + np.log1p(-2.0 / (neg_z * neg_z + 3.0))
        )
        finite_logs = log_ei_finite[np.isfinite(log_ei_finite)]
        if finite_logs.size > 0:
            max_log = float(np.max(finite_logs))
            shifted = log_ei_finite - max_log
            min_shifted = float(np.min(shifted[np.isfinite(shifted)]))
            fallback = np.full_like(mu, min_shifted - 1.0)
            fallback[finite] = shifted
            return fallback
    return scores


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
    underflows to ``0.0`` everywhere while ``sigma > 0``, falls back to shifted
    log-space :func:`scipy.special.log_ndtr` scores so deep-tail candidates
    remain strictly ordered without ties.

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
    f_best_val = _require_finite_scalar(f_best, "f_best")
    xi_val = _require_finite_scalar(xi, "xi")
    mu = np.asarray(mu, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    if mu.shape != sigma.shape:
        raise ValueError(f"mu shape {mu.shape} must match sigma shape {sigma.shape}")
    if mu.size == 0:
        return np.array([], dtype=float)
    finite = sigma > ACQUISITION_SIGMA_FLOOR
    if not np.any(finite):
        return -mu
    z = _finite_sigma_z(f_best_val - xi_val - mu, sigma)
    pi = special.ndtr(z)
    degenerate = np.where(mu < f_best_val - xi_val, 1.0, 0.0)
    scores = np.where(finite, pi, degenerate)
    if np.all(scores == 0.0):
        log_pi_finite = special.log_ndtr(z[finite])
        finite_logs = log_pi_finite[np.isfinite(log_pi_finite)]
        if finite_logs.size > 0:
            max_log = float(np.max(finite_logs))
            shifted = log_pi_finite - max_log
            min_shifted = float(np.min(shifted[np.isfinite(shifted)]))
            fallback = np.full_like(mu, min_shifted - 1.0)
            fallback[finite] = shifted
            return fallback
    return scores


def _farthest_point_indices(
    features: pd.DataFrame | np.ndarray,
    n_pick: int,
    rng: np.random.RandomState,
    *,
    scaled_features: np.ndarray | None = None,
) -> list[int]:
    """Greedy farthest-point sampling in pose-metric feature space."""
    matrix, scaled = _as_scaled_matrix(features, scaled_features)
    n_pool = matrix.shape[0]
    if n_pick >= n_pool:
        return list(range(n_pool))
    first = int(rng.randint(n_pool))
    chosen = [first]
    min_dists = np.linalg.norm(scaled - scaled[first], axis=1)
    min_dists = np.where(np.isfinite(min_dists), min_dists, -1.0)
    for _ in range(n_pick - 1):
        min_dists[chosen] = -1.0
        if float(np.max(min_dists)) < 0.0:
            avail = [idx for idx in range(n_pool) if idx not in set(chosen)]
            if not avail:
                break
            nxt = int(avail[int(rng.randint(len(avail)))])
        else:
            nxt = int(np.argmax(min_dists))
        chosen.append(nxt)
        d_new = np.linalg.norm(scaled - scaled[nxt], axis=1)
        d_new = np.where(np.isfinite(d_new), d_new, -1.0)
        min_dists = np.minimum(min_dists, d_new)
    return chosen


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
    for i, value in enumerate(features["conformer_index"].astype(int)):
        groups.setdefault(int(value), []).append(i)
    keys = list(groups.keys())
    rng.shuffle(keys)

    chosen: list[int] = []
    for key in keys[:n_pick]:
        members = groups[key]
        pick = members[int(rng.randint(len(members)))]
        chosen.append(int(pick))

    if len(chosen) < n_pick and len(chosen) < len(features):
        _, scaled = _as_scaled_matrix(features, scaled_features)
        min_dists = cdist(scaled, scaled[chosen]).min(axis=1)
        min_dists = np.where(np.isfinite(min_dists), min_dists, -1.0)
        for _ in range(min(n_pick, len(features)) - len(chosen)):
            min_dists[chosen] = -1.0
            if float(np.max(min_dists)) < 0.0:
                avail = [idx for idx in range(len(features)) if idx not in set(chosen)]
                if not avail:
                    break
                nxt = int(avail[int(rng.randint(len(avail)))])
            else:
                nxt = int(np.argmax(min_dists))
            chosen.append(nxt)
            d_new = np.linalg.norm(scaled - scaled[nxt], axis=1)
            d_new = np.where(np.isfinite(d_new), d_new, -1.0)
            min_dists = np.minimum(min_dists, d_new)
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
        ``spread`` and ``stratified`` (and ignored for ``spread_xyz``, which
        re-scales the position subset).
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
        subset = (
            candidate_features[position_cols] if position_cols else candidate_features
        )
        return _farthest_point_indices(subset, n_pick, rng)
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
    if higher_is_better:
        safe = np.where(np.isnan(s), -np.inf, s)
        order = np.argsort(-safe, kind="mergesort")
    else:
        safe = np.where(np.isnan(s), np.inf, s)
        order = np.argsort(safe, kind="mergesort")
    selected: list[int] = []
    for idx in order:
        if evaluated_indices is not None and int(idx) in evaluated_indices:
            continue
        selected.append(int(idx))
        if len(selected) >= batch_size:
            break
    return selected


def select_candidates_batch_diverse(
    scores: np.ndarray,
    features: pd.DataFrame | np.ndarray,
    batch_size: int,
    evaluated_indices: set[int] | None = None,
    *,
    higher_is_better: bool = False,
    scaled_features: np.ndarray | None = None,
) -> list[int]:
    """Greedy batch selection with soft local penalization in feature space.

    Picks the best remaining score, then down-weights (or up-penalizes for
    minimisation) candidates near the chosen point so a single batch does not
    collapse onto a tight cluster of near-duplicates. ``NaN`` scores are
    ranked last behind all finite candidates.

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
    """
    s = np.asarray(scores, dtype=float).ravel()
    matrix, scaled = _as_scaled_matrix(features, scaled_features)
    n = len(s)
    if matrix.shape[0] != n:
        raise ValueError(
            f"features rows ({matrix.shape[0]}) must match scores length ({n})"
        )
    blocked: set[int] = set(evaluated_indices or ())
    available = [i for i in range(n) if i not in blocked]
    if not available or batch_size <= 0:
        return []
    if batch_size == 1 or len(available) == 1:
        return select_candidates(
            s,
            batch_size,
            evaluated_indices=blocked,
            higher_is_better=higher_is_better,
        )

    lengthscale = _median_nn_lengthscale(scaled[available], use_kdtree=True)
    finite = s[np.isfinite(s)]
    strength = float(np.std(finite)) if finite.size > 1 else 1.0
    strength = max(strength, 1e-3)

    chosen: list[int] = []
    avail_mask = np.zeros(n, dtype=bool)
    avail_mask[available] = True
    nan_sentinel = -np.inf if higher_is_better else np.inf
    working = np.where(np.isnan(s), nan_sentinel, s).copy()
    inv_ls_sq = 0.5 / (lengthscale * lengthscale)
    for _ in range(min(batch_size, len(available))):
        rem = np.flatnonzero(avail_mask)
        if rem.size == 0:
            break
        vals = np.where(np.isnan(working[rem]), nan_sentinel, working[rem])
        pick = int(rem[int(np.argmax(vals) if higher_is_better else np.argmin(vals))])
        chosen.append(pick)
        avail_mask[pick] = False
        rem = np.flatnonzero(avail_mask)
        if rem.size == 0:
            break
        diff = scaled[rem] - scaled[pick]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        near = np.where(np.isfinite(dist_sq), np.exp(-dist_sq * inv_ls_sq), 0.0)
        if higher_is_better:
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
    )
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
        if materialization_cache is not None:
            materialization_cache[int(descriptor.placement_index)] = (
                adsorbate.copy(),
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
        scaled_arr = np.asarray(scaled_features, dtype=float)
        if scaled_arr.ndim != 2 or scaled_arr.shape[0] != n_pool:
            raise ValueError(
                f"scaled_features rows ({scaled_arr.shape[0]}) must "
                f"match candidate_features rows ({n_pool})"
            )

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
    if acquisition == "lcb":
        scores = lcb_scores(mu, sigma, kappa=kappa)
        higher_is_better = False
    elif acquisition in ("ei", "pi"):
        if f_best is None:
            raise ValueError("f_best is required for EI and PI acquisition")
        scores = (
            ei_scores(mu, sigma, f_best=f_best, xi=xi)
            if acquisition == "ei"
            else pi_scores(mu, sigma, f_best=f_best, xi=xi)
        )
        higher_is_better = True
    else:
        raise ValueError(f"Unknown acquisition: {acquisition!r}")
    local_picks = select_candidates_batch_diverse(
        scores,
        uneval_features,
        batch_size,
        evaluated_indices=None,
        higher_is_better=higher_is_better,
        scaled_features=uneval_scaled,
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
    frac = float(exploration_fraction)
    if frac <= 0.0 or not chosen:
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
