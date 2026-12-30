"""Surrogate training, uncertainty-aware prediction, and acquisition scoring for BO."""

from .acquisition import (
    build_spec_features_geometry_aware,
    lcb_scores,
    score_and_select,
    select_candidates_batch_diverse,
    select_initial_bo_indices,
    splice_exploration_picks,
)
from .surrogate import (
    DEFAULT_ENSEMBLE_MEMBERS,
    EnsembleRegressor,
    predict_with_uncertainty,
    train_surrogate,
)
from .transfer import (
    TransferSurrogateResult,
    build_cumulative_refit_surrogate,
    build_transfer_surrogate,
)

__all__ = [
    "DEFAULT_ENSEMBLE_MEMBERS",
    "EnsembleRegressor",
    "TransferSurrogateResult",
    "build_cumulative_refit_surrogate",
    "build_spec_features_geometry_aware",
    "build_transfer_surrogate",
    "lcb_scores",
    "predict_with_uncertainty",
    "score_and_select",
    "select_candidates_batch_diverse",
    "select_initial_bo_indices",
    "splice_exploration_picks",
    "train_surrogate",
]
