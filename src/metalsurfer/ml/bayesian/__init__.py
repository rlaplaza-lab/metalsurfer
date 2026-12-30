"""Surrogate training, uncertainty-aware prediction, and acquisition scoring for BO."""

from .acquisition import (
    build_spec_features_geometry_aware,
    ei_scores,
    lcb_scores,
    pi_scores,
    score_and_select,
    select_candidates,
    select_candidates_batch_diverse,
    select_initial_bo_indices,
    splice_exploration_picks,
)
from .surrogate import (
    EnsembleRegressor,
    predict_with_uncertainty,
    train_surrogate,
)
from .transfer import (
    TransferSurrogateResult,
    build_cumulative_refit_surrogate,
    build_transfer_surrogate,
)
from .types import (
    DEFAULT_ENSEMBLE_MEMBERS,
    AcquisitionType,
    InitialSamplingType,
    SurrogateType,
    TransferCapableSurrogateType,
)

__all__ = [
    "AcquisitionType",
    "DEFAULT_ENSEMBLE_MEMBERS",
    "EnsembleRegressor",
    "InitialSamplingType",
    "SurrogateType",
    "TransferCapableSurrogateType",
    "TransferSurrogateResult",
    "build_cumulative_refit_surrogate",
    "build_spec_features_geometry_aware",
    "build_transfer_surrogate",
    "ei_scores",
    "lcb_scores",
    "pi_scores",
    "predict_with_uncertainty",
    "score_and_select",
    "select_candidates",
    "select_candidates_batch_diverse",
    "select_initial_bo_indices",
    "splice_exploration_picks",
    "train_surrogate",
]
