"""Package root: lazy exports for campaign, placement, and path APIs.

Core types and helpers (config, models, exceptions, logging) are imported
eagerly on purpose.
"""

import importlib

from ._logging import configure_logging
from ._version import __version__
from .config import (
    AdsorptionConfig,
    BOConfig,
    BOTransferConfig,
    bo_eval_schedule,
    fold_bo_config,
    resolved_bo_eval_budget,
)
from .exceptions import (
    DependencyMissingError,
    GeometryValidationError,
    OptimizationError,
)
from .models import (
    BindingCampaignResult,
    MoleculeCampaignSummary,
    MoleculeSummary,
    MultiMolSaturationRunResult,
    MultiMolSaturationStepResult,
    ReferenceEnergies,
    SaturationCampaignResult,
    SaturationRunResult,
    SaturationStepResult,
    ScreeningResult,
    ScreeningRunResult,
)

__all__ = [
    "__version__",
    "AdsorptionConfig",
    "BOConfig",
    "BOTransferConfig",
    "resolved_bo_eval_budget",
    "bo_eval_schedule",
    "fold_bo_config",
    "run_adsorption",
    "run_adsorption_bo",
    "run_saturation",
    "run_saturation_bo",
    "run_campaign",
    "load_campaign_yaml",
    "CampaignDocument",
    "BindingCampaignResult",
    "MoleculeCampaignSummary",
    "MoleculeSummary",
    "ReferenceEnergies",
    "SaturationCampaignResult",
    "SaturationRunResult",
    "SaturationStepResult",
    "MultiMolSaturationRunResult",
    "MultiMolSaturationStepResult",
    "ScreeningResult",
    "ScreeningRunResult",
    "MIN_CALCULATOR_CELL_C_ANG",
    "DependencyMissingError",
    "GeometryValidationError",
    "OptimizationError",
    "configure_logging",
    "results_dir_for",
    "prepare_substrate",
    "finalize_substrate",
    "enumerate_placement_specs",
    "generate_placement_from_spec",
]

_LAZY_MODULES = {
    "surface_prep": {
        "prepare_substrate",
        "finalize_substrate",
    },
    "placement": {
        "generate_placement_from_spec",
        "enumerate_placement_specs",
    },
    "campaigns": {
        "run_adsorption",
        "run_adsorption_bo",
        "run_saturation",
        "run_saturation_bo",
        "run_campaign",
    },
    "campaign_schema": {
        "load_campaign_yaml",
        "CampaignDocument",
    },
    "result_paths": {
        "results_dir_for",
    },
    "_numeric_defaults": {
        "MIN_CALCULATOR_CELL_C_ANG",
    },
}


_LAZY_EXPORT_TO_MODULE: dict[str, str] = {
    name: mod for mod, names in _LAZY_MODULES.items() for name in names
}


def __getattr__(name: str):
    # Intentional lazy import: heavy/optional submodules loaded on first access.
    mod = _LAZY_EXPORT_TO_MODULE.get(name)
    if mod is not None:
        return getattr(importlib.import_module(f".{mod}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
