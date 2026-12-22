"""Package root: lazy exports for campaign, placement, and path APIs.

Core types and helpers (config, models, exceptions, logging) are imported
eagerly on purpose.
"""

import importlib
from typing import TYPE_CHECKING

from ._logging import configure_logging
from ._numeric_defaults import MIN_CALCULATOR_CELL_C_ANG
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

if TYPE_CHECKING:
    from .campaign_schema import CampaignDocument as CampaignDocument
    from .campaign_schema import load_campaign_yaml as load_campaign_yaml
    from .campaigns import run_adsorption as run_adsorption
    from .campaigns import run_adsorption_bo as run_adsorption_bo
    from .campaigns import run_campaign as run_campaign
    from .campaigns import run_saturation as run_saturation
    from .campaigns import run_saturation_bo as run_saturation_bo
    from .placement import enumerate_placement_specs as enumerate_placement_specs
    from .placement import generate_placement_from_spec as generate_placement_from_spec
    from .result_paths import results_dir_for as results_dir_for
    from .surface_prep import Substrate as Substrate
    from .surface_prep import finalize_substrate as finalize_substrate
    from .surface_prep import prepare_substrate as prepare_substrate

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
    "Substrate",
    "prepare_substrate",
    "finalize_substrate",
    "enumerate_placement_specs",
    "generate_placement_from_spec",
]

_LAZY_MODULES = {
    "surface_prep": {
        "Substrate",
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
