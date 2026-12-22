"""Configuration for adsorption screening workflows."""

import difflib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from math import isfinite
from numbers import Real
from typing import Any, Literal, cast, get_args

from ._numeric_defaults import (
    ACQUISITION_XI_DEFAULT,
    AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT,
    BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM,
    BO_TRANSFER_MAE_TOLERANCE_DEFAULT,
    BO_TRANSFER_MIN_SIMILARITY_DEFAULT,
    BO_TRANSFER_PROXIMITY_FLOOR_DEFAULT,
    BO_TRANSFER_RECENCY_LENGTHSCALE_DEFAULT,
    BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    BO_TRANSFER_WEIGHT_CAP_DEFAULT,
    CONTACT_COVALENT_SCALE_DEFAULT,
    CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM,
    DEFAULT_BO_ACQUISITION,
    DEFAULT_BO_MIN_STEP_OBSERVATIONS,
    DEFAULT_BO_N_ESTIMATORS,
    DEFAULT_BO_PROXIMITY_LENGTHSCALE,
    DEFAULT_BO_SIMILARITY_LENGTHSCALE,
    DEFAULT_BO_TOTAL_BATCHES,
    DEFAULT_BOLTZMANN_TEMPERATURE_K,
    DEFAULT_CONNECTIVITY_MULTIPLIER,
    DEFAULT_DEVICE,
    DEFAULT_DISPERSION,
    DEFAULT_FMAX,
    DEFAULT_MAX_ADSORPTION_ENERGY_EV,
    DEFAULT_MIN_INTERATOMIC_DISTANCE_ANG,
    DEFAULT_MODEL_NAME,
    DEFAULT_N_JOBS,
    DEFAULT_NUM_CONFORMERS,
    DEFAULT_PLACEMENT_RETRY_OVERSAMPLE_MAX,
    DEFAULT_REFERENCE_OPTIMIZATION_STEPS,
    DEFAULT_RELAXATION_STEPS,
    DEFAULT_SEED,
    DEFAULT_SITE_CONTACT_TOLERANCE,
    DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    DEFAULT_SITE_PROBE_RADIUS,
    DEFAULT_SLAB_RELAXATION_STEPS,
    DEFAULT_STEPS_BETWEEN_SWAPS,
    DEFAULT_SYMMETRY_TOLERANCE,
    DEFAULT_TASK_NAME,
    DEFAULT_TOP_LAYER_TOLERANCE,
    DEFAULT_TRANSFER_EXPLORATION_FRACTION,
    DEFAULT_UCB_KAPPA,
    DEFAULT_VACUUM_BOX_SIZE_ANG,
    DEFAULT_VDW_OVERLAP_SCALE,
    ENERGY_DEDUP_THRESHOLD_DEFAULT_EV,
    MIN_ADSORBATE_SEPARATION_DEFAULT_ANGSTROM,
    MIN_CONTACT_RATIO_DEFAULT,
    MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
    MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM,
    OCCUPANCY_FOOTPRINT_SCALE_DEFAULT,
    RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM,
    STANDARD_PRESSURE_BAR,
    STANDARD_TEMPERATURE_K,
)
from .models import PlacementSpec
from .reporting import BO_FAILURE_PENALTY_STAGES, FailureStage
from .site_plugin_ids import (
    PLUGIN_ALLOWED_MATERIALS as _SITE_GENERATOR_ALLOWED_MATERIALS,
)
from .site_plugin_ids import SiteGeneratorSetting

BOTransferMode = Literal["weighted", "cumulative_refit"]
BOInitialSampling = Literal["random", "spread", "spread_xyz", "stratified"]
BOAcquisition = Literal["lcb", "ei", "pi"]
BOSurrogate = Literal[
    "random_forest",
    "extra_trees",
    "gradient_boost",
    "ridge",
    "gaussian_process",
    "ensemble",
]
BOTransferCapableSurrogate = Literal[
    "random_forest",
    "extra_trees",
    "gradient_boost",
    "ridge",
    "ensemble",
]
DispersionSetting = Literal["none", "d3"]
ConformerWeighting = Literal["uniform", "boltzmann"]
SidePolicy = Literal["all", "positive", "negative", "external"]
TSOptimizer = Literal["fire", "lbfgs", "bfgs"]
SLAB_RELAXATION_MODE = Literal["none", "ionic_only", "cell_only", "full"]
SLAB_RELAXATION_OPTIMIZER = Literal["lbfgs", "bfgs", "fire"]


def _choice_options(alias: Any) -> tuple[str, ...]:
    """Return the string members of a ``Literal`` alias, in declaration order."""
    return tuple(get_args(alias))


DISPERSION_OPTIONS: tuple[str, ...] = _choice_options(DispersionSetting)
CONFORMER_WEIGHTING_OPTIONS: tuple[str, ...] = _choice_options(ConformerWeighting)
SITE_GENERATOR_OPTIONS: tuple[str, ...] = _choice_options(SiteGeneratorSetting)
SIDE_POLICY_OPTIONS: tuple[str, ...] = _choice_options(SidePolicy)
BO_TRANSFER_MODE_OPTIONS: tuple[str, ...] = _choice_options(BOTransferMode)
BO_ACQUISITION_OPTIONS: tuple[str, ...] = _choice_options(BOAcquisition)
BO_INITIAL_SAMPLING_OPTIONS: tuple[str, ...] = _choice_options(BOInitialSampling)
BO_SURROGATE_OPTIONS: tuple[str, ...] = _choice_options(BOSurrogate)
BO_TRANSFER_CAPABLE_SURROGATES: tuple[str, ...] = tuple(
    s for s in BO_SURROGATE_OPTIONS if s != "gaussian_process"
)
if get_args(BOTransferCapableSurrogate) != BO_TRANSFER_CAPABLE_SURROGATES:
    raise RuntimeError(
        "BOTransferCapableSurrogate Literal must match "
        "BO_TRANSFER_CAPABLE_SURROGATES derived from BOSurrogate"
    )
TS_OPTIMIZER_OPTIONS: tuple[str, ...] = _choice_options(TSOptimizer)


def require_transfer_capable_surrogate(
    name: str, *, context: str | None = None
) -> BOTransferCapableSurrogate:
    """Return *name* if it is transfer-capable; otherwise raise ``ValueError``."""
    if name not in BO_TRANSFER_CAPABLE_SURROGATES:
        prefix = f"{context} requires a transfer-capable surrogate; " if context else ""
        raise ValueError(
            f"{prefix}surrogate {name!r} is not transfer-capable "
            f"({', '.join(BO_TRANSFER_CAPABLE_SURROGATES)})"
        )
    return cast(BOTransferCapableSurrogate, name)


SLAB_RELAXATION_MODE_OPTIONS: tuple[str, ...] = _choice_options(SLAB_RELAXATION_MODE)
SLAB_RELAXATION_OPTIMIZER_OPTIONS: tuple[str, ...] = _choice_options(
    SLAB_RELAXATION_OPTIMIZER
)

_BO_FAILURE_PENALTY_DEFAULTS: dict[FailureStage, float] = {
    "generation": 18.0,
    "optimization": 20.0,
    "validation": 14.0,
    "energy_cap": 12.0,
    "filter": 11.0,
}

_DEFAULT_BO_FAILURE_PENALTY_OVERRIDES: dict[str, float] = {
    stage: _BO_FAILURE_PENALTY_DEFAULTS[stage] for stage in BO_FAILURE_PENALTY_STAGES
}


@dataclass
class BOTransferConfig:
    """Cross-step Bayesian transfer hyperparameters for saturation BO."""

    enabled: bool = True
    mode: BOTransferMode = "weighted"
    min_step_observations: int = DEFAULT_BO_MIN_STEP_OBSERVATIONS
    weight_cap: float = BO_TRANSFER_WEIGHT_CAP_DEFAULT
    similarity_lengthscale: float = DEFAULT_BO_SIMILARITY_LENGTHSCALE
    min_similarity: float = BO_TRANSFER_MIN_SIMILARITY_DEFAULT
    trust_patience: int = BO_TRANSFER_TRUST_PATIENCE_DEFAULT
    mae_tolerance: float = BO_TRANSFER_MAE_TOLERANCE_DEFAULT
    exploration_fraction: float = DEFAULT_TRANSFER_EXPLORATION_FRACTION
    proximity_lengthscale: float = DEFAULT_BO_PROXIMITY_LENGTHSCALE
    proximity_floor: float = BO_TRANSFER_PROXIMITY_FLOOR_DEFAULT
    prior_step_window: int | None = 2
    recency_lengthscale: float = BO_TRANSFER_RECENCY_LENGTHSCALE_DEFAULT

    def __post_init__(self) -> None:
        """Validate transfer hyperparameters on standalone construction."""
        _validate_bo_transfer(self)


@dataclass
class BOConfig:
    """Bayesian placement-selection hyperparameters."""

    initial_random: int | None = None
    initial_sampling: BOInitialSampling = "spread_xyz"
    batch_size: int | None = None
    total_batches: int = DEFAULT_BO_TOTAL_BATCHES
    ucb_kappa: float = DEFAULT_UCB_KAPPA
    acquisition: BOAcquisition = DEFAULT_BO_ACQUISITION
    acquisition_xi: float = ACQUISITION_XI_DEFAULT
    surrogate: BOSurrogate = "gradient_boost"
    n_estimators: int = DEFAULT_BO_N_ESTIMATORS
    candidate_pool_size: int | None = None
    include_failure_negatives: bool = True
    failure_penalty_default: float = 10.0
    failure_penalty_overrides: dict[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_BO_FAILURE_PENALTY_OVERRIDES)
    )
    transfer: BOTransferConfig = field(default_factory=BOTransferConfig)

    def __post_init__(self) -> None:
        """Validate BO hyperparameters on standalone construction."""
        _validate_bo_fields(self)


_BO_TRANSFER_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(BOTransferConfig)
)
_BO_TOP_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(BOConfig) if f.name != "transfer"
)

# Keys renamed in a past release: new name and the version that introduced it.
_BO_RENAMED_KEYS: dict[str, tuple[str, str]] = {
    "total_budget": ("total_batches", "0.10.0"),
}

# Keys removed in a past release: version that removed them and migration note.
_REMOVED_CONFIG_KEYS: dict[str, tuple[str, str]] = {
    "optimize_isolated_sequentially": (
        "0.12.0",
        "TorchSim 0.7 autobatching handles isolated conformers automatically",
    ),
    "saturation_autobatcher_reuse": (
        "0.12.0",
        "TorchSim 0.7 memory scalers are reused automatically",
    ),
    "saturation_autobatcher_reuse_growth_atoms": (
        "0.12.0",
        "TorchSim 0.7 memory scalers no longer depend on per-step atom growth",
    ),
    "saturation_autobatcher_reuse_growth_fraction": (
        "0.12.0",
        "TorchSim 0.7 memory scalers no longer depend on per-step atom growth",
    ),
    "placement_z_range": (
        "0.12.0",
        "initial placement heights are solved from pairwise contact clearances",
    ),
    "placement_z_scale_by_covalent_radius": (
        "0.12.0",
        "initial placement heights are solved from pairwise contact clearances",
    ),
    "stage1_steps": (
        "0.12.0",
        "use relaxation_steps for single-pass TorchSim relaxation",
    ),
    "stage2_steps": (
        "0.12.0",
        "use relaxation_steps for single-pass TorchSim relaxation",
    ),
    "voronoi_probe_radius": (
        "0.12.0",
        "use site_probe_radius (radius-subtracted rolling-probe clearance in Å)",
    ),
    "voronoi_max_site_distance": (
        "0.12.0",
        "wall contacts are tangent at r_i + site_probe_radius; porous voids are floored by site_void_min_clearance",
    ),
    "voronoi_site_enrichment": (
        "0.12.0",
        "long porous Voronoi channel ridges are subdivided automatically above 2 * site_void_min_clearance",
    ),
    "voronoi_auto_widen": (
        "0.12.0",
        "exact radius-subtracted rolling-probe contacts no longer require centre-to-centre window retries",
    ),
    "site_classification_method": (
        "0.12.0",
        "site_type is always determined directly from geometric support atoms (0=pore, 1=atop, 2=bridge, >=3=hollow)",
    ),
    "planar_z_variance_threshold": (
        "0.12.0",
        "planar-vs-rough slab branching was retired in favor of unified rolling-probe wall contacts",
    ),
    "adaptive_grid_spacing": (
        "0.12.0",
        "the adaptive_grid plugin was retired; use site_generator='auto' or 'rolling_probe' with site_probe_radius",
    ),
    "adaptive_grid_refine_levels": (
        "0.12.0",
        "the adaptive_grid plugin was retired; use site_generator='auto' or 'rolling_probe'",
    ),
    "adaptive_grid_nms_framework_scale": (
        "0.12.0",
        "the adaptive_grid plugin was retired; use site_equivalence_tolerance for site deduplication",
    ),
}


def _format_unknown_key(
    key: str,
    allowed: Iterable[str] = (),
    *,
    renamed_to: str | None = None,
    renamed_in: str | None = None,
) -> str:
    """Format one unknown key with a rename / close-match hint."""
    if renamed_to is not None:
        if renamed_in is None:
            raise ValueError("renamed_in is required when renamed_to is set")
        return f"{key!r} (renamed to {renamed_to!r} in {renamed_in})"
    if allowed:
        suggestion = difflib.get_close_matches(key, sorted(allowed), n=1, cutoff=0.6)
        if suggestion:
            return f"{key!r} (did you mean {suggestion[0]!r}?)"
    return repr(key)


def _coerce_config_dataclass[T](
    cls: type[T],
    data: Mapping[str, Any] | None,
    known: frozenset[str],
    *,
    context: str,
    format_unknown: Callable[[str], str] = str,
    **extra: Any,
) -> T:
    """Build *cls* from *data*, rejecting unknown keys with *context*."""
    if data is None:
        return cls(**extra)
    if isinstance(data, cls):
        return data
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    _reject_unknown_keys(data, known, context=context, format_unknown=format_unknown)
    return cls(**dict(data), **extra)


def _bo_transfer_from_mapping(data: Mapping[str, Any] | None) -> BOTransferConfig:
    return _coerce_config_dataclass(
        BOTransferConfig,
        data,
        _BO_TRANSFER_FIELDS,
        context="bo.transfer",
        format_unknown=lambda key: _format_unknown_key(key, _BO_TRANSFER_FIELDS),
    )


def _bo_config_from_mapping(data: Mapping[str, Any] | None) -> BOConfig:
    if isinstance(data, BOConfig):
        return data
    if data is not None and not isinstance(data, Mapping):
        raise ValueError(f"bo must be a mapping, got {type(data).__name__}")
    payload = {} if data is None else dict(data)
    transfer = _bo_transfer_from_mapping(payload.pop("transfer", None))
    return _coerce_config_dataclass(
        BOConfig,
        payload,
        _BO_TOP_FIELDS,
        context="bo",
        format_unknown=lambda key: (
            _format_unknown_key(key, renamed_to=rename[0], renamed_in=rename[1])
            if (rename := _BO_RENAMED_KEYS.get(key)) is not None
            else _format_unknown_key(key, _BO_TOP_FIELDS)
        ),
        transfer=transfer,
    )


def fold_bo_config(config_data: dict[str, Any]) -> BOConfig:
    """Extract nested ``bo:`` from a campaign config mapping into a :class:`BOConfig`.

    Mutates *config_data* by removing the ``bo`` key.

    Parameters
    ----------
    config_data
        Campaign config mapping that may contain a nested ``bo`` key.

    Returns
    -------
    BOConfig
        The constructed Bayesian-optimization configuration. The ``bo`` key is
        popped (removed) from *config_data*.
    """
    return _bo_config_from_mapping(config_data.pop("bo", None))


def _require_real(name: str, value: Any) -> None:
    """Raise ``ValueError`` (not ``TypeError``) for non-numeric or bool values."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number, got {value!r}")


def _check_positive(name: str, value: float) -> None:
    _require_real(name, value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")


def _check_non_negative(name: str, value: float) -> None:
    _require_real(name, value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")


def _check_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")


def _check_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _check_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_relaxation_settings(
    mode: Any = None,
    optimizer: Any = None,
    fmax: Any = None,
    steps: Any = None,
    *,
    prefix: str = "",
) -> None:
    """Validate any provided (non-None) slab/adatom relaxation settings."""
    if mode is not None:
        _check_choice(f"{prefix}mode", mode, allowed=SLAB_RELAXATION_MODE_OPTIONS)
    if optimizer is not None:
        _check_choice(
            f"{prefix}optimizer", optimizer, allowed=SLAB_RELAXATION_OPTIMIZER_OPTIONS
        )
    if fmax is not None:
        _check_positive(f"{prefix}fmax", fmax)
    if steps is not None:
        _check_positive_int(f"{prefix}steps", steps)


def _check_in_range(
    name: str,
    value: float,
    low: float,
    high: float,
    *,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> None:
    """Require *value* in ``[low, high]`` (inclusivity controlled by flags)."""
    _require_real(name, value)
    low_ok = value >= low if low_inclusive else value > low
    high_ok = value <= high if high_inclusive else value < high
    if not isfinite(value) or not low_ok or not high_ok:
        left = "[" if low_inclusive else "("
        right = "]" if high_inclusive else ")"
        raise ValueError(f"{name} must be in {left}{low}, {high}{right}, got {value!r}")


def _reject_unknown_keys(
    data: Mapping[str, Any],
    allowed: frozenset[str] | set[str] | Iterable[str],
    *,
    context: str,
    format_unknown: Callable[[str], str] = str,
    suffix: str = "",
) -> None:
    """Raise ``ValueError`` when *data* contains keys outside *allowed*."""
    unknown = sorted(set(data) - set(allowed))
    if not unknown:
        return
    quoted = ", ".join(format_unknown(key) for key in unknown)
    message = f"{context} contains unknown keys: {quoted}"
    if suffix:
        message = f"{message}. {suffix}"
    raise ValueError(message)


def _coerce_float_sequence(
    raw: Any,
    *,
    name: str,
    allow_scalar: bool,
    require_positive: bool,
) -> float | tuple[float, ...] | None:
    """Coerce *raw* to a finite float or a non-empty tuple of finite floats."""
    if raw is None:
        return None
    if allow_scalar:
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be a finite number or sequence, got {raw!r}")
        if isinstance(raw, Real):
            value = float(raw)
            if not isfinite(value) or (require_positive and value <= 0):
                kind = "positive" if require_positive else "finite"
                raise ValueError(f"{name} must be {kind}, got {raw!r}")
            return value
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        kind = (
            "a sequence of positive floats or None"
            if require_positive and not allow_scalar
            else "a finite number, a sequence of finite numbers, or None"
        )
        raise ValueError(f"{name} must be {kind}, got {type(raw).__name__}")
    if len(raw) == 0:
        raise ValueError(f"{name} must be non-empty when provided")
    values: list[float] = []
    for i, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, Real):
            kind = "a positive number" if require_positive else "a finite number"
            raise ValueError(f"{name}[{i}] must be {kind}, got {item!r}")
        value = float(item)
        if not isfinite(value) or (require_positive and value <= 0):
            kind = "positive" if require_positive else "finite"
            raise ValueError(f"{name}[{i}] must be {kind}, got {item!r}")
        values.append(value)
    return tuple(values)


def _check_device(value: str) -> None:
    if not isinstance(value, str):
        raise ValueError(
            f"device must be 'cpu', 'cuda', or 'cuda:<int>', got {value!r}"
        )
    if value == "cpu" or value == "cuda":
        return
    if value.startswith("cuda:") and value[5:].isascii() and value[5:].isdigit():
        return
    raise ValueError(f"device must be 'cpu', 'cuda', or 'cuda:<int>', got {value!r}")


def _check_range_tuple(
    name: str, value: tuple[float, float], *, allow_equal: bool = False
) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a 2-tuple (low, high), got {value!r}")
    if len(value) != 2:
        raise ValueError(
            f"{name} must be a 2-tuple (low, high), got length {len(value)}"
        )
    _require_real(f"{name}[0]", value[0])
    _require_real(f"{name}[1]", value[1])
    low, high = float(value[0]), float(value[1])
    if not isfinite(low) or not isfinite(high):
        raise ValueError(f"{name} bounds must be finite numbers, got {value!r}")
    if allow_equal:
        if low > high:
            raise ValueError(
                f"{name} lower bound ({low}) must be less than or equal to "
                f"upper bound ({high})"
            )
    elif low >= high:
        raise ValueError(
            f"{name} lower bound ({low}) must be less than upper bound ({high})"
        )
    return (low, high)


def _check_choice(name: str, value: str, *, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        quoted = ", ".join(repr(item) for item in allowed[:-1])
        message = f"{quoted}, or {allowed[-1]!r}" if quoted else repr(allowed[-1])
        raise ValueError(f"{name} must be {message}, got {value!r}")


# Exact registry names. Local checkpoint paths stay unrestricted.
_SINGLE_TASK_MODELS: dict[str, str] = {
    "uma-s-1p2p1-ft-d4rev": "omol",
    "uma-s-1p2p1-ft-r2scan": "omat",
}
_UMA_1P1_MODELS: frozenset[str] = frozenset({"uma-s-1p1", "uma-m-1p1"})
_TASKS_FROM_UMA_1P2: frozenset[str] = frozenset({"oc22", "oc25"})
_BASE_UMA_OMAT_MODELS: frozenset[str] = frozenset(
    {"uma-s-1p1", "uma-m-1p1", "uma-s-1p2", "uma-s-1p2p1"}
)
_TASKS_WITH_DISPERSION_LABELS: frozenset[str] = frozenset(
    {"omol", "oc25", "odac", "omc"}
)


@dataclass(frozen=True)
class D3BJParameters:
    """Becke–Johnson DFT-D3 damping coefficients for one functional."""

    a1: float
    a2: float
    s6: float
    s8: float


# Grimme, Ehrlich, Goerigk, J. Comput. Chem. 32, 1456 (2011).
D3_BJ_PBE = D3BJParameters(a1=0.4289, a2=4.4407, s6=1.0, s8=0.7875)
# Ehlert et al., J. Chem. Phys. 154, 061101 (2021).
D3_BJ_R2SCAN = D3BJParameters(a1=0.49484001, a2=5.73083694, s6=1.0, s8=0.78981345)


def d3_preset_for(model_name: str, task_name: str) -> D3BJParameters | None:
    """Return the D3(BJ) preset for this checkpoint and task, if one is defined.

    Base UMA ``omat`` uses PBE parameters. ``uma-s-1p2p1-ft-r2scan`` uses the
    r²SCAN parameters. Every other pair has no preset.
    """
    if task_name != "omat":
        return None
    if model_name == "uma-s-1p2p1-ft-r2scan":
        return D3_BJ_R2SCAN
    if model_name in _BASE_UMA_OMAT_MODELS:
        return D3_BJ_PBE
    return None


def _validate_uma_task(model_name: str, task_name: str) -> None:
    """Reject checkpoint/task pairs that UMA cannot route."""
    required = _SINGLE_TASK_MODELS.get(model_name)
    if required is not None and task_name != required:
        raise ValueError(
            f"{model_name!r} only supports task_name={required!r}, got {task_name!r}"
        )
    if model_name in _UMA_1P1_MODELS and task_name in _TASKS_FROM_UMA_1P2:
        raise ValueError(
            f"task_name {task_name!r} is only available on UMA 1.2+ checkpoints "
            f"({model_name!r} does not include that head)"
        )


def _dispersion_rejection_message(model_name: str, task_name: str) -> str:
    if (
        model_name == "uma-s-1p2p1-ft-d4rev"
        or task_name in _TASKS_WITH_DISPERSION_LABELS
    ):
        return (
            "dispersion='d3' would double-count dispersion already present in "
            f"{model_name!r} / {task_name!r} labels"
        )
    if task_name == "oc20":
        return (
            "dispersion='d3' has no RPBE preset; D3(BJ) parameters are published "
            "only for PBE (base UMA omat) and r2SCAN (uma-s-1p2p1-ft-r2scan)"
        )
    if task_name == "oc22":
        return (
            "dispersion='d3' is not defined for the oc22 PBE+U head; D3(BJ) "
            "parameters are published only for PBE (base UMA omat) and r2SCAN "
            "(uma-s-1p2p1-ft-r2scan)"
        )
    return (
        "dispersion='d3' is only supported for base UMA omat (PBE) and "
        f"uma-s-1p2p1-ft-r2scan (r2SCAN); got model_name={model_name!r}, "
        f"task_name={task_name!r}"
    )


def require_d3_preset(model_name: str, task_name: str) -> D3BJParameters:
    """Return the D3(BJ) preset, or raise when this pair has none."""
    preset = d3_preset_for(model_name, task_name)
    if preset is None:
        raise ValueError(_dispersion_rejection_message(model_name, task_name))
    return preset


def validate_uma_setup(
    model_name: str, task_name: str, dispersion: str = "none"
) -> None:
    """Reject illegal UMA checkpoint, task, and dispersion combinations.

    Unknown model names (local checkpoint paths) are not task-restricted.
    ``dispersion='d3'`` still requires a known preset.
    """
    _check_choice("dispersion", dispersion, allowed=DISPERSION_OPTIONS)
    _validate_uma_task(model_name, task_name)
    if dispersion == "d3":
        require_d3_preset(model_name, task_name)


def _validate_saturation_reservoir(root: "AdsorptionConfig") -> None:
    """Validate reservoir T/p (bool rejected; positivity via ``_check_positive``)."""
    _check_positive("saturation_temperature", root.saturation_temperature)
    _check_positive("saturation_pressure", root.saturation_pressure)
    activities = _coerce_float_sequence(
        root.saturation_activities,
        name="saturation_activities",
        allow_scalar=False,
        require_positive=True,
    )
    if activities is not None:
        root.saturation_activities = cast(tuple[float, ...], activities)
    omega_shift = _coerce_float_sequence(
        root.saturation_omega_shift,
        name="saturation_omega_shift",
        allow_scalar=True,
        require_positive=False,
    )
    if omega_shift is not None:
        root.saturation_omega_shift = omega_shift


def _validate_strict_contact_window(root: "AdsorptionConfig") -> None:
    """Require a non-empty band when a stricter contact check is on.

    Either ``strict_initial_placement`` or ``require_multiple_contact`` turns
    the contact-quality gate on. Contact counting uses a covalent-radius scale,
    so the remaining absolute band is ``min_initial_distance <=
    max_closest_approach``.
    """
    if not (root.strict_initial_placement or root.require_multiple_contact):
        return
    if float(root.min_initial_distance) <= float(root.max_closest_approach):
        return
    raise ValueError(
        "When strict_initial_placement or require_multiple_contact is enabled, "
        "require min_initial_distance <= max_closest_approach "
        "(empty admissible contact window otherwise); "
        f"got min_initial_distance={root.min_initial_distance}, "
        f"max_closest_approach={root.max_closest_approach}"
    )


def _validate_placement(root: "AdsorptionConfig") -> None:
    _check_positive("max_closest_approach", root.max_closest_approach)
    _check_positive_int("min_contact_atoms", root.min_contact_atoms)
    _check_in_range("contact_covalent_scale", root.contact_covalent_scale, 0.5, 2.0)

    if root.num_placements is not None:
        _check_positive_int("num_placements", root.num_placements)

    _require_real("placement_retry_oversample_max", root.placement_retry_oversample_max)
    if (
        not isfinite(root.placement_retry_oversample_max)
        or root.placement_retry_oversample_max < 1.0
    ):
        raise ValueError(
            "placement_retry_oversample_max must be finite and >= 1.0, "
            f"got {root.placement_retry_oversample_max!r}"
        )
    if root.placement_filter is not None and not callable(root.placement_filter):
        raise ValueError(
            "placement_filter must be callable or None, "
            f"got {type(root.placement_filter).__name__}"
        )
    for _parallel_field in ("n_jobs", "placement_materialize_workers"):
        _value = getattr(root, _parallel_field)
        if _value is None and _parallel_field == "placement_materialize_workers":
            continue
        if isinstance(_value, bool) or not isinstance(_value, int):
            raise ValueError(
                f"{_parallel_field} must be a nonzero integer (joblib-style "
                f"n_jobs), got {_value!r}"
            )
        if _value == 0:
            raise ValueError(
                f"{_parallel_field} must be != 0 "
                "(positive count, or joblib-style negative: -1=all CPUs, -2=all but one)"
            )
    _check_non_negative_int("seed", root.seed)

    for pos_name, pos_value in (
        ("min_initial_distance", root.min_initial_distance),
        ("top_layer_tolerance", root.top_layer_tolerance),
        ("symmetry_tolerance", root.symmetry_tolerance),
        ("site_equivalence_tolerance", root.site_equivalence_tolerance),
        ("site_probe_radius", root.site_probe_radius),
        ("vdw_overlap_scale", root.vdw_overlap_scale),
        ("min_adsorbate_separation", root.min_adsorbate_separation),
    ):
        _check_positive(pos_name, pos_value)
    if root.site_void_min_clearance is not None:
        _check_positive("site_void_min_clearance", root.site_void_min_clearance)
    _check_non_negative("site_contact_tolerance", root.site_contact_tolerance)

    if root.placement_x_range is not None:
        root.placement_x_range = _check_range_tuple(
            "placement_x_range", root.placement_x_range, allow_equal=True
        )
    if root.placement_y_range is not None:
        root.placement_y_range = _check_range_tuple(
            "placement_y_range", root.placement_y_range, allow_equal=True
        )

    _check_in_range("min_contact_ratio", root.min_contact_ratio, 0.5, 1.2)
    if root.max_initial_distance is not None:
        _check_positive("max_initial_distance", root.max_initial_distance)
    if (
        root.max_initial_distance is not None
        and root.min_initial_distance > root.max_initial_distance
    ):
        raise ValueError(
            "min_initial_distance must be <= max_initial_distance, "
            f"got min={root.min_initial_distance}, max={root.max_initial_distance}"
        )
    _validate_strict_contact_window(root)
    if root.flat_aromatic_parallel_fraction is not None:
        _check_in_range(
            "flat_aromatic_parallel_fraction",
            root.flat_aromatic_parallel_fraction,
            0.0,
            1.0,
        )
    for bool_name, bool_val in (
        ("site_include_voids", root.site_include_voids),
        ("occupancy_use_footprint", root.occupancy_use_footprint),
        ("placement_clash_descent", root.placement_clash_descent),
        ("placement_distance_recovery", root.placement_distance_recovery),
        ("adaptive_parallel_fraction", root.adaptive_parallel_fraction),
        ("strict_initial_placement", root.strict_initial_placement),
        ("reject_vdw_overlaps", root.reject_vdw_overlaps),
        ("require_multiple_contact", root.require_multiple_contact),
        ("placement_retry_enabled", root.placement_retry_enabled),
        ("placement_fill_clamp_to_capacity", root.placement_fill_clamp_to_capacity),
    ):
        _check_bool(bool_name, bool_val)
    _check_in_range(
        "occupancy_footprint_scale",
        root.occupancy_footprint_scale,
        0.0,
        2.0,
        low_inclusive=False,
    )
    _check_choice(
        "site_generator",
        root.site_generator,
        allowed=SITE_GENERATOR_OPTIONS,
    )
    _check_choice(
        "side_policy",
        root.side_policy,
        allowed=SIDE_POLICY_OPTIONS,
    )


def validate_site_generator_for_material(
    site_generator: str, material_type: str
) -> None:
    """Reject ``site_generator`` values incompatible with *material_type*.

    ``auto`` is always accepted.
    """
    if site_generator == "auto":
        return
    allowed = _SITE_GENERATOR_ALLOWED_MATERIALS[site_generator]
    if material_type not in allowed:
        raise ValueError(
            f"site_generator={site_generator!r} is incompatible with "
            f"material_type={material_type!r}; allowed materials: "
            f"{sorted(allowed)}"
        )


def _validate_relaxation(root: "AdsorptionConfig") -> None:
    for int_name, int_value in (
        ("relaxation_steps", root.relaxation_steps),
        ("reference_optimization_steps", root.reference_optimization_steps),
        ("steps_between_swaps", root.steps_between_swaps),
    ):
        _check_positive_int(int_name, int_value)

    _check_positive("fmax", root.fmax)
    _check_choice("ts_optimizer", root.ts_optimizer, allowed=TS_OPTIMIZER_OPTIONS)
    _check_choice(
        "slab_relaxation_mode",
        root.slab_relaxation_mode,
        allowed=SLAB_RELAXATION_MODE_OPTIONS,
    )
    _check_choice(
        "slab_relaxation_optimizer",
        root.slab_relaxation_optimizer,
        allowed=SLAB_RELAXATION_OPTIMIZER_OPTIONS,
    )
    _check_positive_int("slab_relaxation_steps", root.slab_relaxation_steps)
    if root.slab_relaxation_fmax is not None:
        _check_positive("slab_relaxation_fmax", root.slab_relaxation_fmax)
    _check_in_range(
        "autobatcher_max_memory_padding",
        root.autobatcher_max_memory_padding,
        0.1,
        1.0,
    )
    if root.autobatcher_max_memory_scaler is not None:
        _check_positive(
            "autobatcher_max_memory_scaler", root.autobatcher_max_memory_scaler
        )
    if root.autobatcher_max_atoms_to_try is not None:
        _check_positive_int(
            "autobatcher_max_atoms_to_try", root.autobatcher_max_atoms_to_try
        )


def _validate_bo_transfer(transfer: BOTransferConfig) -> None:
    _check_bool("bo.transfer.enabled", transfer.enabled)
    _check_choice("bo.transfer.mode", transfer.mode, allowed=BO_TRANSFER_MODE_OPTIONS)
    for name, int_val in (
        ("bo.transfer.min_step_observations", transfer.min_step_observations),
        ("bo.transfer.trust_patience", transfer.trust_patience),
    ):
        _check_positive_int(name, int_val)
    if transfer.prior_step_window is not None:
        _check_positive_int("bo.transfer.prior_step_window", transfer.prior_step_window)
    for name, float_val in (
        ("bo.transfer.recency_lengthscale", transfer.recency_lengthscale),
        ("bo.transfer.similarity_lengthscale", transfer.similarity_lengthscale),
        ("bo.transfer.proximity_lengthscale", transfer.proximity_lengthscale),
    ):
        _check_positive(name, float_val)
    _check_non_negative("bo.transfer.mae_tolerance", transfer.mae_tolerance)
    _check_in_range(
        "bo.transfer.weight_cap", transfer.weight_cap, 0.0, 1.0, high_inclusive=False
    )
    for name, unit_val in (
        ("bo.transfer.min_similarity", transfer.min_similarity),
        ("bo.transfer.exploration_fraction", transfer.exploration_fraction),
        ("bo.transfer.proximity_floor", transfer.proximity_floor),
    ):
        _check_in_range(name, unit_val, 0.0, 1.0)


def _validate_bo_fields(bo: BOConfig) -> None:
    for name, opt_int in (
        ("bo.initial_random", bo.initial_random),
        ("bo.batch_size", bo.batch_size),
        ("bo.candidate_pool_size", bo.candidate_pool_size),
    ):
        if opt_int is not None:
            _check_positive_int(name, opt_int)
    _check_positive_int("bo.total_batches", bo.total_batches)
    _check_positive_int("bo.n_estimators", bo.n_estimators)
    for name, nn_val in (
        ("bo.ucb_kappa", bo.ucb_kappa),
        ("bo.acquisition_xi", bo.acquisition_xi),
        ("bo.failure_penalty_default", bo.failure_penalty_default),
    ):
        _check_non_negative(name, nn_val)
    for name, choice, allowed in (
        ("bo.initial_sampling", bo.initial_sampling, BO_INITIAL_SAMPLING_OPTIONS),
        ("bo.acquisition", bo.acquisition, BO_ACQUISITION_OPTIONS),
        ("bo.surrogate", bo.surrogate, BO_SURROGATE_OPTIONS),
    ):
        _check_choice(name, choice, allowed=allowed)
    _check_bool("bo.include_failure_negatives", bo.include_failure_negatives)
    if not isinstance(bo.transfer, BOTransferConfig):
        raise ValueError(
            f"bo.transfer must be a BOTransferConfig, got {type(bo.transfer).__name__}"
        )
    _validate_bo_transfer(bo.transfer)
    if bo.transfer.enabled:
        require_transfer_capable_surrogate(bo.surrogate, context="bo.transfer.enabled")
    if not isinstance(bo.failure_penalty_overrides, dict):
        raise ValueError(
            "bo.failure_penalty_overrides must be a dict[str, float], "
            f"got {type(bo.failure_penalty_overrides).__name__}"
        )
    for penalty_key, penalty_value in bo.failure_penalty_overrides.items():
        if not isinstance(penalty_key, str) or not penalty_key:
            raise ValueError(
                "bo.failure_penalty_overrides keys must be non-empty strings, "
                f"got {penalty_key!r}"
            )
        _check_choice(
            f"bo.failure_penalty_overrides key {penalty_key!r}",
            penalty_key,
            allowed=BO_FAILURE_PENALTY_STAGES,
        )
        _check_non_negative(
            f"bo.failure_penalty_overrides[{penalty_key!r}]", penalty_value
        )


def _validate_bo(root: "AdsorptionConfig") -> None:
    if not isinstance(root.bo, BOConfig):
        raise ValueError(f"bo must be a BOConfig, got {type(root.bo).__name__}")
    _validate_bo_fields(root.bo)


def _validate_io(root: "AdsorptionConfig") -> None:
    _check_positive_int("vasp_nsw", root.vasp_nsw)
    _check_positive_int("vasp_encut", root.vasp_encut)
    _check_positive("vasp_ediff", root.vasp_ediff)
    _require_real("vasp_ediffg", root.vasp_ediffg)
    if not isfinite(root.vasp_ediffg) or root.vasp_ediffg == 0:
        raise ValueError(
            f"vasp_ediffg must be finite and nonzero, got {root.vasp_ediffg!r}"
        )
    if isinstance(root.vasp_kpoints, (str, bytes)) or not isinstance(
        root.vasp_kpoints, (list, tuple)
    ):
        raise ValueError(f"vasp_kpoints must be a 3-tuple, got {root.vasp_kpoints!r}")
    if len(root.vasp_kpoints) != 3:
        raise ValueError(
            f"vasp_kpoints must be a 3-tuple, got length {len(root.vasp_kpoints)}"
        )
    kpts: list[int] = []
    for i, k in enumerate(root.vasp_kpoints):
        _check_positive_int(f"vasp_kpoints[{i}]", k)
        kpts.append(int(k))
    root.vasp_kpoints = (kpts[0], kpts[1], kpts[2])


def require_resolved_bo_batch_fields(
    config: "AdsorptionConfig",
    *,
    context: str = "BO",
) -> tuple[int, int]:
    """Return ``(initial_random, batch_size)`` or raise if still unresolved."""
    if config.bo.initial_random is None or config.bo.batch_size is None:
        raise ValueError(
            f"{context} requires bo.initial_random and bo.batch_size "
            "to be resolved (not None)"
        )
    return int(config.bo.initial_random), int(config.bo.batch_size)


def resolved_bo_eval_budget(config: "AdsorptionConfig") -> int:
    """Total BO placement evaluations after auto-resolution of batch sizes.

    Parameters
    ----------
    config
        Adsorption configuration with resolved BO fields.
    """
    initial, batch = require_resolved_bo_batch_fields(
        config, context="resolved_bo_eval_budget"
    )
    return initial + config.bo.total_batches * batch


def bo_eval_schedule(config: "AdsorptionConfig") -> list[int]:
    """Cumulative placement-evaluation counts for BO replay curves.

    Matches the live workflow: one initial-random batch plus
    ``bo.total_batches`` acquisition batches of ``bo.batch_size`` placements.

    Parameters
    ----------
    config
        Adsorption configuration with resolved BO fields.
    """
    initial, batch = require_resolved_bo_batch_fields(
        config, context="bo_eval_schedule"
    )
    return [initial + i * batch for i in range(config.bo.total_batches + 1)]


@dataclass
class AdsorptionConfig:
    """Configuration for adsorption screening, Bayesian search, and saturation.

    Primary knobs: ``model_name``, ``num_conformers``, and ``num_placements``.
    For dissociative adsorption (e.g. H₂ → 2H), set
    ``enable_dissociative_placement=True`` (and usually ``skip_topology_check=True``
    so connectivity filters allow fragmented adsorbates). Use ``run_*_bo``
    (or YAML ``campaign: adsorption_bo`` / ``saturation_bo``) for Bayesian
    placement selection; nested ``bo`` / ``bo.transfer`` hold BO hyperparameters
    only. Reference energies remain isolated-molecule energies; positive E_ads
    can result when the relaxed adsorbate dissociates.

    Full field documentation:
    https://metalsurfer.readthedocs.io/en/latest/api/config.html
    """

    model_name: str = DEFAULT_MODEL_NAME
    # UMA/FairChem task head. ``oc22`` and ``oc25`` need a 1.2+ checkpoint.
    task_name: str = DEFAULT_TASK_NAME
    # Off by default. ``"d3"`` adds TorchSim DFT-D3(BJ) for base ``omat`` (PBE)
    # or ``uma-s-1p2p1-ft-r2scan`` only.
    dispersion: DispersionSetting = DEFAULT_DISPERSION
    num_conformers: int = DEFAULT_NUM_CONFORMERS
    num_placements: int | None = None
    device: str = DEFAULT_DEVICE
    fmax: float = DEFAULT_FMAX
    relaxation_steps: int = DEFAULT_RELAXATION_STEPS
    reference_optimization_steps: int = DEFAULT_REFERENCE_OPTIMIZATION_STEPS
    # None (default) auto-scales lateral clash-descent bounds to ±max(0.5 Å, r_footprint)
    # (and (-0.5, 0.5) for discrete XY fallback); explicit (lo, hi) is respected verbatim.
    placement_x_range: tuple[float, float] | None = None
    placement_y_range: tuple[float, float] | None = None
    placement_distance_recovery: bool = True
    # Rigid-body clash descent in recovery / n-tuplet packing; False → XY jitter only.
    placement_clash_descent: bool = True
    # ``auto`` → rolling_probe walls on all materials (+ voronoi voids on porous
    # when site_include_voids=True). Explicit options: rolling_probe, voronoi, topology.
    site_generator: SiteGeneratorSetting = "auto"
    # Radius-subtracted rolling-probe sphere radius in Å (R_i = r_i + site_probe_radius).
    site_probe_radius: float = DEFAULT_SITE_PROBE_RADIUS
    # Co-tangency shell tolerance (Å) for support completion (merges 4-fold hollows).
    site_contact_tolerance: float = DEFAULT_SITE_CONTACT_TOLERANCE
    # Include 3D Voronoi free-volume pore centres alongside wall sites on porous frameworks.
    site_include_voids: bool = True
    # Minimum radius-subtracted clearance (Å) for a porous Voronoi void/pore site.
    # None (default) = auto-adapt to the smallest sampled adsorbate (fallback 1.5 Å
    # when enumerating a substrate standalone); explicit float overrides verbatim.
    site_void_min_clearance: float | None = None
    # Slab (2D) face filter for wall-site enumeration; ignored on 0D/3D.
    # positive = vacuum-richer face; negative = opposite; all = both;
    # external = unfiltered outward normals.
    side_policy: SidePolicy = "positive"
    # Conformer prior: ``"boltzmann"`` weights by energy; ``"uniform"`` ignores energies.
    conformer_weighting: ConformerWeighting = "boltzmann"
    placement_filter: Callable[[PlacementSpec], bool] | None = field(
        default=None, repr=False
    )
    # None (default) defers to adaptive_parallel_fraction (or 0.5 when False);
    # an explicit float in [0, 1] overrides adaptive mode directly.
    flat_aromatic_parallel_fraction: float | None = None
    adaptive_parallel_fraction: bool = True
    # Absolute Å floor on mol–substrate pairs; the covalent ratio can raise it.
    min_initial_distance: float = MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    # Too close when d <= ratio * (r_i + r_j), then max with min_initial_distance.
    min_contact_ratio: float = MIN_CONTACT_RATIO_DEFAULT
    max_initial_distance: float | None = None
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE
    symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE
    site_equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    min_interatomic_distance: float = DEFAULT_MIN_INTERATOMIC_DISTANCE_ANG
    max_force_convergence: float = DEFAULT_FMAX
    binding_distance_threshold: float = BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM
    strict_initial_placement: bool = False
    # Also reject d <= vdw_overlap_scale * (R_i + R_j) on van der Waals radii.
    reject_vdw_overlaps: bool = False
    vdw_overlap_scale: float = DEFAULT_VDW_OVERLAP_SCALE
    # In-plane site occupancy clearance (not adsorbate–adsorbate bonding).
    min_adsorbate_separation: float = MIN_ADSORBATE_SEPARATION_DEFAULT_ANGSTROM
    # Under coverage, prune occupied anchors; footprint ranks survivors only.
    occupancy_use_footprint: bool = True
    # Scale on incoming in-plane footprint radius; ranking under coverage only.
    occupancy_footprint_scale: float = OCCUPANCY_FOOTPRINT_SCALE_DEFAULT
    max_closest_approach: float = CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM
    min_contact_atoms: int = 1
    # An adsorbate atom counts as in contact when d <= scale * (r_i + r_j).
    contact_covalent_scale: float = CONTACT_COVALENT_SCALE_DEFAULT
    require_multiple_contact: bool = False
    max_adsorption_energy: float = DEFAULT_MAX_ADSORPTION_ENERGY_EV
    energy_dedup_threshold: float = ENERGY_DEDUP_THRESHOLD_DEFAULT_EV
    # Local-pose RMSD (Å) after centering. The same geometry on another site
    # is one pose. Heavy atoms are matched within each element when the
    # adsorbate has at least two; there is no rotation. Also the gas-phase
    # conformer dedup distance (Kabsch on every atom).
    rmsd_dedup_threshold: float = RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM
    # Bonded when d <= m*(ri+rj). Same cutoff for adsorbate–adsorbate fusion.
    connectivity_multiplier: float = DEFAULT_CONNECTIVITY_MULTIPLIER
    seed: int = DEFAULT_SEED
    # Weighting T (K) for boltzmann prior only — NOT a stochastic pre-filter.
    boltzmann_temperature: float = DEFAULT_BOLTZMANN_TEMPERATURE_K
    min_pbc_image_separation: float = MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM
    vacuum_box_size: float = DEFAULT_VACUUM_BOX_SIZE_ANG
    vasp_encut: int = 400
    vasp_ediff: float = 1e-6
    vasp_ediffg: float = -0.02
    vasp_nsw: int = 100
    vasp_kpoints: tuple[int, int, int] = (4, 4, 1)
    write_vasp_inputs: bool = False
    multi_molecule_saturation: bool = False
    saturation_save_all_placements: bool = True
    save_benchmark_dataset: bool = False
    # False: ML features + labels only; True: also initial_* / ctx_* provenance.
    export_placement_provenance: bool = False
    saturation_discard_topology_rearrangements: bool = True
    saturation_max_steps: int | None = None
    # 1 = sequential; >1 = joint n-tuplet (exact-n configs relaxed together).
    saturation_molecules_per_step: int = 1
    # Reservoir T/p/a for Ω. Not boltzmann_temperature. None activities → a_i = 1.
    # saturation_omega_shift: Ω' = Ω − δ (eV); scalar broadcasts or per-species.
    saturation_temperature: float = STANDARD_TEMPERATURE_K
    saturation_pressure: float = STANDARD_PRESSURE_BAR
    saturation_activities: tuple[float, ...] | None = None
    saturation_omega_shift: float | tuple[float, ...] | None = None
    skip_topology_check: bool = False
    enable_dissociative_placement: bool = False
    skip_desorption_check: bool = False
    fail_on_missing_reference: bool = False
    fail_on_conformer_failure: bool = False
    debug_write_initial_placements: bool = False
    # Write sites_plugin.xyz / sites_final.xyz overlays (Z=0 markers on substrate).
    debug_write_sites: bool = False
    # One diversity retry excluding failed-spec keys / overlap sites / bad-z families.
    placement_retry_enabled: bool = True
    # Cap on specs requested for one-shot fill as a multiple of the target count.
    placement_retry_oversample_max: float = DEFAULT_PLACEMENT_RETRY_OVERSAMPLE_MAX
    # Clamp fill target to enumerable spec capacity when True.
    placement_fill_clamp_to_capacity: bool = True
    # Global CPU parallelism (joblib): 1 serial, -1 all CPUs, -2 all but one.
    n_jobs: int = DEFAULT_N_JOBS
    # Placement-materialization thread-pool override; None inherits n_jobs.
    placement_materialize_workers: int | None = None
    ts_optimizer: TSOptimizer = "fire"
    steps_between_swaps: int = DEFAULT_STEPS_BETWEEN_SWAPS
    slab_relaxation_mode: SLAB_RELAXATION_MODE = "ionic_only"
    slab_relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER = "lbfgs"
    slab_relaxation_fmax: float | None = None
    slab_relaxation_steps: int = DEFAULT_SLAB_RELAXATION_STEPS
    autobatcher_max_memory_padding: float = AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT
    autobatcher_max_memory_scaler: float | None = None
    autobatcher_max_atoms_to_try: int | None = None
    bo: BOConfig = field(default_factory=BOConfig)

    def __post_init__(self) -> None:
        """Validate configuration fields after initialization."""
        _validate_placement(self)
        _validate_relaxation(self)
        _validate_io(self)
        _validate_bo(self)

        _check_positive_int("num_conformers", self.num_conformers)

        positive_fields: list[tuple[str, float]] = [
            ("min_interatomic_distance", self.min_interatomic_distance),
            ("max_force_convergence", self.max_force_convergence),
            ("binding_distance_threshold", self.binding_distance_threshold),
            ("max_adsorption_energy", self.max_adsorption_energy),
            ("vacuum_box_size", self.vacuum_box_size),
            ("boltzmann_temperature", self.boltzmann_temperature),
            ("min_pbc_image_separation", self.min_pbc_image_separation),
        ]
        for pos_name, pos_value in positive_fields:
            _check_positive(pos_name, pos_value)

        non_negative_fields: list[tuple[str, float]] = [
            ("energy_dedup_threshold", self.energy_dedup_threshold),
            ("rmsd_dedup_threshold", self.rmsd_dedup_threshold),
        ]
        for nn_name, nn_value in non_negative_fields:
            _check_non_negative(nn_name, nn_value)

        _validate_saturation_reservoir(self)

        _check_choice(
            "conformer_weighting",
            self.conformer_weighting,
            allowed=CONFORMER_WEIGHTING_OPTIONS,
        )
        _check_positive("connectivity_multiplier", self.connectivity_multiplier)

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.model_name = self.model_name.strip()

        if not isinstance(self.task_name, str) or not self.task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        self.task_name = self.task_name.strip()

        validate_uma_setup(self.model_name, self.task_name, self.dispersion)

        for bool_name, bool_val in (
            ("skip_topology_check", self.skip_topology_check),
            ("write_vasp_inputs", self.write_vasp_inputs),
            ("multi_molecule_saturation", self.multi_molecule_saturation),
            ("saturation_save_all_placements", self.saturation_save_all_placements),
            ("save_benchmark_dataset", self.save_benchmark_dataset),
            ("export_placement_provenance", self.export_placement_provenance),
            (
                "saturation_discard_topology_rearrangements",
                self.saturation_discard_topology_rearrangements,
            ),
            ("enable_dissociative_placement", self.enable_dissociative_placement),
            ("skip_desorption_check", self.skip_desorption_check),
            ("fail_on_missing_reference", self.fail_on_missing_reference),
            ("fail_on_conformer_failure", self.fail_on_conformer_failure),
            ("debug_write_initial_placements", self.debug_write_initial_placements),
            ("debug_write_sites", self.debug_write_sites),
        ):
            _check_bool(bool_name, bool_val)

        _check_device(self.device)

        if self.saturation_max_steps is not None:
            _check_positive_int("saturation_max_steps", self.saturation_max_steps)
        _check_positive_int(
            "saturation_molecules_per_step", self.saturation_molecules_per_step
        )
