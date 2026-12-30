"""`ComputationContext` and schema version helpers for binding-energy CSV rows.

Units: Å, degrees, eV, eV/Å (forces).
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from .._csv_coerce import (
    is_missing as _is_missing,
)
from .._csv_coerce import (
    parse_float_strict as _parse_float_strict,
)
from .._csv_coerce import (
    parse_int_strict as _parse_int_strict,
)
from .._numeric_defaults import (
    CONTACT_COVALENT_SCALE_DEFAULT,
    DEFAULT_DEVICE,
    DEFAULT_DISPERSION,
    DEFAULT_FMAX,
    DEFAULT_MODEL_NAME,
    DEFAULT_RELAXATION_STEPS,
    DEFAULT_SEED,
    DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    DEFAULT_SYMMETRY_TOLERANCE,
    DEFAULT_TASK_NAME,
    DEFAULT_TOP_LAYER_TOLERANCE,
    MIN_CONTACT_RATIO_DEFAULT,
    MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
)
from .._utils import require_finite_float as _require_finite_float
from ..config import AdsorptionConfig
from ..placement._material import MATERIAL_PBC
from ..placement.geometry import normalize_quaternions

SCHEMA_VERSION = "4.0"
_SCHEMA_VERSION_INT_ALIAS = (
    SCHEMA_VERSION[:-2] if SCHEMA_VERSION.endswith(".0") else SCHEMA_VERSION
)
_SETTINGS_HASH_HEX_LEN: int = 12


def validate_schema_version(schema_version: Any) -> None:
    """Validate an optional ``schema_version`` token against :data:`SCHEMA_VERSION`."""
    if _is_missing(schema_version):
        return
    if isinstance(schema_version, (bool, np.bool_)):
        sv_norm = str(schema_version)
    elif isinstance(schema_version, (int, np.integer)):
        sv_norm = f"{int(schema_version)}.0"
    elif isinstance(schema_version, (float, np.floating)):
        sv_norm = str(float(schema_version))
    else:
        sv_text = str(schema_version).strip()
        sv_norm = SCHEMA_VERSION if sv_text == _SCHEMA_VERSION_INT_ALIAS else sv_text
    if sv_norm != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {schema_version!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )


def require_unit_quaternion(w: Any, x: Any, y: Any, z: Any) -> np.ndarray:
    """Validate four finite non-zero quaternion components and return a unit array.

    Accepts any finite non-zero quaternion, normalizes it to unit length, and
    canonicalizes its hemisphere sign so ``q`` and ``-q`` map to the same
    representative. Raises :class:`ValueError` on missing, non-finite, boolean,
    or zero-norm inputs.
    """
    arr = np.array(
        [
            _require_finite_float(w, "quat_w"),
            _require_finite_float(x, "quat_x"),
            _require_finite_float(y, "quat_y"),
            _require_finite_float(z, "quat_z"),
        ],
        dtype=float,
    )
    return normalize_quaternions(arr.reshape(1, 4), require_nonzero=True)[0]


def _require_conformer_index(value: Any) -> int:
    """Validate that *value* is a non-negative integer conformer index."""
    idx = _parse_int_strict(value)
    if idx < 0:
        raise ValueError(f"conformer_index must be >= 0, got {value!r}")
    return idx


@dataclass(frozen=True)
class _ContextField:
    name: str
    kind: Literal["str", "int", "float"]


# Order matches ComputationContext fields; settings_hash depends on it.
_CONTEXT_FIELDS: tuple[_ContextField, ...] = (
    _ContextField("model_name", "str"),
    _ContextField("task_name", "str"),
    _ContextField("dispersion", "str"),
    _ContextField("material_type", "str"),
    _ContextField("fmax", "float"),
    _ContextField("relaxation_steps", "int"),
    _ContextField("device", "str"),
    _ContextField("seed", "int"),
    _ContextField("min_initial_distance", "float"),
    _ContextField("min_contact_ratio", "float"),
    _ContextField("contact_covalent_scale", "float"),
    _ContextField("top_layer_tolerance", "float"),
    _ContextField("symmetry_tolerance", "float"),
    _ContextField("site_equivalence_tolerance", "float"),
)


def _parse_context_field(spec: _ContextField, value: Any) -> Any:
    """Coerce a ComputationContext field value to canonical str/int/float."""
    if spec.kind == "str":
        if value is None or not str(value).strip():
            raise ValueError(
                f"ctx_{spec.name} must be a non-empty string, got {value!r}"
            )
        return str(value)
    if spec.kind == "int":
        return _parse_int_strict(value)
    return _parse_float_strict(value)


@dataclass
class ComputationContext:
    """Calculator and method settings that affect binding energy values.

    Stored alongside placement geometry so that results computed with
    different models or convergence criteria are distinguishable.
    ``task_name`` is included because the UMA task head affects energies
    even for the same checkpoint weights. ``dispersion`` is included because
    a D3 correction changes energies for the same checkpoint and head.
    """

    model_name: str = DEFAULT_MODEL_NAME
    task_name: str = DEFAULT_TASK_NAME
    dispersion: str = DEFAULT_DISPERSION
    material_type: str = field(kw_only=True)
    fmax: float = DEFAULT_FMAX
    relaxation_steps: int = DEFAULT_RELAXATION_STEPS
    device: str = DEFAULT_DEVICE
    seed: int = DEFAULT_SEED
    min_initial_distance: float = MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    min_contact_ratio: float = MIN_CONTACT_RATIO_DEFAULT
    contact_covalent_scale: float = CONTACT_COVALENT_SCALE_DEFAULT
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE
    symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE
    site_equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE

    def __post_init__(self) -> None:
        """Coerce field values to canonical Python str/int/float types."""
        for spec in _CONTEXT_FIELDS:
            setattr(
                self, spec.name, _parse_context_field(spec, getattr(self, spec.name))
            )
        if self.material_type not in MATERIAL_PBC:
            allowed = ", ".join(sorted(MATERIAL_PBC))
            raise ValueError(
                f"Invalid material_type {self.material_type!r}; expected one of: {allowed}"
            )

    @classmethod
    def from_config(
        cls, config: AdsorptionConfig, *, material_type: str
    ) -> "ComputationContext":
        """Build a computation context from an AdsorptionConfig."""
        return cls(
            material_type=material_type,
            **{
                spec.name: getattr(config, spec.name)
                for spec in _CONTEXT_FIELDS
                if spec.name != "material_type"
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return asdict(self)

    def settings_hash(self) -> str:
        """Deterministic hash of computation settings (first 12 hex chars)."""
        payload = self.to_dict()
        dev = payload.get("device")
        if isinstance(dev, str):
            dev_norm = dev.strip().lower()
            payload["device"] = (
                "cuda"
                if (dev_norm == "cuda" or dev_norm.startswith("cuda:"))
                else dev_norm
            )
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:_SETTINGS_HASH_HEX_LEN]

    def to_flat_row(
        self,
        *,
        include_provenance: bool = False,
        context_hash: str | None = None,
    ) -> dict[str, Any]:
        """Serialize schema version, settings hash, and optional ``ctx_*`` fields."""
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "context_hash": (
                context_hash if context_hash is not None else self.settings_hash()
            ),
        }
        if include_provenance:
            row.update({f"ctx_{k}": v for k, v in self.to_dict().items()})
        return row


def config_to_context_row(
    config: AdsorptionConfig,
    *,
    material_type: str,
    include_provenance: bool | None = None,
) -> dict[str, Any]:
    """Build computation-context fields for CSV / reproducibility.

    Lean default (``include_provenance=False`` / config default): ``context_hash``
    and ``schema_version`` only. Rich mode adds full ``ctx_*`` settings.
    """
    if include_provenance is None:
        include_provenance = bool(config.export_placement_provenance)
    ctx = ComputationContext.from_config(config, material_type=material_type)
    return ctx.to_flat_row(include_provenance=include_provenance)
