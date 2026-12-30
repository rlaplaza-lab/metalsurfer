"""`PlacementRecord` and `ComputationContext` for binding-energy rows.

Units: Å, degrees, eV, eV/Å (forces).
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, cast, get_args

import numpy as np

from .._csv_coerce import (
    _normalized_cell_text,
)
from .._csv_coerce import (
    is_missing as _is_missing,
)
from .._csv_coerce import (
    parse_bool_strict as _parse_bool_strict,
)
from .._csv_coerce import (
    parse_float_strict as _parse_float_strict,
)
from .._csv_coerce import (
    parse_int_strict as _parse_int_strict,
)
from .._csv_coerce import (
    require_key as _require_row_key,
)
from .._csv_coerce import (
    require_row_value as _require_row_value,
)
from .._messages import missing_required_column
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
    XYZ_HASH_DECIMALS,
)
from .._utils import (
    require_finite_float as _require_finite_float,
)
from ..config import AdsorptionConfig
from ..models import (
    _INITIAL_PROVENANCE_COLUMN_SET as _INITIAL_COLUMN_NAMES,
)
from ..models import (
    PlacementDescriptor,
    PlacementSpec,
    ScreeningResult,
)
from ..placement._material import MATERIAL_PBC
from ..placement.geometry import (
    normalize_quaternions,
)
from ..placement.geometry import (
    valid_quaternion_norms_mask as valid_quaternion_norms_mask,
)
from ..reporting import FailureStage

SCHEMA_VERSION = "4.0"
_SCHEMA_VERSION_INT_ALIAS = (
    SCHEMA_VERSION[:-2] if SCHEMA_VERSION.endswith(".0") else SCHEMA_VERSION
)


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


_ALLOWED_FAILURE_STAGES: frozenset[str] = frozenset(get_args(FailureStage))
_ALLOWED_LABEL_SOURCES: frozenset[str] = frozenset({"observed", "bo_failure_penalty"})
_SPEC_PLACEHOLDER_TAG = "spec_placeholder"


def _validate_label_source(value: Any) -> str:
    """Validate and normalize *value* against :data:`_ALLOWED_LABEL_SOURCES`."""
    text = value.strip() if isinstance(value, str) else None
    if text is None or text not in _ALLOWED_LABEL_SOURCES:
        allowed_csv = ", ".join(sorted(_ALLOWED_LABEL_SOURCES))
        raise ValueError(
            f"Invalid label_source {value!r}; expected one of: {allowed_csv}"
        )
    return text


def require_unit_quaternion(w: Any, x: Any, y: Any, z: Any) -> np.ndarray:
    """Validate four finite non-zero quaternion components and return a unit array.

    Accepts any finite non-zero quaternion (not only already-normalized inputs),
    normalizes it to unit length, and canonicalizes its hemisphere sign so ``q``
    and ``-q`` map to the same representative. Raises :class:`ValueError` on
    missing, non-finite, boolean, or zero-norm inputs (no identity fallback).

    Parameters
    ----------
    w, x, y, z
        Scalar quaternion components.

    Returns
    -------
    np.ndarray
        Canonicalized unit quaternion ``[w, x, y, z]``.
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


def _round6(value: float) -> float:
    """Round *value* to ``XYZ_HASH_DECIMALS`` places and collapse ``-0.0`` to ``0.0``."""
    return round(float(value), XYZ_HASH_DECIMALS) + 0.0


def _require_conformer_index(value: Any) -> int:
    """Validate that *value* is a non-negative integer conformer index."""
    idx = _parse_int_strict(value)
    if idx < 0:
        raise ValueError(f"conformer_index must be >= 0, got {value!r}")
    return idx


def _is_spec_placeholder(descriptor: PlacementDescriptor) -> bool:
    """Return True when *descriptor* carries an unmaterialized spec placeholder tag."""
    return descriptor.site_source == _SPEC_PLACEHOLDER_TAG


def _optional_str_cell(row: dict[str, Any], key: str) -> str:
    """Read a required string identity cell, mapping null/NaN/pd.NA to ``""``."""
    value = _require_row_key(row, key)
    if isinstance(value, str):
        return value
    if value is None or _is_missing(value):
        return ""
    return str(value)


_SETTINGS_HASH_HEX_LEN: int = 12
_RECORD_HASH_HEX_LEN: int = 16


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
_CTX_COLUMN_NAMES: frozenset[str] = frozenset(
    f"ctx_{spec.name}" for spec in _CONTEXT_FIELDS
)


def _has_nonmissing_ctx_cell(row: dict[str, Any], col: str) -> bool:
    """Return True when ``row[col]`` is present and non-missing (exempting ``dispersion='none'``)."""
    if col not in row:
        return False
    val = row[col]
    if (
        col == "ctx_dispersion"
        and val is not None
        and _normalized_cell_text(val) == "none"
    ):
        return True
    return not _is_missing(val)


def _context_cell(row: dict[str, Any], spec: _ContextField) -> Any:
    """Read one ``ctx_*`` cell.

    ``dispersion="none"`` is a real setting. The shared missing-token list
    treats the word ``none`` as an empty cell, so this column is exempt.
    """
    key = f"ctx_{spec.name}"
    if not _has_nonmissing_ctx_cell(row, key):
        raise ValueError(missing_required_column(key))
    value = row[key]
    if spec.name == "dispersion" and _normalized_cell_text(value) == "none":
        return "none"
    return value


def _parse_context_field(spec: _ContextField, value: Any) -> Any:
    """Coerce a required CSV ``ctx_*`` cell into a ComputationContext field value."""
    if spec.kind == "str":
        if value is None or not str(value).strip():
            raise ValueError(
                f"ctx_{spec.name} must be a non-empty string, got {value!r}"
            )
        return str(value)
    if spec.kind == "int":
        return _parse_int_strict(value)
    return _parse_float_strict(value)


def _require_descriptor_pose(
    descriptor: PlacementDescriptor,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Return (quat_w/x/y/z, x_abs, y_abs, surface_ref_z_abs, z_abs).

    Missing, non-finite, or zero-norm pose fields raise — never invent identity
    or zeros.
    """
    if (
        descriptor.quat_w is None
        or descriptor.quat_x is None
        or descriptor.quat_y is None
        or descriptor.quat_z is None
    ):
        raise ValueError(
            "PlacementDescriptor quaternion components are required "
            "(quat_w/quat_x/quat_y/quat_z); no identity fallback"
        )
    if descriptor.x_abs is None or descriptor.y_abs is None:
        raise ValueError(
            "PlacementDescriptor absolute Cartesian coordinates "
            "(x_abs, y_abs) are required; no zero fallback"
        )
    if descriptor.surface_ref_z_abs is None:
        raise ValueError(
            "PlacementDescriptor.surface_ref_z_abs is required; no zero fallback"
        )
    if descriptor.z_abs is None:
        raise ValueError("PlacementDescriptor.z_abs is required; no zero fallback")
    q = require_unit_quaternion(
        descriptor.quat_w,
        descriptor.quat_x,
        descriptor.quat_y,
        descriptor.quat_z,
    )
    x_abs = _require_finite_float(descriptor.x_abs, "x_abs")
    y_abs = _require_finite_float(descriptor.y_abs, "y_abs")
    surface_ref_z_abs = _require_finite_float(
        descriptor.surface_ref_z_abs, "surface_ref_z_abs"
    )
    z_abs = _require_finite_float(descriptor.z_abs, "z_abs")
    return (
        float(q[0]),
        float(q[1]),
        float(q[2]),
        float(q[3]),
        x_abs,
        y_abs,
        surface_ref_z_abs,
        z_abs,
    )


def _normalized_descriptor(
    descriptor: PlacementDescriptor,
    *,
    placement_index: int | None = None,
) -> PlacementDescriptor:
    """Require absolute pose + quaternion; never invent identity or zeros.

    Spec placeholders must set these explicitly (see :func:`_descriptor_from_spec`).
    """
    (
        quat_w,
        quat_x,
        quat_y,
        quat_z,
        x_abs,
        y_abs,
        surface_ref_z_abs,
        z_abs,
    ) = _require_descriptor_pose(descriptor)
    conformer_index = _require_conformer_index(descriptor.conformer_index)
    x_rel = _require_finite_float(descriptor.x, "x")
    y_rel = _require_finite_float(descriptor.y, "y")
    z_offset = _require_finite_float(descriptor.z_offset, "z_offset")
    tilt_deg = _require_finite_float(descriptor.tilt_deg, "tilt_deg")
    azimuth_deg = _require_finite_float(descriptor.azimuth_deg, "azimuth_deg")
    azimuth_in_plane_deg = _require_finite_float(
        descriptor.azimuth_in_plane_deg, "azimuth_in_plane_deg"
    )
    z_fraction = _require_finite_float(descriptor.z_fraction, "z_fraction")
    site_xy_frac_a = (
        _require_finite_float(descriptor.site_xy_frac_a, "site_xy_frac_a")
        if descriptor.site_xy_frac_a is not None
        else None
    )
    site_xy_frac_b = (
        _require_finite_float(descriptor.site_xy_frac_b, "site_xy_frac_b")
        if descriptor.site_xy_frac_b is not None
        else None
    )
    fragment_positions = (
        tuple(
            (
                _require_finite_float(pt[0], "fragment_positions.x"),
                _require_finite_float(pt[1], "fragment_positions.y"),
                _require_finite_float(pt[2], "fragment_positions.z"),
            )
            for pt in descriptor.fragment_positions
        )
        if descriptor.fragment_positions is not None
        else None
    )
    return replace(
        descriptor,
        conformer_index=conformer_index,
        tilt_deg=tilt_deg,
        azimuth_deg=azimuth_deg,
        azimuth_in_plane_deg=azimuth_in_plane_deg,
        z_fraction=z_fraction,
        placement_index=(
            descriptor.placement_index if placement_index is None else placement_index
        ),
        x=x_rel,
        y=y_rel,
        z_offset=z_offset,
        x_abs=x_abs,
        y_abs=y_abs,
        surface_ref_z_abs=surface_ref_z_abs,
        z_abs=z_abs,
        site_xy_frac_a=site_xy_frac_a,
        site_xy_frac_b=site_xy_frac_b,
        quat_w=quat_w,
        quat_x=quat_x,
        quat_y=quat_y,
        quat_z=quat_z,
        fragment_positions=fragment_positions,
    )


def _descriptor_from_spec(spec: PlacementSpec) -> PlacementDescriptor:
    return PlacementDescriptor(
        conformer_index=spec.conformer_index,
        orientation_type=spec.orientation_type,
        face_flip=spec.face_flip,
        en_atom_index=spec.en_atom_index,
        site_index=spec.site_index,
        site_type=spec.site_type,
        tilt_deg=spec.tilt_deg,
        azimuth_deg=spec.azimuth_deg,
        azimuth_in_plane_deg=spec.azimuth_in_plane_deg,
        z_fraction=spec.z_fraction,
        placement_index=spec.placement_index,
        x=0.0,
        y=0.0,
        z_offset=0.0,
        x_abs=0.0,
        y_abs=0.0,
        surface_ref_z_abs=0.0,
        z_abs=0.0,
        shape="round",
        placement_mode_resolved="sites" if spec.site_index >= 0 else "no_sites",
        site_source=_SPEC_PLACEHOLDER_TAG,
        site_reference_frame="global_top_layer",
        site_xy_frac_a=None,
        site_xy_frac_b=None,
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
    )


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
        """Build a computation context from an AdsorptionConfig.

        Parameters
        ----------
        config
            Adsorption configuration to translate.
        material_type
            ``"slab"``, ``"nanoparticle"``, or ``"porous"``.

        Returns
        -------
        ComputationContext
        """
        return cls(
            material_type=material_type,
            **{
                spec.name: getattr(config, spec.name)
                for spec in _CONTEXT_FIELDS
                if spec.name != "material_type"
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary.

        Returns
        -------
        dict[str, Any]
        """
        return asdict(self)

    def settings_hash(self) -> str:
        """Deterministic hash of computation settings (first 12 hex chars)."""
        payload = self.to_dict()
        dev = payload.get("device")
        if isinstance(dev, str) and (dev == "cuda" or dev.startswith("cuda:")):
            payload["device"] = "cuda"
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

    def to_config(self) -> AdsorptionConfig:
        """Build an AdsorptionConfig matching this computation context."""
        return AdsorptionConfig(
            **{
                spec.name: getattr(self, spec.name)
                for spec in _CONTEXT_FIELDS
                if spec.name != "material_type"
            },
            max_force_convergence=max(DEFAULT_FMAX, float(self.fmax)),
        )


def _context_for_record(
    config: AdsorptionConfig | None, *, material_type: str
) -> ComputationContext:
    if config is None:
        return ComputationContext(material_type=material_type)
    return ComputationContext.from_config(config, material_type=material_type)


def config_to_context_row(
    config: AdsorptionConfig,
    *,
    material_type: str,
    include_provenance: bool | None = None,
) -> dict[str, Any]:
    """Build computation-context fields for CSV / reproducibility.

    Lean default (``include_provenance=False`` / config default): ``context_hash``
    and ``schema_version`` only. Rich mode adds full ``ctx_*`` settings.

    Parameters
    ----------
    config
        Adsorption configuration to translate.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    include_provenance
        If True, include full provenance fields.
    """
    if include_provenance is None:
        include_provenance = bool(config.export_placement_provenance)
    ctx = _context_for_record(config, material_type=material_type)
    return ctx.to_flat_row(include_provenance=include_provenance)


@dataclass
class PlacementRecord:
    """ML dataset row: initial placement + post-relax energies/labels.

    Geometry lives on ``descriptor`` (:class:`PlacementDescriptor`). Absolute
    pose fields and ``conformer_index`` are the training features (see
    :func:`~metalsurfer.ml.features.extract_features` /
    :func:`~metalsurfer.ml.features.placement_pose_from_features`) and describe
    the **initial** placement. Site/orientation fields are initial enumeration
    provenance only; adsorbates may move during relaxation. ``distance`` and
    ``energy_*`` are post-relax outcomes. CSV exports default to lean
    feature+label columns; set ``export_placement_provenance=True`` for
    ``initial_*`` provenance.
    """

    # --- Identity ---
    molecule: str
    smiles: str
    surface_id: str
    placement_id: int

    # --- Initial placement geometry ---
    descriptor: PlacementDescriptor

    # --- Energies (eV, post-relax) ---
    energy_adsorption: float = 0.0
    energy_adslab: float = 0.0
    energy_slab: float = 0.0
    energy_adsorbate: float = 0.0

    # --- Post-optimization metadata ---
    distance: float = 0.0
    converged: bool = True
    failure_stage: FailureStage | None = None
    failure_reason: str | None = None
    is_penalty_label: bool = False
    label_source: str = "observed"

    # --- Computation context ---
    context: ComputationContext = field(
        default_factory=lambda: ComputationContext(material_type="slab")
    )

    def __post_init__(self) -> None:
        """Canonicalize placement_id, descriptor pose, quaternion, and label_source."""
        self.placement_id = _parse_int_strict(self.placement_id)
        self.label_source = _validate_label_source(self.label_source)
        self.descriptor = _normalized_descriptor(
            self.descriptor, placement_index=self.placement_id
        )

    def to_placement_descriptor(self) -> PlacementDescriptor:
        """Return the stored PlacementDescriptor for placement replay.

        Absolute pose fields must be finite and must not originate from an
        unmaterialized ``spec_placeholder``. Dissociative replay also needs
        ``fragment_positions`` on the in-memory record (CSV lean exports omit it;
        enable ``export_placement_provenance`` to persist ``initial_fragment_positions``).
        """
        d = self.descriptor
        if _is_spec_placeholder(d):
            raise ValueError(
                "Cannot replay an unmaterialized spec_placeholder descriptor; "
                "materialize pose geometry first"
            )
        _require_descriptor_pose(d)
        _require_conformer_index(d.conformer_index)
        _require_finite_float(d.x, "x")
        _require_finite_float(d.y, "y")
        _require_finite_float(d.z_offset, "z_offset")
        return d

    def to_config(self) -> AdsorptionConfig:
        """Build an AdsorptionConfig matching the computation context."""
        return self.context.to_config()

    @classmethod
    def from_screening_result(
        cls,
        result: ScreeningResult,
        smiles: str,
        surface_id: str,
        *,
        material_type: str,
        config: AdsorptionConfig | None = None,
    ) -> "PlacementRecord":
        """Build a record from a validated ScreeningResult.

        Parameters
        ----------
        result
            Screening result to convert.
        smiles
            SMILES string of the molecule.
        surface_id
            Surface identifier.
        material_type
            ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
        config
            Optional adsorption config for context.
        """
        return cls(
            molecule=result.molecule,
            smiles=smiles,
            surface_id=surface_id,
            placement_id=result.placement_id,
            descriptor=result.placement_descriptor,
            energy_adsorption=result.energy_adsorption,
            energy_adslab=result.energy_adslab,
            energy_slab=result.energy_slab,
            energy_adsorbate=result.energy_adsorbate,
            distance=result.distance,
            converged=bool(result.converged),
            failure_stage=None,
            failure_reason=None,
            is_penalty_label=False,
            label_source="observed",
            context=_context_for_record(config, material_type=material_type),
        )

    @classmethod
    def from_descriptor(
        cls,
        descriptor: PlacementDescriptor,
        *,
        material_type: str,
        molecule: str = "",
        smiles: str = "",
        surface_id: str = "",
        config: AdsorptionConfig | None = None,
        placement_id: int | None = None,
    ) -> "PlacementRecord":
        """Build a PlacementRecord from a descriptor.

        Parameters
        ----------
        descriptor
            Placement descriptor to convert.
        material_type
            ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
        molecule
            Molecule name.
        smiles
            SMILES string.
        surface_id
            Surface identifier.
        config
            Optional adsorption config for context.
        placement_id
            Optional placement index override.

        Returns
        -------
        PlacementRecord
        """
        pid = descriptor.placement_index if placement_id is None else placement_id
        return cls(
            molecule=molecule,
            smiles=smiles,
            surface_id=surface_id,
            placement_id=pid,
            descriptor=descriptor,
            context=_context_for_record(config, material_type=material_type),
        )

    @classmethod
    def from_spec(
        cls,
        spec: PlacementSpec,
        *,
        material_type: str,
        molecule: str = "",
        smiles: str = "",
        surface_id: str = "",
        config: AdsorptionConfig | None = None,
    ) -> "PlacementRecord":
        """Build a PlacementRecord from a placement spec.

        Parameters
        ----------
        spec
            Placement spec to convert.
        material_type
            ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
        molecule
            Molecule name.
        smiles
            SMILES string.
        surface_id
            Surface identifier.
        config
            Optional adsorption config for context.

        Returns
        -------
        PlacementRecord
        """
        return cls(
            molecule=molecule,
            smiles=smiles,
            surface_id=surface_id,
            placement_id=spec.placement_index,
            descriptor=_descriptor_from_spec(spec),
            context=_context_for_record(config, material_type=material_type),
        )

    def record_hash(self, *, context_hash: str | None = None) -> str:
        """Deterministic hash uniquely identifying this placement + method combination.

        Combines placement geometry, identity, and computation settings.
        """
        d = self.descriptor
        (
            quat_w,
            quat_x,
            quat_y,
            quat_z,
            x_abs,
            y_abs,
            surface_ref_z_abs,
            z_abs,
        ) = _require_descriptor_pose(d)
        conformer_index = _require_conformer_index(d.conformer_index)
        rqw = _round6(quat_w)
        rqx = _round6(quat_x)
        rqy = _round6(quat_y)
        rqz = _round6(quat_z)
        if rqw < 0.0 or (rqw == 0.0 and (rqx, rqy, rqz) < (0.0, 0.0, 0.0)):
            rqw = -rqw + 0.0
            rqx = -rqx + 0.0
            rqy = -rqy + 0.0
            rqz = -rqz + 0.0
        key_dict = {
            "molecule": str(self.molecule),
            "smiles": str(self.smiles),
            "surface_id": str(self.surface_id),
            "placement_id": _parse_int_strict(self.placement_id),
            "conformer_index": conformer_index,
            "orientation_type": str(d.orientation_type),
            "face_flip": bool(d.face_flip),
            "en_atom_index": _parse_int_strict(d.en_atom_index)
            if d.en_atom_index is not None
            else None,
            "site_index": _parse_int_strict(d.site_index),
            "site_type": str(d.site_type) if d.site_type is not None else None,
            "tilt_deg": _round6(_require_finite_float(d.tilt_deg, "tilt_deg")),
            "azimuth_deg": _round6(_require_finite_float(d.azimuth_deg, "azimuth_deg")),
            "azimuth_in_plane_deg": _round6(
                _require_finite_float(d.azimuth_in_plane_deg, "azimuth_in_plane_deg")
            ),
            "z_fraction": _round6(_require_finite_float(d.z_fraction, "z_fraction")),
            "x_abs": _round6(x_abs),
            "y_abs": _round6(y_abs),
            "z_offset": _round6(_require_finite_float(d.z_offset, "z_offset")),
            "surface_ref_z_abs": _round6(surface_ref_z_abs),
            "z_abs": _round6(z_abs),
            "quat_w": rqw,
            "quat_x": rqx,
            "quat_y": rqy,
            "quat_z": rqz,
            "fragment_positions": (
                tuple(
                    (
                        _round6(_require_finite_float(p[0], "fragment_positions.x")),
                        _round6(_require_finite_float(p[1], "fragment_positions.y")),
                        _round6(_require_finite_float(p[2], "fragment_positions.z")),
                    )
                    for p in d.fragment_positions
                )
                if d.fragment_positions is not None
                else None
            ),
            "context_hash": context_hash
            if context_hash is not None
            else self.context.settings_hash(),
        }
        blob = json.dumps(key_dict, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:_RECORD_HASH_HEX_LEN]

    def to_flat_dict(self, *, include_provenance: bool = False) -> dict[str, Any]:
        """Flatten into a single-level dict suitable for DataFrame rows.

        Lean default: identity, ML pose features, energies/labels, and
        ``context_hash``. Rich mode adds ``initial_*`` provenance and ``ctx_*``.
        Geometry columns come from :meth:`PlacementDescriptor.to_row`.

        Parameters
        ----------
        include_provenance
            If True, include full provenance and context fields.
        """
        if not include_provenance and _is_spec_placeholder(self.descriptor):
            raise ValueError(
                "Cannot export an unmaterialized spec_placeholder record without "
                "include_provenance=True; materialize pose geometry first"
            )
        context_hash = self.context.settings_hash()
        row: dict[str, Any] = {
            "record_hash": self.record_hash(context_hash=context_hash),
            "molecule": self.molecule,
            "smiles": self.smiles,
            "surface_id": self.surface_id,
            "placement_id": self.placement_id,
            **self.descriptor.to_row(include_provenance=include_provenance),
            "energy_adsorption": self.energy_adsorption,
            "energy_adslab": self.energy_adslab,
            "energy_slab": self.energy_slab,
            "energy_adsorbate": self.energy_adsorbate,
            "distance": self.distance,
            "converged": self.converged,
            "failure_stage": self.failure_stage,
            "failure_reason": self.failure_reason,
            "is_penalty_label": self.is_penalty_label,
            "label_source": self.label_source,
            **self.context.to_flat_row(
                include_provenance=include_provenance,
                context_hash=context_hash,
            ),
        }
        return row

    @classmethod
    def from_flat_dict(
        cls,
        row: dict[str, Any],
        *,
        context: ComputationContext | None = None,
    ) -> "PlacementRecord":
        """Reconstruct a PlacementRecord from a flattened dict (e.g. CSV row).

        Rich rows require the full ``ctx_*`` and ``initial_*`` sets; if
        *context* is also supplied, its ``settings_hash()`` must match. Lean
        rows (no ``ctx_*`` / ``initial_*``) require an explicit *context* whose
        ``settings_hash()`` matches ``row["context_hash"]``.

        Parameters
        ----------
        row
            Flat dictionary representing a placement record.
        context
            Explicit :class:`ComputationContext` required to deserialize lean
            rows without ``ctx_*`` columns (validated against ``context_hash``).
        """
        validate_schema_version(row.get("schema_version"))
        placement_id = _parse_int_strict(_require_row_value(row, "placement_id"))

        has_nonmissing_ctx = any(
            _has_nonmissing_ctx_cell(row, col) for col in _CTX_COLUMN_NAMES
        )
        has_nonmissing_initial = any(
            col in row and not _is_missing(row[col]) for col in _INITIAL_COLUMN_NAMES
        )
        rich = has_nonmissing_ctx or has_nonmissing_initial

        if rich:
            missing_ctx = [col for col in _CTX_COLUMN_NAMES if col not in row]
            missing_initial = [col for col in _INITIAL_COLUMN_NAMES if col not in row]
            if missing_ctx or missing_initial:
                parts = []
                if missing_ctx:
                    parts.append("ctx_*: " + ", ".join(sorted(missing_ctx)))
                if missing_initial:
                    parts.append("initial_*: " + ", ".join(sorted(missing_initial)))
                raise ValueError("Rich CSV row incomplete; missing " + "; ".join(parts))
            if not has_nonmissing_initial:
                raise ValueError(
                    "Rich CSV row incomplete; all initial_* provenance columns are missing"
                )
            ctx = ComputationContext(
                **{
                    spec.name: _parse_context_field(spec, _context_cell(row, spec))
                    for spec in _CONTEXT_FIELDS
                }
            )
            reconstructed = ctx.settings_hash()
            row_hash = row.get("context_hash")
            if not _is_missing(row_hash) and str(row_hash).strip() != reconstructed:
                raise ValueError(
                    "context_hash does not match reconstructed ComputationContext "
                    f"(row={row_hash!r}, reconstructed={reconstructed!r})"
                )
            if context is not None:
                if not isinstance(context, ComputationContext):
                    raise TypeError(
                        f"context must be a ComputationContext, got {type(context).__name__}"
                    )
                if context.settings_hash() != reconstructed:
                    raise ValueError(
                        "Supplied ComputationContext does not match reconstructed "
                        f"ctx_* columns (context={context.settings_hash()!r}, "
                        f"reconstructed={reconstructed!r})"
                    )
        else:
            row_hash = row.get("context_hash")
            if _is_missing(row_hash):
                raise ValueError(
                    "Lean CSV row missing required 'context_hash'; cannot "
                    "reconstruct ComputationContext without silently guessing "
                    "material_type. Export with include_provenance/"
                    "export_placement_provenance=True to preserve ctx_* columns."
                )
            if context is None:
                raise ValueError(
                    "Lean CSV row cannot reconstruct ComputationContext without an "
                    f"explicit context matching context_hash={row_hash!r}. Pass "
                    "context=ComputationContext(...) or export with "
                    "include_provenance/export_placement_provenance=True to "
                    "preserve ctx_* columns."
                )
            if not isinstance(context, ComputationContext):
                raise TypeError(
                    f"context must be a ComputationContext, got {type(context).__name__}"
                )
            expected_hash = context.settings_hash()
            if str(row_hash).strip() != expected_hash:
                raise ValueError(
                    "Lean CSV row context_hash does not match supplied "
                    f"ComputationContext (row={row_hash!r}, context={expected_hash!r})"
                )
            ctx = context

        converged_val = row.get("converged")
        converged = (
            True if _is_missing(converged_val) else _parse_bool_strict(converged_val)
        )
        penalty_val = row.get("is_penalty_label")
        is_penalty_label = (
            False if _is_missing(penalty_val) else _parse_bool_strict(penalty_val)
        )
        failure_stage: FailureStage | None = None
        stage_val = row.get("failure_stage")
        if not _is_missing(stage_val):
            stage_text = str(stage_val).strip()
            if stage_text not in _ALLOWED_FAILURE_STAGES:
                allowed_csv = ", ".join(sorted(_ALLOWED_FAILURE_STAGES))
                raise ValueError(
                    f"Invalid failure_stage {stage_val!r}; "
                    f"expected one of: {allowed_csv}"
                )
            failure_stage = cast(FailureStage, stage_text)
        reason_val = row.get("failure_reason")
        failure_reason = None if _is_missing(reason_val) else str(reason_val)

        return cls(
            molecule=_optional_str_cell(row, "molecule"),
            smiles=_optional_str_cell(row, "smiles"),
            surface_id=_optional_str_cell(row, "surface_id"),
            placement_id=placement_id,
            descriptor=PlacementDescriptor.from_row(row, placement_index=placement_id),
            energy_adsorption=_parse_float_strict(
                _require_row_value(row, "energy_adsorption")
            ),
            energy_adslab=_parse_float_strict(_require_row_value(row, "energy_adslab")),
            energy_slab=_parse_float_strict(_require_row_value(row, "energy_slab")),
            energy_adsorbate=_parse_float_strict(
                _require_row_value(row, "energy_adsorbate")
            ),
            distance=_parse_float_strict(_require_row_value(row, "distance")),
            converged=converged,
            failure_stage=failure_stage,
            failure_reason=failure_reason,
            is_penalty_label=is_penalty_label,
            label_source=str(_require_row_value(row, "label_source")),
            context=ctx,
        )
