"""`PlacementRecord` and `ComputationContext` for binding-energy rows.

Units: Å, degrees, eV, eV/Å (forces).
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Literal, cast, get_args

import numpy as np

from .._csv_coerce import (
    is_missing as _is_missing,
)
from .._csv_coerce import (
    parse_bool_strict as _parse_bool_strict,
)
from .._csv_coerce import (
    parse_float_pair_strict as _parse_float_pair_strict,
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
from .._messages import missing_required_column
from .._numeric_defaults import (
    CONTACT_COVALENT_SCALE_DEFAULT,
    DEFAULT_DEVICE,
    DEFAULT_DISPERSION,
    DEFAULT_FMAX,
    DEFAULT_MODEL_NAME,
    DEFAULT_PLACEMENT_Z_RANGE,
    DEFAULT_PLANAR_Z_VARIANCE_THRESHOLD,
    DEFAULT_SEED,
    DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
    DEFAULT_STAGE1_STEPS,
    DEFAULT_STAGE2_STEPS,
    DEFAULT_SYMMETRY_TOLERANCE,
    DEFAULT_TASK_NAME,
    DEFAULT_TOP_LAYER_TOLERANCE,
    MIN_CONTACT_RATIO_DEFAULT,
    MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
)
from .._utils import is_finite_number as _is_finite_number
from ..config import AdsorptionConfig
from ..models import (
    INITIAL_PROVENANCE_COLUMN_MAP,
    PlacementDescriptor,
    PlacementSpec,
    ScreeningResult,
    _require_row_value,
)
from ..placement._constants import _QUATERNION_NORM_EPS
from ..placement.geometry import normalize_quaternion
from ..reporting import FailureStage

SCHEMA_VERSION = "3.2"
_ALLOWED_FAILURE_STAGES: frozenset[str] = frozenset(get_args(FailureStage))
_SPEC_PLACEHOLDER_TAG = "spec_placeholder"


def _round6(value: float) -> float:
    """Round *value* to 6 decimal places and collapse IEEE ``-0.0`` to ``0.0``."""
    return round(float(value), 6) + 0.0


def _require_finite_float(value: Any, field_name: str) -> float:
    """Validate that *value* is a finite non-boolean real number."""
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be a finite float, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return parsed


def _require_conformer_index(value: Any) -> int:
    """Validate that *value* is a non-negative integer conformer index."""
    idx = _parse_int_strict(value)
    if idx < 0:
        raise ValueError(f"conformer_index must be >= 0, got {value!r}")
    return idx


def _is_spec_placeholder(descriptor: PlacementDescriptor) -> bool:
    """Return True when *descriptor* carries an unmaterialized spec placeholder tag."""
    return (
        descriptor.site_source == _SPEC_PLACEHOLDER_TAG
        or descriptor.site_reference_frame == _SPEC_PLACEHOLDER_TAG
    )


@dataclass(frozen=True)
class _ContextField:
    name: str
    kind: Literal["str", "int", "float", "bool", "float_pair"]


# Order matches ComputationContext fields; settings_hash depends on it.
_CONTEXT_FIELDS: tuple[_ContextField, ...] = (
    _ContextField("model_name", "str"),
    _ContextField("task_name", "str"),
    _ContextField("dispersion", "str"),
    _ContextField("material_type", "str"),
    _ContextField("fmax", "float"),
    _ContextField("stage1_steps", "int"),
    _ContextField("stage2_steps", "int"),
    _ContextField("device", "str"),
    _ContextField("seed", "int"),
    _ContextField("placement_z_range", "float_pair"),
    _ContextField("placement_z_scale_by_covalent_radius", "bool"),
    _ContextField("min_initial_distance", "float"),
    _ContextField("min_contact_ratio", "float"),
    _ContextField("contact_covalent_scale", "float"),
    _ContextField("top_layer_tolerance", "float"),
    _ContextField("symmetry_tolerance", "float"),
    _ContextField("site_equivalence_tolerance", "float"),
    _ContextField("planar_z_variance_threshold", "float"),
)


def _context_cell(row: dict[str, Any], spec: _ContextField) -> Any:
    """Read one ``ctx_*`` cell.

    ``dispersion="none"`` is a real setting. The shared missing-token list
    treats the word ``none`` as an empty cell, so this column is exempt.
    """
    key = f"ctx_{spec.name}"
    if spec.name == "dispersion":
        if key not in row:
            raise ValueError(missing_required_column(key))
        value = row[key]
        if value is None or str(value).strip() == "":
            raise ValueError(missing_required_column(key))
        return value
    return _require_row_value(row, key)


def _parse_context_field(spec: _ContextField, value: Any) -> Any:
    """Coerce a required CSV ``ctx_*`` cell into a ComputationContext field value."""
    if spec.kind == "str":
        return str(value)
    if spec.kind == "int":
        return _parse_int_strict(value)
    if spec.kind == "float":
        return _parse_float_strict(value)
    if spec.kind == "bool":
        return _parse_bool_strict(value)
    return _parse_float_pair_strict(value)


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
    quat_w = _require_finite_float(descriptor.quat_w, "quat_w")
    quat_x = _require_finite_float(descriptor.quat_x, "quat_x")
    quat_y = _require_finite_float(descriptor.quat_y, "quat_y")
    quat_z = _require_finite_float(descriptor.quat_z, "quat_z")
    q_norm = math.sqrt(
        quat_w * quat_w + quat_x * quat_x + quat_y * quat_y + quat_z * quat_z
    )
    if q_norm < _QUATERNION_NORM_EPS:
        raise ValueError(
            "PlacementDescriptor quaternion must have non-zero norm; "
            "no identity fallback"
        )
    x_abs = _require_finite_float(descriptor.x_abs, "x_abs")
    y_abs = _require_finite_float(descriptor.y_abs, "y_abs")
    surface_ref_z_abs = _require_finite_float(
        descriptor.surface_ref_z_abs, "surface_ref_z_abs"
    )
    z_abs = _require_finite_float(descriptor.z_abs, "z_abs")
    return (
        quat_w,
        quat_x,
        quat_y,
        quat_z,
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
        else 0.0
    )
    site_xy_frac_b = (
        _require_finite_float(descriptor.site_xy_frac_b, "site_xy_frac_b")
        if descriptor.site_xy_frac_b is not None
        else 0.0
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
    return PlacementDescriptor(
        conformer_index=conformer_index,
        orientation_type=descriptor.orientation_type,
        face_flip=descriptor.face_flip,
        en_atom_index=descriptor.en_atom_index,
        site_index=descriptor.site_index,
        site_type=descriptor.site_type,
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
        shape=descriptor.shape,
        slab_indices=descriptor.slab_indices,
        placement_mode_resolved=descriptor.placement_mode_resolved,
        site_source=descriptor.site_source,
        site_reference_frame=descriptor.site_reference_frame,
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
        site_source="spec_placeholder",
        site_reference_frame="global_top_layer",
        site_xy_frac_a=0.0,
        site_xy_frac_b=0.0,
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
    stage1_steps: int = DEFAULT_STAGE1_STEPS
    stage2_steps: int = DEFAULT_STAGE2_STEPS
    device: str = DEFAULT_DEVICE
    seed: int = DEFAULT_SEED
    placement_z_range: tuple[float, float] = DEFAULT_PLACEMENT_Z_RANGE
    placement_z_scale_by_covalent_radius: bool = True
    min_initial_distance: float = MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    min_contact_ratio: float = MIN_CONTACT_RATIO_DEFAULT
    contact_covalent_scale: float = CONTACT_COVALENT_SCALE_DEFAULT
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE
    symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE
    site_equivalence_tolerance: float = DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    planar_z_variance_threshold: float = DEFAULT_PLANAR_Z_VARIANCE_THRESHOLD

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
        d = asdict(self)
        d["placement_z_range"] = list(d["placement_z_range"])
        return d

    def settings_hash(self) -> str:
        """Deterministic hash of computation settings (first 12 hex chars)."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def to_config(self) -> AdsorptionConfig:
        """Build an AdsorptionConfig matching this computation context."""
        return AdsorptionConfig(
            **{
                spec.name: getattr(self, spec.name)
                for spec in _CONTEXT_FIELDS
                if spec.name != "material_type"
            }
        )


_LEAN_DEFAULT_HASH_TO_MATERIAL: dict[str, str] = {
    ComputationContext(material_type=mt).settings_hash(): mt
    for mt in ("slab", "nanoparticle", "porous")
}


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
    and ``schema_version`` only. Rich mode adds full ``ctx_*`` settings and
    ``reference_optimization_steps``.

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
    row: dict[str, Any] = {
        "context_hash": ctx.settings_hash(),
        "schema_version": SCHEMA_VERSION,
    }
    if include_provenance:
        row.update({f"ctx_{k}": v for k, v in ctx.to_dict().items()})
        row["reference_optimization_steps"] = config.reference_optimization_steps
    return row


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
        """Canonicalize quaternion representation for deterministic records."""
        self.descriptor = _normalized_descriptor(
            self.descriptor, placement_index=self.placement_id
        )
        q = normalize_quaternion(
            np.array(
                [
                    self.descriptor.quat_w,
                    self.descriptor.quat_x,
                    self.descriptor.quat_y,
                    self.descriptor.quat_z,
                ],
                dtype=float,
            )
        )
        self.descriptor.quat_w = float(q[0])
        self.descriptor.quat_x = float(q[1])
        self.descriptor.quat_y = float(q[2])
        self.descriptor.quat_z = float(q[3])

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
        required_fields = {
            "x_abs": d.x_abs,
            "y_abs": d.y_abs,
            "z_abs": d.z_abs,
            "surface_ref_z_abs": d.surface_ref_z_abs,
            "quat_w": d.quat_w,
            "quat_x": d.quat_x,
            "quat_y": d.quat_y,
            "quat_z": d.quat_z,
        }
        missing = [
            name
            for name, value in required_fields.items()
            if isinstance(value, (bool, np.bool_)) or not _is_finite_number(value)
        ]
        if missing:
            missing_csv = ", ".join(missing)
            raise ValueError(
                "PlacementRecord is missing finite deterministic geometry fields: "
                f"{missing_csv}"
            )
        _require_conformer_index(d.conformer_index)
        _require_finite_float(d.x, "x")
        _require_finite_float(d.y, "y")
        _require_finite_float(d.z_offset, "z_offset")
        qw = float(cast(float, d.quat_w))
        qx = float(cast(float, d.quat_x))
        qy = float(cast(float, d.quat_y))
        qz = float(cast(float, d.quat_z))
        if math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) < _QUATERNION_NORM_EPS:
            raise ValueError(
                "PlacementRecord quaternion must have non-zero norm; "
                "no identity fallback"
            )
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
            converged=True,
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
            descriptor=_normalized_descriptor(descriptor, placement_index=pid),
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
        q = normalize_quaternion(
            np.array([quat_w, quat_x, quat_y, quat_z], dtype=float)
        )
        rqw = _round6(float(q[0]))
        rqx = _round6(float(q[1]))
        rqy = _round6(float(q[2]))
        rqz = _round6(float(q[3]))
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
        return hashlib.sha256(blob).hexdigest()[:16]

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
            "schema_version": SCHEMA_VERSION,
            "context_hash": context_hash,
        }
        if include_provenance:
            for key, value in self.context.to_dict().items():
                row[f"ctx_{key}"] = value
        return row

    @classmethod
    def from_flat_dict(cls, row: dict[str, Any]) -> "PlacementRecord":
        """Reconstruct a PlacementRecord from a flattened dict (e.g. CSV row).

        Lean rows (no ``ctx_*`` / ``initial_*``) require pose, energies, and
        identity columns; ``context_hash`` must match a default
        :class:`ComputationContext` when present. Rich rows require the full
        ``ctx_*`` and ``initial_*`` sets.

        Parameters
        ----------
        row
            Flat dictionary representing a placement record.
        """
        schema_version = row.get("schema_version")
        if not _is_missing(schema_version) and str(schema_version) != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {schema_version!r}; "
                f"expected {SCHEMA_VERSION!r}"
            )

        has_ctx_columns = any(
            isinstance(key, str) and key.startswith("ctx_") for key in row
        )
        has_initial_columns = any(
            isinstance(key, str) and key.startswith("initial_") for key in row
        )
        rich = has_ctx_columns or has_initial_columns

        ctx_field_names = tuple(f.name for f in dataclass_fields(ComputationContext))
        if rich:
            missing_ctx = [
                f"ctx_{name}" for name in ctx_field_names if f"ctx_{name}" not in row
            ]
            missing_initial = [
                col for col in INITIAL_PROVENANCE_COLUMN_MAP.values() if col not in row
            ]
            if missing_ctx or missing_initial:
                parts = []
                if missing_ctx:
                    parts.append("ctx_*: " + ", ".join(sorted(missing_ctx)))
                if missing_initial:
                    parts.append("initial_*: " + ", ".join(sorted(missing_initial)))
                raise ValueError("Rich CSV row incomplete; missing " + "; ".join(parts))
            ctx = ComputationContext(
                **{
                    spec.name: _parse_context_field(spec, _context_cell(row, spec))
                    for spec in _CONTEXT_FIELDS
                }
            )
            row_hash = row.get("context_hash")
            if not _is_missing(row_hash):
                reconstructed = ctx.settings_hash()
                if str(row_hash) != reconstructed:
                    raise ValueError(
                        "context_hash does not match reconstructed ComputationContext "
                        f"(row={row_hash!r}, reconstructed={reconstructed!r})"
                    )
        else:
            row_hash = row.get("context_hash")
            if not _is_missing(row_hash):
                matched_material = _LEAN_DEFAULT_HASH_TO_MATERIAL.get(str(row_hash))
                if matched_material is None:
                    expected = ", ".join(sorted(_LEAN_DEFAULT_HASH_TO_MATERIAL))
                    raise ValueError(
                        "Lean CSV row cannot reconstruct ComputationContext: "
                        f"context_hash={row_hash!r} does not match any default "
                        f"material context ({expected}). Export with include_provenance/"
                        "export_placement_provenance=True to preserve ctx_* columns."
                    )
                ctx = ComputationContext(material_type=matched_material)
            else:
                ctx = ComputationContext(material_type="slab")

        placement_id = _parse_int_strict(_require_row_value(row, "placement_id"))
        converged = (
            True
            if "converged" not in row or _is_missing(row.get("converged"))
            else _parse_bool_strict(row["converged"])
        )
        is_penalty_label = (
            False
            if "is_penalty_label" not in row or _is_missing(row.get("is_penalty_label"))
            else _parse_bool_strict(row["is_penalty_label"])
        )
        failure_stage: FailureStage | None = None
        if "failure_stage" in row and not _is_missing(row.get("failure_stage")):
            stage_text = str(row["failure_stage"]).strip()
            if stage_text not in _ALLOWED_FAILURE_STAGES:
                allowed_csv = ", ".join(sorted(_ALLOWED_FAILURE_STAGES))
                raise ValueError(
                    f"Invalid failure_stage {row['failure_stage']!r}; "
                    f"expected one of: {allowed_csv}"
                )
            failure_stage = cast(FailureStage, stage_text)

        return cls(
            molecule=str(_require_row_key(row, "molecule") or ""),
            smiles=str(_require_row_key(row, "smiles") or ""),
            surface_id=str(_require_row_key(row, "surface_id") or ""),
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
            failure_reason=(
                str(row["failure_reason"])
                if "failure_reason" in row
                and not _is_missing(row.get("failure_reason"))
                else None
            ),
            is_penalty_label=is_penalty_label,
            label_source=str(_require_row_value(row, "label_source")),
            context=ctx,
        )
