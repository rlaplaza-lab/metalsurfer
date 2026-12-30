"""Numeric features from :class:`PlacementRecord` for sklearn / Bayesian screening.

The feature vector is the initial-pose replay recipe: adsorbate COM
(``x``/``y``/``z`` from ``x_abs``/``y_abs``/``z_abs``), unit quaternion, and
conformer index. Those eight numbers fully describe a molecular initial pose
for regression / BO, independent of how the site was enumerated, and are
enough to rebuild a :class:`~metalsurfer.models.PlacementPose` via
:func:`placement_pose_from_features` then
:func:`~metalsurfer.placement.pose.generate_placement_from_pose`.

Site/orientation provenance (``site_index``, tilts, ``z_fraction``, …) and
variable-length ``fragment_positions`` are not features.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .._csv_coerce import (
    is_missing as _is_missing,
)
from .._csv_coerce import (
    parse_bool_strict as _parse_bool_strict,
)
from .._csv_coerce import (
    parse_int_strict as _parse_int_strict,
)
from .._utils import require_finite_float as _as_finite_float
from ..models import (
    MolecularOrientationType,
    PlacementDescriptor,
    PlacementPose,
    _coerce_orientation_type,
)
from ..placement.geometry import normalize_quaternions
from .schema import (
    _SPEC_PLACEHOLDER_TAG,
    PlacementRecord,
    _is_spec_placeholder,
    _require_conformer_index,
    require_unit_quaternion,
    validate_schema_version,
)

logger = logging.getLogger(__name__)

# Sklearn / BO column names. Absolute Cartesian COM is stored on the descriptor
# as ``x_abs``/``y_abs``/``z_abs`` and aliased here for spread_xyz / kernels.
FEATURE_NAMES = [
    "x",
    "y",
    "z",
    "conformer_index",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
]
FEATURE_ABS_COLUMNS: dict[str, str] = {
    "x": "x_abs",
    "y": "y_abs",
    "z": "z_abs",
}
_QUAT_FEATURE_NAMES = ("quat_w", "quat_x", "quat_y", "quat_z")
# PlacementPose requires z_fraction; Cartesian replay uses z_abs instead.
_REPLAY_Z_FRACTION = 0.5


def extract_descriptor_features(descriptor: PlacementDescriptor) -> dict[str, float]:
    """Extract the 8-D initial-pose feature block directly from a descriptor.

    Parameters
    ----------
    descriptor
        Materialized placement descriptor with absolute pose geometry.

    Returns
    -------
    dict[str, float]
        Mapping matching :data:`FEATURE_NAMES`.
    """
    if _is_spec_placeholder(descriptor):
        raise ValueError(
            "Cannot extract features from an unmaterialized spec_placeholder "
            "descriptor; materialize pose geometry first"
        )
    features: dict[str, float] = {
        name: _as_finite_float(getattr(descriptor, abs_name), abs_name)
        for name, abs_name in FEATURE_ABS_COLUMNS.items()
    }
    features["conformer_index"] = float(
        _require_conformer_index(descriptor.conformer_index)
    )
    quat = require_unit_quaternion(
        descriptor.quat_w,
        descriptor.quat_x,
        descriptor.quat_y,
        descriptor.quat_z,
    )
    for i, name in enumerate(_QUAT_FEATURE_NAMES):
        features[name] = float(quat[i])
    return features


def extract_features(record: PlacementRecord) -> dict[str, float]:
    """Extract the 8-D initial-pose feature block from a PlacementRecord.

    Parameters
    ----------
    record
        Placement record to extract features from.
    """
    return extract_descriptor_features(record.descriptor)


def placement_pose_from_features(
    row: Mapping[str, Any],
    *,
    placement_index: int = 0,
) -> PlacementPose:
    """Rebuild a :class:`~metalsurfer.models.PlacementPose` from FEATURE_NAMES.

    Only the 8-D feature block is required. Provenance fields that are not part
    of the BO vector (site index, tilts, …) are filled with replay placeholders
    (``site_index=-1``, default ``z_fraction``); molecular Cartesian replay uses
    COM + quaternion + conformer. If *row* carries ``orientation_type`` or
    ``initial_orientation_type``, it is forwarded onto the returned pose, and
    ``"dissociative"`` rows raise :class:`ValueError` so they cannot silently
    replay as intact bonded molecules.

    Parameters
    ----------
    row
        Mapping with FEATURE_NAMES keys (e.g. ``extract_features`` output).
    placement_index
        Placement index stored on the pose.
    """
    orientation_type: MolecularOrientationType | None = None
    raw_orient = row.get("orientation_type")
    if _is_missing(raw_orient):
        raw_orient = row.get("initial_orientation_type")
    if not _is_missing(raw_orient):
        coerced_orient = _coerce_orientation_type(str(raw_orient).strip())
        if coerced_orient == "dissociative":
            raise ValueError(
                "Cannot build a molecular PlacementPose from a 'dissociative' row; "
                "replay dissociative placements via PlacementRecord.to_placement_descriptor() "
                "and fragment_positions instead"
            )
        orientation_type = coerced_orient
    quat = require_unit_quaternion(
        row.get("quat_w"),
        row.get("quat_x"),
        row.get("quat_y"),
        row.get("quat_z"),
    )
    return PlacementPose(
        conformer_index=_require_conformer_index(row.get("conformer_index")),
        site_index=-1,
        site_type=None,
        placement_index=_parse_int_strict(placement_index),
        quat_w=float(quat[0]),
        quat_x=float(quat[1]),
        quat_y=float(quat[2]),
        quat_z=float(quat[3]),
        x_abs=_as_finite_float(row.get("x"), "x"),
        y_abs=_as_finite_float(row.get("y"), "y"),
        z_fraction=_REPLAY_Z_FRACTION,
        z_abs=_as_finite_float(row.get("z"), "z"),
        orientation_type=orientation_type,
    )


def _column_contains_bool(series: pd.Series) -> bool:
    """Return True if *series* has boolean dtype or contains Python/NumPy bools."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    if series.dtype == object:
        return any(isinstance(v, (bool, np.bool_)) for v in series)
    return False


def extract_features_from_dataset(
    df: pd.DataFrame,
    target_column: str = "energy_adsorption",
    exclude_penalty_labels: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract feature matrix X and target vector y from a dataset DataFrame.

    Every FEATURE_NAMES column must be finite (via ``x_abs``/``y_abs``/``z_abs``
    plus quaternion + conformer). Missing, non-finite, or zero-norm
    geometry/quaternion values raise; no identity-quaternion fallback is
    applied.

    Parameters
    ----------
    df : DataFrame
        Placement rows with absolute geometry columns (for example a campaign
        detailed CSV).
    target_column : str
        Column name for the regression target.
    exclude_penalty_labels : bool
        If True (default), exclude rows marked with ``is_penalty_label=True``
        so regression datasets use clean physical observations only.

    Returns
    -------
    X : DataFrame
        Feature matrix with named columns (FEATURE_NAMES).
    y : Series
        Target values.
    """
    if df.columns.has_duplicates:
        raise ValueError("Dataset contains duplicate column names")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not in dataset")
    if len(df) == 0:
        raise ValueError("Dataset is empty; cannot extract training features")
    if "schema_version" in df.columns:
        for sv in pd.unique(df["schema_version"]):
            validate_schema_version(sv)

    if exclude_penalty_labels and "is_penalty_label" in df.columns:
        penalty_col = df["is_penalty_label"]
        penalty_mask: np.ndarray
        if pd.api.types.is_bool_dtype(penalty_col.dtype):
            penalty_mask = penalty_col.to_numpy(dtype=bool, na_value=False)
        else:
            penalty_mask = np.array(
                [
                    False if _is_missing(val) else _parse_bool_strict(val)
                    for val in penalty_col
                ],
                dtype=bool,
            )
        df = df.loc[~penalty_mask]
        if len(df) == 0:
            raise ValueError(
                "Dataset is empty after excluding penalty labels; "
                "cannot extract training features"
            )

    for source_col in ("initial_site_source", "site_source"):
        if source_col in df.columns:
            col_vals = df[source_col].astype(str).str.strip()
            if bool((col_vals == _SPEC_PLACEHOLDER_TAG).any()):
                raise ValueError(
                    f"Dataset contains unmaterialized {_SPEC_PLACEHOLDER_TAG!r} rows "
                    f"in column '{source_col}'; cannot extract training features"
                )

    required_geometry_cols = (*FEATURE_ABS_COLUMNS.values(), "conformer_index")
    missing = [col for col in required_geometry_cols if col not in df.columns]
    if missing:
        missing_csv = ", ".join(missing)
        raise ValueError(
            "Dataset must contain strict geometric feature columns: "
            f"{missing_csv} missing"
        )
    missing_quat = [col for col in _QUAT_FEATURE_NAMES if col not in df.columns]
    if missing_quat:
        missing_csv = ", ".join(missing_quat)
        raise ValueError(
            f"Dataset must contain quaternion feature columns: {missing_csv} missing"
        )

    strict_cols = list(required_geometry_cols) + list(_QUAT_FEATURE_NAMES)
    for col in strict_cols:
        if _column_contains_bool(df[col]):
            raise ValueError(f"Dataset column '{col}' must not contain boolean values")
    if _column_contains_bool(df[target_column]):
        raise ValueError(
            f"Target column '{target_column}' must not contain boolean values"
        )

    values = (
        df.loc[:, strict_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )
    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Dataset contains missing/invalid/non-finite values in strict "
            f"feature columns ({', '.join(strict_cols)})"
        )

    n_abs = len(FEATURE_ABS_COLUMNS)
    conf_vals = values[:, n_abs]
    if np.any(conf_vals < 0.0) or not np.all(np.floor(conf_vals) == conf_vals):
        raise ValueError(
            "Dataset 'conformer_index' must contain non-negative integer values"
        )
    raw_quats = values[:, n_abs + 1 :]
    try:
        quat_values = normalize_quaternions(raw_quats, require_nonzero=True)
    except ValueError:
        raise ValueError(
            "Dataset contains zero-norm quaternions; no identity fallback"
        ) from None
    X = pd.DataFrame(
        {
            **{name: values[:, i] for i, name in enumerate(FEATURE_ABS_COLUMNS)},
            "conformer_index": conf_vals,
            "quat_w": quat_values[:, 0],
            "quat_x": quat_values[:, 1],
            "quat_y": quat_values[:, 2],
            "quat_z": quat_values[:, 3],
        },
        columns=FEATURE_NAMES,
        index=df.index,
    )
    y = pd.to_numeric(df[target_column], errors="coerce")
    if y.isna().any() or not np.all(np.isfinite(y.to_numpy(dtype=float))):
        raise ValueError(
            f"Dataset contains missing/non-finite values in target column "
            f"'{target_column}'"
        )

    logger.info("Extracted %d features from %d records", X.shape[1], len(X))
    return X, y
