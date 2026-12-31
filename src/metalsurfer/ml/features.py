"""Numeric pose features for sklearn / Bayesian screening.

The feature vector is the initial-pose recipe: adsorbate COM
(``x``/``y``/``z`` from ``x_abs``/``y_abs``/``z_abs``), unit quaternion, and
conformer index. Site/orientation provenance (``site_index``, tilts,
``z_fraction``, …) and variable-length ``fragment_positions`` are not features.
"""

from __future__ import annotations

import logging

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
from ..models import PlacementDescriptor
from ..placement.geometry import normalize_quaternions
from .schema import (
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
    features: dict[str, float] = {
        name: _as_finite_float(getattr(descriptor, abs_name), abs_name)
        for name, abs_name in FEATURE_ABS_COLUMNS.items()
    }
    conf_idx = _parse_int_strict(descriptor.conformer_index)
    if conf_idx < 0:
        raise ValueError(
            f"conformer_index must be >= 0, got {descriptor.conformer_index!r}"
        )
    features["conformer_index"] = float(conf_idx)
    quat = require_unit_quaternion(
        descriptor.quat_w,
        descriptor.quat_x,
        descriptor.quat_y,
        descriptor.quat_z,
    )
    for i, name in enumerate(_QUAT_FEATURE_NAMES):
        features[name] = float(quat[i])
    return features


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
