"""Tests for metalsurfer.ml features, schema, and surrogate builders."""

from dataclasses import fields as dataclass_fields
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from metalsurfer import _numeric_defaults as numeric_defaults
from metalsurfer import ml as ml_package
from metalsurfer.config import AdsorptionConfig
from metalsurfer.ml import ComputationContext as PublicComputationContext
from metalsurfer.ml.bayesian.acquisition import _improvement_scores
from metalsurfer.ml.features import (
    FEATURE_NAMES,
    extract_descriptor_features,
    extract_features_from_dataset,
)
from metalsurfer.ml.regression import (
    _build_estimator,
    _PoseMetricScaler,
    _sanitize_sample_weight,
)
from metalsurfer.ml.schema import (
    _CONTEXT_FIELDS,
    SCHEMA_VERSION,
    ComputationContext,
    config_to_context_row,
    require_unit_quaternion,
    validate_schema_version,
)
from tests.conftest import make_placement_descriptor
from tests.factories import make_random_dataset_df

_DEFAULT_SLAB_SETTINGS_HASH = "847460d02151"


def test_schema_version_is_4_0():
    assert SCHEMA_VERSION == "4.0"


def test_ml_package_exports():
    """Public ml package exports only active schema/feature symbols."""
    assert PublicComputationContext is ComputationContext
    assert set(ml_package.__all__) == {
        "ComputationContext",
        "FEATURE_ABS_COLUMNS",
        "FEATURE_NAMES",
        "extract_features_from_dataset",
    }


def test_computation_context_defaults_match_numeric_defaults():
    ctx = ComputationContext(material_type="slab")
    assert (
        ctx.min_initial_distance
        == numeric_defaults.MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    )
    assert ctx.contact_covalent_scale == numeric_defaults.CONTACT_COVALENT_SCALE_DEFAULT
    assert ctx.min_contact_ratio == numeric_defaults.MIN_CONTACT_RATIO_DEFAULT
    assert ctx.symmetry_tolerance == numeric_defaults.DEFAULT_SYMMETRY_TOLERANCE
    assert (
        ctx.site_equivalence_tolerance
        == numeric_defaults.DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    )
    assert ctx.relaxation_steps == numeric_defaults.DEFAULT_RELAXATION_STEPS
    assert ctx.top_layer_tolerance == numeric_defaults.DEFAULT_TOP_LAYER_TOLERANCE
    lean_ctx_row = config_to_context_row(AdsorptionConfig(), material_type="slab")
    assert lean_ctx_row["context_hash"] == ctx.settings_hash()
    assert lean_ctx_row["schema_version"] == SCHEMA_VERSION


# ── Schema tests ──


class TestComputationContext:
    def test_context_fields_match_dataclass(self):
        assert tuple(f.name for f in dataclass_fields(ComputationContext)) == tuple(
            spec.name for spec in _CONTEXT_FIELDS
        )

    def test_default_settings_hash_pinned(self):
        actual = ComputationContext(material_type="slab").settings_hash()
        assert actual == _DEFAULT_SLAB_SETTINGS_HASH, (
            f"Default ComputationContext.settings_hash() drifted to {actual!r}; "
            "changing default context serialization requires bumping SCHEMA_VERSION."
        )

    def test_from_config(self):
        config = AdsorptionConfig(model_name="test-model", fmax=0.03, seed=123)
        ctx = ComputationContext.from_config(config, material_type="slab")
        assert ctx.model_name == "test-model"
        assert ctx.task_name == "oc25"
        assert ctx.dispersion == "none"
        assert ctx.fmax == 0.03
        assert ctx.seed == 123

        custom = ComputationContext.from_config(
            AdsorptionConfig(model_name="test-model", task_name="oc20"),
            material_type="slab",
        )
        assert custom.task_name == "oc20"

    def test_settings_hash_deterministic(self):
        ctx1 = ComputationContext(material_type="slab")
        ctx2 = ComputationContext(material_type="slab")
        assert ctx1.settings_hash() == ctx2.settings_hash()

    @pytest.mark.parametrize(
        "kwargs_a, kwargs_b",
        [
            ({"model_name": "a"}, {"model_name": "b"}),
            ({"task_name": "oc20"}, {"task_name": "oc25"}),
            (
                {"dispersion": "none"},
                {"model_name": "uma-s-1p2", "task_name": "omat", "dispersion": "d3"},
            ),
        ],
    )
    def test_settings_hash_changes(self, kwargs_a, kwargs_b):
        ctx1 = ComputationContext(material_type="slab", **kwargs_a)
        ctx2 = ComputationContext(material_type="slab", **kwargs_b)
        assert ctx1.settings_hash() != ctx2.settings_hash()

    def test_to_dict_roundtrip(self):
        ctx = ComputationContext(fmax=0.02, seed=99, material_type="slab")
        d = ctx.to_dict()
        assert d["fmax"] == 0.02
        assert d["seed"] == 99
        assert d["relaxation_steps"] == 200

    def test_validation_guards(self):
        with pytest.raises(ValueError, match="Invalid material_type"):
            ComputationContext(material_type="bogus")
        with pytest.raises(ValueError, match="non-empty string"):
            ComputationContext(model_name="   ", material_type="slab")


# ── Feature tests ──


class TestFeatureExtraction:
    def test_descriptor_feature_count_and_names(self):
        desc = make_placement_descriptor()
        features = extract_descriptor_features(desc)
        assert list(features.keys()) == list(FEATURE_NAMES)
        assert len(features) == 8
        assert {"x", "y", "z", "conformer_index"} <= set(features)

    def test_quaternion_normalization_and_sign_invariance(self):
        desc = make_placement_descriptor(quat_w=2.0, quat_x=2.0, quat_y=2.0, quat_z=2.0)
        features = extract_descriptor_features(desc)
        for k in ("quat_w", "quat_x", "quat_y", "quat_z"):
            assert abs(features[k] - 0.5) < 1e-8

        d1 = make_placement_descriptor(quat_w=0.5, quat_x=0.5, quat_y=0.5, quat_z=0.5)
        d2 = make_placement_descriptor(
            quat_w=-0.5, quat_x=-0.5, quat_y=-0.5, quat_z=-0.5
        )
        assert extract_descriptor_features(d1) == extract_descriptor_features(d2)

        w0_a = make_placement_descriptor(quat_w=0.0, quat_x=1.0, quat_y=0.0, quat_z=0.0)
        w0_b = make_placement_descriptor(
            quat_w=0.0, quat_x=-1.0, quat_y=0.0, quat_z=0.0
        )
        assert extract_descriptor_features(w0_a) == extract_descriptor_features(w0_b)

    def test_non_geometric_descriptor_fields_not_encoded(self):
        da = make_placement_descriptor(
            orientation_type="parallel", site_type="bridge", face_flip=False
        )
        db = make_placement_descriptor(
            orientation_type="upright", site_type="atop", face_flip=True
        )
        fa = extract_descriptor_features(da)
        fb = extract_descriptor_features(db)
        assert fa == fb

    def test_descriptor_features_use_absolute_geometry_only(self):
        desc = make_placement_descriptor(
            x=99.0, y=88.0, z_offset=77.0, x_abs=1.25, y_abs=-2.5, z_abs=3.75
        )
        features = extract_descriptor_features(desc)
        assert (features["x"], features["y"], features["z"]) == (1.25, -2.5, 3.75)

    def test_descriptor_features_reject_invalid_quaternion_or_conformer(self):
        bad_q = make_placement_descriptor(quat_w=None)
        with pytest.raises(ValueError, match="quat_w must be a number"):
            extract_descriptor_features(bad_q)
        zero_q = make_placement_descriptor(
            quat_w=0.0, quat_x=0.0, quat_y=0.0, quat_z=0.0
        )
        with pytest.raises(ValueError, match="non-zero norm"):
            extract_descriptor_features(zero_q)
        bad_conf = make_placement_descriptor(conformer_index=-1)
        with pytest.raises(ValueError, match="conformer_index"):
            extract_descriptor_features(bad_conf)

    def test_extract_from_dataset(self):
        df = make_random_dataset_df(20)
        X, y = extract_features_from_dataset(df)
        assert X.shape == (20, 8)
        assert len(y) == 20
        assert list(X.columns) == list(FEATURE_NAMES)

    def test_extract_from_dataset_preserves_dataframe_index(self):
        df = make_random_dataset_df(5)
        df.index = [10, 20, 30, 40, 50]
        X, y = extract_features_from_dataset(df)
        assert X.index.equals(y.index)
        assert X.index.equals(df.index)
        assigned = X.assign(target=y)["target"]
        assert assigned.tolist() == y.tolist()

    def test_extract_from_dataset_requires_absolute_geometry_columns(self):
        df = make_random_dataset_df(4).drop(columns=["x_abs", "y_abs", "z_abs"])
        with pytest.raises(ValueError, match="strict geometric feature columns"):
            extract_features_from_dataset(df)

    def test_extract_from_dataset_rejects_empty_or_nonfinite_targets(self):
        df = make_random_dataset_df(3)
        with pytest.raises(ValueError, match="empty"):
            extract_features_from_dataset(df.iloc[0:0].copy())
        bad = df.copy()
        bad.loc[0, "energy_adsorption"] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            extract_features_from_dataset(bad)
        bad2 = df.copy()
        bad2.loc[1, "energy_adsorption"] = float("inf")
        with pytest.raises(ValueError, match="non-finite"):
            extract_features_from_dataset(bad2)

    def test_extract_from_dataset_rejects_nonfinite_quaternion(self):
        df = make_random_dataset_df(3)
        df.loc[0, "quat_w"] = float("nan")
        with pytest.raises(ValueError, match="strict feature columns"):
            extract_features_from_dataset(df)


# ── Estimator construction ──


class TestBuildEstimator:
    def test_invalid_model_type(self):
        with pytest.raises(ValueError, match="Unknown model_type"):
            _build_estimator(cast(Any, "invalid"))


class TestAcquisitionMinimization:
    """LCB / EI / PI for minimisation (lower binding energy is better)."""

    @pytest.mark.parametrize(
        ("mu", "f_best"),
        [
            ([-1.0], -3.0),
            ([-3.0], -1.0),
            ([1.0, 2.0, -0.5], 0.0),
        ],
    )
    def test_ei_scores_sigma_zero_ranks_by_negative_mu(self, mu, f_best):
        mu_arr = np.array(mu, dtype=float)
        sig = np.zeros_like(mu_arr)
        out, _ = _improvement_scores(
            "ei", mu_arr, sig, f_best, numeric_defaults.ACQUISITION_XI_DEFAULT
        )
        assert_allclose(out, -mu_arr, atol=1e-5)

    def test_pi_scores_sigma_zero(self):
        mu = np.array([-2.0, 0.0])
        sig = np.array([0.0, 0.0])
        out, _ = _improvement_scores(
            "pi", mu, sig, -1.0, numeric_defaults.ACQUISITION_XI_DEFAULT
        )
        assert_allclose(out, -mu)
        assert out[0] > out[1]

    def test_ei_matches_analytic_normal(self):
        mu = np.array([0.5])
        sig = np.array([1.0])
        f_best = 0.0
        xi = 0.0
        imp = f_best - mu - xi
        z = imp / sig
        expected = imp * stats.norm.cdf(z) + sig * stats.norm.pdf(z)
        out, used_log = _improvement_scores("ei", mu, sig, f_best, xi)
        assert used_log is False
        assert_allclose(out, expected)

    def test_mixed_sigma_pi_stays_in_unit_interval(self):
        mu = np.array([-1.5, -0.2, -2.0, -0.8])
        sig = np.array([0.0, 0.3, 0.0, 0.25])
        f_best = -1.0
        out, _ = _improvement_scores("pi", mu, sig, f_best, 0.0)
        expected = np.array(
            [
                1.0,
                stats.norm.cdf((f_best - mu[1]) / sig[1]),
                1.0,
                stats.norm.cdf((f_best - mu[3]) / sig[3]),
            ]
        )
        assert_allclose(out, expected)
        assert 0.0 < out[1] < out[3] < out[0] == out[2] == 1.0

    def test_mixed_sigma_worse_zero_sigma_does_not_beat_better_uncertain(self):
        mu = np.array([-0.1, -1.8])
        sig = np.array([0.0, 0.4])
        ei, _ = _improvement_scores("ei", mu, sig, -1.0, 0.0)
        pi, _ = _improvement_scores("pi", mu, sig, -1.0, 0.0)
        assert int(np.argmax(ei)) == 1
        assert int(np.argmax(pi)) == 1
        assert ei[0] == pytest.approx(0.0)
        assert pi[0] == pytest.approx(0.0)


def test_extract_features_from_dataset_excludes_penalty_labels_by_default():
    df = make_random_dataset_df(6)
    df["is_penalty_label"] = [False, True, False, False, True, False]

    X_clean, y_clean = extract_features_from_dataset(df)
    assert len(X_clean) == 4
    assert list(X_clean.index) == [0, 2, 3, 5]
    assert list(y_clean.index) == [0, 2, 3, 5]

    X_all, y_all = extract_features_from_dataset(df, exclude_penalty_labels=False)
    assert len(X_all) == 6
    assert len(y_all) == 6


def test_pose_metric_scaler_antipodal_invariance_chordal_norm_and_noise_floor():
    thetas = [0.0, np.pi / 6.0, np.pi / 2.0, 2.0 * np.pi / 3.0, np.pi]
    rows = []
    for i, th in enumerate(thetas):
        rows.append(
            {
                "x": float(i),
                "y": float(-i),
                "z": 2.5,  # flat z column exercises variance floor
                "conformer_index": 0.0,
                "quat_w": float(np.cos(th / 2.0)),
                "quat_x": 1e-17 * ((-1.0) ** i),  # 1e-17 roundoff noise
                "quat_y": 1e-17 * i,
                "quat_z": float(np.sin(th / 2.0)),
            }
        )
    X_q = pd.DataFrame(rows, columns=FEATURE_NAMES)
    X_neg_q = X_q.copy()
    for col in ("quat_w", "quat_x", "quat_y", "quat_z"):
        X_neg_q[col] = -X_neg_q[col]

    scaler = _PoseMetricScaler().fit(X_q)
    Z_pos = scaler.transform(X_q)
    Z_neg = scaler.transform(X_neg_q)
    assert Z_pos.shape == (len(thetas), 13)
    assert np.all(np.isfinite(Z_pos))
    assert_allclose(Z_pos, Z_neg, atol=1e-15, rtol=0.0)

    # Identical leading coordinates isolate SO(3) chordal norm sqrt(2)*sin(theta/2).
    X_same_xyz = X_q.copy()
    X_same_xyz["x"] = 0.0
    X_same_xyz["y"] = 0.0
    X_same_xyz["quat_x"] = 0.0
    X_same_xyz["quat_y"] = 0.0
    Z_rot = scaler.transform(X_same_xyz)
    for idx, th in enumerate(thetas):
        chord = float(np.linalg.norm(Z_rot[idx] - Z_rot[0]))
        assert chord == pytest.approx(np.sqrt(2.0) * np.sin(th / 2.0), abs=1e-14)

    # Non-pose 3-column input falls back to variance-floored standardization.
    X_3d = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0], "y": [5.0, 5.0, 5.0], "z": [1.0, 2.0, 3.0]}
    )
    Z_3d = _PoseMetricScaler().fit_transform(X_3d)
    assert Z_3d.shape == (3, 3)
    assert_allclose(Z_3d[:, 1], 0.0, atol=1e-15)


def test_pi_and_ei_deep_tail_strict_ordering_and_nonfinite_f_best():
    f_best = -5.0
    mu = np.array([-0.8, -1.0, -0.9, -1.1])
    sigma = np.full_like(mu, 0.1)

    pi, pi_log = _improvement_scores("pi", mu, sigma, f_best, 0.0)
    ei, ei_log = _improvement_scores("ei", mu, sigma, f_best, 0.0)
    assert pi_log is True and ei_log is True
    assert np.all(np.isfinite(pi))
    assert np.all(np.isfinite(ei))
    assert list(np.argsort(-pi)) == [3, 1, 2, 0]
    assert list(np.argsort(-ei)) == [3, 1, 2, 0]
    assert len(set(pi.tolist())) == 4
    assert len(set(ei.tolist())) == 4

    for bad_f_best in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="f_best must be finite"):
            _improvement_scores("pi", mu, sigma, bad_f_best, 0.0)
        with pytest.raises(ValueError, match="f_best must be finite"):
            _improvement_scores("ei", mu, sigma, bad_f_best, 0.0)


def test_pi_and_ei_mixed_plausible_and_deep_tail_no_tie():
    mu = np.array([100.0, 0.5, 60.0])
    sigma = np.array([0.01, 0.5, 0.01])
    ei, _ = _improvement_scores("ei", mu, sigma, 0.0, 0.0)
    pi, _ = _improvement_scores("pi", mu, sigma, 0.0, 0.0)
    assert list(np.argsort(-ei)) == [1, 2, 0]
    assert list(np.argsort(-pi)) == [1, 2, 0]
    assert ei[2] > ei[0]
    assert pi[2] > pi[0]


def test_extract_features_from_dataset_nullable_boolean_penalty_column():
    df = make_random_dataset_df(4)
    df["is_penalty_label"] = pd.Series(
        [False, pd.NA, True, False], dtype="boolean", index=df.index
    )
    X_clean, y_clean = extract_features_from_dataset(df)
    assert list(X_clean.index) == [0, 1, 3]
    assert list(y_clean.index) == [0, 1, 3]


def test_pose_metric_scaler_flat_noise_uses_unit_scale_and_tree_kind_validated():
    from metalsurfer.ml.regression import tree_regressor_for_bayesian_surrogate

    X = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": [2.5, 2.5 + 1e-16, 2.5 - 1e-16, 2.5],
            "z": [0.0, 0.0, 0.0, 0.0],
        }
    )
    scaler = _PoseMetricScaler().fit(X)
    assert scaler.scale_[1] == pytest.approx(1.0)
    assert scaler.scale_[2] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Unknown tree surrogate kind"):
        tree_regressor_for_bayesian_surrogate(
            "bogus",  # type: ignore[arg-type]
            n_estimators=5,
            random_state=0,
        )


def test_require_unit_quaternion_and_pose_scaler_column_alignment_and_weights():
    q = require_unit_quaternion(-2.0, 0.0, 0.0, 0.0)
    assert_allclose(q, [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero norm"):
        require_unit_quaternion(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="quat_w must be a number"):
        require_unit_quaternion(None, 0.0, 0.0, 0.0)

    X = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0],
            "y": [10.0, 20.0, 30.0],
            "z": [2.0, 2.5, 3.0],
        }
    )
    scaler = _PoseMetricScaler().fit(X)
    assert list(scaler.feature_names_in_) == ["x", "y", "z"]
    assert_allclose(scaler.transform(X[["z", "x", "y"]]), scaler.transform(X))
    with pytest.raises(ValueError, match="Missing required feature columns"):
        scaler.transform(X[["x", "y"]])
    with pytest.raises(ValueError, match="Expected 3 feature columns"):
        scaler.transform(X.assign(extra=1.0))

    with pytest.raises(ValueError, match="finite values"):
        _PoseMetricScaler().fit(X, sample_weight=np.array([1.0, float("nan"), 1.0]))
    with pytest.raises(ValueError, match="length"):
        _sanitize_sample_weight(np.array([1.0, 2.0]), 3)
    with pytest.raises(ValueError, match="non-negative"):
        _sanitize_sample_weight(np.array([1.0, -1.0, 1.0]), 3)
    with pytest.raises(ValueError, match="positive"):
        _sanitize_sample_weight(np.array([0.0, 0.0, 0.0]), 3)


def test_pose_scaler_quats_floor_nan_parity():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(10, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    df = pd.DataFrame(
        np.hstack([rng.uniform(0.0, 5.0, size=(10, 4)), q]), columns=list(FEATURE_NAMES)
    )
    f0, f1, f2, f3 = FEATURE_NAMES[:4]
    df_perm = df[["quat_z", f0, "quat_w", f1, "quat_x", f2, "quat_y", f3]]
    scaler = _PoseMetricScaler().fit(df_perm)
    assert scaler.has_pose_quat_
    df_flip = df_perm.copy()
    for qcol in ("quat_w", "quat_x", "quat_y", "quat_z"):
        df_flip[qcol] = -df_flip[qcol]
    assert_allclose(scaler.transform(df_perm), scaler.transform(df_flip), atol=1e-12)
    assert _PoseMetricScaler().fit(pd.DataFrame({"z": [0.0, 0.018]})).scale_[
        0
    ] == pytest.approx(0.01)
    assert _PoseMetricScaler().fit(pd.DataFrame({"z": [0.0, 0.022]})).scale_[
        0
    ] == pytest.approx(0.011)

    arr = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [np.nan, 0.0, 1.0, 0.0, np.nan, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    s_df = _PoseMetricScaler().fit(pd.DataFrame(arr, columns=list(FEATURE_NAMES)))
    s_arr = _PoseMetricScaler().fit(arr)
    assert s_df.has_pose_quat_ is True
    assert s_arr.has_pose_quat_ is False
    assert s_df.transform(pd.DataFrame(arr[:2], columns=list(FEATURE_NAMES))).shape == (
        2,
        13,
    )
    assert s_arr.transform(arr[:2]).shape == (2, 8)


def test_computation_context_coerces_int_float_fields_and_quat_overflow():
    """AdsorptionConfig(fmax=1) and fmax=1.0 produce identical settings_hash."""
    ctx_int = ComputationContext.from_config(
        AdsorptionConfig(fmax=1, max_force_convergence=1.0), material_type="slab"
    )
    ctx_flt = ComputationContext.from_config(
        AdsorptionConfig(fmax=1.0, max_force_convergence=1.0), material_type="slab"
    )
    assert isinstance(ctx_int.fmax, float)
    assert ctx_int.settings_hash() == ctx_flt.settings_hash()

    import warnings

    from metalsurfer.ml.regression import _quat_to_half_rotmat_vec

    with pytest.raises(ValueError, match="non-zero norm"):
        _quat_to_half_rotmat_vec(np.array([[0.0, 0.0, 0.0, 0.0]], dtype=float))
    rot180 = _quat_to_half_rotmat_vec(np.array([[0.0, 1e200, 0.0, 0.0]], dtype=float))
    assert_allclose(rot180, [[0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, -0.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        inf_out = _quat_to_half_rotmat_vec(
            np.array([[np.inf, 0.0, 0.0, 0.0]], dtype=float)
        )
    assert np.all(np.isnan(inf_out))


def test_extract_features_and_pose_scaler_strict_error_guards():
    base = pd.DataFrame(
        {
            "x_abs": [1.0, 2.0],
            "y_abs": [0.5, 1.5],
            "z_abs": [7.0, 8.0],
            "conformer_index": [0, 1],
            "quat_w": [1.0, 0.0],
            "quat_x": [0.0, 1.0],
            "quat_y": [0.0, 0.0],
            "quat_z": [0.0, 0.0],
            "energy_adsorption": [-1.2, -0.8],
        }
    )

    with pytest.raises(ValueError, match="duplicate column"):
        extract_features_from_dataset(pd.concat([base, base[["x_abs"]]], axis=1))
    with pytest.raises(ValueError, match="not in dataset"):
        extract_features_from_dataset(base.drop(columns=["energy_adsorption"]))
    with pytest.raises(ValueError, match="quaternion feature columns"):
        extract_features_from_dataset(base.drop(columns=["quat_z"]))
    with pytest.raises(ValueError, match="must not contain boolean"):
        extract_features_from_dataset(base.assign(conformer_index=[True, False]))
    with pytest.raises(ValueError, match="must not contain boolean"):
        extract_features_from_dataset(
            base.assign(x_abs=pd.Series([1.0, True], dtype=object))
        )
    with pytest.raises(ValueError, match="Target column.*must not contain boolean"):
        extract_features_from_dataset(base.assign(energy_adsorption=[True, False]))
    with pytest.raises(ValueError, match="non-negative integer"):
        extract_features_from_dataset(base.assign(conformer_index=[-1, 0]))
    with pytest.raises(ValueError, match="non-negative integer"):
        extract_features_from_dataset(base.assign(conformer_index=[0.5, 1.0]))
    with pytest.raises(ValueError, match="zero-norm quaternions"):
        extract_features_from_dataset(base.assign(quat_w=[0.0, 0.0], quat_x=[0.0, 0.0]))

    unfitted = _PoseMetricScaler()
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted.transform(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="non-empty 2-D"):
        _PoseMetricScaler().fit(np.empty((0, 2)))

    X_df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    fitted_df = _PoseMetricScaler().fit(X_df)
    with pytest.raises(ValueError, match="Missing required feature columns"):
        fitted_df.transform(pd.DataFrame({"a": [1.0]}))
    with pytest.raises(ValueError, match="Expected 2 feature columns"):
        fitted_df.transform(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))
    with pytest.raises(ValueError, match="Expected 2-D array with 2 features"):
        fitted_df.transform(np.ones((2, 3)))
    assert fitted_df.transform(pd.DataFrame({"a": [], "b": []})).shape == (0, 2)

    nan_arr = np.full((2, 2), np.nan)
    s_nan = _PoseMetricScaler().fit(nan_arr)
    np.testing.assert_array_equal(s_nan.mean_, [0.0, 0.0])
    np.testing.assert_array_equal(s_nan.scale_, [1.0, 1.0])
    s_zero_w = _PoseMetricScaler().fit(
        np.array([[1.0, 2.0], [np.nan, np.nan]]), sample_weight=np.array([0.0, 1.0])
    )
    np.testing.assert_array_equal(s_zero_w.mean_, [0.0, 0.0])
    np.testing.assert_array_equal(s_zero_w.scale_, [1.0, 1.0])

    non_quat = np.ones((3, len(FEATURE_NAMES)), dtype=float) * 5.0
    s_non_q = _PoseMetricScaler().fit(non_quat)
    assert not s_non_q.has_pose_quat_
    assert s_non_q.transform(non_quat).shape == (3, len(FEATURE_NAMES))


def test_pose_metric_scaler_smooth_scale_dup_cols_and_ndarray_plain_zscore():
    s_below = _PoseMetricScaler().fit(pd.DataFrame({"z": [0.0, 1.8e-8]})).scale_[0]
    s_above = _PoseMetricScaler().fit(pd.DataFrame({"z": [0.0, 2.2e-8]})).scale_[0]
    assert 0.95 <= s_above / s_below <= 1.05

    dup_df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["x", "x"])
    with pytest.raises(ValueError, match="duplicate"):
        _PoseMetricScaler().fit(dup_df)
    fitted = _PoseMetricScaler().fit(pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}))
    with pytest.raises(ValueError, match="duplicate"):
        fitted.transform(dup_df)

    pose_like_8d = np.array(
        [
            [0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    s_gen = _PoseMetricScaler().fit(pose_like_8d)
    assert s_gen.has_pose_quat_ is False
    assert s_gen.transform(pose_like_8d).shape == (2, 8)


def test_quaternion_overflow_and_schema_version_validation():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        q_huge = require_unit_quaternion(0.0, 1e200, 0.0, 0.0)
    assert_allclose(q_huge, [0.0, 1.0, 0.0, 0.0])

    df_huge = pd.DataFrame(
        {
            "x_abs": [1.0],
            "y_abs": [2.0],
            "z_abs": [3.0],
            "conformer_index": [0],
            "quat_w": [0.0],
            "quat_x": [1e200],
            "quat_y": [0.0],
            "quat_z": [0.0],
            "energy_adsorption": [-1.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        X_huge, _ = extract_features_from_dataset(df_huge)
    assert_allclose(
        X_huge[["quat_w", "quat_x", "quat_y", "quat_z"]].to_numpy(),
        [[0.0, 1.0, 0.0, 0.0]],
    )

    for valid_sv in (None, 4, " 4.0 ", "4", 4.0):
        validate_schema_version(valid_sv)
    for bad_sv in (True, "4.1", 3):
        with pytest.raises(ValueError, match="Unsupported schema_version"):
            validate_schema_version(bad_sv)


def test_valid_quaternion_norms_mask_overflow_safe():
    """Shared overflow-safe quaternion norm mask handles 1e200 without RuntimeWarning."""
    import warnings

    from metalsurfer.placement.geometry import valid_quaternion_norms_mask

    quats = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1e200, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1e-20, 0.0, 0.0, 0.0],
            [np.nan, 1.0, 0.0, 0.0],
            [np.inf, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mask = valid_quaternion_norms_mask(quats)
    assert mask.tolist() == [True, True, False, False, False, False]


def test_median_nn_lengthscale_and_transfer_trust_gate_edge_cases():
    """Overflowing finite distances fall back to 1.0; trust gate requires >=2 physical rows."""
    from metalsurfer.ml.bayesian.surrogate import _median_nn_lengthscale
    from metalsurfer.ml.bayesian.transfer import _transfer_trust_gate

    assert _median_nn_lengthscale(np.array([[0.0, 0.0], [1e308, 1e308]])) == 1.0
    X_cur = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    y_cur = np.array([-1.0, 100.0, 100.0])
    X_prev = pd.DataFrame({"x": [0.0, 1.0]})
    y_prev = np.array([-1.0, -0.5])
    _, _, transfer_model, _, evaluated = _transfer_trust_gate(
        X_cur,
        y_cur,
        X_prev,
        y_prev,
        np.array([0.5, 0.5]),
        surrogate="rf",
        n_estimators=5,
        random_state=0,
        build_fold_transfer_weights=lambda *_a: None,
        X_prev_raw=X_prev,
        y_prev_raw=y_prev,
        current_is_penalty=np.array([False, True, True]),
    )
    assert transfer_model is None and evaluated is False


def test_extract_features_from_dataset_validates_schema_version():
    base = pd.DataFrame(
        [
            {
                "x_abs": 1.0,
                "y_abs": 2.0,
                "z_abs": 3.0,
                "conformer_index": 0,
                "quat_w": 1.0,
                "quat_x": 0.0,
                "quat_y": 0.0,
                "quat_z": 0.0,
                "energy_adsorption": -0.5,
                "schema_version": SCHEMA_VERSION,
            }
        ]
    )
    X, y = extract_features_from_dataset(base)
    assert len(X) == 1 and len(y) == 1

    bad = base.copy()
    bad["schema_version"] = "2.0"
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        extract_features_from_dataset(bad)

    from metalsurfer.models import PlacementDescriptor

    lean_desc = PlacementDescriptor.from_row(
        {
            "placement_id": 0,
            "conformer_index": 0,
            "x_abs": 1.0,
            "y_abs": 2.0,
            "z_abs": 5.0,
            "surface_ref_z_abs": 3.0,
            "quat_w": 1.0,
            "quat_x": 0.0,
            "quat_y": 0.0,
            "quat_z": 0.0,
        }
    )
    assert lean_desc.site_xy_frac_a is None and lean_desc.site_xy_frac_b is None


def test_computation_context_cuda_device_hash():
    """CUDA device aliases and whitespace/casing normalize in settings_hash only."""
    ctx_cuda = ComputationContext(material_type="slab", device="cuda")
    ctx_cuda0 = ComputationContext(material_type="slab", device="cuda:0")
    ctx_cuda1 = ComputationContext(material_type="slab", device="cuda:1")
    ctx_cuda_ws = ComputationContext(material_type="slab", device=" CUDA:0 ")
    ctx_cpu = ComputationContext(material_type="slab", device="cpu")
    assert (
        ctx_cuda.settings_hash()
        == ctx_cuda0.settings_hash()
        == ctx_cuda1.settings_hash()
        == ctx_cuda_ws.settings_hash()
        == _DEFAULT_SLAB_SETTINGS_HASH
    )
    assert ctx_cuda0.device == "cuda:0"
    assert ctx_cuda1.device == "cuda:1"
    assert ctx_cpu.settings_hash() != _DEFAULT_SLAB_SETTINGS_HASH
