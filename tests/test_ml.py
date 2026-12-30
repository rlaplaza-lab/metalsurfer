"""Tests for metalsurfer.ml features, schema, and surrogate builders."""

from dataclasses import fields as dataclass_fields
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from metalsurfer import _numeric_defaults as numeric_defaults
from metalsurfer import ml as ml_package
from metalsurfer.config import AdsorptionConfig
from metalsurfer.ml import (
    ComputationContext as PublicComputationContext,
)
from metalsurfer.ml import (
    PlacementRecord as PublicPlacementRecord,
)
from metalsurfer.ml import (
    extract_features as public_extract_features,
)
from metalsurfer.ml.bayesian import ei_scores, pi_scores
from metalsurfer.ml.features import (
    FEATURE_NAMES,
    extract_features,
    extract_features_from_dataset,
    placement_pose_from_features,
)
from metalsurfer.ml.regression import _build_estimator, _PoseMetricScaler
from metalsurfer.ml.schema import (
    _CONTEXT_FIELDS,
    SCHEMA_VERSION,
    ComputationContext,
    PlacementRecord,
    config_to_context_row,
)
from tests.conftest import (
    make_placement_descriptor,
    make_placement_spec,
    make_screening_result,
)
from tests.factories import make_placement_record, make_random_placement_records


def test_schema_version_is_4_0():
    assert SCHEMA_VERSION == "4.0"


def test_ml_package_exports_expanded_surface():
    """Public ml package re-exports schema/features helpers."""
    assert PublicComputationContext is ComputationContext
    assert PublicPlacementRecord is PlacementRecord
    assert public_extract_features is extract_features
    assert ml_package.__getattr__("regression") is not None


def _records_dataframe(records: list[PlacementRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.to_flat_dict() for r in records])


def _with_descriptor(base: PlacementRecord, **desc_updates: Any) -> PlacementRecord:
    return PlacementRecord(
        molecule=base.molecule,
        smiles=base.smiles,
        surface_id=base.surface_id,
        placement_id=base.placement_id,
        descriptor=replace(base.descriptor, **desc_updates),
        context=base.context,
    )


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
        assert actual == "847460d02151", (
            f"Default ComputationContext.settings_hash() drifted to {actual!r}; "
            "changing default context serialization requires bumping SCHEMA_VERSION "
            "and updating _LEAN_DEFAULT_HASH_TO_MATERIAL."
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

    def test_nondefault_rich_csv_context_roundtrip(self):
        ctx = ComputationContext(
            model_name="other",
            fmax=0.02,
            relaxation_steps=7,
            material_type="slab",
        )
        r = make_placement_record(0)
        r.context = ctx
        flat = r.to_flat_dict(include_provenance=True)
        r2 = PlacementRecord.from_flat_dict(flat)
        assert r2.context.settings_hash() == ctx.settings_hash()
        assert r2.context.model_name == "other"
        assert r2.context.fmax == 0.02
        assert r2.context.relaxation_steps == 7


class TestPlacementRecord:
    def test_record_hash_deterministic_and_position_sensitive(self):
        assert (
            make_placement_record(0).record_hash()
            == make_placement_record(0).record_hash()
        )
        assert (
            make_placement_record(0).record_hash()
            != make_placement_record(1).record_hash()
        )

    def test_to_flat_dict_lean_and_rich_keys(self):
        r = make_placement_record()
        lean = r.to_flat_dict()
        assert {
            "record_hash",
            "molecule",
            "energy_adsorption",
            "context_hash",
            "x_abs",
            "quat_w",
        } <= set(lean)
        assert {
            "model_name",
            "tilt_deg",
            "initial_tilt_deg",
            "orientation_type",
        }.isdisjoint(lean)

        rich = r.to_flat_dict(include_provenance=True)
        assert {
            "initial_tilt_deg",
            "initial_orientation_type",
            "initial_site_type",
            "ctx_model_name",
            "ctx_task_name",
            "ctx_dispersion",
        } <= set(rich)
        assert "model_name" not in rich
        assert rich["ctx_dispersion"] == "none"
        assert rich["initial_tilt_deg"] == r.descriptor.tilt_deg

    def test_flat_dict_roundtrip_rich_and_context_fields(self):
        r = make_placement_record(42, energy=-1.23)
        r.converged = False
        r.failure_stage = "validation"
        r.failure_reason = "desorbed"
        r.is_penalty_label = True
        r.label_source = "bo_failure_penalty"
        r.context = ComputationContext(
            model_name="m",
            task_name="oc20",
            fmax=0.02,
            relaxation_steps=46,
            device="cpu",
            seed=9,
            min_initial_distance=1.2,
            min_contact_ratio=0.7,
            top_layer_tolerance=0.4,
            material_type="slab",
        )
        r2 = PlacementRecord.from_flat_dict(r.to_flat_dict(include_provenance=True))
        assert (r2.molecule, r2.placement_id, r2.converged, r2.is_penalty_label) == (
            r.molecule,
            r.placement_id,
            False,
            True,
        )
        assert r2.energy_adsorption == pytest.approx(r.energy_adsorption, abs=1e-10)
        assert r2.descriptor.tilt_deg == r.descriptor.tilt_deg
        assert (r2.failure_stage, r2.failure_reason, r2.label_source) == (
            "validation",
            "desorbed",
            "bo_failure_penalty",
        )
        assert (
            r2.context.device,
            r2.context.relaxation_steps,
            r2.context.model_name,
            r2.context.task_name,
        ) == ("cpu", 46, "m", "oc20")

    def test_lean_flat_dict_roundtrip_ignores_unprefixed_and_parses_string_bools(self):
        r = make_placement_record(7, energy=-0.4)
        flat = r.to_flat_dict(include_provenance=False)
        flat.update(
            {
                "tilt_deg": 15.0,
                "orientation_type": "round",
                "site_index": 2,
                "site_type": "atop",
                "azimuth_deg": 45.0,
                "azimuth_in_plane_deg": 0.0,
                "face_flip": False,
            }
        )
        r2 = PlacementRecord.from_flat_dict(flat)
        assert (
            r2.descriptor.x_abs,
            r2.descriptor.y_abs,
            r2.descriptor.z_abs,
            r2.descriptor.conformer_index,
        ) == (
            r.descriptor.x_abs,
            r.descriptor.y_abs,
            r.descriptor.z_abs,
            r.descriptor.conformer_index,
        )
        assert r2.energy_adsorption == pytest.approx(r.energy_adsorption, abs=1e-10)
        assert (
            r2.descriptor.tilt_deg,
            r2.descriptor.site_index,
            r2.descriptor.site_type,
        ) == (0.0, -1, None)

        rich = make_placement_record(3).to_flat_dict(include_provenance=True)
        rich.update(
            {"initial_face_flip": "False", "converged": "0", "is_penalty_label": "True"}
        )
        r3 = PlacementRecord.from_flat_dict(rich)
        assert (r3.descriptor.face_flip, r3.converged, r3.is_penalty_label) == (
            False,
            False,
            True,
        )

    def test_quaternion_is_canonicalized(self):
        r = _with_descriptor(
            make_placement_record(0), quat_w=-2.0, quat_x=0.0, quat_y=0.0, quat_z=0.0
        )
        assert (
            r.descriptor.quat_w,
            r.descriptor.quat_x,
            r.descriptor.quat_y,
            r.descriptor.quat_z,
        ) == (1.0, 0.0, 0.0, 0.0)

    def test_quaternion_w_zero_antipodal_canonicalized(self):
        base = make_placement_record(0)
        r1 = _with_descriptor(base, quat_w=0.0, quat_x=1.0, quat_y=0.0, quat_z=0.0)
        r2 = _with_descriptor(base, quat_w=0.0, quat_x=-1.0, quat_y=0.0, quat_z=0.0)
        for rec in (r1, r2):
            assert rec.descriptor.quat_w == pytest.approx(0.0)
            assert rec.descriptor.quat_x == pytest.approx(1.0)
        assert extract_features(r1) == extract_features(r2)
        assert r1.record_hash() == r2.record_hash()

    def test_from_screening_result_returns_record_with_descriptor(self):
        result = make_screening_result(
            molecule="test",
            energy_adsorption=-0.5,
            distance=2.0,
            placement_descriptor=make_placement_descriptor(),
        )
        record = PlacementRecord.from_screening_result(
            result,
            smiles="C",
            surface_id="test",
            material_type="slab",
        )
        assert record is not None
        assert record.molecule == "test"
        assert record.placement_id == 0
        assert record.energy_adsorption == pytest.approx(-0.5)


# ── Feature tests ──


class TestFeatureExtraction:
    def test_feature_count(self):
        r = make_placement_record()
        features = extract_features(r)
        assert len(features) == 8
        assert "x" in features
        assert "y" in features
        assert "z" in features
        assert "height_above_surface" not in features
        assert "xy_radius" not in features
        assert "shape_round" not in features
        assert "face_flip" not in features
        assert "z_fraction" not in features

    def test_quaternion_features(self):
        r = make_placement_record()
        r.descriptor.quat_w = 2.0
        r.descriptor.quat_x = 2.0
        r.descriptor.quat_y = 2.0
        r.descriptor.quat_z = 2.0
        features = extract_features(r)
        assert abs(features["quat_w"] - 0.5) < 1e-8
        assert abs(features["quat_x"] - 0.5) < 1e-8
        assert abs(features["quat_y"] - 0.5) < 1e-8
        assert abs(features["quat_z"] - 0.5) < 1e-8

    def test_quaternion_sign_invariance(self):
        base = make_placement_record()
        r1 = _with_descriptor(base, quat_w=0.5, quat_x=0.5, quat_y=0.5, quat_z=0.5)
        r2 = _with_descriptor(base, quat_w=-0.5, quat_x=-0.5, quat_y=-0.5, quat_z=-0.5)
        assert extract_features(r1) == extract_features(r2)

    @pytest.mark.parametrize(
        ("updates_a", "updates_b"),
        [
            (
                {"orientation_type": "parallel", "site_type": "bridge"},
                {"orientation_type": "upright", "site_type": "atop"},
            ),
            ({"face_flip": False}, {"face_flip": True}),
            ({"z_fraction": 0.1}, {"z_fraction": 0.9}),
        ],
        ids=["categorical", "face_flip", "z_fraction"],
    )
    def test_non_geometric_descriptor_fields_not_encoded(self, updates_a, updates_b):
        base = make_placement_record()
        fa = extract_features(_with_descriptor(base, **updates_a))
        fb = extract_features(_with_descriptor(base, **updates_b))
        assert fa == fb
        for absent in (
            "orient_parallel",
            "site_bridge",
            "tilt_sin",
            "azimuth_sin",
            "azimuth_in_plane_sin",
        ):
            assert absent not in fa

    def test_feature_com_moves_with_translation(self):
        """In-plane COM translation changes x/y features (replayable abs pose)."""

        r0 = make_placement_record()
        f0 = extract_features(r0)

        r1 = make_placement_record()
        assert r1.descriptor.x_abs is not None
        assert r1.descriptor.y_abs is not None
        r1.descriptor.x_abs += 2.0
        r1.descriptor.y_abs += 1.0
        f1 = extract_features(r1)
        assert f1["x"] == pytest.approx(f0["x"] + 2.0)
        assert f1["y"] == pytest.approx(f0["y"] + 1.0)
        assert f1["z"] == f0["z"]
        assert f1["quat_w"] == f0["quat_w"]

        r2 = make_placement_record()
        assert r0.descriptor.x_abs is not None
        assert r0.descriptor.y_abs is not None
        x, y = float(r0.descriptor.x_abs), float(r0.descriptor.y_abs)
        r2.descriptor.x_abs = -y
        r2.descriptor.y_abs = x
        f2 = extract_features(r2)
        assert f2["x"] == pytest.approx(-y)
        assert f2["y"] == pytest.approx(x)
        assert f2["z"] == f0["z"]

    def test_extract_from_dataset(self):
        records = make_random_placement_records(20, variant="ml")
        df = _records_dataframe(records)
        X, y = extract_features_from_dataset(df)
        assert X.shape[0] == 20
        assert X.shape[1] == 8
        assert len(y) == 20
        assert "x" in X.columns
        assert "y" in X.columns
        assert "z" in X.columns
        assert "face_flip" not in X.columns
        assert "z_fraction" not in X.columns

    def test_extract_from_dataset_preserves_dataframe_index(self):
        records = make_random_placement_records(5, variant="ml")
        df = _records_dataframe(records)
        df.index = [10, 20, 30, 40, 50]
        X, y = extract_features_from_dataset(df)
        assert X.index.equals(y.index)
        assert X.index.equals(df.index)
        assigned = X.assign(target=y)["target"]
        assert assigned.tolist() == y.tolist()

    def test_extract_features_uses_absolute_geometry_only(self):
        r = make_placement_record()
        r.descriptor.x = 99.0
        r.descriptor.y = 88.0
        r.descriptor.z_offset = 77.0
        r.descriptor.x_abs = 1.25
        r.descriptor.y_abs = -2.5
        r.descriptor.z_abs = 3.75
        features = extract_features(r)
        # Absolute COM, not fractional provenance offsets.
        assert features["x"] == 1.25
        assert features["y"] == -2.5
        assert features["z"] == 3.75

    def test_extract_from_dataset_requires_absolute_geometry_columns(self):
        records = make_random_placement_records(4, variant="ml")
        df = _records_dataframe(records).drop(columns=["x_abs", "y_abs", "z_abs"])
        with pytest.raises(ValueError, match="strict geometric feature columns"):
            extract_features_from_dataset(df)

    def test_extract_from_dataset_rejects_empty_or_nonfinite_targets(self):
        records = make_random_placement_records(3, variant="ml")
        df = _records_dataframe(records)
        empty = df.iloc[0:0].copy()
        with pytest.raises(ValueError, match="empty"):
            extract_features_from_dataset(empty)
        bad = df.copy()
        bad.loc[0, "energy_adsorption"] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            extract_features_from_dataset(bad)
        bad2 = df.copy()
        bad2.loc[1, "energy_adsorption"] = float("inf")
        with pytest.raises(ValueError, match="non-finite"):
            extract_features_from_dataset(bad2)

    def test_extract_from_dataset_rejects_nonfinite_quaternion(self):
        records = make_random_placement_records(3, variant="ml")
        df = _records_dataframe(records)
        df.loc[0, "quat_w"] = float("nan")
        with pytest.raises(ValueError, match="strict feature columns"):
            extract_features_from_dataset(df)

    def test_extract_features_raises_on_none_quaternion(self):
        r = make_placement_record()
        r.descriptor.quat_w = None
        with pytest.raises(ValueError, match="quat_w must be finite"):
            extract_features(r)

    def test_feature_names_consistent(self):
        names = list(FEATURE_NAMES)
        r = make_placement_record()
        features = extract_features(r)
        assert list(features.keys()) == names


# ── Estimator construction ──


class TestBuildEstimator:
    def test_invalid_model_type(self):
        with pytest.raises(ValueError, match="Unknown model_type"):
            _build_estimator(cast(Any, "invalid"))


# ── Record replay tests ──


class TestRecordReplay:
    def test_record_to_descriptor(self):
        r = make_placement_record()
        r.descriptor.x_abs = 4.1
        r.descriptor.y_abs = -1.2
        r.descriptor.z_offset = 2.8
        r.descriptor.surface_ref_z_abs = 10.0
        r.descriptor.z_abs = 12.8
        r.descriptor.site_source = "adsorption_sites"
        r.descriptor.site_reference_frame = "local_site"
        r.descriptor.site_xy_frac_a = 0.25
        r.descriptor.site_xy_frac_b = 0.75
        d = r.to_placement_descriptor()
        assert d.conformer_index == r.descriptor.conformer_index
        assert d.tilt_deg == r.descriptor.tilt_deg
        assert d.x == r.descriptor.x
        assert d.x_abs == r.descriptor.x_abs
        assert d.y_abs == r.descriptor.y_abs
        assert d.z_offset == r.descriptor.z_offset
        assert d.surface_ref_z_abs == r.descriptor.surface_ref_z_abs
        assert d.z_abs == r.descriptor.z_abs
        assert d.site_source == r.descriptor.site_source
        assert d.site_reference_frame == r.descriptor.site_reference_frame
        assert d.site_xy_frac_a == r.descriptor.site_xy_frac_a
        assert d.site_xy_frac_b == r.descriptor.site_xy_frac_b
        assert d.fragment_positions is None

    def test_record_to_descriptor_preserves_fragment_positions(self):
        r = make_placement_record()
        fragments = ((1.0, 2.0, 3.0), (1.5, 2.5, 3.5))
        r.descriptor.fragment_positions = fragments
        d = r.to_placement_descriptor()
        assert d.fragment_positions == fragments
        flat = r.to_flat_dict(include_provenance=True)
        r2 = PlacementRecord.from_flat_dict(flat)
        assert r2.descriptor.fragment_positions == fragments
        lean = r.to_flat_dict(include_provenance=False)
        assert "initial_fragment_positions" not in lean
        assert "fragment_positions" not in lean

    def test_record_to_config(self):
        r = make_placement_record()
        cfg = AdsorptionConfig(
            symmetry_tolerance=0.2,
            site_equivalence_tolerance=0.06,
        )
        r.context = ComputationContext.from_config(cfg, material_type="slab")
        config = r.to_config()
        assert config.model_name == r.context.model_name
        assert config.fmax == r.context.fmax
        assert config.seed == r.context.seed
        assert config.symmetry_tolerance == r.context.symmetry_tolerance
        assert config.site_equivalence_tolerance == r.context.site_equivalence_tolerance

    def test_record_to_descriptor_requires_finite_geometry(self):
        r = make_placement_record()
        r.descriptor.z_abs = float("nan")
        with pytest.raises(ValueError, match="z_abs must be finite"):
            r.to_placement_descriptor()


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
        out = ei_scores(
            mu_arr, sig, f_best=f_best, xi=numeric_defaults.ACQUISITION_XI_DEFAULT
        )
        assert_allclose(out, -mu_arr, atol=1e-5)

    def test_pi_scores_sigma_zero(self):
        mu = np.array([-2.0, 0.0])
        sig = np.array([0.0, 0.0])
        f_best = -1.0
        xi = numeric_defaults.ACQUISITION_XI_DEFAULT
        out = pi_scores(mu, sig, f_best=f_best, xi=xi)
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
        out = ei_scores(mu, sig, f_best=f_best, xi=xi)
        assert_allclose(out, expected)

    def test_mixed_sigma_pi_stays_in_unit_interval(self):
        mu = np.array([-1.5, -0.2, -2.0, -0.8])
        sig = np.array([0.0, 0.3, 0.0, 0.25])
        f_best = -1.0
        xi = 0.0
        out = pi_scores(mu, sig, f_best=f_best, xi=xi)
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
        # Zero-σ μ=-0.1 (worse) vs uncertain μ=-1.8 (better); finite-σ should win.
        mu = np.array([-0.1, -1.8])
        sig = np.array([0.0, 0.4])
        f_best = -1.0
        xi = 0.0
        ei = ei_scores(mu, sig, f_best=f_best, xi=xi)
        pi = pi_scores(mu, sig, f_best=f_best, xi=xi)
        assert int(np.argmax(ei)) == 1
        assert int(np.argmax(pi)) == 1
        assert ei[0] == pytest.approx(0.0)
        assert pi[0] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("include_provenance", "mutate", "match"),
    [
        (None, lambda _d: {"schema_version": SCHEMA_VERSION}, "placement_id"),
        (
            True,
            lambda d: {**d, "schema_version": "2.0"},
            "Unsupported schema_version",
        ),
        (
            False,
            lambda d: {**d, "context_hash": "deadbeefcafe"},
            "Lean CSV row cannot reconstruct",
        ),
        (
            False,
            lambda d: {k: v for k, v in d.items() if k != "context_hash"},
            "missing required 'context_hash'",
        ),
        (
            True,
            lambda d: {k: v for k, v in d.items() if k != "ctx_model_name"},
            "Rich CSV row incomplete",
        ),
        (
            True,
            lambda d: {**d, "ctx_relaxation_steps": "not-an-int"},
            "invalid integer",
        ),
        (
            True,
            lambda d: {**d, "initial_face_flip": "maybe"},
            "unrecognised boolean",
        ),
    ],
    ids=[
        "corrupt",
        "bad_schema_version",
        "lean_nondefault_ctx",
        "lean_missing_ctx_hash",
        "incomplete_ctx",
        "bad_ctx_int",
        "bad_ctx_bool",
    ],
)
def test_from_flat_dict_rejects_invalid_payloads(include_provenance, mutate, match):
    base = (
        {}
        if include_provenance is None
        else make_placement_record(0).to_flat_dict(
            include_provenance=include_provenance
        )
    )
    with pytest.raises(ValueError, match=match):
        PlacementRecord.from_flat_dict(mutate(base))


def test_from_flat_dict_accepts_lean_default_context_hash():
    flat = make_placement_record(0).to_flat_dict(include_provenance=False)
    flat["ctx_notes"] = "unrelated-extra-column"
    r2 = PlacementRecord.from_flat_dict(flat)
    assert (
        r2.context.settings_hash()
        == ComputationContext(material_type="slab").settings_hash()
    )


def test_record_hash_invariant_across_negative_zero_and_near_zero_quat_w():
    base = make_placement_record(0)
    r_pos = _with_descriptor(
        base,
        x_abs=0.0,
        y_abs=0.0,
        tilt_deg=0.0,
        quat_w=1e-9,
        quat_x=1.0,
        quat_y=0.0,
        quat_z=0.0,
        fragment_positions=((0.0, 1.0, 2.0),),
    )
    r_neg = _with_descriptor(
        base,
        x_abs=-0.0,
        y_abs=-0.0,
        tilt_deg=-0.0,
        quat_w=1e-9,
        quat_x=-1.0,
        quat_y=-0.0,
        quat_z=-0.0,
        fragment_positions=((-0.0, 1.0, 2.0),),
    )
    assert r_pos.record_hash() == r_neg.record_hash()


def test_spec_placeholder_rejected_by_extract_features_and_replay():
    rec = PlacementRecord.from_spec(
        make_placement_spec(), material_type="slab", molecule="water", smiles="O"
    )
    with pytest.raises(ValueError, match="spec_placeholder"):
        extract_features(rec)
    with pytest.raises(ValueError, match="spec_placeholder"):
        rec.to_placement_descriptor()


def test_zero_norm_quaternion_and_invalid_conformer_index_rejected():
    base = make_placement_record(0)
    with pytest.raises(ValueError, match="non-zero norm"):
        _with_descriptor(base, quat_w=0.0, quat_x=0.0, quat_y=0.0, quat_z=0.0)

    for bad_conf in (-1, 1.5, True):
        with pytest.raises(ValueError, match="conformer_index|integer|bool"):
            _with_descriptor(base, conformer_index=cast(Any, bad_conf))

    with pytest.raises(ValueError, match="boolean|integer"):
        PlacementRecord(
            molecule=base.molecule,
            smiles=base.smiles,
            surface_id=base.surface_id,
            placement_id=cast(Any, True),
            descriptor=base.descriptor,
            context=base.context,
        )

    row = extract_features(base)
    with pytest.raises(ValueError, match="non-zero"):
        placement_pose_from_features(
            {**row, "quat_w": 0.0, "quat_x": 0.0, "quat_y": 0.0, "quat_z": 0.0}
        )
    with pytest.raises(ValueError, match="conformer_index"):
        placement_pose_from_features({**row, "conformer_index": -2})


def test_from_flat_dict_strict_bools_failure_stage_and_all_lean_materials():
    for mat in ("slab", "nanoparticle", "porous"):
        r = make_placement_record(0)
        r.context = ComputationContext(material_type=mat)
        lean = r.to_flat_dict(include_provenance=False)
        restored = PlacementRecord.from_flat_dict(lean)
        assert restored.context.material_type == mat

    base_flat = make_placement_record(0).to_flat_dict(include_provenance=False)
    bad_conv = {**base_flat, "converged": "maybe"}
    with pytest.raises(ValueError, match="unrecognised boolean"):
        PlacementRecord.from_flat_dict(bad_conv)

    bad_pen = {**base_flat, "is_penalty_label": "not_a_bool"}
    with pytest.raises(ValueError, match="unrecognised boolean"):
        PlacementRecord.from_flat_dict(bad_pen)

    bad_stage = {**base_flat, "failure_stage": "bogus_stage"}
    with pytest.raises(ValueError, match="Invalid failure_stage"):
        PlacementRecord.from_flat_dict(bad_stage)

    # Absent optional boolean flags fall back to defaults cleanly.
    omitted = dict(base_flat)
    omitted.pop("converged")
    omitted.pop("is_penalty_label")
    restored_omitted = PlacementRecord.from_flat_dict(omitted)
    assert restored_omitted.converged is True
    assert restored_omitted.is_penalty_label is False


def test_extract_features_from_dataset_excludes_penalty_labels_by_default():
    records = make_random_placement_records(6, variant="ml")
    records[1].is_penalty_label = True
    records[4].is_penalty_label = True
    df = _records_dataframe(records)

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
    # z around -40 where linear norm.cdf(-40) and norm.pdf(-40) underflow to 0.0.
    f_best = -5.0
    mu = np.array([-0.8, -1.0, -0.9, -1.1])
    sigma = np.full_like(mu, 0.1)

    pi = pi_scores(mu, sigma, f_best=f_best, xi=0.0)
    ei = ei_scores(mu, sigma, f_best=f_best, xi=0.0)
    assert np.all(np.isfinite(pi))
    assert np.all(np.isfinite(ei))
    # Best (most negative) mu = -1.1 (index 3) > -1.0 (1) > -0.9 (2) > -0.8 (0).
    assert list(np.argsort(-pi)) == [3, 1, 2, 0]
    assert list(np.argsort(-ei)) == [3, 1, 2, 0]
    assert len(set(pi.tolist())) == 4
    assert len(set(ei.tolist())) == 4

    for bad_f_best in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="f_best must be finite"):
            pi_scores(mu, sigma, f_best=bad_f_best)
        with pytest.raises(ValueError, match="f_best must be finite"):
            ei_scores(mu, sigma, f_best=bad_f_best)


def test_pi_and_ei_mixed_plausible_and_deep_tail_no_tie():
    mu = np.array([100.0, 0.5, 60.0])
    sigma = np.array([0.01, 0.5, 0.01])
    ei = ei_scores(mu, sigma, f_best=0.0, xi=0.0)
    pi = pi_scores(mu, sigma, f_best=0.0, xi=0.0)
    assert list(np.argsort(-ei)) == [1, 2, 0]
    assert list(np.argsort(-pi)) == [1, 2, 0]
    assert ei[2] > ei[0]
    assert pi[2] > pi[0]


def test_from_flat_dict_optional_identity_cells_preserve_sodium_and_clear_na():
    rec = make_placement_record(0)
    flat = rec.to_flat_dict(include_provenance=False)

    # Empty CSV identity cells loaded as None / float("nan") / pd.NA become "".
    for missing_val in (None, float("nan"), pd.NA):
        row = {
            **flat,
            "molecule": missing_val,
            "smiles": missing_val,
            "surface_id": missing_val,
        }
        restored = PlacementRecord.from_flat_dict(row)
        assert restored.molecule == ""
        assert restored.smiles == ""
        assert restored.surface_id == ""

    # Chemical symbol "Na" (Sodium) must NOT be coerced to "".
    sodium_row = {**flat, "molecule": "Na", "smiles": "[Na]", "surface_id": "Na"}
    restored_na = PlacementRecord.from_flat_dict(sodium_row)
    assert restored_na.molecule == "Na"
    assert restored_na.smiles == "[Na]"
    assert restored_na.surface_id == "Na"


def test_extract_features_from_dataset_nullable_boolean_penalty_column():
    records = make_random_placement_records(4, variant="ml")
    df = _records_dataframe(records)
    df["is_penalty_label"] = pd.Series(
        [False, pd.NA, True, False], dtype="boolean", index=df.index
    )
    X_clean, y_clean = extract_features_from_dataset(df)
    assert list(X_clean.index) == [0, 1, 3]
    assert list(y_clean.index) == [0, 1, 3]


def test_pose_metric_scaler_flat_noise_uses_unit_scale_and_tree_kind_validated():
    from metalsurfer.ml.regression import tree_regressor_for_bayesian_surrogate

    # Machine-epsilon jitter on a constant coordinate must substitute scale 1.0 (not 0.01).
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


def test_context_dispersion_rejects_na_tokens_and_accepts_none():
    r = make_placement_record(0)
    flat = r.to_flat_dict(include_provenance=True)
    assert PlacementRecord.from_flat_dict(flat).context.dispersion == "none"

    for bad_disp in (None, "", "   ", float("nan"), pd.NA, "NaN", "NULL"):
        bad_row = {**flat, "ctx_dispersion": bad_disp}
        with pytest.raises(ValueError, match="ctx_dispersion"):
            PlacementRecord.from_flat_dict(bad_row)


def test_require_unit_quaternion_and_pose_scaler_column_alignment_and_weights():
    from metalsurfer.ml.regression import _sanitize_sample_weight
    from metalsurfer.ml.schema import require_unit_quaternion

    q = require_unit_quaternion(-2.0, 0.0, 0.0, 0.0)
    assert_allclose(q, [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero norm"):
        require_unit_quaternion(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="quat_w must be finite"):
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
    # Permuted DataFrame columns align automatically to fitted column order.
    assert_allclose(scaler.transform(X[["z", "x", "y"]]), scaler.transform(X))
    with pytest.raises(ValueError, match="Missing required feature columns"):
        scaler.transform(X[["x", "y"]])
    with pytest.raises(ValueError, match="Expected 3 feature columns"):
        scaler.transform(X.assign(extra=1.0))

    with pytest.raises(ValueError, match="finite values"):
        _PoseMetricScaler().fit(X, sample_weight=np.array([1.0, float("nan"), 1.0]))
    with pytest.raises(ValueError, match="length"):
        _sanitize_sample_weight(np.array([1.0, 2.0]), 3)
    assert _sanitize_sample_weight(np.array([0.0, -1.0, 0.0]), 3) is None


def test_placeholder_record_and_pose_scaler_quats_floor_nan_parity():
    rec = PlacementRecord.from_spec(
        make_placement_spec(), material_type="slab", molecule="water", smiles="O"
    )
    with pytest.raises(ValueError, match="spec_placeholder"):
        rec.to_flat_dict(include_provenance=False)
    rich_placeholder = rec.to_flat_dict(include_provenance=True)
    assert rich_placeholder["initial_site_source"] == "spec_placeholder"
    rich_placeholder["energy_adsorption"] = -1.0
    with pytest.raises(ValueError, match="spec_placeholder"):
        extract_features_from_dataset(pd.DataFrame([rich_placeholder]))

    # Permuted quaternion columns retain antipodal invariance; smooth 0.01 scale floor.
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

    # NaN row in 8-column pose ndarray keeps 13-D quaternion embedding like DataFrame.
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
    assert s_df.has_pose_quat_ and s_arr.has_pose_quat_
    assert (
        s_arr.transform(arr[:2]).shape
        == s_df.transform(pd.DataFrame(arr[:2], columns=list(FEATURE_NAMES))).shape
    )


def test_computation_context_coerces_int_float_fields_and_roundtrips():
    """AdsorptionConfig(fmax=1) and fmax=1.0 must produce identical settings_hash."""
    ctx_int = ComputationContext.from_config(
        AdsorptionConfig(fmax=1, max_force_convergence=1.0), material_type="slab"
    )
    ctx_flt = ComputationContext.from_config(
        AdsorptionConfig(fmax=1.0, max_force_convergence=1.0), material_type="slab"
    )
    assert isinstance(ctx_int.fmax, float)
    assert ctx_int.settings_hash() == ctx_flt.settings_hash()

    # Zero-norm, huge-scale, and non-finite quaternions in _quat_to_half_rotmat_vec.
    import warnings

    from metalsurfer.ml.regression import _quat_to_half_rotmat_vec

    with pytest.raises(ValueError, match="non-zero norm"):
        _quat_to_half_rotmat_vec(np.array([[0.0, 0.0, 0.0, 0.0]], dtype=float))
    # Huge finite quaternion scales cleanly to 180° rotation about x, not identity.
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
    with pytest.raises(ValueError, match="quaternion feature columns"):
        extract_features_from_dataset(base.drop(columns=["quat_z"]))
    with pytest.raises(ValueError, match="must not contain boolean"):
        extract_features_from_dataset(base.assign(conformer_index=[True, False]))
    with pytest.raises(ValueError, match="must not contain boolean"):
        extract_features_from_dataset(
            base.assign(x_abs=pd.Series([1.0, True], dtype=object))
        )
    with pytest.raises(ValueError, match="Target column"):
        extract_features_from_dataset(base.assign(energy_adsorption=[True, False]))
    with pytest.raises(ValueError, match="non-negative integer"):
        extract_features_from_dataset(base.assign(conformer_index=[-1, 0]))
    with pytest.raises(ValueError, match="non-negative integer"):
        extract_features_from_dataset(base.assign(conformer_index=[0.5, 1.0]))
    with pytest.raises(ValueError, match="zero-norm quaternions"):
        extract_features_from_dataset(base.assign(quat_w=[0.0, 0.0], quat_x=[0.0, 0.0]))

    # _PoseMetricScaler error and degenerate-input branches.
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

    # All-NaN / zero-weight lead features fall back to mean=0, scale=1.
    nan_arr = np.full((2, 2), np.nan)
    s_nan = _PoseMetricScaler().fit(nan_arr)
    np.testing.assert_array_equal(s_nan.mean_, [0.0, 0.0])
    np.testing.assert_array_equal(s_nan.scale_, [1.0, 1.0])
    s_zero_w = _PoseMetricScaler().fit(
        np.array([[1.0, 2.0], [np.nan, np.nan]]), sample_weight=np.array([0.0, 1.0])
    )
    np.testing.assert_array_equal(s_zero_w.mean_, [0.0, 0.0])
    np.testing.assert_array_equal(s_zero_w.scale_, [1.0, 1.0])

    # 8-column ndarray without unit-norm trailing columns stays non-quaternion.
    non_quat = np.ones((3, len(FEATURE_NAMES)), dtype=float) * 5.0
    s_non_q = _PoseMetricScaler().fit(non_quat)
    assert not s_non_q.has_pose_quat_
    assert s_non_q.transform(non_quat).shape == (3, len(FEATURE_NAMES))

    # PlacementRecord preserves None site_xy_frac_a/b and rejects all-null rich rows.
    desc_none = make_placement_descriptor(site_xy_frac_a=None, site_xy_frac_b=None)
    rec = PlacementRecord.from_descriptor(desc_none, material_type="nanoparticle")
    assert (
        rec.descriptor.site_xy_frac_a is None and rec.descriptor.site_xy_frac_b is None
    )
    rich_row = rec.to_flat_dict(include_provenance=True)
    for key in list(rich_row):
        if key.startswith("initial_"):
            rich_row[key] = None
    with pytest.raises(ValueError, match="initial_\\*"):
        PlacementRecord.from_flat_dict(rich_row)


def test_pose_metric_scaler_smooth_scale_dup_cols_and_ndarray_guard():
    """No 100x scale cliff at std=1e-8; duplicate columns rejected; 8-col ndarray tightened."""
    import warnings

    s_below = _PoseMetricScaler().fit(pd.DataFrame({"z": [0.0, 1.8e-8]})).scale_[0]
    s_above = _PoseMetricScaler().fit(pd.DataFrame({"z": [0.0, 2.2e-8]})).scale_[0]
    assert 0.95 <= s_above / s_below <= 1.05

    dup_df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["x", "x"])
    with pytest.raises(ValueError, match="duplicate"):
        _PoseMetricScaler().fit(dup_df)
    fitted = _PoseMetricScaler().fit(pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}))
    with pytest.raises(ValueError, match="duplicate"):
        fitted.transform(dup_df)

    # 8-col ndarray with continuous negative/fractional col 3 is NOT misclassified as pose.
    generic_8d = np.array(
        [
            [0.0, 1.0, 2.0, -0.5, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 0.25, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    s_gen = _PoseMetricScaler().fit(generic_8d)
    assert not s_gen.has_pose_quat_
    assert s_gen.transform(generic_8d).shape == (2, 8)

    # Huge trailing values must not emit overflow RuntimeWarning during ndarray check.
    huge_8d = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 1e200, 0.0, 0.0, 0.0],
            [1.0, 1.0, 2.0, 0.0, 0.0, 1e200, 0.0, 0.0],
        ],
        dtype=float,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s_huge = _PoseMetricScaler().fit(huge_8d)
    assert not s_huge.has_pose_quat_


def test_quaternion_overflow_dispersion_casing_schema_version_and_material_type():
    """Overflow-safe quaternion normalization, ctx_dispersion casing, schema_version, material_type."""
    import warnings

    from metalsurfer.ml.schema import require_unit_quaternion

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

    rec = make_placement_record(0)
    rich = rec.to_flat_dict(include_provenance=True)
    for token in ("None", "NONE", " none "):
        restored = PlacementRecord.from_flat_dict({**rich, "ctx_dispersion": token})
        assert restored.context.dispersion == "none"
        assert restored.context.settings_hash() == rec.context.settings_hash()
        assert restored.to_config().dispersion == "none"

    lean = rec.to_flat_dict(include_provenance=False)
    for valid_sv in (4, " 4.0 ", "4", 4.0):
        assert (
            PlacementRecord.from_flat_dict(
                {**lean, "schema_version": valid_sv}
            ).placement_id
            == rec.placement_id
        )
    for bad_sv in (True, "4.1", 3):
        with pytest.raises(ValueError, match="Unsupported schema_version"):
            PlacementRecord.from_flat_dict({**lean, "schema_version": bad_sv})

    with pytest.raises(ValueError, match="Invalid material_type"):
        ComputationContext(material_type="bogus")


def test_pose_metric_scaler_all_nan_conformer_col_not_pose():
    """All-NaN column 3 in an 8-col ndarray must not vacuously trigger pose mode."""
    arr = np.array(
        [
            [0.0, 1.0, 2.0, np.nan, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, np.nan, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    scaler = _PoseMetricScaler().fit(arr)
    assert scaler.has_pose_quat_ is False
    assert scaler.transform(arr).shape == (2, 8)


def test_valid_quaternion_norms_mask_overflow_safe():
    """Shared overflow-safe quaternion norm mask handles 1e200 without RuntimeWarning."""
    import warnings

    from metalsurfer.ml.schema import valid_quaternion_norms_mask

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
    import pandas as pd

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
    from metalsurfer.ml.features import extract_features_from_dataset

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
    with pytest.raises(ValueError, match="non-empty string"):
        ComputationContext(model_name="   ", material_type="slab")

    # _PoseMetricScaler ndarray/DataFrame canonical column-order mismatch guards.
    from metalsurfer.ml.features import FEATURE_NAMES
    from metalsurfer.ml.regression import _PoseMetricScaler
    from metalsurfer.models import PlacementDescriptor

    X_pose = pd.DataFrame(
        [
            [1.0, 2.0, 2.5, 0.0, 1.0, 0.0, 0.0, 0.0],
            [2.0, 3.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        columns=list(FEATURE_NAMES),
    )
    scaler_arr = _PoseMetricScaler().fit(X_pose.to_numpy())
    assert scaler_arr.transform(X_pose).shape == (2, 13)
    permuted = X_pose[list(FEATURE_NAMES[-4:]) + list(FEATURE_NAMES[:4])]
    with pytest.raises(ValueError, match="quaternion column positions"):
        scaler_arr.transform(permuted)
    lead_permuted = X_pose[[FEATURE_NAMES[1], FEATURE_NAMES[0], *FEATURE_NAMES[2:]]]
    with pytest.raises(ValueError, match="out of canonical order"):
        scaler_arr.transform(lead_permuted)
    non_quat_8 = np.full((2, len(FEATURE_NAMES)), 2.5, dtype=float)
    scaler_noq_arr = _PoseMetricScaler().fit(non_quat_8)
    assert scaler_noq_arr.transform(X_pose).shape == (2, 8)
    with pytest.raises(ValueError, match="out of canonical order"):
        scaler_noq_arr.transform(permuted)

    # Lean CSV deserialization preserves site_xy_frac_a/b as None (not 0.0).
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


def test_ml_schema_label_source_lean_merge_and_dissociative_pose():
    """Cover label_source validation, lean+rich CSV merge, and dissociative pose guards."""
    # #28: placement_pose_from_features forwards orientation_type and rejects dissociative rows.
    desc = make_placement_descriptor(orientation_type="parallel")
    rec = PlacementRecord.from_descriptor(desc, material_type="slab")
    feat = extract_features(rec)
    pose_plain = placement_pose_from_features(feat)
    assert pose_plain.orientation_type is None
    pose_with_orient = placement_pose_from_features(
        {**feat, "orientation_type": "parallel"}
    )
    assert pose_with_orient.orientation_type == "parallel"
    pose_with_init_orient = placement_pose_from_features(
        {**feat, "initial_orientation_type": "EN-down"}
    )
    assert pose_with_init_orient.orientation_type == "EN-down"
    with pytest.raises(ValueError, match="dissociative"):
        placement_pose_from_features({**feat, "orientation_type": "dissociative"})
    with pytest.raises(ValueError, match="dissociative"):
        placement_pose_from_features(
            {**feat, "initial_orientation_type": "dissociative"}
        )

    # #42: reference_optimization_steps is export-only provenance (not hashed / restored).
    cfg_a = AdsorptionConfig(reference_optimization_steps=50)
    cfg_b = AdsorptionConfig(reference_optimization_steps=250)
    row_a = config_to_context_row(cfg_a, material_type="slab", include_provenance=True)
    row_b = config_to_context_row(cfg_b, material_type="slab", include_provenance=True)
    assert row_a["reference_optimization_steps"] == 50
    assert row_b["reference_optimization_steps"] == 250
    assert row_a["context_hash"] == row_b["context_hash"]

    # #43: label_source is validated in __post_init__ and from_flat_dict.
    for bad_source in ("", "   ", "unknown_source"):
        with pytest.raises(ValueError, match="Invalid label_source"):
            PlacementRecord(
                molecule="H2O",
                smiles="O",
                surface_id="s1",
                placement_id=0,
                descriptor=desc,
                label_source=bad_source,
            )
    valid_pen = PlacementRecord(
        molecule="H2O",
        smiles="O",
        surface_id="s1",
        placement_id=0,
        descriptor=desc,
        label_source="bo_failure_penalty",
    )
    assert valid_pen.label_source == "bo_failure_penalty"
    bad_flat = rec.to_flat_dict(include_provenance=False)
    bad_flat["label_source"] = "invalid_source"
    with pytest.raises(ValueError, match="Invalid label_source"):
        PlacementRecord.from_flat_dict(bad_flat)

    # #49: Union-merged lean+rich CSV row (all ctx_* and initial_* cells missing)
    # deserializes as lean, while half-rich rows are still rejected.
    lean_row = rec.to_flat_dict(include_provenance=False)
    rich_row = rec.to_flat_dict(include_provenance=True)
    union_df = pd.DataFrame([lean_row, rich_row])
    rebuilt_lean = PlacementRecord.from_flat_dict(union_df.iloc[0].to_dict())
    rebuilt_rich = PlacementRecord.from_flat_dict(union_df.iloc[1].to_dict())
    assert rebuilt_lean.context == ComputationContext(material_type="slab")
    assert rebuilt_rich.context == rec.context
    assert rebuilt_rich.descriptor.orientation_type == "parallel"

    # Half-rich: initial_* present, ctx_* all missing -> still rejected.
    half_rich_no_ctx = dict(rich_row)
    for k in list(half_rich_no_ctx):
        if k.startswith("ctx_"):
            half_rich_no_ctx[k] = None
    with pytest.raises(ValueError):
        PlacementRecord.from_flat_dict(half_rich_no_ctx)


def test_computation_context_to_config_high_fmax_and_cuda_device_hash():
    """#1: to_config raises max_force_convergence when fmax > DEFAULT_FMAX;
    #2/#56: CUDA device indices normalize to 'cuda' in settings_hash only.
    """
    cfg = AdsorptionConfig(fmax=0.2, max_force_convergence=0.2)
    ctx = ComputationContext.from_config(cfg, material_type="slab")
    rebuilt_cfg = ctx.to_config()
    assert rebuilt_cfg.fmax == pytest.approx(0.2)
    assert rebuilt_cfg.max_force_convergence == pytest.approx(0.2)

    rec = make_placement_record(0)
    rec.context = ctx
    rec_cfg = rec.to_config()
    assert rec_cfg.fmax == pytest.approx(0.2)
    assert rec_cfg.max_force_convergence == pytest.approx(0.2)

    # CUDA device aliases produce the pinned default slab hash without mutating device.
    ctx_cuda = ComputationContext(material_type="slab", device="cuda")
    ctx_cuda0 = ComputationContext(material_type="slab", device="cuda:0")
    ctx_cuda1 = ComputationContext(material_type="slab", device="cuda:1")
    ctx_cpu = ComputationContext(material_type="slab", device="cpu")
    assert (
        ctx_cuda.settings_hash()
        == ctx_cuda0.settings_hash()
        == ctx_cuda1.settings_hash()
        == "847460d02151"
    )
    assert ctx_cuda0.device == "cuda:0"
    assert ctx_cuda1.device == "cuda:1"
    assert ctx_cpu.settings_hash() != "847460d02151"

    # Lean CSV row written with device="cuda:0" reconstructs cleanly.
    rec_cuda0 = make_placement_record(3, energy=-0.75)
    rec_cuda0.context = ctx_cuda0
    lean_cuda0 = rec_cuda0.to_flat_dict(include_provenance=False)
    rebuilt = PlacementRecord.from_flat_dict(lean_cuda0)
    assert rebuilt.context.material_type == "slab"
    assert rebuilt.context.settings_hash() == "847460d02151"
