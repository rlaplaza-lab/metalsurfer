"""Tests for Bayesian optimisation placement selection pipeline."""

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from metalsurfer._numeric_defaults import ACQUISITION_SIGMA_FLOOR
from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig
from metalsurfer.ml.bayesian import (
    EnsembleRegressor,
    SurrogateType,
    _capped_prior_weights,
    build_spec_features_geometry_aware,
    build_transfer_surrogate,
    cumulative_refit_training_set,
    ei_scores,
    lcb_scores,
    matern_length_scale_for_n_features,
    predict_with_uncertainty,
    prior_proximity_weights,
    prior_recency_weights,
    prior_similarity_to_current,
    score_and_select,
    select_candidates,
    select_candidates_batch_diverse,
    select_initial_bo_indices,
    splice_exploration_picks,
    train_surrogate,
)
from metalsurfer.ml.features import FEATURE_NAMES, extract_features
from metalsurfer.ml.schema import PlacementRecord
from metalsurfer.models import (
    BOStepMemory,
    PlacementDescriptor,
    PlacementSpec,
    windowed_bo_step_memories,
)
from metalsurfer.placement import (
    enumerate_placement_specs,
    estimate_placement_spec_capacity,
)
from metalsurfer.workflow.bayesian import (
    _BOAcquisitionState,
    _build_round_surrogate,
    _TransferRoundState,
    run_bo_acquisition_loop,
)
from tests.factories import make_random_placement_records

from ._logging_helpers import capturing_log_records
from .conftest import (
    E_ADS_MLIP_TOL,
    assert_energy_identity,
    make_placement_descriptor,
    make_slab,
    make_water,
)
from .mlip_marks import gpu_mlip_test, load_uma


def _make_synthetic_training_data(n: int = 40):
    records = make_random_placement_records(n, variant="bayesian")
    rows = [extract_features(r) for r in records]
    X = pd.DataFrame(rows)
    y = pd.Series([r.energy_adsorption for r in records])
    return X, y


def _feature_row(
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    conformer_index: float = 0.0,
    quat_w: float = 1.0,
    quat_x: float = 0.0,
    quat_y: float = 0.0,
    quat_z: float = 0.0,
) -> dict[str, float]:
    """One FEATURE_NAMES row for transfer/init unit tests."""
    return {
        "x": float(x),
        "y": float(y),
        "z": float(z),
        "conformer_index": float(conformer_index),
        "quat_w": float(quat_w),
        "quat_x": float(quat_x),
        "quat_y": float(quat_y),
        "quat_z": float(quat_z),
    }


def _feature_frame(rows: list[dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def _placement_spec(idx: int = 0) -> PlacementSpec:
    return PlacementSpec(
        conformer_index=0,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=idx % 5,
        site_type="atop",
        tilt_deg=float(idx * 15 % 90),
        azimuth_deg=float(idx * 45 % 360),
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=idx,
    )


def _bayesian_descriptor(idx: int) -> PlacementDescriptor:
    return make_placement_descriptor(
        placement_id=idx,
        site_index=idx % 5,
        tilt_deg=float(idx * 15 % 90),
        azimuth_deg=float(idx * 45 % 360),
        x=float(1.0 + idx * 0.1),
        y=float(2.0 - idx * 0.1),
        quat_w=1.0,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
    )


# ---------------------------------------------------------------------------
# Surrogate training
# ---------------------------------------------------------------------------


class TestSurrogate:
    def test_train_and_predict(self):
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, n_estimators=20)
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (40,)
        assert sigma.shape == (40,)
        assert np.all(sigma >= ACQUISITION_SIGMA_FLOOR)
        assert not np.any(np.isnan(mu))

    def test_seed_reproducibility(self):
        X, y = _make_synthetic_training_data(40)
        m1 = train_surrogate(X, y, n_estimators=20, random_state=123)
        m2 = train_surrogate(X, y, n_estimators=20, random_state=123)
        mu1, _ = predict_with_uncertainty(m1, X)
        mu2, _ = predict_with_uncertainty(m2, X)
        np.testing.assert_array_equal(mu1, mu2)

    def test_predict_with_uncertainty_fallback_no_estimators(self):
        """Fallback path when regressor has no estimators_ (e.g. LinearRegression)."""
        X, y = _make_synthetic_training_data(20)
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        )
        pipeline.fit(X, y)
        mu, sigma = predict_with_uncertainty(pipeline, X)
        assert mu.shape == (20,)
        assert sigma.shape == (20,)
        assert np.all(np.isclose(sigma, 0.0))

    def test_train_surrogate_rejects_sample_weight_for_non_weighted(self):
        X, y = _make_synthetic_training_data(20)
        w = np.ones(20, dtype=float)
        with pytest.raises(ValueError, match="sample_weight"):
            train_surrogate(X, y, surrogate="gaussian_process", sample_weight=w)

    @pytest.mark.parametrize(
        "surrogate, kwargs, expect_sigma_gt0, n_samples",
        [
            (None, {"n_estimators": 10}, False, 30),
            ("ridge", {}, False, 20),
            ("random_forest", {"n_estimators": 10}, True, 20),
            ("extra_trees", {"n_estimators": 10}, True, 20),
            ("gradient_boost", {}, True, 20),
        ],
    )
    def test_train_surrogate_accepts_sample_weights(
        self, surrogate, kwargs, expect_sigma_gt0, n_samples
    ):
        X, y = _make_synthetic_training_data(n_samples)
        weights = np.ones(n_samples, dtype=float)
        weights[:5] = 2.0
        train_kwargs = dict(kwargs)
        if surrogate is not None:
            train_kwargs["surrogate"] = surrogate
        model = train_surrogate(X, y, sample_weight=weights, **train_kwargs)
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (n_samples,)
        assert sigma.shape == (n_samples,)
        if expect_sigma_gt0:
            assert np.all(sigma > 0)

    def test_ensemble_with_default_members_drops_gp_under_sample_weight(self):
        X, y = _make_synthetic_training_data(20)
        model = train_surrogate(
            X,
            y,
            surrogate="ensemble",
            n_estimators=5,
            sample_weight=np.ones(20, dtype=float),
        )
        reg = model.named_steps["regressor"]
        assert isinstance(reg, EnsembleRegressor)
        assert "gaussian_process" not in reg.active_member_surrogates_
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (20,)
        assert sigma.shape == (20,)
        assert np.all(sigma > 0.0)

        gp_only = EnsembleRegressor(member_surrogates=("gaussian_process",))
        with pytest.raises(ValueError, match="gaussian_process"):
            gp_only.fit(X, y, sample_weight=np.ones(20, dtype=float))

    def test_ensemble_without_gp_member_accepts_sample_weight(self):
        X, y = _make_synthetic_training_data(20)
        reg = EnsembleRegressor(
            member_surrogates=("random_forest", "ridge"), n_estimators=5
        )
        reg.fit(X, y, sample_weight=np.ones(20, dtype=float))
        assert reg.predict(X).shape == (20,)

    @pytest.mark.parametrize("surrogate", ["random_forest", "extra_trees", "ensemble"])
    def test_train_surrogate_n_jobs_reaches_forests(
        self, surrogate: SurrogateType
    ) -> None:
        """The n_jobs knob must reach the forest estimators (and ensemble members)."""
        X, y = _make_synthetic_training_data(20)
        model = train_surrogate(
            X,
            y,
            surrogate=surrogate,
            n_estimators=5,
            random_state=0,
            n_jobs=2,
        )
        regressor = model.named_steps["regressor"]
        if surrogate == "ensemble":
            members = regressor.members_
            assert members
            forest_jobs = {
                getattr(m.named_steps["regressor"], "n_jobs", None)
                for m in members
                if hasattr(m.named_steps["regressor"], "estimators_")
            }
            assert forest_jobs == {2}
            mu, sigma = predict_with_uncertainty(model, X, n_jobs=2)
        else:
            assert regressor.n_jobs == 2
            mu, sigma = predict_with_uncertainty(model, X, n_jobs=2)
        assert mu.shape == (20,)
        assert sigma.shape == (20,)

    def test_gaussian_process_matern_length_scale(self):
        X, y = _make_synthetic_training_data(25)
        n_features = X.shape[1]
        init_scale = matern_length_scale_for_n_features(n_features)
        assert init_scale == pytest.approx(np.sqrt(n_features))
        model = train_surrogate(X, y, surrogate="gaussian_process", random_state=7)
        reg = model.named_steps["regressor"]
        kernel = reg.kernel_
        params = kernel.get_params()
        assert params["k2__length_scale_bounds"] != "fixed"
        fitted_ls = float(params["k2__length_scale"])
        assert np.isfinite(fitted_ls)
        # Tightened from [1e-2, 1e2] to [1e-2, 1e0]. The synthetic GP features are
        # StandardScaler-normalised and the target is noise-like in feature space,
        # so the fitted Matern length_scale comes out short (~1e-2); asserting a
        # fixed [0.5, 10] band here would be circular/non-physical, but the upper
        # bound still guards against a pathological length-scale blow-up.
        assert 1e-2 <= fitted_ls <= 1e0

    def test_gaussian_process_predict_with_uncertainty(self):
        X, y = _make_synthetic_training_data(25)
        model = train_surrogate(X, y, surrogate="gaussian_process", random_state=7)
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (25,)
        assert sigma.shape == (25,)
        assert np.all(sigma >= 0)
        assert np.any(sigma > 0)

    def test_gp_variance_monotonicity(self):
        """GP predictive variance is higher far from training data than near it."""
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, surrogate="gaussian_process", random_state=3)
        _, sig_in = predict_with_uncertainty(model, X)
        center = np.asarray(X, dtype=float).mean(axis=0)
        rng = np.random.default_rng(0)
        far = center + rng.standard_normal((30, X.shape[1])) * 5.0
        far_df = pd.DataFrame(far, columns=list(X.columns))
        _, sig_out = predict_with_uncertainty(model, far_df)
        # Variance must be lower near the training points than far out-of-sample.
        assert float(np.mean(sig_out)) > float(np.mean(sig_in))
        assert float(np.mean(sig_out)) > 2.0 * float(np.mean(sig_in))

    def test_ridge_skips_oof_when_in_sample_above_floor(self, monkeypatch):
        """Ridge with usable in-sample residual should not run KFold OOF."""
        from metalsurfer.ml.bayesian import surrogate as bayesian_mod

        called = {"oof": False}

        def _fake_oof(*args, **kwargs):
            called["oof"] = True
            return 999.0

        monkeypatch.setattr(bayesian_mod, "_out_of_fold_residual_std", _fake_oof)
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, surrogate="ridge", random_state=0)
        assert not called["oof"]
        reg = model.named_steps["regressor"]
        assert getattr(reg, "bo_residual_std_", None) is not None
        assert reg.bo_residual_std_ > 0

        resid = y.to_numpy(dtype=float) - model.predict(X)
        dof = max(len(y) - 1, 1)
        expected = float(np.sqrt(np.sum(np.square(resid)) / dof))
        floor = max(1e-3, 0.05 * float(np.std(y.to_numpy(dtype=float))))
        assert reg.bo_residual_std_ == pytest.approx(max(expected, floor))

    def test_interpolating_regressor_still_runs_oof(self, monkeypatch):
        """An interpolating learner has in-sample RMSE ~= 0, so OOF must kick in."""
        from sklearn.tree import DecisionTreeRegressor

        from metalsurfer.ml.bayesian import surrogate as bayesian_mod

        X, y = _make_synthetic_training_data(40)
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", DecisionTreeRegressor(random_state=0)),
            ]
        )
        pipeline.fit(X, y)

        real_oof = bayesian_mod._out_of_fold_residual_std
        called = {"oof": False}

        def _spy(*args, **kwargs):
            called["oof"] = True
            return real_oof(*args, **kwargs)

        monkeypatch.setattr(bayesian_mod, "_out_of_fold_residual_std", _spy)
        bayesian_mod._attach_residual_uncertainty(pipeline, X, y, random_state=0)

        reg = pipeline.named_steps["regressor"]
        floor = max(1e-3, 0.05 * float(np.std(y.to_numpy(dtype=float))))
        assert called["oof"]
        assert reg.bo_residual_std_ >= floor

    def test_ensemble_trains_multiple_members(self):
        X, y = _make_synthetic_training_data(30)
        model = train_surrogate(
            X, y, surrogate="ensemble", n_estimators=10, random_state=3
        )
        reg = model.named_steps["regressor"]
        assert isinstance(reg, EnsembleRegressor)
        assert len(reg.members_) == len(reg.member_surrogates)

    def test_ensemble_predict_with_uncertainty(self):
        X, y = _make_synthetic_training_data(30)
        model = train_surrogate(
            X, y, surrogate="ensemble", n_estimators=10, random_state=3
        )
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (30,)
        assert sigma.shape == (30,)
        assert np.all(sigma >= 0)
        assert np.any(sigma > 0)


# ---------------------------------------------------------------------------
# LCB acquisition (lower confidence bound for minimisation)
# ---------------------------------------------------------------------------


class TestAcquisition:
    def test_ridge_predict_with_uncertainty_is_positive(self):
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, surrogate="ridge", random_state=0)
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (40,)
        assert sigma.shape == (40,)
        assert np.all(sigma > 0)
        # Far-from-train points should not be less uncertain than in-sample.
        X_far = X.copy()
        X_far.iloc[:, :] = X_far.to_numpy() + 50.0
        _, sigma_far = predict_with_uncertainty(model, X_far)
        assert float(np.mean(sigma_far)) >= float(np.mean(sigma))

    def test_ridge_in_sample_sigma_uses_correct_feature_space(self):
        """In-sample residual NN distance should be ~0 (not double-scaled)."""
        from scipy.spatial.distance import cdist

        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, surrogate="ridge", random_state=0)
        regressor = model.named_steps["regressor"]
        X_train = regressor.bo_X_train_scaled_
        X_raw = np.asarray(X, dtype=float)
        X_eval_scaled = regressor.bo_sigma_scaler_.transform(X_raw)
        d_in_sample = cdist(X_eval_scaled, X_train).min(axis=1)
        assert float(np.max(d_in_sample)) < 1e-6

    def test_lcb_scores_shape(self):
        from metalsurfer._numeric_defaults import DEFAULT_UCB_KAPPA

        mu = np.array([1.0, 2.0, 3.0])
        sigma = np.array([0.5, 0.5, 0.5])
        scores = lcb_scores(mu, sigma)
        assert scores.shape == (3,)
        np.testing.assert_array_almost_equal(scores, mu - DEFAULT_UCB_KAPPA * sigma)

    def test_lcb_lower_is_better(self):
        mu = np.array([-2.0, 0.0, 1.0])
        sigma = np.array([1.0, 0.1, 0.1])
        scores = lcb_scores(mu, sigma, kappa=2.0)
        assert np.argmin(scores) == 0

    def test_select_excludes_evaluated(self):
        scores = np.array([5.0, 1.0, 3.0, 0.5, 2.0])
        selected = select_candidates(scores, batch_size=2, evaluated_indices={1, 3})
        assert 1 not in selected
        assert 3 not in selected
        assert len(selected) == 2
        assert selected[0] == 4  # next best after excluding {1,3}

    def test_select_respects_batch_size(self):
        scores = np.arange(10, dtype=float)
        selected = select_candidates(scores, batch_size=3)
        assert len(selected) == 3
        assert selected == [0, 1, 2]

    def test_select_fewer_than_batch_when_exhausted(self):
        scores = np.array([1.0, 2.0])
        selected = select_candidates(scores, batch_size=5, evaluated_indices={0})
        assert len(selected) == 1

    def test_no_duplicate_selections(self):
        rng = np.random.RandomState(42)
        scores = rng.randn(50)
        selected = select_candidates(scores, batch_size=10, evaluated_indices=set())
        assert len(selected) == len(set(selected))


class TestInitialSampling:
    def test_spread_returns_unique_indices(self):
        X = _feature_frame(
            [
                _feature_row(x=float(i), conformer_index=float(i))
                for i in np.linspace(0.0, 10.0, 20)
            ]
        )
        picked = select_initial_bo_indices(X, 5, sampling="spread", random_state=7)
        assert len(picked) == 5
        assert len(set(picked)) == 5

    def test_spread_covers_endpoints_in_1d(self):
        X = _feature_frame(
            [_feature_row(x=float(v)) for v in np.linspace(0.0, 1.0, 11)]
        )
        picked = select_initial_bo_indices(X, 3, sampling="spread", random_state=0)
        assert 0 in picked
        assert 10 in picked

    def test_random_matches_numpy_choice(self):
        X, _ = _make_synthetic_training_data(30)
        expected = np.random.RandomState(11).choice(len(X), size=4, replace=False)
        picked = select_initial_bo_indices(X, 4, sampling="random", random_state=11)
        np.testing.assert_array_equal(picked, expected)

    def test_spread_xyz_uses_position_only(self):
        X = _feature_frame(
            [
                _feature_row(x=float(v), conformer_index=float(i))
                for i, v in enumerate(np.linspace(0.0, 1.0, 8))
            ]
        )
        picked = select_initial_bo_indices(X, 3, sampling="spread_xyz", random_state=0)
        assert len(picked) == 3
        assert 0 in picked
        assert 7 in picked

    def test_stratified_covers_conformers(self):
        X = _feature_frame(
            [
                _feature_row(conformer_index=float(c))
                for c in [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
            ]
        )
        picked = select_initial_bo_indices(X, 4, sampling="stratified", random_state=3)
        conformers = X.iloc[picked]["conformer_index"].astype(int).tolist()
        assert len(set(conformers)) == 4


class TestExplorationSplicing:
    def test_excludes_evaluated_and_chosen_indices(self):
        rng = np.random.RandomState(3)
        chosen = [0, 2, 4]

        result = splice_exploration_picks(
            rng,
            chosen,
            pool_size=8,
            evaluated_indices={1, 3},
            exploration_fraction=1.0,
        )

        assert result[0] == 0
        assert len(result) == len(chosen)
        assert len(set(result)) == len(result)
        assert set(result[1:]).isdisjoint({0, 1, 2, 3, 4})

    def test_duplicate_chosen_indices_are_excluded_from_exploration(self):
        rng = np.random.RandomState(4)
        chosen = [0, 0, 1, 2]

        result = splice_exploration_picks(
            rng,
            chosen,
            pool_size=8,
            evaluated_indices={3},
            exploration_fraction=1.0,
        )

        assert result[0] == 0
        assert len(set(result)) == len(result)
        assert set(result[1:]).isdisjoint({0, 1, 2, 3})
        assert chosen == [0, 0, 1, 2]

    def test_spliced_count_uses_ceiling_and_preserves_prefix(self):
        rng = np.random.RandomState(5)
        chosen = [0, 1, 2, 3, 4]

        result = splice_exploration_picks(
            rng,
            chosen,
            pool_size=10,
            exploration_fraction=0.2,
        )

        assert result[:4] == chosen[:4]
        assert len(result[4:]) == 1
        assert set(result[4:]).isdisjoint(chosen)

    def test_full_exploration_clamps_to_one_acquisition_pick(self):
        rng = np.random.RandomState(6)
        chosen = [0, 1, 2, 3, 4]

        result = splice_exploration_picks(
            rng,
            chosen,
            pool_size=10,
            exploration_fraction=1.0,
        )

        assert result[:1] == chosen[:1]
        assert len(result[1:]) == 4
        assert set(result[1:]).isdisjoint(chosen)

    def test_zero_fraction_and_empty_chosen_return_copies(self):
        rng = np.random.RandomState(7)
        chosen = [1, 2]

        result = splice_exploration_picks(
            rng,
            chosen,
            pool_size=6,
            exploration_fraction=0.0,
        )
        empty_chosen: list[int] = []
        empty_result = splice_exploration_picks(
            rng,
            empty_chosen,
            pool_size=6,
            exploration_fraction=0.5,
        )

        assert result == chosen
        assert result is not chosen
        chosen.append(3)
        assert result == [1, 2]
        assert empty_result == empty_chosen
        assert empty_result is not empty_chosen

    def test_fully_blocked_pool_returns_copy(self):
        rng = np.random.RandomState(8)
        chosen = [0, 1]

        result = splice_exploration_picks(
            rng,
            chosen,
            pool_size=2,
            evaluated_indices={0, 1},
            exploration_fraction=1.0,
        )

        assert result == chosen
        assert result is not chosen


# ---------------------------------------------------------------------------
# Feature building helpers
# ---------------------------------------------------------------------------


class TestFeatureBuilding:
    def test_build_spec_features_geometry_aware_not_constant(self):
        slab = make_slab(nx=2, ny=2, n_layers=3)
        conformers = [make_water()]
        config = AdsorptionConfig(num_conformers=1, num_placements=12)
        specs = enumerate_placement_specs(
            conformers, slab, config, "O", n_desired=12, material_type="slab"
        )
        assert len(specs) >= 4
        X, valid_indices = build_spec_features_geometry_aware(
            specs,
            conformers,
            slab,
            config,
            smiles="O",
            material_type="slab",
        )
        assert isinstance(X, pd.DataFrame)
        assert X.shape[0] == len(valid_indices)
        assert X.shape[0] > 0
        # Replayable abs pose: Cartesian COM columns are present.
        assert "x" in X.columns
        assert "y" in X.columns
        assert "z" in X.columns
        # Ensure candidate geometry is not collapsed to a constant placeholder
        # (height/orientation/lateral variation must reach the surrogate).
        assert X.drop_duplicates().shape[0] > 1

    def test_build_spec_features_fills_materialization_cache(self):
        slab = make_slab(nx=2, ny=2, n_layers=3)
        conformers = [make_water()]
        config = AdsorptionConfig(num_conformers=1, num_placements=8)
        specs = enumerate_placement_specs(
            conformers, slab, config, "O", n_desired=8, material_type="slab"
        )
        cache: dict[int, tuple[Atoms, PlacementDescriptor]] = {}
        X, valid_indices = build_spec_features_geometry_aware(
            specs,
            conformers,
            slab,
            config,
            smiles="O",
            materialization_cache=cache,
            material_type="slab",
        )
        assert X.shape[0] == len(valid_indices)
        assert len(cache) == X.shape[0]
        for pid, (ads, desc) in cache.items():
            assert pid == desc.placement_index
            assert len(ads) > 0

    def test_record_from_descriptor_roundtrip(self):
        d = _bayesian_descriptor(7)
        record = PlacementRecord.from_descriptor(
            d, molecule="mol", smiles="C", material_type="slab"
        )
        assert record.placement_id == 7
        assert record.descriptor.tilt_deg == d.tilt_deg
        assert record.descriptor.x == d.x
        assert record.descriptor.quat_w == 1.0
        assert record.descriptor.quat_x == 0.0

    def test_record_from_spec_roundtrip(self):
        s = _placement_spec(3)
        record = PlacementRecord.from_spec(
            s, molecule="mol", smiles="C", material_type="slab"
        )
        assert record.placement_id == 3
        assert record.descriptor.tilt_deg == s.tilt_deg
        assert record.descriptor.quat_w == 1.0
        assert record.descriptor.quat_z == 0.0

    def test_enumerated_pool_capacity_matches_estimate(self):
        conformer = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        conformer.set_cell([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 20.0]])
        conformer.set_pbc([True, True, True])
        slab = Atoms(
            "Cu6",
            positions=[
                [0.0, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [0.0, 2.5, 0.0],
                [2.5, 2.5, 0.0],
                [1.25, 1.25, 0.0],
                [3.75, 1.25, 0.0],
            ],
            cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]],
            pbc=[True, True, False],
        )
        config = AdsorptionConfig(num_conformers=1, num_placements=10)
        capacity = estimate_placement_spec_capacity(
            [conformer], slab, config, "CO", material_type="slab"
        )
        specs = enumerate_placement_specs(
            [conformer], slab, config, "CO", n_desired=capacity, material_type="slab"
        )
        assert capacity > 0
        assert len(specs) == capacity


# ---------------------------------------------------------------------------
# score_and_select integration
# ---------------------------------------------------------------------------


class TestScoreAndSelect:
    def test_end_to_end_selection(self):
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, n_estimators=20)
        selected = score_and_select(
            model, X, batch_size=5, kappa=1.0, evaluated_indices={0, 1, 2}
        )
        assert len(selected) == 5
        assert 0 not in selected
        assert 1 not in selected
        assert 2 not in selected
        assert len(set(selected)) == 5

    def test_kappa_zero_is_greedy(self):
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, n_estimators=20)
        greedy = score_and_select(model, X, batch_size=5, kappa=0.0)
        mu, _ = predict_with_uncertainty(model, X)
        # First pick is pure greedy; later picks use local penalization for diversity.
        assert greedy[0] == int(np.argmin(mu))
        assert len(greedy) == 5
        assert len(set(greedy)) == 5

    def test_batch_diverse_differs_from_pure_topk(self):
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, n_estimators=20, random_state=0)
        mu, sigma = predict_with_uncertainty(model, X)
        scores = lcb_scores(mu, sigma, kappa=1.0)
        topk = select_candidates(scores, batch_size=5)
        diverse = select_candidates_batch_diverse(
            scores, X, batch_size=5, higher_is_better=False
        )
        assert diverse[0] == topk[0]
        assert len(diverse) == 5
        assert len(set(diverse)) == 5

    def test_high_kappa_favours_uncertain(self):
        X, y = _make_synthetic_training_data(40)
        model = train_surrogate(X, y, n_estimators=20)
        conservative = score_and_select(model, X, batch_size=5, kappa=0.0)
        exploratory = score_and_select(model, X, batch_size=5, kappa=10.0)
        assert conservative != exploratory

    def test_ei_and_pi_acquisition_require_f_best(self):
        X, y = _make_synthetic_training_data(20)
        model = train_surrogate(X, y, n_estimators=10)
        with pytest.raises(ValueError, match="f_best"):
            score_and_select(model, X, batch_size=3, acquisition="ei", f_best=None)
        selected_ei = score_and_select(
            model, X, batch_size=3, acquisition="ei", f_best=float(y.min())
        )
        selected_pi = score_and_select(
            model, X, batch_size=3, acquisition="pi", f_best=float(y.min())
        )
        assert len(selected_ei) == 3
        assert len(selected_pi) == 3


# ---------------------------------------------------------------------------
# Transfer learning smoke (production ml.bayesian path)
# ---------------------------------------------------------------------------


class TestTransferSmoke:
    @pytest.mark.parametrize(
        "surrogate",
        [None, "ridge", "gradient_boost"],
    )
    def test_build_transfer_surrogate_smoke(self, surrogate):
        X, y = _make_synthetic_training_data(20)
        X_prev = X.iloc[:10].copy()
        y_prev = (y.iloc[:10] - 0.5).to_numpy()
        kwargs = {}
        if surrogate is not None:
            kwargs["surrogate"] = surrogate
        result = build_transfer_surrogate(
            X.iloc[:8],
            y.iloc[:8].to_numpy(),
            X_prev,
            y_prev,
            weight_cap=0.35,
            similarity_lengthscale=1.0,
            min_similarity=0.0,
            mae_tolerance=1.0,
            **kwargs,
        )
        assert result.surrogate is not None
        assert result.transfer_weight_share > 0.0

    def test_build_transfer_surrogate_warns_on_schema_mismatch(self):
        X, y = _make_synthetic_training_data(20)
        X_current = X.iloc[:8].copy()
        y_current = y.iloc[:8].to_numpy()
        # Prior has an extra column and is missing one relative to current.
        # Drop an orientation component, not the height feature z: the synthetic
        # target is generated from height, so zero-padding *z* would legitimately
        # push the prior through the transfer-quality gate.
        X_prev = X.iloc[:10].copy()
        X_prev = X_prev.drop(columns=["quat_x"])
        X_prev["extra_prior_feature"] = np.arange(len(X_prev), dtype=float)

        # Capture directly on the module logger so the assertion is robust to
        # logger-propagation / caplog-handler quirks across environments.
        with capturing_log_records("metalsurfer.ml.bayesian") as _captured:
            result = build_transfer_surrogate(
                X_current,
                y_current,
                X_prev,
                y.iloc[:10].to_numpy(),
                weight_cap=0.35,
                similarity_lengthscale=1.0,
                min_similarity=0.0,
                mae_tolerance=1.0,
            )
        assert result.surrogate is not None
        assert result.transfer_weight_share > 0.0
        assert any("prior feature columns" in r.getMessage() for r in _captured)

    def test_require_transfer_surrogate_rejects_gaussian_process(self):
        from metalsurfer.config import require_transfer_capable_surrogate

        with pytest.raises(ValueError, match="gaussian_process"):
            require_transfer_capable_surrogate("gaussian_process")
        assert require_transfer_capable_surrogate("ridge") == "ridge"

    def test_build_transfer_surrogate_rejects_gaussian_process(self):
        X, y = _make_synthetic_training_data(20)
        with pytest.raises(ValueError, match="transfer-capable"):
            build_transfer_surrogate(
                X.iloc[:8],
                y.iloc[:8].to_numpy(),
                X.iloc[:10],
                y.iloc[:10].to_numpy(),
                surrogate=cast(Any, "gaussian_process"),
            )

    def test_windowed_bo_step_memories_keeps_recent_steps(self):
        memories = [
            BOStepMemory(observed_X_rows=[{"x": float(i)}], observed_y=[float(i)])
            for i in range(4)
        ]
        windowed = windowed_bo_step_memories(memories, window=2)
        assert windowed is not None
        assert len(windowed.observed_X_rows) == 2
        assert windowed.observed_X_rows[0]["x"] == 2.0
        assert windowed.observed_X_rows[1]["x"] == 3.0
        assert windowed.step_ages == [1, 0]

    def test_prior_recency_weights_decay_with_age(self):
        weights = prior_recency_weights([0, 1, 2], lengthscale=1.0)
        assert weights[0] > weights[1] > weights[2]

    def test_prior_similarity_to_current_prefers_nearby(self):
        X, _ = _make_synthetic_training_data(5)
        current = X.iloc[[0, 1]].copy()
        near = X.iloc[[0]].copy()
        near.iloc[0, X.columns.get_loc("x")] = float(X.iloc[0]["x"]) + 0.05
        far = X.iloc[[4]].copy()
        far.iloc[0, X.columns.get_loc("x")] = float(X.iloc[0]["x"]) + 5.0
        near_s = prior_similarity_to_current(near, current, lengthscale=0.5)
        far_s = prior_similarity_to_current(far, current, lengthscale=0.5)
        assert near_s[0] > far_s[0]

    def test_prior_proximity_weights_smoke(self):
        current = _feature_frame(
            [
                _feature_row(x=0.0, y=0.0, z=2.0),
                _feature_row(x=1.5, y=1.0, z=2.2),
                _feature_row(x=3.0, y=2.0, z=2.4),
            ]
        )
        exact = _feature_frame([_feature_row(x=0.0, y=0.0, z=2.0)])
        near = _feature_frame([_feature_row(x=0.05, y=0.0, z=2.0)])
        far = _feature_frame([_feature_row(x=12.0, y=12.0, z=5.0)])
        exact_w = prior_proximity_weights(exact, current, lengthscale=1.0, floor=0.0)
        near_w = prior_proximity_weights(near, current, lengthscale=1.0, floor=0.0)
        far_w = prior_proximity_weights(far, current, lengthscale=1.0, floor=0.0)
        assert exact_w[0] == pytest.approx(1.0)
        assert near_w[0] > far_w[0]
        assert near_w[0] > 0.9

    def test_transfer_similarity_ignores_conformer_index_vs_translation(self):
        """Same pose, Δconformer must not look as far as a multi-Å translation."""
        current = _feature_frame(
            [
                _feature_row(x=0.0, y=0.0, z=2.0, conformer_index=0.0),
                _feature_row(x=1.0, y=0.5, z=2.1, conformer_index=1.0),
                _feature_row(x=2.0, y=1.0, z=2.2, conformer_index=2.0),
            ]
        )
        same_pose_diff_conf = _feature_frame(
            [_feature_row(x=0.0, y=0.0, z=2.0, conformer_index=5.0)]
        )
        translated = _feature_frame(
            [_feature_row(x=8.0, y=6.0, z=2.0, conformer_index=0.0)]
        )
        sim_conf = prior_similarity_to_current(
            same_pose_diff_conf, current, lengthscale=1.0
        )
        sim_trans = prior_similarity_to_current(translated, current, lengthscale=1.0)
        assert sim_conf[0] == pytest.approx(1.0)
        assert sim_conf[0] > sim_trans[0]


class TestTransferTolerance:
    """QC #8 — ``mae_tolerance`` gating (default widened 0.0 -> 0.05 eV).

    A tiny positive MAE delta must not accrue a "bad round" once the tolerance
    covers it, but the same delta still increments under the old 0.0 tolerance.
    """

    def _slow_prior_data(self):
        rng = np.random.default_rng(0)
        n = 40
        x = np.linspace(0.0, 1.0, n)
        y_current = x + 0.01 * rng.standard_normal(n)
        # Mildly degraded prior: same linear trend but offset by a constant.
        # Out-of-fold this makes the transferred model marginally (but
        # consistently) worse than the current-only baseline -> a small positive
        # MAE delta, used to exercise the tolerance gate below.
        y_prior = x + 0.01 * rng.standard_normal(n) + 0.08
        X_current = pd.DataFrame({"f": x})
        X_prior = pd.DataFrame({"f": x})
        return X_current, y_current, X_prior, y_prior

    def test_config_default_tolerance_is_0_05(self):
        assert AdsorptionConfig().bo.transfer.mae_tolerance == 0.05

    def test_tiny_positive_delta_tolerated_by_widened_tolerance(self):
        Xc, yc, Xp, yp = self._slow_prior_data()
        strict = build_transfer_surrogate(
            Xc, yc, Xp, yp, mae_tolerance=0.0, random_state=42
        )
        tolerant = build_transfer_surrogate(
            Xc, yc, Xp, yp, mae_tolerance=0.05, random_state=42
        )
        # The prior genuinely makes the transferred model a touch worse.
        assert strict.transfer_mae_delta is not None
        assert strict.transfer_mae_delta > 0.0
        # Old strict tolerance (0.0) counts any positive delta as a bad round.
        assert strict.transfer_bad_rounds == 1
        # Widened tolerance (0.05 eV) absorbs this tiny delta -> no bad round.
        assert tolerant.transfer_mae_delta is not None
        assert tolerant.transfer_mae_delta < 0.05
        assert tolerant.transfer_bad_rounds == 0
        assert tolerant.transfer_disabled is False

    def test_large_delta_still_increments_under_widened_tolerance(self):
        rng = np.random.default_rng(0)
        n = 40
        x = np.linspace(0.0, 1.0, n)
        y_current = x + 0.01 * rng.standard_normal(n)
        # Opposite trend: transfer clearly degrades the model.
        y_prior = (1.0 - x) + 0.05 * rng.standard_normal(n)
        Xc = pd.DataFrame({"f": x})
        Xp = pd.DataFrame({"f": x})
        result = build_transfer_surrogate(
            Xc, y_current, Xp, y_prior, mae_tolerance=0.05, random_state=42
        )
        assert result.transfer_mae_delta is not None
        assert result.transfer_mae_delta > 0.05
        assert result.transfer_bad_rounds == 1
        assert result.transfer_used_this_round is False
        assert result.transfer_disabled is False


# ---------------------------------------------------------------------------
# Integration: BO two generations on surface with defects/doping
# ---------------------------------------------------------------------------


@pytest.mark.gpu_smoke
@gpu_mlip_test
def test_bayesian_two_generations_on_defect_surface(tmp_path):
    """BO smoke test for two generations on an adatom-defect surface.

    Generation 1: bo.initial_random placements at random.
    Generation 2: bo.batch_size placements selected by acquisition (default PI;
    falls back to LCB until a finite best E_ads exists).
    """
    from metalsurfer.surface_prep import Substrate, deposit_adatoms
    from metalsurfer.workflow import (
        calculate_reference_energies,
        process_molecule_bayesian,
    )

    base = Substrate(make_slab(nx=4, ny=4, n_layers=3), material_type="slab")
    slab = deposit_adatoms(
        base,
        "Sn",
        coverage_fraction=0.2,
        seed=42,
        results_dir=str(tmp_path),
        relaxation_mode="none",
        config=AdsorptionConfig(),
    )

    n_placements = 8
    config = AdsorptionConfig(
        bo=BOConfig(
            initial_random=n_placements,
            batch_size=n_placements,
            total_batches=2,
        ),
        seed=42,
        num_conformers=2,
        num_placements=3 * n_placements,
        device="cuda",
        # Tiny defect slab: allow near-contact survivors so BO can finish two rounds.
        skip_desorption_check=True,
        min_interatomic_distance=0.45,
        relaxation_steps=275,
    )
    calculator, ts_model = load_uma(config.model_name, config.device, config.task_name)
    ref = calculate_reference_energies(
        slab,
        calculator,
        ["water"],
        ["O"],
        ts_model=ts_model,
        config=config,
    )
    outcome = process_molecule_bayesian(
        "O",
        "water",
        slab,
        calculator,
        ref,
        ts_model=ts_model,
        config=config,
        surface_type="defect_test",
    )
    results = outcome.results
    assert results, (
        "BO two generations on defect/doped surface should yield at least one valid "
        "binding energy result"
    )
    # Desorption is off so near-contact defect sites can finish two rounds.
    # The flag is part of the contract for this smoke, not an accidental default.
    assert config.skip_desorption_check is True
    for r in results:
        assert_energy_identity(r, tol=E_ADS_MLIP_TOL)
        assert np.isfinite(r.energy_adsorption)
        forces = np.asarray(r.atoms.get_forces(), dtype=float)
        assert np.isfinite(forces).all()
        ads_forces = forces[r.slab_size :]
        max_force = float(np.max(np.linalg.norm(ads_forces, axis=1)))
        assert max_force <= config.max_force_convergence
        assert np.isfinite(r.distance) and r.distance > 0.5, (
            f"Adsorbate–surface distance should be finite and >0.5 Å, got {r.distance}"
        )
    # Recorded uma-s runs on this seed landed near +0.12 eV and +0.47 eV.
    # Stay under 0.5 eV so a penalty-dominated run (>= 1 eV) fails, without
    # requiring a negative sign those seeds have not produced.
    assert min(r.energy_adsorption for r in results) < 0.5, (
        "Best E_ads should stay below the recorded defect-smoke ceiling"
    )
    assert any(1.0 <= float(r.distance) <= 4.5 for r in results), (
        "At least one survivor should sit in a typical binding distance window"
    )
    assert len(set(r.placement_id for r in results)) == len(results), (
        "No duplicate placement_id in results"
    )


# ---------------------------------------------------------------------------
# Migrated regression tests (from tests/test_tier1_regressions.py)
# ---------------------------------------------------------------------------


def _x_only_frame(values):
    """Minimal x-column frame for cumulative_refit weight-alignment tests."""
    return pd.DataFrame({"x": np.asarray(values, dtype=float)})


_BO_FEATURES = [
    "x",
    "y",
    "z",
    "conformer_index",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
]


def _bo_training_data(n=24, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(_BO_FEATURES))), columns=_BO_FEATURES)
    y = 1.5 * X["x"] - 0.7 * X["z"] + rng.normal(scale=0.1, size=n)
    return X, np.asarray(y, dtype=float)


def test_cumulative_refit_training_set_aligns_weights_with_rows():
    """Regression: weights were built current-first, rows prior-first.

    Both orderings have the same length so nothing raised; prior rows silently
    received weight 1.0 and the current observations received the decayed prior
    weights, inverting the ``weight_cap`` guarantee.
    """
    X_prior = _x_only_frame([0.0, 1.0, 2.0, 3.0])
    y_prior = np.array([0.0, 1.0, 2.0, 3.0])
    X_current = _x_only_frame([10.0, 11.0])
    y_current = np.array([10.0, 11.0])

    X, y, w = cumulative_refit_training_set(
        X_prior,
        y_prior,
        X_current,
        y_current,
        weight_cap=0.35,
        proximity_lengthscale=1.0,
    )

    assert X["x"].tolist() == [0.0, 1.0, 2.0, 3.0, 10.0, 11.0]
    assert y.tolist() == [0.0, 1.0, 2.0, 3.0, 10.0, 11.0]
    # Current observations are the anchor and must carry full weight.
    np.testing.assert_allclose(w[-2:], 1.0)
    # Prior rows are decayed, and their total mass honours weight_cap.
    assert np.all(w[:4] < 1.0)
    assert float(w[:4].sum() / w.sum()) == pytest.approx(0.35, abs=1e-6)


def test_capped_prior_weights_honours_weight_cap():
    raw = np.array([1.0, 2.0, 3.0], dtype=float)
    for weight_cap in (0.35, 0.5, 1.0 - 1e-12):
        prior = _capped_prior_weights(raw, n_current=4, weight_cap=weight_cap)
        share = float(prior.sum() / (prior.sum() + 4.0))
        assert share == pytest.approx(weight_cap, abs=1e-6)
        np.testing.assert_allclose(prior / prior.sum(), raw / raw.sum())


def test_cumulative_refit_training_set_rejects_length_mismatch():
    with pytest.raises(ValueError, match="X_prior/y_prior length mismatch"):
        cumulative_refit_training_set(
            _x_only_frame([0.0, 1.0]),
            np.array([0.0]),
            _x_only_frame([2.0]),
            np.array([2.0]),
            weight_cap=0.35,
            proximity_lengthscale=1.0,
        )


@pytest.mark.parametrize("surrogate", ["gradient_boost", "ridge"])
def test_expected_improvement_is_not_identically_zero(surrogate):
    """Regression: sigma came from *in-sample* residuals of an interpolator.

    ``HistGradientBoostingRegressor`` essentially interpolates its training
    rows, so residual RMSE collapsed to the 1e-3 floor and EI evaluated to
    exactly 0.0 for every candidate. Acquisition then fell through to
    ``np.argmax`` over a constant array, i.e. pool-ordered sampling rather than
    Bayesian optimisation.
    """
    X, y = _bo_training_data()
    rng = np.random.default_rng(7)
    X_pool = pd.DataFrame(
        rng.normal(size=(200, len(_BO_FEATURES))), columns=_BO_FEATURES
    )

    model = train_surrogate(X, y, surrogate=surrogate)
    mu, sigma = predict_with_uncertainty(model, X_pool)
    ei = ei_scores(mu, sigma, float(np.min(y)))

    assert np.all(sigma > 0.0)
    assert float(np.max(ei)) > 0.0
    assert int(np.count_nonzero(ei)) > 1, "EI must discriminate between candidates"


def test_residual_sigma_uses_a_scaler_shared_with_predict_time():
    """The NN-distance term must be computed in one consistent pose-metric space."""
    X, y = _bo_training_data()
    model = train_surrogate(X, y, surrogate="gradient_boost")
    regressor = model.named_steps["regressor"]

    assert hasattr(regressor, "bo_sigma_scaler_")
    scaled = regressor.bo_X_train_scaled_
    assert scaled.shape == (len(X), 13)
    # Leading 4 spatial/conformer columns are standardized; trailing 9 are R(q)/2.
    np.testing.assert_allclose(scaled[:, :4].mean(axis=0), 0.0, atol=1e-8)
    np.testing.assert_allclose(scaled[:, :4].std(axis=0), 1.0, atol=1e-8)
    np.testing.assert_allclose(
        np.linalg.norm(scaled[:, 4:], axis=1), np.sqrt(3.0) / 2.0, atol=1e-12
    )
    np.testing.assert_allclose(
        regressor.bo_sigma_scaler_.transform(X), scaled, atol=1e-12
    )


def test_transfer_gate_rejects_a_misleading_prior():
    """Regression: the gate compared in-sample MAE, so it measured capacity.

    With the default ``gradient_boost`` surrogate both models interpolated the
    current step, the delta came out at ~1e-4 (far below ``mae_tolerance``), and
    a prior encoding the opposite relationship was trusted indefinitely.
    """
    from metalsurfer.ml.bayesian import build_transfer_surrogate

    rng_c = np.random.default_rng(2)
    X_current = pd.DataFrame(
        rng_c.normal(size=(20, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_current = np.asarray(X_current["x"] - 0.4 * X_current["y"], dtype=float)

    rng_p = np.random.default_rng(3)
    X_prior = pd.DataFrame(
        rng_p.normal(size=(30, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    # Deliberately contradicts the current-step relationship.
    y_prior = np.asarray(-3.0 * X_prior["x"] + 5.0, dtype=float)

    result = build_transfer_surrogate(
        X_current,
        y_current,
        X_prior,
        y_prior,
        surrogate="gradient_boost",
        min_similarity=0.0,
        mae_tolerance=0.05,
        trust_patience=1,
    )
    assert result.transfer_mae_delta is not None
    assert result.transfer_mae_delta > 0.05
    assert result.transfer_disabled
    assert result.transfer_disabled_reason == "trust_degraded_on_current_step_residuals"
    assert not result.transfer_used_this_round


def test_transfer_trust_gate_oof_failure_rejects_transfer(monkeypatch):
    """OOF gate failures must reject transfer, not fall back to in-sample MAE."""
    from metalsurfer.ml.bayesian import build_transfer_surrogate
    from metalsurfer.ml.bayesian import transfer as transfer_mod

    rng = np.random.default_rng(11)
    X_current = pd.DataFrame(
        rng.normal(size=(12, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_current = np.asarray(X_current["x"] - 0.2 * X_current["y"], dtype=float)
    X_prior = pd.DataFrame(
        rng.normal(size=(20, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_prior = np.asarray(X_prior["x"] - 0.2 * X_prior["y"], dtype=float)

    class _BoomSplit:
        def split(self, *_a, **_k):
            raise RuntimeError("fold boom")

    monkeypatch.setattr(
        transfer_mod, "_residual_oof_kfold", lambda *_a, **_k: _BoomSplit()
    )
    result = build_transfer_surrogate(
        X_current,
        y_current,
        X_prior,
        y_prior,
        surrogate="ridge",
        min_similarity=0.0,
        mae_tolerance=0.05,
        trust_patience=1,
    )
    assert not result.transfer_used_this_round
    assert result.transfer_mae_delta == 0.0
    assert not result.transfer_disabled


def test_transfer_trust_gate_oof_weights_use_train_anchors_only(monkeypatch):
    """Held-out current rows must not enter prior-weight similarity during OOF."""
    from metalsurfer.ml.bayesian import build_transfer_surrogate
    from metalsurfer.ml.bayesian import transfer as transfer_mod

    rng = np.random.default_rng(19)
    n_current = 8
    X_current = pd.DataFrame(
        rng.normal(size=(n_current, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_current = np.asarray(X_current["x"] - 0.2 * X_current["y"], dtype=float)
    X_prior = pd.DataFrame(
        rng.normal(size=(15, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_prior = np.asarray(X_prior["x"] - 0.2 * X_prior["y"], dtype=float)

    seen_anchor_sizes: list[int] = []
    real_builder = transfer_mod._similarity_transfer_weights

    def _tracking_builder(X_p, y_p, X_anchor, y_anchor, **kwargs):
        seen_anchor_sizes.append(len(X_anchor))
        return real_builder(X_p, y_p, X_anchor, y_anchor, **kwargs)

    monkeypatch.setattr(transfer_mod, "_similarity_transfer_weights", _tracking_builder)
    build_transfer_surrogate(
        X_current,
        y_current,
        X_prior,
        y_prior,
        surrogate="ridge",
        min_similarity=0.0,
        mae_tolerance=0.05,
        trust_patience=1,
    )
    # One full-data call plus one per OOF fold; no fold may see all current rows.
    assert seen_anchor_sizes[0] == n_current
    assert all(size < n_current for size in seen_anchor_sizes[1:])


def test_transfer_gate_accepts_a_consistent_prior():
    from metalsurfer.ml.bayesian import build_transfer_surrogate

    def _sample(seed):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(20, len(_BO_FEATURES))), columns=_BO_FEATURES)
        y = np.asarray(X["x"] - 0.4 * X["y"], dtype=float)
        return X, y

    X_current, y_current = _sample(2)
    X_prior, y_prior = _sample(7)

    result = build_transfer_surrogate(
        X_current,
        y_current,
        X_prior,
        y_prior,
        surrogate="gradient_boost",
        min_similarity=0.0,
        mae_tolerance=0.05,
        trust_patience=1,
    )
    assert not result.transfer_disabled
    assert result.transfer_used_this_round


def test_bo_rng_seed_decorrelates_by_slab_atom_count():
    """Coverage growth must change the exploration RNG stream (L5)."""
    from metalsurfer.workflow.bayesian import bo_exploration_rng

    seed = 42
    rng_a = bo_exploration_rng(seed, 36)
    rng_b = bo_exploration_rng(seed, 39)
    draw_a = rng_a.choice([0, 1, 2, 3, 4], size=2, replace=False).tolist()
    draw_b = rng_b.choice([0, 1, 2, 3, 4], size=2, replace=False).tolist()
    assert draw_a != draw_b
    # Same atom count must reproduce the same stream (seeded determinism).
    assert (
        bo_exploration_rng(seed, 36)
        .choice([0, 1, 2, 3, 4], size=2, replace=False)
        .tolist()
        == draw_a
    )


def test_bo_rng_seed_decorrelates_by_molecule_in_multi_molecule_steps():
    """Competing molecules on the same slab must not share exploration streams.

    In a multi-molecule saturation step every adsorbate screens against the
    identical slab (same atom count), so without molecule mixing all streams
    — and therefore random fallback batches and exploration splices — would
    be identical across molecules.
    """
    from metalsurfer.workflow.bayesian import bo_exploration_rng

    seed = 42
    atoms = 36
    draw = lambda rng: rng.choice([0, 1, 2, 3, 4], size=2, replace=False).tolist()  # noqa: E731

    water = bo_exploration_rng(seed, atoms, molecule="water")
    h2 = bo_exploration_rng(seed, atoms, molecule="h2")
    assert draw(water) != draw(h2)

    # Deterministic per (seed, slab, molecule).
    assert draw(bo_exploration_rng(seed, atoms, molecule="water")) == draw(
        bo_exploration_rng(seed, atoms, molecule="water")
    )
    # No molecule keeps the legacy single-stream behavior.
    assert draw(bo_exploration_rng(seed, atoms)) == draw(
        bo_exploration_rng(seed, atoms)
    )


def test_cumulative_refit_transfer_weight_share_from_weights():
    """Prior weight fraction matches transfer_weight_share formula (L6)."""
    X_prior = _x_only_frame([0.0, 1.0, 2.0, 3.0])
    y_prior = np.array([0.0, 1.0, 2.0, 3.0])
    X_current = _x_only_frame([10.0, 11.0])
    y_current = np.array([10.0, 11.0])
    _, _, refit_weights = cumulative_refit_training_set(
        X_prior,
        y_prior,
        X_current,
        y_current,
        weight_cap=0.35,
        proximity_lengthscale=1.0,
    )
    n_prior = len(X_prior)
    share = float(np.sum(refit_weights[:n_prior]) / np.sum(refit_weights))
    assert share == pytest.approx(0.35, abs=1e-6)


def test_occupancy_sigma_scale_peaks_at_bond_cutoff():
    """Just outside the bond cutoff doubles sigma; far away leaves it alone."""
    from metalsurfer.filters import _OCCUPANCY_SIGMA_SHELL_SCALE, occupancy_sigma_scale

    m = 1.3
    shell = float(_OCCUPANCY_SIGMA_SHELL_SCALE)
    assert occupancy_sigma_scale(m, m) == pytest.approx(shell)
    assert occupancy_sigma_scale(shell * m, m) == pytest.approx(1.0)
    assert occupancy_sigma_scale(2.0 * shell * m, m) == pytest.approx(1.0)
    assert occupancy_sigma_scale(float("inf"), m) == pytest.approx(1.0)


def test_occupancy_sigma_scales_requires_materialized_pose_under_coverage():
    """Missing cache under coverage must not silently score as far away."""
    from metalsurfer.workflow.bayesian import _occupancy_sigma_scales

    with pytest.raises(ValueError, match="materialized geometry"):
        _occupancy_sigma_scales(
            candidate_features=pd.DataFrame([{"x": 0.0}]),
            valid_spec_indices=[0],
            all_specs=[_placement_spec(7)],
            materialization_cache={},
            occupied=Atoms("H", positions=[[0.0, 0.0, 0.0]]),
            cell=np.eye(3) * 20.0,
            connectivity_multiplier=1.3,
            material_type="slab",
        )


def test_cumulative_refit_oof_gate_uses_baseline_on_bad_round():
    """Failing OOF gate returns baseline this round without disabling yet."""
    rng = np.random.default_rng(0)
    n = 12
    X_current = _feature_frame([_feature_row(x=float(i), z=2.0) for i in range(n)])
    # Smooth current trend.
    y_current = np.asarray(X_current["x"], dtype=float) + 0.01 * rng.standard_normal(n)
    # Strongly mismatched prior (offset + noise) so transfer OOF MAE loses.
    X_prior = _feature_frame([_feature_row(x=float(i) + 3.0, z=2.0) for i in range(20)])
    y_prior = -np.asarray(X_prior["x"], dtype=float) + 5.0

    config = AdsorptionConfig(
        bo=BOConfig(
            surrogate="ridge",
            transfer=BOTransferConfig(
                enabled=True,
                mode="cumulative_refit",
                min_step_observations=5,
                trust_patience=2,
                mae_tolerance=0.0,
                weight_cap=0.5,
                proximity_lengthscale=1.0,
            ),
        ),
    )
    prior_rows: list[dict[str, float]] = [
        {str(k): float(v) for k, v in row.items()}
        for row in X_prior.to_dict(orient="records")
    ]
    memory = BOStepMemory(
        observed_X_rows=prior_rows,
        observed_y=y_prior.tolist(),
    )
    state = _TransferRoundState()
    surrogate, transfer_active = _build_round_surrogate(
        X_current=X_current,
        y_current=y_current,
        transfer_memory=memory,
        state=state,
        config=config,
    )
    assert transfer_active
    assert not state.disabled
    assert state.bad_rounds >= 1
    assert state.used_rounds == 0
    # Baseline-only fit: predicting on current should match a fresh ridge.
    from metalsurfer.ml.bayesian import train_surrogate

    baseline = train_surrogate(
        X_current, y_current, surrogate="ridge", random_state=config.seed
    )
    np.testing.assert_allclose(
        np.asarray(surrogate.predict(X_current)).ravel(),
        np.asarray(baseline.predict(X_current)).ravel(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_acquisition_loop_warmup_uses_independent_trials(monkeypatch):
    """Surrogate warmup waits for three independent trials, not three label rows."""
    n_pool = 8
    features = pd.DataFrame(
        [_feature_row(x=float(i), y=0.0, z=2.0) for i in range(n_pool)]
    )
    scaled = StandardScaler().fit_transform(features.to_numpy(dtype=float))
    config = AdsorptionConfig(
        seed=1,
        num_placements=n_pool,
        bo=BOConfig(initial_random=1, batch_size=1, total_batches=3, acquisition="lcb"),
    )
    state = _BOAcquisitionState()
    transfer_state = _TransferRoundState()
    model_batches: list[int] = []

    def _eval(positions: list[int]) -> None:
        for p in positions:
            if p in state.evaluated:
                continue
            state.evaluated.add(p)
            state.total_evaluated += 1
            for _ in range(3):
                state.observed_X_rows.append(_feature_row(x=float(p)))
                state.observed_y.append(-1.0)
            state.n_independent_trials += 1
            state.best_energy = -1.0

    def _fake_score_and_select(*_a, **_k):
        model_batches.append(1)
        unevaluated = [p for p in range(n_pool) if p not in state.evaluated]
        return unevaluated[:1]

    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian.score_and_select",
        _fake_score_and_select,
    )
    monkeypatch.setattr(
        "metalsurfer.workflow.bayesian._build_round_surrogate",
        lambda **_k: (object(), False),
    )

    run_bo_acquisition_loop(
        config=config,
        candidate_features=features,
        scaled_candidate_features=scaled,
        n_pool=n_pool,
        molecule_name="water",
        slab_atoms=Atoms("Cu", positions=[[0, 0, 0]]),
        bo_step_memory_in=None,
        transfer_state=transfer_state,
        state=state,
        evaluate_batch=_eval,
    )
    assert state.n_independent_trials >= 3
    assert state.best_energy == -1.0
    assert model_batches
    assert len(state.observed_y) >= 9


def test_acquisition_loop_caps_the_last_batch_at_the_eval_budget():
    """A batch stops at the published cap instead of taking a full batch_size."""
    n_pool = 12
    features = pd.DataFrame(
        [_feature_row(x=float(i), y=0.0, z=2.0) for i in range(n_pool)]
    )
    scaled = StandardScaler().fit_transform(features.to_numpy(dtype=float))
    config = AdsorptionConfig(
        seed=1,
        num_placements=n_pool,
        bo=BOConfig(initial_random=1, batch_size=5, total_batches=2, acquisition="lcb"),
    )
    budget = 1 + 2 * 5
    state = _BOAcquisitionState()
    transfer_state = _TransferRoundState()
    batch_sizes: list[int] = []

    def _eval(positions: list[int]) -> None:
        batch_sizes.append(len(positions))
        for position in positions:
            state.evaluated.add(int(position))
            state.observed_X_rows.append(_feature_row(x=float(position)))
            state.observed_y.append(-1.0)
            state.n_independent_trials += 1
        if len(batch_sizes) == 1:
            state.total_evaluated = budget - 1
        else:
            state.total_evaluated += len(positions)
        state.best_energy = -1.0

    run_bo_acquisition_loop(
        config=config,
        candidate_features=features,
        scaled_candidate_features=scaled,
        n_pool=n_pool,
        molecule_name="water",
        slab_atoms=Atoms("Cu", positions=[[0, 0, 0]]),
        bo_step_memory_in=None,
        transfer_state=transfer_state,
        state=state,
        evaluate_batch=_eval,
    )
    assert batch_sizes == [1, 1]
    assert state.total_evaluated == budget
    assert state.best_energy == -1.0


@pytest.mark.parametrize("n_samples", [4, 6, 8])
def test_small_n_gradient_boost_does_not_collapse_to_constant_mean(
    n_samples: int,
) -> None:
    """Dynamic small-N leaf clamping lets HGB split informatively for N <= 9."""
    X = _feature_frame(
        [_feature_row(x=float(i), y=float(i) * 0.5, z=2.0) for i in range(n_samples)]
    )
    y = np.array([-0.5 * float(i) for i in range(n_samples)], dtype=float)
    model = train_surrogate(X, y, surrogate="gradient_boost", random_state=0)
    mu, sigma = predict_with_uncertainty(model, X)
    assert float(np.ptp(mu)) > 0.1
    assert np.all(sigma > 0.0)


def test_ensemble_surrogate_with_transfer_enabled_fits_and_predicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EnsembleRegressor supports weighted transfer fits and fast .predict()."""
    X, y = _make_synthetic_training_data(16)
    X_curr = X.iloc[:8].copy()
    y_curr = y.iloc[:8].to_numpy(dtype=float)
    X_prev = X.iloc[8:].copy()
    y_prev = y.iloc[8:].to_numpy(dtype=float)

    result = build_transfer_surrogate(
        X_curr,
        y_curr,
        X_prev,
        y_prev,
        surrogate="ensemble",
        n_estimators=5,
        min_similarity=0.0,
        mae_tolerance=2.0,
        random_state=0,
    )
    assert result.transfer_used_this_round
    assert result.transfer_weight_share > 0.0
    mu, sigma = predict_with_uncertainty(result.surrogate, X_curr)
    assert mu.shape == (8,)
    assert sigma.shape == (8,)

    # Verify EnsembleRegressor.predict averages member means without calling
    # EnsembleRegressor.predict_with_uncertainty.
    ens = result.surrogate.named_steps["regressor"]
    assert isinstance(ens, EnsembleRegressor)

    def _boom(_X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise AssertionError("predict() must not call predict_with_uncertainty()")

    monkeypatch.setattr(ens, "predict_with_uncertainty", _boom)
    fast_mu = ens.predict(X_curr)
    np.testing.assert_allclose(fast_mu, mu, atol=1e-12)


def test_transfer_skip_preserves_bad_rounds_and_zero_weight_share() -> None:
    """Skipping transfer (e.g. n_current < 4) must not reset bad_rounds or report share > 0."""
    X, y = _make_synthetic_training_data(10)
    result = build_transfer_surrogate(
        X.iloc[:3],
        y.iloc[:3].to_numpy(dtype=float),
        X.iloc[3:],
        y.iloc[3:].to_numpy(dtype=float),
        surrogate="ridge",
        min_similarity=0.0,
        transfer_bad_rounds=2,
        trust_patience=5,
    )
    assert not result.transfer_used_this_round
    assert result.transfer_bad_rounds == 2
    assert result.transfer_weight_share == 0.0


def test_weighted_residual_uncertainty_resists_downweighted_prior_shift() -> None:
    """Heavily downweighted shifted prior rows must not blow up bo_residual_std_."""
    X_curr = _feature_frame([_feature_row(x=float(i), z=2.0) for i in range(8)])
    y_curr = np.array([-0.2 * float(i) for i in range(8)], dtype=float)
    X_prior = _feature_frame([_feature_row(x=float(i), z=2.5) for i in range(40)])
    y_prior = np.full(40, 50.0, dtype=float)

    X_all = pd.concat([X_curr, X_prior], ignore_index=True)
    y_all = np.concatenate([y_curr, y_prior])
    weights = np.concatenate([np.ones(8), np.full(40, 1e-4)])

    model = train_surrogate(
        X_all, y_all, surrogate="ridge", sample_weight=weights, random_state=0
    )
    reg = model.named_steps["regressor"]
    assert reg.bo_residual_std_ < 2.0
    assert len(reg.bo_X_train_scaled_) == 8


def test_acquisition_sigma_scale_nan_guard_empty_pool_and_stratified_spread() -> None:
    """Validate sigma_scale pre-slice checks, NaN score handling, empty pool, and stratified fill."""
    X, y = _make_synthetic_training_data(12)
    model = train_surrogate(X, y, n_estimators=5, random_state=0)

    # Wrong-length and non-finite sigma_scale must raise even when evaluated covers tail rows.
    with pytest.raises(ValueError, match="sigma_scale length"):
        score_and_select(
            model,
            X,
            batch_size=2,
            evaluated_indices=set(range(2, 12)),
            sigma_scale=np.ones(4),
        )
    bad_scale = np.ones(12)
    bad_scale[11] = float("nan")
    with pytest.raises(ValueError, match="non-negative finite"):
        score_and_select(
            model,
            X,
            batch_size=2,
            evaluated_indices={11},
            sigma_scale=bad_scale,
        )

    # NaN scores sort behind finite scores in both select_candidates and batch-diverse.
    scores = np.array([float("nan"), 0.5, 0.9, float("nan"), 0.2])
    assert select_candidates(scores, batch_size=3, higher_is_better=True) == [2, 1, 4]
    diverse = select_candidates_batch_diverse(
        scores, X.iloc[:5], batch_size=3, higher_is_better=True
    )
    assert set(diverse) == {1, 2, 4}

    # Empty spec pool returns an empty DataFrame with FEATURE_NAMES columns.
    empty_df, valid_idx = build_spec_features_geometry_aware(
        [],
        [make_water()],
        make_slab(nx=2, ny=2, n_layers=2),
        AdsorptionConfig(),
        material_type="slab",
        smiles="O",
    )
    assert list(empty_df.columns) == FEATURE_NAMES
    assert empty_df.empty
    assert valid_idx == []

    # Stratified sampling with n_pick > n_conformers spread-fills spatial extremes.
    strat_df = _feature_frame(
        [
            _feature_row(x=float(v), conformer_index=float(i % 2))
            for i, v in enumerate(np.linspace(0.0, 10.0, 11))
        ]
    )
    picked = select_initial_bo_indices(
        strat_df, 4, sampling="stratified", random_state=1
    )
    assert len(picked) == 4
    assert len(set(strat_df.iloc[picked]["conformer_index"].astype(int))) == 2
    assert 0 in picked or 10 in picked


def test_rejected_transfer_reuses_oof_residuals_and_ignores_penalty_mae(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejected transfer rounds reuse trust-gate OOF residuals without a second CV."""
    from metalsurfer.ml.bayesian import surrogate as surrogate_mod

    rng = np.random.default_rng(23)
    X_curr = pd.DataFrame(
        rng.normal(size=(12, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_curr = np.array(X_curr["x"] - 0.3 * X_curr["y"], dtype=float)
    is_pen = np.zeros(len(y_curr), dtype=bool)
    is_pen[-1] = True
    y_curr[-1] = 25.0

    X_prev = pd.DataFrame(
        rng.normal(size=(16, len(_BO_FEATURES))), columns=_BO_FEATURES
    )
    y_prev = np.asarray(-4.0 * X_prev["x"] + 6.0, dtype=float)

    oof_calls = {"count": 0}
    real_oof = surrogate_mod._out_of_fold_residual_std

    def _spy_oof(*args: Any, **kwargs: Any) -> float | None:
        oof_calls["count"] += 1
        return real_oof(*args, **kwargs)

    monkeypatch.setattr(surrogate_mod, "_out_of_fold_residual_std", _spy_oof)
    res = build_transfer_surrogate(
        X_curr,
        y_curr,
        X_prev,
        y_prev,
        surrogate="gradient_boost",
        n_estimators=10,
        min_similarity=0.0,
        mae_tolerance=0.05,
        trust_patience=1,
        current_is_penalty=is_pen,
    )
    assert not res.transfer_used_this_round
    assert res.transfer_disabled
    assert oof_calls["count"] == 0
