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
    build_cumulative_refit_surrogate,
    build_spec_features_geometry_aware,
    build_transfer_surrogate,
    ei_scores,
    lcb_scores,
    matern_length_scale_for_n_features,
    pi_scores,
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
from metalsurfer.ml.bayesian.transfer import _capped_prior_weights
from metalsurfer.ml.features import FEATURE_NAMES, extract_features
from metalsurfer.models import (
    BOStepMemory,
    PlacementDescriptor,
    PlacementSpec,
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
    make_placement_spec,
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
    return make_placement_spec(
        site_index=idx % 5,
        tilt_deg=float(idx * 15 % 90),
        azimuth_deg=float(idx * 45 % 360),
        placement_index=idx,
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
        weights = np.full(n_samples, 0.1, dtype=float)
        weights[:5] = 20.0
        train_kwargs = dict(kwargs)
        if surrogate is not None:
            train_kwargs["surrogate"] = surrogate
        model = train_surrogate(X, y, sample_weight=weights, **train_kwargs)
        unweighted = train_surrogate(X, y, **train_kwargs)
        mu, sigma = predict_with_uncertainty(model, X)
        mu_unw, _ = predict_with_uncertainty(unweighted, X)
        assert mu.shape == (n_samples,)
        assert sigma.shape == (n_samples,)
        assert np.all(np.isfinite(mu))
        assert np.all(np.isfinite(sigma))
        assert not np.allclose(mu, mu_unw)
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
        weights = np.full(20, 0.1, dtype=float)
        weights[:5] = 20.0
        reg = EnsembleRegressor(
            member_surrogates=("random_forest", "ridge"), n_estimators=5, random_state=0
        )
        reg_unw = EnsembleRegressor(
            member_surrogates=("random_forest", "ridge"), n_estimators=5, random_state=0
        )
        reg.fit(X, y, sample_weight=weights)
        reg_unw.fit(X, y)
        pred_w = reg.predict(X)
        pred_u = reg_unw.predict(X)
        assert pred_w.shape == (20,)
        assert np.all(np.isfinite(pred_w))
        assert not np.allclose(pred_w, pred_u)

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
        assert "k2__noise_level" not in params
        fitted_ls = float(params["k2__length_scale"])
        assert np.isfinite(fitted_ls)
        assert 1e-2 <= fitted_ls <= 1e0

    @pytest.mark.parametrize(
        "surrogate, n_samples, kwargs",
        [
            ("gaussian_process", 25, {"random_state": 7}),
            ("ensemble", 30, {"n_estimators": 10, "random_state": 3}),
        ],
    )
    def test_gp_and_ensemble_predict_with_uncertainty(
        self, surrogate, n_samples, kwargs
    ):
        X, y = _make_synthetic_training_data(n_samples)
        model = train_surrogate(X, y, surrogate=surrogate, **kwargs)
        mu, sigma = predict_with_uncertainty(model, X)
        assert mu.shape == (n_samples,)
        assert sigma.shape == (n_samples,)
        assert np.all(np.isfinite(mu))
        assert np.all(np.isfinite(sigma))
        assert np.all(sigma >= 0)
        assert np.any(sigma > 0)
        if surrogate == "ensemble":
            reg = model.named_steps["regressor"]
            assert isinstance(reg, EnsembleRegressor)
            assert len(reg.members_) == len(reg.member_surrogates)

    def test_gp_variance_monotonicity(self):
        """GP predictive variance is higher far from training data than near it."""
        X, _ = _make_synthetic_training_data(40)
        y = pd.Series(-0.5 * X["z"] + 0.1 * X["x"] - 0.1 * X["y"])
        model = train_surrogate(X, y, surrogate="gaussian_process", random_state=3)
        _, sig_in = predict_with_uncertainty(model, X)
        center = np.asarray(X, dtype=float).mean(axis=0)
        rng = np.random.default_rng(0)
        far = center + rng.standard_normal((30, X.shape[1])) * 5.0
        far_df = pd.DataFrame(far, columns=list(X.columns))
        _, sig_out = predict_with_uncertainty(model, far_df)
        # Epistemic std must be tiny at training points and much larger far away.
        assert float(np.mean(sig_in)) < 0.05 * float(np.mean(sig_out))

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
        assert selected == [1]

    def test_no_duplicate_selections(self):
        rng = np.random.RandomState(42)
        scores = rng.randn(50)
        selected = select_candidates(scores, batch_size=10, evaluated_indices=set())
        assert selected == list(np.argsort(scores)[:10])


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
    @pytest.mark.parametrize(
        ("seed", "chosen", "pool_size", "evaluated", "frac", "prefix_len", "forbidden"),
        [
            (3, [0, 2, 4], 8, {1, 3}, 1.0, 1, {0, 1, 2, 3, 4}),
            (4, [0, 0, 1, 2], 8, {3}, 1.0, 1, {0, 1, 2, 3}),
            (5, [0, 1, 2, 3, 4], 10, None, 0.2, 4, {0, 1, 2, 3, 4}),
            (6, [0, 1, 2, 3, 4], 10, None, 1.0, 1, {0, 1, 2, 3, 4}),
        ],
    )
    def test_splicing_preserves_prefix_and_excludes_seen(
        self, seed, chosen, pool_size, evaluated, frac, prefix_len, forbidden
    ):
        original = list(chosen)
        kwargs = {"evaluated_indices": evaluated} if evaluated is not None else {}
        result = splice_exploration_picks(
            np.random.RandomState(seed),
            chosen,
            pool_size=pool_size,
            exploration_fraction=frac,
            **kwargs,
        )
        assert chosen == original
        assert result[:prefix_len] == original[:prefix_len]
        assert len(set(result)) == len(result)
        assert set(result[prefix_len:]).isdisjoint(forbidden)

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
        xs = [0.0, 0.01, 0.02, 0.03, 0.04, 10.0, 20.0, 30.0, 40.0]
        X = _feature_frame([_feature_row(x=v) for v in xs])
        scores = np.array([-5.0, -4.99, -4.98, -4.97, -4.96, -4.9, -4.8, -4.7, -4.6])
        topk = select_candidates(scores, batch_size=5)
        diverse = select_candidates_batch_diverse(
            scores, X, batch_size=5, higher_is_better=False
        )
        assert topk == [0, 1, 2, 3, 4]
        assert diverse[0] == topk[0]
        assert diverse != topk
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
        assert 0.0 < result.transfer_weight_share <= 0.35 + 1e-9
        mu, sigma = predict_with_uncertainty(result.surrogate, X.iloc[:8])
        assert mu.shape == (8,) and sigma.shape == (8,)
        assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma))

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
        assert 0.0 < result.transfer_weight_share <= 0.35 + 1e-9
        mu, sigma = predict_with_uncertainty(result.surrogate, X.iloc[:8])
        assert mu.shape == (8,) and sigma.shape == (8,)
        assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma))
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
    Generation 2: bo.batch_size placements selected by acquisition (default EI;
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
    # Recorded uma-s runs on this seed landed near +0.12 eV, +0.47 eV, and +0.53 eV.
    # Stay under 0.75 eV so a penalty-dominated run (>= 1 eV) fails, without
    # requiring a negative sign those seeds have not produced.
    assert min(r.energy_adsorption for r in results) < 0.75, (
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


def _bo_training_data(n=24, seed=0, *, noise=0.1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    y = 1.5 * X["x"] - 0.7 * X["z"]
    if noise > 0.0:
        y = y + rng.normal(scale=noise, size=n)
    return X, np.asarray(y, dtype=float)


def test_cumulative_refit_weights_cap_and_proximity_decay():
    """Prior rows decay with distance and cap share at weight_cap."""
    from metalsurfer.ml.bayesian.transfer import _cumulative_refit_weights

    X_prior = _x_only_frame([0.0, 1.0, 2.0, 3.0])
    y_prior = np.array([0.0, 1.0, 2.0, 3.0])
    X_current = _x_only_frame([10.0, 11.0])

    weighted = _cumulative_refit_weights(
        X_prior,
        y_prior,
        X_current,
        weight_cap=0.35,
        proximity_lengthscale=1.0,
        proximity_floor=0.0,
    )
    assert weighted is not None
    X_used, y_used, prior_w, share, keep_idx = weighted
    assert keep_idx is None
    assert X_used["x"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert y_used.tolist() == [0.0, 1.0, 2.0, 3.0]
    # Distant prior rows are decayed and never amplified above their raw proximity.
    assert np.all(prior_w < 1.0)
    assert 0.0 < share <= 0.35 + 1e-6

    # When total prior proximity mass exceeds the cap, share hits weight_cap exactly.
    capped = _cumulative_refit_weights(
        X_prior,
        y_prior,
        X_current,
        weight_cap=0.35,
        proximity_lengthscale=5.0,
        proximity_floor=0.0,
    )
    assert capped is not None
    _, _, w_capped, share_capped, _ = capped
    assert share_capped == pytest.approx(0.35, abs=1e-6)
    assert float(w_capped.sum() / (w_capped.sum() + len(X_current))) == pytest.approx(
        0.35, abs=1e-6
    )


def test_capped_prior_weights_honours_weight_cap():
    # Cap-active regime (total > scale): share hits weight_cap exactly.
    raw = np.array([1.0, 2.0, 3.0], dtype=float)
    for weight_cap in (0.35, 0.5):
        prior = _capped_prior_weights(raw, n_current=4, weight_cap=weight_cap)
        share = float(prior.sum() / (prior.sum() + 4.0))
        assert share == pytest.approx(weight_cap, abs=1e-6)
        np.testing.assert_allclose(prior / prior.sum(), raw / raw.sum())

    # Under-cap regime (total <= scale): raw weights are NOT amplified above 1.0.
    small_raw = np.array([0.2, 0.4, 0.6], dtype=float)
    under = _capped_prior_weights(small_raw, n_current=4, weight_cap=0.35)
    np.testing.assert_allclose(under, small_raw)
    assert float(under.sum() / (under.sum() + 4.0)) <= 0.35
    assert float(np.max(under)) <= 1.0

    # Validation checks on invalid inputs.
    with pytest.raises(ValueError, match="weight_cap"):
        _capped_prior_weights(small_raw, n_current=4, weight_cap=1.0)
    with pytest.raises(ValueError, match="n_current"):
        _capped_prior_weights(small_raw, n_current=-1, weight_cap=0.35)
    with pytest.raises(ValueError, match="raw prior weights"):
        _capped_prior_weights(np.array([-0.1, 0.2]), n_current=4, weight_cap=0.35)


def test_cumulative_refit_surrogate_rejects_length_mismatch():
    with pytest.raises(
        ValueError, match="observed_X_prev/observed_y_prev length mismatch"
    ):
        build_cumulative_refit_surrogate(
            _x_only_frame([2.0]),
            np.array([2.0]),
            _x_only_frame([0.0, 1.0]),
            np.array([0.0]),
            surrogate="ridge",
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
    X_pool, _ = _bo_training_data(200, seed=7)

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
    X_current, y_current = _bo_training_data(20, seed=2, noise=0.0)
    X_prior, _ = _bo_training_data(30, seed=3, noise=0.0)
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
    from metalsurfer.ml.bayesian import (
        transfer as transfer_mod,
    )

    X_current, y_current = _bo_training_data(12, seed=11, noise=0.0)
    X_prior, y_prior = _bo_training_data(20, seed=12, noise=0.0)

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
    assert result.transfer_mae_delta is not None and np.isnan(result.transfer_mae_delta)
    assert result.transfer_bad_rounds == 1
    assert result.transfer_disabled


def test_transfer_trust_gate_oof_weights_use_train_anchors_only(monkeypatch):
    """Held-out current rows must not enter prior-weight similarity during OOF."""
    from metalsurfer.ml.bayesian import (
        transfer as transfer_mod,
    )

    n_current = 8
    X_current, y_current = _bo_training_data(n_current, seed=19, noise=0.0)
    X_prior, y_prior = _bo_training_data(15, seed=20, noise=0.0)

    seen_anchor_sizes: list[int] = []
    real_builder = transfer_mod._similarity_transfer_weights

    def _tracking_builder(X_p, y_p, X_anchor, **kwargs):
        seen_anchor_sizes.append(len(X_anchor))
        return real_builder(X_p, y_p, X_anchor, **kwargs)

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
    X_current, y_current = _bo_training_data(20, seed=2, noise=0.0)
    X_prior, y_prior = _bo_training_data(20, seed=7, noise=0.0)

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
            state.record_trial([_feature_row(x=float(p)) for _ in range(3)], -1.0)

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
            state.record_trial([_feature_row(x=float(position))], -1.0)
        if len(batch_sizes) == 1:
            state.total_evaluated = budget - 1
        else:
            state.total_evaluated += len(positions)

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
    xs = strat_df.iloc[picked]["x"].to_numpy()
    assert float(xs.max() - xs.min()) >= 8.0


def test_rejected_transfer_reuses_oof_residuals_and_ignores_penalty_mae(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejected transfer rounds reuse trust-gate OOF residuals without a second CV."""
    from metalsurfer.ml.bayesian import surrogate as surrogate_mod

    rng = np.random.default_rng(23)
    X_curr = pd.DataFrame(
        rng.normal(size=(12, len(FEATURE_NAMES))), columns=FEATURE_NAMES
    )
    y_curr = np.array(X_curr["x"] - 0.3 * X_curr["y"], dtype=float)
    is_pen = np.zeros(len(y_curr), dtype=bool)
    is_pen[-1] = True
    y_curr[-1] = 25.0

    X_prev = pd.DataFrame(
        rng.normal(size=(16, len(FEATURE_NAMES))), columns=FEATURE_NAMES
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


def test_ei_pi_propagate_invalid_sigma_and_score_and_select_0d_scaled():
    mu = np.array([-1.0, -2.0, -3.0, -4.0])
    bad_sigma = np.array([0.5, float("nan"), -0.1, float("inf")])
    ei = ei_scores(mu, bad_sigma, f_best=-2.0)
    pi = pi_scores(mu, bad_sigma, f_best=-2.0)
    assert np.isfinite(ei[0]) and np.all(np.isnan(ei[1:]))
    assert np.isfinite(pi[0]) and np.all(np.isnan(pi[1:]))

    # All-non-positive-sigma branch still propagates NaN for invalid sigma/mu.
    zero_and_nan = np.array([0.0, float("nan"), -0.5, 0.0])
    mu_with_nan = np.array([-1.0, -2.0, -3.0, float("nan")])
    ei_z = ei_scores(mu_with_nan, zero_and_nan, f_best=-2.0)
    pi_z = pi_scores(mu_with_nan, zero_and_nan, f_best=-2.0)
    assert ei_z[0] == pytest.approx(1.0) and np.all(np.isnan(ei_z[1:]))
    assert pi_z[0] == pytest.approx(1.0) and np.all(np.isnan(pi_z[1:]))

    X, y = _make_synthetic_training_data(6)
    model = train_surrogate(X, y, surrogate="ridge", random_state=0)
    with pytest.raises(ValueError, match="scaled_features shape"):
        score_and_select(model, X, batch_size=2, scaled_features=np.array(1.0))


def test_select_candidates_batch_diverse_mixed_log_tail_and_early_return():
    # Two nearby positive-EI candidates plus deep-tail negative log-EI candidates.
    feats = _feature_frame(
        [
            _feature_row(x=0.0, y=0.0, z=2.0),
            _feature_row(x=0.05, y=0.0, z=2.0),
            _feature_row(x=5.0, y=0.0, z=2.0),
            _feature_row(x=10.0, y=0.0, z=2.0),
        ]
    )
    scores = np.array([0.05, 0.04, -1.0, -200.0])
    picks = select_candidates_batch_diverse(
        scores, feats, batch_size=2, higher_is_better=True, mixed_log_tail=True
    )
    assert picks == [0, 1]

    # Zero-sigma -mu fallback with repulsive mu >= 1.0 eV must NOT trigger split log-tail.
    repulsive_neg_mu = np.array([0.5, 0.01, -1.01, -3.0])
    picks_unified = select_candidates_batch_diverse(
        repulsive_neg_mu, feats, batch_size=2, higher_is_better=True
    )
    assert picks_unified == [0, 2]

    # -DBL_MAX underflow stays strictly finite and ordered without NaN.
    from metalsurfer.ml.bayesian.acquisition import _apply_log_tail_fallback

    huge_logs = np.array([-10.0, -np.finfo(float).max, -np.inf])
    tail_out = _apply_log_tail_fallback(
        np.zeros(4, dtype=float),
        huge_logs,
        np.array([True, True, True, False]),
        np.array([False, False, False, True]),
    )
    assert np.all(np.isfinite(tail_out))
    assert tail_out[0] > tail_out[1] > tail_out[2] > tail_out[3]

    # lcb_scores checks pre-ravel shape compatibility.
    with pytest.raises(ValueError, match="shape"):
        lcb_scores(np.zeros((2, 3)), np.zeros(6))

    # NaN row in X_prior must not corrupt column standardization for finite rows.
    from metalsurfer.ml.bayesian.transfer import _min_feature_distances

    x_ref = _feature_frame([_feature_row(x=0.0, z=2.0), _feature_row(x=10.0, z=2.0)])
    x_clean = _feature_frame([_feature_row(x=1.0, z=2.0)])
    x_with_nan = pd.concat(
        [x_clean, _feature_frame([_feature_row(x=float("nan"), z=2.0)])],
        ignore_index=True,
    )
    d_clean = _min_feature_distances(x_clean, x_ref)
    d_nan = _min_feature_distances(x_with_nan, x_ref)
    assert d_nan[0] == pytest.approx(d_clean[0], rel=1e-9)
    assert np.isnan(d_nan[1])

    # Early returns happen before scaling (empty available or batch_size=0).
    empty_feats = pd.DataFrame(columns=FEATURE_NAMES)
    assert (
        select_candidates_batch_diverse(np.array([]), empty_feats, batch_size=2) == []
    )
    assert select_candidates_batch_diverse(
        scores, feats, batch_size=1, higher_is_better=True
    ) == [0]


def test_residual_uncertainty_penalty_filtering_sparse_transfer_anchors_and_single_transform(
    monkeypatch: pytest.MonkeyPatch,
):
    # Huge synthetic penalty label must not inflate bo_residual_std_.
    X = _feature_frame([_feature_row(x=float(i), z=2.0) for i in range(10)])
    y = np.array([-0.5 * float(i) for i in range(10)], dtype=float)
    is_pen = np.zeros(10, dtype=bool)
    is_pen[-1] = True
    y[-1] = 200.0
    for surr in ("ridge", "gradient_boost"):
        m_pen = train_surrogate(X, y, surrogate=surr, random_state=0, is_penalty=is_pen)
        m_raw = train_surrogate(X, y, surrogate=surr, random_state=0)
        assert (
            m_pen.named_steps["regressor"].bo_residual_std_
            < m_raw.named_steps["regressor"].bo_residual_std_
        )

    # Option A capped prior (w_prior <= 1.0) keeps unit-weight current anchors;
    # rows below 0.5 * w_max are excluded from the anchor KDTree.
    w_sparse = np.concatenate([np.ones(8), np.array([0.8])])
    X_sp = _feature_frame([_feature_row(x=float(i), z=2.0) for i in range(9)])
    y_sp = np.array([-0.2 * float(i) for i in range(9)], dtype=float)
    m_sp = train_surrogate(
        X_sp, y_sp, surrogate="ridge", sample_weight=w_sparse, random_state=0
    )
    assert len(m_sp.named_steps["regressor"].bo_X_train_scaled_) == 9

    w_dom = np.concatenate([np.array([10.0]), np.ones(8)])
    m_dom = train_surrogate(
        X_sp, y_sp, surrogate="ridge", sample_weight=w_dom, random_state=0
    )
    assert len(m_dom.named_steps["regressor"].bo_X_train_scaled_) == 1

    # predict_with_uncertainty should transform through the pipeline scaler only once.
    scaler = m_sp.named_steps["scaler"]
    orig_transform = scaler.transform
    transform_calls = {"n": 0}

    def _counting_transform(arg: Any) -> np.ndarray:
        transform_calls["n"] += 1
        return orig_transform(arg)

    monkeypatch.setattr(scaler, "transform", _counting_transform)
    mu, sigma = predict_with_uncertainty(m_sp, X_sp.iloc[:3])
    assert mu.shape == (3,) and sigma.shape == (3,)
    assert transform_calls["n"] == 1


def test_ensemble_unfitted_and_forwards_attach_uncertainty_and_penalty():
    unfitted = EnsembleRegressor(member_surrogates=("ridge",), n_estimators=5)
    assert not hasattr(unfitted, "members_")
    assert not hasattr(unfitted, "active_member_surrogates_")
    X, y = _make_synthetic_training_data(8)
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted.predict(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        unfitted.predict_with_uncertainty(X)

    pipe = train_surrogate(
        X, y, surrogate="ensemble", n_estimators=5, attach_uncertainty=False
    )
    ens = pipe.named_steps["regressor"]
    assert isinstance(ens, EnsembleRegressor)
    for member in ens.members_:
        reg = member.named_steps["regressor"]
        assert not hasattr(reg, "bo_residual_std_")


def test_transfer_trust_gate_nan_mae_and_penalty_length_mismatch(
    monkeypatch: pytest.MonkeyPatch,
):
    from metalsurfer.ml.bayesian import (
        transfer as transfer_mod,
    )

    X, y = _make_synthetic_training_data(12)
    X_c, y_c = X.iloc[:6].copy(), y.iloc[:6].to_numpy(dtype=float)
    X_p, y_p = X.iloc[6:].copy(), y.iloc[6:].to_numpy(dtype=float)

    with pytest.raises(ValueError, match="current_is_penalty length"):
        build_transfer_surrogate(
            X_c,
            y_c,
            X_p,
            y_p,
            surrogate="ridge",
            current_is_penalty=np.zeros(3, dtype=bool),
        )

    # Non-finite transfer_mae must reject transfer and increment bad_rounds.
    real_train = transfer_mod.train_surrogate

    class _NanPredict:
        def predict(self, x_in: pd.DataFrame) -> np.ndarray:
            return np.full(len(x_in), float("nan"))

    def _patched_train(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("sample_weight") is not None and not kwargs.get(
            "attach_uncertainty", True
        ):
            return _NanPredict()
        return real_train(*args, **kwargs)

    monkeypatch.setattr(transfer_mod, "train_surrogate", _patched_train)
    res = build_transfer_surrogate(
        X_c,
        y_c,
        X_p,
        y_p,
        surrogate="ridge",
        min_similarity=0.0,
        trust_patience=1,
    )
    assert not res.transfer_used_this_round
    assert res.transfer_bad_rounds == 1
    assert res.transfer_disabled


def test_surrogate_baseforest_guard_ensemble_single_scale_and_nn_finite(
    monkeypatch: pytest.MonkeyPatch,
):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    from metalsurfer.ml.bayesian import surrogate as surrogate_mod

    X, y = _make_synthetic_training_data(16)
    # GradientBoostingRegressor has estimators_ but is NOT a BaseForest.
    gbr_pipe = Pipeline(
        [("regressor", GradientBoostingRegressor(n_estimators=5, random_state=0))]
    )
    gbr_pipe.fit(X, y)
    mu_g, sig_g = predict_with_uncertainty(gbr_pipe, X)
    assert mu_g.shape == (16,) and np.all(sig_g == 0.0)

    # RandomForestRegressor with default n_jobs=None must not fail when n_jobs=None.
    rf_pipe = Pipeline(
        [
            (
                "regressor",
                RandomForestRegressor(n_estimators=5, random_state=0, n_jobs=None),
            )
        ]
    )
    rf_pipe.fit(X, y)
    mu_r, sig_r = predict_with_uncertainty(rf_pipe, X, n_jobs=None)
    assert mu_r.shape == (16,) and sig_r.shape == (16,)

    # EnsembleRegressor scales X once per predict/predict_with_uncertainty and forwards n_jobs.
    ens_pipe = train_surrogate(
        X, y, surrogate="ensemble", n_estimators=5, random_state=0
    )
    ens = ens_pipe.named_steps["regressor"]
    assert isinstance(ens, EnsembleRegressor)
    orig_transform = ens.scaler_.transform
    t_calls = {"n": 0}

    def _count_transform(arg: Any) -> np.ndarray:
        t_calls["n"] += 1
        return orig_transform(arg)

    monkeypatch.setattr(ens.scaler_, "transform", _count_transform)
    mu_e, sig_e = predict_with_uncertainty(ens_pipe, X.iloc[:4], n_jobs=1)
    assert mu_e.shape == (4,) and sig_e.shape == (4,)
    assert t_calls["n"] == 1
    ens.predict(X.iloc[:4])
    assert t_calls["n"] == 2

    # _median_nn_lengthscale filters non-finite rows cleanly.
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [float("nan"), 0.0]])
    assert surrogate_mod._median_nn_lengthscale(pts) == pytest.approx(1.0)
    assert surrogate_mod._median_nn_lengthscale(
        np.array([[0.0, 0.0], [float("nan"), 1.0]])
    ) == pytest.approx(1.0)


def test_acquisition_hardening_lcb_ei_overflow_diverse_and_spread_xyz():
    import warnings

    # lcb_scores ravels 2-D inputs and masks invalid entries to NaN.
    lcb = lcb_scores(
        np.array([[1.0, float("nan")], [2.0, 3.0]]),
        np.array([[0.5, 0.5], [-0.1, float("inf")]]),
        kappa=2.0,
    )
    assert lcb.shape == (4,)
    assert lcb[0] == pytest.approx(0.0)
    assert np.all(np.isnan(lcb[1:]))

    # ei_scores handles |z| > 1e154 without overflow warnings and never lets
    # zero-sigma non-improving rows outrank finite-sigma rows.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        ei_extreme = ei_scores(
            np.array([1e160, 10.0, 5.0]),
            np.array([1.0, 0.0, 0.1]),
            f_best=0.0,
            xi=0.0,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.all(np.isfinite(ei_extreme))
    assert ei_extreme[2] > ei_extreme[0] > ei_extreme[1]

    # All-log_ndtr==-inf finite-sigma rows still beat zero-sigma non-improving rows.
    ei_all_inf = ei_scores(
        np.array([1e200, 5.0]),
        np.array([1.0, 0.0]),
        f_best=0.0,
        xi=0.0,
    )
    assert ei_all_inf[0] > ei_all_inf[1]

    # All-zero-sigma -mu fallback spanning (-1, 0) uses unified penalization, not log-tail split.
    feats = _feature_frame(
        [
            _feature_row(x=0.0, y=0.0, z=2.0),
            _feature_row(x=0.01, y=0.0, z=2.0),
            _feature_row(x=5.0, y=0.0, z=2.0),
        ]
    )
    signed_scores = np.array([0.5, 0.01, -0.005])
    picks = select_candidates_batch_diverse(
        signed_scores, feats, batch_size=2, higher_is_better=True
    )
    assert picks == [0, 2]

    # spread_xyz uses isotropic raw Cartesian distances (0.02 A z-noise must not beat 10 A x-span).
    slab_pts = _feature_frame(
        [
            _feature_row(x=0.0, y=0.0, z=2.00),
            _feature_row(x=0.0, y=0.0, z=2.02),
            _feature_row(x=5.0, y=0.0, z=2.01),
            _feature_row(x=10.0, y=0.0, z=2.00),
        ]
    )
    picked_xyz = select_initial_bo_indices(
        slab_pts, 2, sampling="spread_xyz", random_state=0
    )
    assert set(picked_xyz) == {0, 3} or set(picked_xyz) == {1, 3}

    # splice_exploration_picks rejects non-finite / bool exploration_fraction.
    rng = np.random.RandomState(0)
    for bad_frac in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="exploration_fraction"):
            splice_exploration_picks(
                rng, [0, 1], pool_size=4, exploration_fraction=cast(Any, bad_frac)
            )


def test_transfer_validation_min_distances_column_alignment_and_patience():
    from metalsurfer.ml.bayesian.transfer import _min_feature_distances

    with pytest.raises(ValueError, match="finite non-negative"):
        prior_recency_weights([-1, 0], lengthscale=1.0)
    with pytest.raises(ValueError, match="finite non-negative"):
        prior_recency_weights(np.array([0.0, float("nan")]), lengthscale=1.0)

    X_a = _feature_frame([_feature_row(x=0.0, z=2.0)])
    for bad_floor in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="floor"):
            prior_proximity_weights(
                X_a, X_a, lengthscale=1.0, floor=cast(Any, bad_floor)
            )

    # _min_feature_distances filters non-finite reference rows instead of poisoning all distances.
    X_ref = _feature_frame(
        [_feature_row(x=1.0, z=2.0), _feature_row(x=float("nan"), z=2.0)]
    )
    dists = _min_feature_distances(X_a, X_ref)
    assert np.all(np.isfinite(dists))
    X_all_nan = _feature_frame([_feature_row(x=float("nan"), z=2.0)])
    assert np.all(np.isnan(_min_feature_distances(X_a, X_all_nan)))

    # _align_to_columns aligns prior columns to current columns without NaNs.
    from metalsurfer.ml.bayesian.transfer import _align_to_columns

    X_p = pd.DataFrame({"x": [0.0, 1.0], "extra": [9.0, 9.0]})
    X_c = pd.DataFrame({"x": [2.0, 3.0], "y": [1.0, 2.0]})
    X_aligned = _align_to_columns(X_p, X_c)
    assert list(X_aligned.columns) == ["x", "y"]
    assert not X_aligned.isna().any().any()

    # trust_patience <= 0 disables transfer immediately without running OOF CV.
    X_full, y_full = _make_synthetic_training_data(12)
    res = build_transfer_surrogate(
        X_full.iloc[:6],
        y_full.iloc[:6].to_numpy(dtype=float),
        X_full.iloc[6:],
        y_full.iloc[6:].to_numpy(dtype=float),
        surrogate="ridge",
        trust_patience=0,
    )
    assert res.transfer_disabled
    assert res.transfer_disabled_reason == "trust_patience_non_positive"
    assert res.transfer_mae_delta is None

    # weight_cap=0 short-circuits both similarity and cumulative refit before CV.

    X_cur = X_full.iloc[:6].reset_index(drop=True)
    y_cur = y_full.iloc[:6].to_numpy(dtype=float)
    X_prev = X_full.iloc[6:].reset_index(drop=True)
    y_prev = y_full.iloc[6:].to_numpy(dtype=float)
    for res_zero in (
        build_transfer_surrogate(
            X_cur, y_cur, X_prev, y_prev, n_estimators=5, weight_cap=0.0
        ),
        build_cumulative_refit_surrogate(
            X_cur,
            y_cur,
            X_prev,
            y_prev,
            surrogate="random_forest",
            n_estimators=5,
            weight_cap=0.0,
        ),
    ):
        assert not res_zero.transfer_used_this_round
        assert res_zero.transfer_weight_share == 0.0


def test_bo_nonfinite_seeds_diverse_tail_forest_and_gp_penalties(monkeypatch):
    from sklearn.ensemble import RandomForestRegressor

    from metalsurfer.ml.bayesian import (
        transfer as transfer_mod,
    )
    from metalsurfer.ml.bayesian.acquisition import _greedy_farthest_fill

    # Spread-xyz and greedy farthest fill skip non-finite seed rows.
    df_nf = pd.DataFrame(
        {
            "x": [np.nan, np.nan, 1.0, 4.0],
            "y": [0.0, np.inf, 2.0, 5.0],
            "z": [0.0, 0.0, 3.0, 6.0],
        }
    )
    assert set(
        select_initial_bo_indices(df_nf, 2, sampling="spread_xyz", random_state=0)
    ) == {2, 3}
    scaled = np.array([[np.nan], [0.0], [10.0], [0.1], [10.1]])
    f_picks = _greedy_farthest_fill(scaled, [0], 4, np.random.RandomState(0))
    assert abs(scaled[f_picks[1], 0] - scaled[f_picks[2], 0]) > 5.0

    # Small EI scores preserve relative order; extreme scores do not overflow std.
    feats = pd.DataFrame({"x": [0.0, 1.5, 3.0, 10.0]})
    picks = select_candidates_batch_diverse(
        np.array([1e-4, 1e-6, 9e-5, -5.0]),
        feats,
        batch_size=3,
        higher_is_better=True,
        mixed_log_tail=True,
    )
    assert picks[:2] == [0, 2]
    extreme_picks = select_candidates_batch_diverse(
        np.array([0.0, 1e200, 1.0, 2.0]),
        feats,
        batch_size=3,
        higher_is_better=False,
    )
    assert 1 not in extreme_picks

    # BaseForest fast path validates feature counts and n_jobs=0.
    X_rf = np.arange(30, dtype=float).reshape(10, 3)
    pipe = Pipeline(
        [
            (
                "regressor",
                RandomForestRegressor(n_estimators=4, random_state=0).fit(
                    X_rf, np.linspace(0.0, 1.0, 10)
                ),
            )
        ]
    )
    with pytest.raises(ValueError, match="features"):
        predict_with_uncertainty(pipe, np.zeros((2, 2)))
    mu, sigma = predict_with_uncertainty(pipe, X_rf, n_jobs=0)
    assert mu.shape == (10,) and sigma.shape == (10,)

    # Transfer filters NaN prior rows, propagates prior_is_penalty, rejects zero-fold CV,
    # and GP penalty alpha preserves a healthy Matern length_scale.
    X_all, y_all = _make_synthetic_training_data(16)
    y_arr = y_all.to_numpy(dtype=float)
    X_cur, y_cur = X_all.iloc[:8].reset_index(drop=True), y_arr[:8]
    X_prev, y_prev = X_all.iloc[8:14].reset_index(drop=True), y_arr[8:14]
    X_prev_nan = X_prev.copy()
    X_prev_nan.iloc[0, 0] = np.nan
    cum_res = build_cumulative_refit_surrogate(
        X_cur, y_cur, X_prev_nan, y_prev, surrogate="ridge", random_state=0
    )
    assert cum_res.surrogate is not None
    assert np.all(np.isfinite(cum_res.surrogate.predict(X_cur)))
    # All-penalty current observations must not burn transfer trust patience.
    all_pen_res = build_cumulative_refit_surrogate(
        X_cur,
        np.full_like(y_cur, 20.0),
        X_prev,
        y_prev,
        surrogate="ridge",
        random_state=0,
        current_is_penalty=np.ones(len(y_cur), dtype=bool),
    )
    assert not all_pen_res.transfer_disabled and all_pen_res.transfer_bad_rounds == 0
    with pytest.raises(ValueError, match="mae_tolerance"):
        build_cumulative_refit_surrogate(
            X_cur,
            y_cur,
            X_prev,
            y_prev,
            surrogate="ridge",
            mae_tolerance=float("nan"),
        )

    y_prev_pen = y_prev.copy()
    y_prev_pen[0] = 5.0
    mem = BOStepMemory(
        observed_X_rows=X_prev.to_dict(orient="records"),
        observed_y=y_prev_pen.tolist(),
        observed_is_penalty=[True] + [False] * (len(y_prev) - 1),
    )
    cfg = AdsorptionConfig(
        bo=BOConfig(
            surrogate="ridge",
            transfer=BOTransferConfig(
                enabled=True,
                mode="cumulative_refit",
                min_step_observations=4,
                mae_tolerance=1e6,
            ),
        )
    )
    seen_pen: list[np.ndarray] = []
    orig_train = transfer_mod.train_surrogate

    def _spy_train(*args, **kwargs):
        if kwargs.get("is_penalty") is not None:
            seen_pen.append(np.asarray(kwargs["is_penalty"], dtype=bool).copy())
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(transfer_mod, "train_surrogate", _spy_train)
    _build_round_surrogate(
        X_current=X_cur,
        y_current=y_cur,
        transfer_memory=mem,
        state=_TransferRoundState(),
        config=cfg,
        current_is_penalty=[False] * len(y_cur),
    )
    assert any(
        len(p) == len(y_cur) + len(y_prev) and bool(p[len(y_cur)]) for p in seen_pen
    )

    res_none = build_transfer_surrogate(
        X_cur,
        y_cur,
        X_prev + 1e3,
        y_prev,
        surrogate="ridge",
        min_similarity=0.999999,
        random_state=0,
    )
    assert not res_none.transfer_used_this_round and res_none.transfer_bad_rounds == 0

    is_pen = np.zeros(len(y_arr), dtype=bool)
    is_pen[:2] = True
    y_gp = y_arr.copy()
    y_gp[is_pen] = 5.0
    gp_model = train_surrogate(
        X_all, y_gp, surrogate="gaussian_process", random_state=0, is_penalty=is_pen
    )
    assert float(gp_model.named_steps["regressor"].kernel_.k2.length_scale) >= 0.1


def test_transfer_empty_current_and_acquisition_nan_hardening():
    """Empty X_current preserves prior lengths; NaN conformer/scores/anchors stay safe."""
    from metalsurfer.ml.bayesian.acquisition import (
        _greedy_farthest_fill,
        _stratified_conformer_indices,
    )
    from metalsurfer.ml.bayesian.surrogate import _sigma_from_residual
    from metalsurfer.ml.bayesian.transfer import _cumulative_refit_weights

    X_prior = pd.DataFrame({"x_abs": [0.0, 1.0], "y_abs": [0.0, 1.0]})
    X_empty = pd.DataFrame(
        {"x_abs": pd.Series(dtype=float), "y_abs": pd.Series(dtype=float)}
    )
    weighted = _cumulative_refit_weights(
        X_prior,
        np.array([-1.0, -2.0]),
        X_empty,
        weight_cap=0.35,
        proximity_lengthscale=1.0,
        proximity_floor=0.1,
    )
    assert weighted is None

    # _stratified_conformer_indices handles NaN conformer_index without crashing.
    df_nan = pd.DataFrame(
        {"conformer_index": [0.0, float("nan"), 1.0], "x": [0.0, 1.0, 2.0]}
    )
    picks = _stratified_conformer_indices(df_nan, 3, np.random.RandomState(0))
    assert len(picks) == 3 and len(set(picks)) == 3

    # _greedy_farthest_fill does not mutate caller list.
    seed_chosen = [0]
    filled = _greedy_farthest_fill(
        np.array([[0.0], [1.0], [5.0]]), seed_chosen, 2, np.random.RandomState(0)
    )
    assert seed_chosen == [0] and filled == [0, 2]

    # NaN always ranks strictly after -inf / +inf.
    assert select_candidates(
        np.array([float("nan"), -float("inf"), -1.0]), 3, higher_is_better=True
    ) == [2, 1, 0]
    assert select_candidates(
        np.array([float("nan"), float("inf"), 1.0]), 3, higher_is_better=False
    ) == [2, 1, 0]

    # Non-finite residual anchor rows (e.g. HGB native NaN input) must be
    # filtered out before KDTree build so predicted sigmas stay finite.
    X_tr = pd.DataFrame({"x_abs": [float("nan"), 1.0, 2.0, 3.0, 4.0]})
    y_tr = np.array([-1.0, -1.2, -1.5, -1.1, -1.4])
    model = train_surrogate(
        X_tr, y_tr, surrogate="gradient_boost", n_estimators=10, random_state=0
    )
    reg = model.named_steps["regressor"]
    assert len(reg.bo_X_train_scaled_) == len(X_tr) - 1
    assert reg.bo_X_train_kdtree_ is not None
    sigma = _sigma_from_residual(reg, pd.DataFrame({"x_abs": [0.5, 1.5]}), np.zeros(2))
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0.0)


def test_transfer_handles_nan_zero_quat_rows_and_penalty_in_trust_gate():
    """Zero-norm/NaN quaternion prior rows drop cleanly and base_fold receives is_penalty."""
    from metalsurfer.ml.bayesian.transfer import (
        _min_feature_distances,
        build_transfer_surrogate,
    )

    cols = ["x", "y", "z", "quat_w", "quat_x", "quat_y", "quat_z"]
    X_cur = pd.DataFrame(
        [[float(i), 0.0, 2.0, 1.0, 0.0, 0.0, 0.0] for i in range(6)],
        columns=cols,
    )
    y_cur = np.array([-1.0, -1.2, -1.1, -1.3, 10.0, -1.4])
    is_pen = np.array([False, False, False, False, True, False])
    # Non-finite row with zero-norm quaternion must return NaN rather than crash.
    X_prior_nan = pd.DataFrame(
        [
            [float("nan"), 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0],
        ],
        columns=cols,
    )
    dists = _min_feature_distances(X_prior_nan, X_cur)
    assert np.isnan(dists[0]) and np.isfinite(dists[1])

    # Prior missing quat_* columns (zero-padded to zero norm) falls back cleanly to baseline.
    X_prev_missing_quat = pd.DataFrame(
        {"x_abs": [0.0, 1.0], "y_abs": [0.0, 0.0], "z_abs": [2.0, 2.0]}
    )
    res = build_transfer_surrogate(
        X_cur,
        y_cur,
        X_prev_missing_quat,
        np.array([-1.0, -1.2]),
        surrogate="ensemble",
        n_estimators=10,
        random_state=0,
        current_is_penalty=is_pen,
    )
    assert res.transfer_used_this_round is False and res.surrogate is not None

    # _build_round_surrogate guards BOStepMemory.label_kind and RESIDUAL_OOF_MIN_SAMPLES.

    cfg = AdsorptionConfig(
        bo=BOConfig(
            surrogate="ridge",
            transfer=BOTransferConfig(enabled=True, min_step_observations=2),
        )
    )
    prior_mem = BOStepMemory(
        observed_X_rows=X_cur.iloc[:4].to_dict(orient="records"),
        observed_y=[-1.0, -1.1, -1.2, -1.3],
        label_kind="omega_per_mol",
    )
    with pytest.raises(ValueError, match="label_kind"):
        _build_round_surrogate(
            X_current=X_cur.iloc[:4],
            y_current=y_cur[:4],
            transfer_memory=prior_mem,
            state=_TransferRoundState(),
            config=cfg,
            expected_label_kind="e_ads",
        )
    # 3 observations < RESIDUAL_OOF_MIN_SAMPLES (4): transfer must stay inactive.
    prior_e = BOStepMemory(
        observed_X_rows=X_cur.iloc[:4].to_dict(orient="records"),
        observed_y=[-1.0, -1.1, -1.2, -1.3],
        label_kind="e_ads",
    )
    _, active = _build_round_surrogate(
        X_current=X_cur.iloc[:3],
        y_current=y_cur[:3],
        transfer_memory=prior_e,
        state=_TransferRoundState(),
        config=cfg,
        expected_label_kind="e_ads",
    )
    assert active is False


def test_surrogate_empty_ensemble_recency_and_gp_warning(monkeypatch):
    """Empty EnsembleRegressor, mismatched prior_recency, and GP warning forwarding."""
    from metalsurfer.ml.bayesian.surrogate import EnsembleRegressor
    from metalsurfer.ml.bayesian.transfer import _similarity_transfer_weights

    X_cur = pd.DataFrame([_feature_row(x=float(i)) for i in range(4)])
    y_cur = np.array([-1.0, -1.2, -0.8, -1.5])

    with pytest.raises(ValueError, match="member_surrogates must not be empty"):
        EnsembleRegressor(member_surrogates=()).fit(X_cur.iloc[:3], y_cur[:3])

    with pytest.raises(ValueError, match="prior_recency length"):
        _similarity_transfer_weights(
            X_cur.iloc[:3],
            y_cur[:3],
            X_cur.iloc[:3],
            prior_recency=np.ones(2),
            similarity_lengthscale=1.0,
            min_similarity=0.0,
            weight_cap=0.35,
        )

    import warnings

    from sklearn.gaussian_process import GaussianProcessRegressor

    orig_fit = GaussianProcessRegressor.fit

    def _warn_fit(self, X, y):
        warnings.warn("synthetic runtime overflow", RuntimeWarning, stacklevel=2)
        return orig_fit(self, X, y)

    monkeypatch.setattr(GaussianProcessRegressor, "fit", _warn_fit)
    with pytest.warns(RuntimeWarning, match="synthetic runtime overflow"):
        train_surrogate(
            X_cur.iloc[:4], y_cur[:4], surrogate="gaussian_process", random_state=0
        )


def test_transfer_trust_gate_1ulp_boundary_parity(monkeypatch):
    """1-ULP boundary (0.1 + 0.05 vs 0.05) never marks transfer used while incrementing bad_rounds."""
    from metalsurfer.ml.bayesian import transfer as transfer_mod

    X_current, _ = _bo_training_data(8, seed=31, noise=0.0)
    y_current = np.zeros(len(X_current), dtype=float)
    X_prior, y_prior = _bo_training_data(8, seed=32, noise=0.0)

    class _ConstPred:
        def __init__(self, val: float) -> None:
            self._val = val

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), self._val, dtype=float)

    for transfer_mae in (0.1 + 0.05, 0.15):
        monkeypatch.setattr(
            transfer_mod,
            "train_surrogate",
            lambda _X, _y, *, sample_weight=None, _t=transfer_mae, **_k: _ConstPred(
                0.1 if sample_weight is None else _t
            ),
        )
        res = build_transfer_surrogate(
            X_current,
            y_current,
            X_prior,
            y_prior,
            surrogate="ridge",
            min_similarity=0.0,
            mae_tolerance=0.05,
            trust_patience=3,
        )
        assert not (res.transfer_used_this_round and res.transfer_bad_rounds > 0)
        if transfer_mae - 0.1 > 0.05:
            assert res.transfer_used_this_round is False
            assert res.transfer_bad_rounds == 1
        else:
            assert res.transfer_used_this_round is True
            assert res.transfer_bad_rounds == 0


def test_transfer_lengthscale_rejects_bool():
    """Boolean lengthscales are rejected in _similarity_transfer_weights and build_transfer_surrogate."""
    from metalsurfer.ml.bayesian.transfer import _similarity_transfer_weights

    X_c, y_c = _bo_training_data(8, seed=41, noise=0.0)
    X_p, y_p = _bo_training_data(8, seed=42, noise=0.0)
    with pytest.raises(ValueError, match="lengthscale"):
        _similarity_transfer_weights(
            X_p,
            y_p,
            X_c,
            similarity_lengthscale=cast(Any, True),
            min_similarity=0.0,
            weight_cap=0.35,
        )
    with pytest.raises(ValueError, match="lengthscale"):
        build_transfer_surrogate(
            X_c,
            y_c,
            X_p,
            y_p,
            surrogate="ridge",
            similarity_lengthscale=cast(Any, True),
        )
    with pytest.raises(ValueError, match="lengthscale"):
        build_transfer_surrogate(
            X_c,
            y_c,
            X_p,
            y_p,
            surrogate="ridge",
            prior_step_ages=[0] * len(X_p),
            recency_lengthscale=cast(Any, True),
        )


@pytest.mark.parametrize(
    "surrogate",
    [
        "ridge",
        "random_forest",
        "extra_trees",
        "gradient_boost",
        "gaussian_process",
        "ensemble",
    ],
)
def test_predict_with_uncertainty_empty_rows_all_surrogates(surrogate: SurrogateType):
    """0-row inputs return empty (0,) float arrays across all 6 surrogates and EnsembleRegressor.predict."""
    X, y = _bo_training_data(20, seed=5)
    kwargs: dict[str, Any] = {"random_state": 0}
    if surrogate in ("random_forest", "extra_trees", "gradient_boost", "ensemble"):
        kwargs["n_estimators"] = 10
    model = train_surrogate(X, y, surrogate=surrogate, **kwargs)
    X_empty = X.iloc[0:0]
    mu, sigma = predict_with_uncertainty(model, X_empty)
    assert mu.shape == (0,) and mu.dtype == float
    assert sigma.shape == (0,) and sigma.dtype == float
    if surrogate == "ensemble":
        ens_pred = model.named_steps["regressor"].predict(X_empty)
        assert ens_pred.shape == (0,) and ens_pred.dtype == float


def test_ei_huge_finite_z_no_warning_and_score_and_select_empty_pool_guards():
    """Huge negative z emits no RuntimeWarning; score_and_select validates args on empty pool."""
    import warnings

    mu = np.array([1e308, 0.0], dtype=float)
    sigma = np.array([1.0, 1.0], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scores = ei_scores(mu, sigma, f_best=0.0, xi=0.0)
    assert np.all(np.isfinite(scores))
    assert not np.any(np.isnan(scores))
    assert scores[1] > scores[0]

    X, y = _bo_training_data(12, seed=9)
    model = train_surrogate(X, y, surrogate="ridge", random_state=0)
    X_empty = X.iloc[0:0]
    with pytest.raises(ValueError, match="Unknown acquisition"):
        score_and_select(model, X_empty, batch_size=2, acquisition=cast(Any, "bogus"))
    for acq in ("ei", "pi"):
        with pytest.raises(ValueError, match="f_best"):
            score_and_select(model, X_empty, batch_size=2, acquisition=acq, f_best=None)
