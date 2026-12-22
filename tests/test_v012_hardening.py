"""Targeted regression tests for v0.12.0 pre-release hardening fixes."""

from __future__ import annotations

import os
import stat
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from metalsurfer.campaign_schema import parse_campaign_dict
from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig
from metalsurfer.exceptions import OptimizationError
from metalsurfer.io_results import _atomic_replace_write
from metalsurfer.ml.bayesian import (
    build_cumulative_refit_surrogate,
    build_transfer_surrogate,
    predict_with_uncertainty,
    select_candidates_batch_diverse,
    train_surrogate,
)
from metalsurfer.ml.bayesian.acquisition import _greedy_farthest_fill
from metalsurfer.ml.features import FEATURE_NAMES
from metalsurfer.ml.regression import _PoseMetricScaler
from metalsurfer.models import BOStepMemory, ScreeningResult
from metalsurfer.optimization import _deps, _model, _optimize
from metalsurfer.placement.geometry import (
    build_site_neighbor_table,
    occupied_neighbor_counts,
)
from metalsurfer.placement.occupancy import bound_adsorbate_cloud
from metalsurfer.placement.policy import _bundle_sort_key
from metalsurfer.placement.pose.height import _feasible_height_interval
from metalsurfer.placement.site_coords import (
    deduplicate_points_hemisphere_aware,
)
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
    get_unified_sites,
)
from metalsurfer.placement.site_rolling_probe import generate_rolling_probe_sites
from metalsurfer.placement.site_types import Site
from metalsurfer.symmetry import SymmetryAnalyzer
from metalsurfer.workflow import composite as comp_mod
from metalsurfer.workflow.bayesian import _build_round_surrogate, _TransferRoundState
from metalsurfer.workflow.saturation import resolve_saturation_slab_refs
from tests.conftest import make_placement_descriptor, make_slab

# ---------------------------------------------------------------------------
# Site enumeration & symmetry regressions
# ---------------------------------------------------------------------------


def test_cluster_equivalent_sites_preserves_opposing_porous_faces():
    """3D periodic thin sheets keep both +z and -z wall sites after clustering."""
    cell = np.diag([6.0, 6.0, 12.0])
    s_pos = Site(
        xyz=np.array([1.5, 1.5, 6.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        material_type="porous",
        site_source="rolling_probe",
        env_fingerprint=(("C",), (0.0,), 0),
        kind="wall",
    )
    s_neg = Site(
        xyz=np.array([1.5, 1.5, 6.0]),
        normal=np.array([0.0, 0.0, -1.0]),
        site_type="atop",
        slab_indices=(0,),
        material_type="porous",
        site_source="rolling_probe",
        env_fingerprint=(("C",), (0.0,), 0),
        kind="wall",
    )
    clustered = _cluster_equivalent_sites([s_pos, s_neg], cell, tolerance=0.2)
    assert len(clustered) == 2
    z_signs = sorted(int(np.sign(s.normal[2])) for s in clustered)
    assert z_signs == [-1, 1]


def test_symmetry_analyzer_does_not_collapse_opposing_normals_on_asymmetric_sheet():
    """Identity symop must not merge +z and -z sites on an asymmetric monolayer."""
    atoms = Atoms(
        "C4O",
        positions=[
            [0.0, 0.0, 6.0],
            [2.0, 0.0, 6.0],
            [0.0, 2.0, 6.0],
            [2.0, 2.0, 6.0],
            [1.0, 1.0, 7.5],
        ],
        cell=[4.0, 4.0, 14.0],
        pbc=[True, True, False],
    )
    sites = [
        Site(
            xyz=np.array([0.0, 0.0, 6.0]),
            normal=np.array([0.0, 0.0, 1.0]),
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("C",), (0.0,), 1),
            kind="wall",
        ),
        Site(
            xyz=np.array([0.0, 0.0, 6.0]),
            normal=np.array([0.0, 0.0, -1.0]),
            site_type="atop",
            slab_indices=(0,),
            material_type="slab",
            site_source="test",
            env_fingerprint=(("C",), (0.0,), -1),
            kind="wall",
        ),
    ]
    analyzer = SymmetryAnalyzer(atoms, mode="periodic")
    orbits = analyzer.analyze_site_symmetry(sites, planar=False)
    assert len(orbits) == 2


def test_symmetry_analyzer_retains_aligned_dataset_and_prolate_d4h_symmetry():
    """Cluster alignment keeps self._dataset and recovers D4h ops on prolate tops."""
    # Elongated D4h square bipyramid (2 axial atoms on outer shell).
    pts = np.array(
        [
            [0.0, 0.0, 3.0],
            [0.0, 0.0, -3.0],
            [1.5, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, -1.5, 0.0],
        ],
        dtype=float,
    )
    rot = Rotation.from_euler("xyz", [23.0, 41.0, 17.0], degrees=True).as_matrix()
    cluster = Atoms("Pt6", positions=(rot @ pts.T).T, pbc=False)
    analyzer = SymmetryAnalyzer(cluster, mode="cluster")
    assert analyzer._dataset is not None
    assert len(analyzer._frac_ops_from_dataset()) == 16


def test_voronoi_respects_custom_void_min_clearance():
    """Custom void_min_clearance gates porous Voronoi free-volume voids."""
    cage = Atoms(
        "Cu4",
        positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=[True, True, True],
    )
    sites = get_unified_sites(
        cage,
        material_type="porous",
        site_generator="voronoi",
        void_min_clearance=1.2,
    )
    assert sites and all(s.site_type == "pore" for s in sites)


def test_hemisphere_aware_dedup_is_nontransitive_and_rolling_probe_small_probe():
    """Rotating normal chain cannot collapse opposing faces; small probe works."""
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.15, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ]
    )
    norms = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.7, 0.7, 0.0],
            [0.0, 1.0, 0.0],
            [-0.7, 0.7, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    keep = deduplicate_points_hemisphere_aware(
        pts,
        0.1,
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=np.array([False, False, False]),
        normals=norms,
    )
    # Non-transitive dedup keeps representatives on both opposing hemispheres.
    assert bool(keep[0])
    assert bool(np.any(norms[keep, 0] < -0.5))

    slab = make_slab(nx=2, ny=2)
    res = generate_rolling_probe_sites(
        np.asarray(slab.get_positions(), dtype=float),
        np.asarray(slab.get_cell(), dtype=float),
        np.array([True, True, False]),
        probe_radius=0.5,
        symbols=list(slab.get_chemical_symbols()),
    )
    assert len(res.vertices) > 0


# ---------------------------------------------------------------------------
# Pose, occupancy, saturation, composite & packing regressions
# ---------------------------------------------------------------------------


def test_wall_height_blocks_close_opposite_roof_wall():
    """Close opposite wall (z=1.6 <= work_allowed) must not allow tunneling past wall."""
    slab_pos = np.array([[5.0, 5.0, 0.0], [5.0, 5.0, 1.6]], dtype=float)
    site = Site(
        xyz=np.array([5.0, 5.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="test",
        env_fingerprint="test",
        material_type="porous",
        kind="wall",
    )
    iv = _feasible_height_interval(
        np.zeros((1, 3), dtype=float),
        ["C"],
        site=site,
        place_normal=np.array([0.0, 0.0, 1.0]),
        slab_positions=slab_pos,
        slab_symbols=["Cu", "Cu"],
        cell=np.diag([10.0, 10.0, 16.0]),
        pbc=[True, True, True],
        config=AdsorptionConfig(),
    )
    assert iv is None


def test_fragment_cache_guards_id_reuse_and_neighbor_table_matches_singleton_type():
    """_fragment_of verifies object identity; SiteNeighborTable matches singleton counts."""
    slab = make_slab(nx=2, ny=2)
    r1 = ScreeningResult(
        molecule="H",
        placement_id=0,
        atoms=slab + Atoms("H", positions=[[0.0, 0.0, 10.0]]),
        slab_size=len(slab),
        energy_adslab=-10.0,
        energy_slab=-9.0,
        energy_adsorbate=-0.5,
        energy_adsorption=-0.5,
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=0),
    )
    r2 = ScreeningResult(
        molecule="O",
        placement_id=1,
        atoms=slab + Atoms("O", positions=[[1.0, 1.0, 10.0]]),
        slab_size=len(slab),
        energy_adslab=-10.0,
        energy_slab=-9.0,
        energy_adsorbate=-0.5,
        energy_adsorption=-0.5,
        distance=2.0,
        placement_descriptor=make_placement_descriptor(placement_id=1),
    )
    cache: comp_mod._FragCache = {}
    # Force an id() collision in cache with a different ScreeningResult object.
    cache[id(r2)] = (r1, r1.atoms[r1.slab_size :])
    frag2 = comp_mod._fragment_of(r2, cache)
    assert frag2.get_chemical_symbols() == ["O"]

    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([2.5, 0.0, 0.0]),
        2: np.array([1.25, 0.0, 0.0]),
    }
    types = {0: "hollow", 1: "hollow", 2: "bridge"}
    cell = np.diag([10.0, 10.0, 10.0])
    pbc = [True, True, False]
    counts = occupied_neighbor_counts(positions, {0}, cell, pbc, site_types=types)
    table = build_site_neighbor_table(positions, cell, pbc, types)
    assert table.count(2, {0}) == counts[2] == 1


def test_bound_adsorbate_cloud_retains_physisorbed_slab_guest():
    """Physisorbed adsorbate at 3.2 A on a slab is retained for occupancy pruning."""
    slab = make_slab(nx=2, ny=2)
    top_z = float(np.max(slab.positions[:, 2]))
    anchor_xy = slab.positions[int(np.argmax(slab.positions[:, 2])), :2]
    phys_pos = np.array([[anchor_xy[0], anchor_xy[1], top_z + 3.2]], dtype=float)
    kept_pos, kept_r = bound_adsorbate_cloud(
        phys_pos,
        np.array([0.76], dtype=float),
        slab,
        cell=np.asarray(slab.cell),
        pbc=list(slab.pbc),
        connectivity_multiplier=1.3,
        material_type="slab",
    )
    assert len(kept_pos) == 1
    assert len(kept_r) == 1


def test_resolve_saturation_slab_refs_validates_freeze_override_and_numpy_int():
    """freeze_override is validated even when site_n is set, and np.int64 is accepted."""
    slab = make_slab(nx=2, ny=2)
    refs = resolve_saturation_slab_refs(
        slab, {"base_slab_for_sites_n": np.int64(len(slab) - 1)}
    )
    assert len(refs.site_base) == len(slab) - 1

    bad_freeze = slab.copy() + Atoms("O", positions=[[0.0, 0.0, 12.0]])
    with pytest.raises(ValueError, match="len\\(base_slab_for_frozen\\)"):
        resolve_saturation_slab_refs(
            slab,
            {
                "base_slab_for_sites_n": len(slab) - 1,
                "base_slab_for_frozen": bad_freeze,
            },
        )

    wrong_elem = slab[: len(slab) - 1].copy()
    wrong_elem[0].symbol = "Au" if wrong_elem[0].symbol != "Au" else "Pt"
    with pytest.raises(ValueError, match="base_slab_for_frozen atomic numbers"):
        resolve_saturation_slab_refs(
            slab,
            {
                "base_slab_for_sites_n": len(slab) - 1,
                "base_slab_for_frozen": wrong_elem,
            },
        )


def test_bundle_sort_key_prefers_inf_clearance_ligand_over_finite():
    """Unobstructed (+inf) ligand sites rank ahead of finite-clearance ligand sites."""
    inf_key = _bundle_sort_key((True, float("inf"), [1]))
    fin_key = _bundle_sort_key((True, 2.0, [0]))
    assert inf_key < fin_key


# ---------------------------------------------------------------------------
# Bayesian optimization & ML regressions
# ---------------------------------------------------------------------------


def _bo_df(n: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 5.0, size=(n, 4))
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    df = pd.DataFrame(np.hstack([x, q]), columns=list(FEATURE_NAMES))
    y = -0.5 * df[FEATURE_NAMES[0]].to_numpy() + 0.1 * df[FEATURE_NAMES[2]].to_numpy()
    return df, y


def test_pose_metric_scaler_permuted_quats_and_smooth_floor():
    """Permuted quaternion columns keep antipodal invariance; no 100x jump at 0.01."""
    df, _ = _bo_df(10, seed=1)
    f0, f1, f2, f3 = FEATURE_NAMES[:4]
    reordered_cols = ["quat_z", f0, "quat_w", f1, "quat_x", f2, "quat_y", f3]
    df_perm = df[reordered_cols]
    scaler = _PoseMetricScaler().fit(df_perm)
    assert scaler.has_pose_quat_
    df_flip = df_perm.copy()
    for qcol in ("quat_w", "quat_x", "quat_y", "quat_z"):
        df_flip[qcol] = -df_flip[qcol]
    np.testing.assert_allclose(
        scaler.transform(df_perm), scaler.transform(df_flip), atol=1e-12
    )

    # Smooth transition across std == 0.01 (no 100x jump).
    x_lo = pd.DataFrame({"z": [0.0, 0.018]})  # std = 0.009
    x_hi = pd.DataFrame({"z": [0.0, 0.022]})  # std = 0.011
    s_lo = _PoseMetricScaler().fit(x_lo).scale_[0]
    s_hi = _PoseMetricScaler().fit(x_hi).scale_[0]
    assert s_lo == pytest.approx(0.01)
    assert s_hi == pytest.approx(0.011)


def test_base_forest_fast_path_validates_features_and_nan():
    """Fast tree path must reject wrong feature counts and NaNs instead of OOB read."""
    X = np.arange(30, dtype=float).reshape(10, 3)
    y = np.linspace(0.0, 1.0, 10)
    rf = RandomForestRegressor(n_estimators=4, random_state=0).fit(X, y)
    pipe = Pipeline([("regressor", rf)])
    with pytest.raises(ValueError, match="features"):
        predict_with_uncertainty(pipe, np.zeros((2, 2)))
    mu, sigma = predict_with_uncertainty(pipe, X, n_jobs=0)
    assert mu.shape == (10,) and sigma.shape == (10,)


def test_select_candidates_batch_diverse_small_ei_and_extreme_scores():
    """Small EI scores keep relative ordering; extreme scores never overflow std."""
    feats = pd.DataFrame({"x": [0.0, 1.5, 3.0, 10.0]})
    picks = select_candidates_batch_diverse(
        np.array([1e-4, 1e-6, 9e-5, -5.0]),
        feats,
        batch_size=3,
        higher_is_better=True,
        mixed_log_tail=True,
    )
    assert picks[0] == 0
    assert picks[1] == 2

    extreme_picks = select_candidates_batch_diverse(
        np.array([0.0, 1e200, 1.0, 2.0]),
        feats,
        batch_size=3,
        higher_is_better=False,
    )
    assert 1 not in extreme_picks


def test_greedy_farthest_fill_survives_nan_seed():
    """A NaN initial seed row must not poison min_dists to -1.0."""
    scaled = np.array([[np.nan], [0.0], [10.0], [0.1], [10.1]])
    picks = _greedy_farthest_fill(scaled, [0], 4, np.random.RandomState(0))
    # After picking one finite point, the next pick must jump to the far cluster.
    assert abs(scaled[picks[1], 0] - scaled[picks[2], 0]) > 5.0


def test_transfer_filters_nan_prior_propagates_prior_penalty_and_rejects_zero_folds():
    """Prior NaNs are filtered, prior_is_penalty reaches fit, all-None folds stay no-transfer."""
    X_cur, y_cur = _bo_df(8, seed=2)
    X_prev, y_prev = _bo_df(6, seed=3)
    X_prev_nan = X_prev.copy()
    X_prev_nan.iloc[0, 0] = np.nan
    res_nan = build_cumulative_refit_surrogate(
        X_cur,
        y_cur,
        X_prev_nan,
        y_prev,
        surrogate="ridge",
        random_state=0,
    )
    assert res_nan.surrogate is not None

    # Prior synthetic penalty flag must be propagated into train_surrogate.
    y_prev_pen = y_prev.copy()
    y_prev_pen[0] = 5.0
    prior_pen = [True] + [False] * (len(y_prev) - 1)
    mem = BOStepMemory(
        observed_X_rows=X_prev.to_dict(orient="records"),
        observed_y=y_prev_pen.tolist(),
        observed_is_penalty=prior_pen,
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
    seen_penalties: list[np.ndarray] = []
    from metalsurfer.ml.bayesian import transfer as transfer_mod

    orig_train = transfer_mod.train_surrogate

    def _spy_train(*args, **kwargs):
        if kwargs.get("is_penalty") is not None:
            seen_penalties.append(np.asarray(kwargs["is_penalty"], dtype=bool).copy())
        return orig_train(*args, **kwargs)

    state = _TransferRoundState()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(transfer_mod, "train_surrogate", _spy_train)
        _build_round_surrogate(
            X_current=X_cur,
            y_current=y_cur,
            transfer_memory=mem,
            state=state,
            config=cfg,
            current_is_penalty=[False] * len(y_cur),
        )
    assert any(
        len(p) == len(y_cur) + len(y_prev) and bool(p[len(y_cur)])
        for p in seen_penalties
    )

    # All-None CV folds must NOT accept transfer or increment bad_rounds.
    res_none = build_transfer_surrogate(
        X_cur,
        y_cur,
        X_prev + 1e3,
        y_prev,
        surrogate="ridge",
        min_similarity=0.999999,
        random_state=0,
    )
    assert not res_none.transfer_used_this_round
    assert res_none.transfer_bad_rounds == 0


def test_gp_with_penalties_maintains_healthy_length_scale():
    """Per-sample penalty alpha keeps Matern length_scale healthy and pure epistemic."""
    X, y = _bo_df(16, seed=5)
    is_pen = np.zeros(len(y), dtype=bool)
    is_pen[:2] = True
    y_pen = y.copy()
    y_pen[is_pen] = 5.0
    model = train_surrogate(
        X, y_pen, surrogate="gaussian_process", random_state=0, is_penalty=is_pen
    )
    ls = float(model.named_steps["regressor"].kernel_.k2.length_scale)
    assert ls >= 0.1


# ---------------------------------------------------------------------------
# Optimization & core module regressions
# ---------------------------------------------------------------------------


def test_estimate_parallel_relaxation_capacity_skips_probe_on_cpu(monkeypatch):
    """CPU models short-circuit without calling determine_max_batch_size(200_000)."""
    slab = make_slab(nx=2, ny=2)
    slab.set_pbc(True)
    monkeypatch.setattr(_deps, "ts", SimpleNamespace())
    monkeypatch.setattr(_deps, "ts_constraints", SimpleNamespace(FixAtoms=object))

    def _boom(*_a, **_k):
        raise AssertionError("determine_max_batch_size must not be called on CPU")

    monkeypatch.setattr(_deps, "determine_max_batch_size", _boom)
    cap = _optimize.estimate_parallel_relaxation_capacity(
        SimpleNamespace(device="cpu"),
        slab,
        AdsorptionConfig(device="cpu"),
        frozen_indices=[],
    )
    assert cap.n_systems == 1
    assert cap.max_memory_scaler is None


def test_autobatcher_backoff_cap_persists_across_configured_batches(monkeypatch):
    """Once OOM backoff succeeds, subsequent batches respect the backed-off cap."""
    slab = make_slab(nx=2, ny=2)
    model = SimpleNamespace(device="cuda")
    cfg = AdsorptionConfig(autobatcher_max_memory_scaler=400.0)
    seen_scalers: list[float | None] = []

    class _FakeBatcher:
        def __init__(self, _model, **kwargs):
            self.max_memory_scaler = kwargs.get("max_memory_scaler")
            seen_scalers.append(self.max_memory_scaler)

    calls = {"n": 0}

    def _invoke(batcher):
        calls["n"] += 1
        if batcher.max_memory_scaler > 250.0:
            raise RuntimeError("CUDA out of memory")
        return "ok"

    for _ in range(2):
        ab, make_ab, key, seeded, max_n = _optimize._prepare_autobatcher(
            _FakeBatcher,
            ts_model=model,
            items=[slab, slab],
            device="cuda",
            padding=0.8,
            mode="optimize",
            context="test",
            config=cfg,
        )
        assert (
            _optimize._invoke_with_autobatcher_backoff(
                _invoke,
                initial_batcher=ab,
                make_retry_batcher=make_ab,
                key=key,
                seeded_scaler=seeded,
                max_n_atoms=max_n,
                ts_model=model,
                record_cache=False,
                context="test",
            )
            == "ok"
        )
    # First batch probes 400 -> OOM -> backs off to 200; second batch starts at 200.
    assert seen_scalers == [400.0, 200.0, 200.0]


def test_torchsim_calculator_clears_state_atomically_on_empty_result(monkeypatch):
    """Empty ts.static result raises OptimizationError and leaves calc.atoms=None."""
    monkeypatch.setattr(_deps, "ts", SimpleNamespace(static=lambda **_k: []))
    monkeypatch.setattr(_model, "_atoms_to_sim_state", lambda *_a, **_k: object())
    calc = _model.TorchSimCalculator(SimpleNamespace(device="cpu"))
    atoms = make_slab(nx=2, ny=2)
    atoms.set_pbc(True)
    with pytest.raises(OptimizationError, match="empty result list"):
        calc.calculate(atoms, ["energy"], ["positions"])
    assert calc.atoms is None
    assert calc.results == {}


def test_campaign_schema_validates_booleans_and_conditional_substrate_fields():
    """String booleans and incomplete alloy/adatom/slab-supercell configs fail early."""
    base = {
        "campaign": "adsorption",
        "surface_type": "demo",
        "substrate": {"material_type": "slab", "slab_file": "slab.xyz"},
        "molecules": [{"name": "h2o", "smiles": "O"}],
    }
    with pytest.raises(ValueError, match="substrate\\.relax_top_layer"):
        parse_campaign_dict(
            {**base, "substrate": {**base["substrate"], "relax_top_layer": "false"}}
        )
    with pytest.raises(ValueError, match="substrate\\.supercell\\[2\\] must be 1"):
        parse_campaign_dict(
            {**base, "substrate": {**base["substrate"], "supercell": [2, 2, 2]}}
        )
    with pytest.raises(ValueError, match="substrate\\.alloy_guest is required"):
        parse_campaign_dict(
            {**base, "substrate": {**base["substrate"], "alloy_fraction": 0.25}}
        )
    with pytest.raises(ValueError, match="substrate\\.adatom_symbol is required"):
        parse_campaign_dict(
            {**base, "substrate": {**base["substrate"], "adatom_coverage": 0.1}}
        )


def test_atomic_replace_write_respects_process_umask(tmp_path):
    """Newly created files honor umask instead of forcing world-readable 0o644."""
    old_umask = os.umask(0o077)
    try:
        target = tmp_path / "secret.txt"
        _atomic_replace_write(target, lambda p: p.write_text("ok", encoding="utf-8"))
        mode = stat.S_IMODE(target.stat().st_mode)
        assert mode & 0o077 == 0
    finally:
        os.umask(old_umask)


def test_charge_and_spin_forwarded_on_slab_adsorbate_assembly():
    """Combining slab + charged/radical adsorbates propagates charge and spin into atoms.info."""
    from metalsurfer.workflow.shared import _combine_slab_adsorbate

    slab = make_slab(nx=2, ny=2)
    slab.info["charge"] = 0
    slab.info["spin"] = 1
    o2 = Atoms("O2", positions=[[0.0, 0.0, 12.0], [0.0, 0.0, 13.21]])
    o2.info["charge"] = -1
    o2.info["spin"] = 3  # triplet (2 unpaired e-)

    combined = _combine_slab_adsorbate(slab, o2)
    assert combined.info["charge"] == -1
    assert combined.info["spin"] == 3

    # Composite tuplet of two doublet radicals -> triplet (1 + 1 + 1 = 3).
    oh1 = Atoms("OH", positions=[[0.0, 0.0, 12.0], [0.0, 0.0, 12.97]])
    oh1.info["charge"] = 0
    oh1.info["spin"] = 2
    oh2 = Atoms("OH", positions=[[2.0, 0.0, 12.0], [2.0, 0.0, 12.97]])
    oh2.info["charge"] = 1
    oh2.info["spin"] = 2
    comp = comp_mod.build_composite_candidate(slab, [oh1, oh2])
    assert comp.info["charge"] == 1
    assert comp.info["spin"] == 3

    # An un-annotated periodic slab (OC25/OMAT default spin=0 convention) must
    # NOT inherit spin=1 or charge from RDKit conformers (reference mismatch).
    bare_slab = make_slab(nx=2, ny=2)
    bare_slab.info.pop("charge", None)
    bare_slab.info.pop("spin", None)
    ethene = Atoms("C2", positions=[[0.0, 0.0, 12.0], [1.33, 0.0, 12.0]])
    ethene.info["charge"] = 0
    ethene.info["spin"] = 1
    bare_comb = _combine_slab_adsorbate(bare_slab, ethene)
    assert "charge" not in bare_comb.info
    assert "spin" not in bare_comb.info


def test_unconstrained_substrate_forces_checked_in_validate_geometry():
    """Unconstrained substrates (no FixAtoms) must enforce max_force_convergence on substrate atoms."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from metalsurfer.workflow.shared import _validate_geometry

    slab = make_slab(nx=2, ny=2)
    slab.set_constraint([])
    combined = slab + Atoms(
        "H", positions=[[1.0, 1.0, float(np.max(slab.positions[:, 2])) + 1.8]]
    )
    combined.set_constraint([])
    forces = np.zeros((len(combined), 3), dtype=float)
    forces[0, 2] = 0.50  # high force on unconstrained substrate atom
    combined.calc = SinglePointCalculator(combined, energy=-10.0, forces=forces)

    ok, reason = _validate_geometry(
        combined,
        slab,
        AdsorptionConfig(max_force_convergence=0.05),
        material_type="slab",
    )
    assert not ok
    assert "high unfrozen forces" in reason


def test_pose_metric_scaler_nan_row_parity_between_dataframe_and_ndarray():
    """A NaN row in an 8-column pose ndarray keeps the 13-D quaternion embedding like DataFrame."""
    from metalsurfer.ml.features import FEATURE_NAMES

    arr = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [np.nan, 0.0, 1.0, 0.0, np.nan, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    df = pd.DataFrame(arr, columns=list(FEATURE_NAMES))
    s_df = _PoseMetricScaler().fit(df)
    s_arr = _PoseMetricScaler().fit(arr)
    assert s_df.has_pose_quat_ is True
    assert s_arr.has_pose_quat_ is True
    assert s_arr.transform(arr[:2]).shape == s_df.transform(df.iloc[:2]).shape


def test_resolve_saturation_slab_refs_rejects_negative_and_prefix_oob_freeze_indices():
    """FixAtoms indices < 0 or >= len(base_slab_for_frozen) must fail loud."""
    from ase.constraints import FixAtoms

    slab = make_slab(nx=2, ny=2)
    neg_ref = slab.copy()
    neg_ref.set_constraint(FixAtoms(indices=[-1, 0]))
    with pytest.raises(ValueError, match="negative index"):
        resolve_saturation_slab_refs(slab, {"base_slab_for_frozen": neg_ref})

    short_ref = slab[:4].copy()
    short_ref.set_constraint(FixAtoms(indices=[0, 1, 5]))
    with pytest.raises(ValueError, match="len\\(base_slab_for_frozen\\)"):
        resolve_saturation_slab_refs(slab, {"base_slab_for_frozen": short_ref})
