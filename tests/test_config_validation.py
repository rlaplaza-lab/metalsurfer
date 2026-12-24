"""Tests for AdsorptionConfig validation rules."""

import inspect
import warnings
from typing import Any, cast

import pytest

from metalsurfer import _numeric_defaults as numeric_defaults
from metalsurfer.config import (
    AdsorptionConfig,
    BOConfig,
    BOTransferConfig,
    bo_eval_schedule,
    fold_bo_config,
    resolved_bo_eval_budget,
    validate_site_generator_for_material,
)
from metalsurfer.ml.bayesian import (
    build_transfer_surrogate,
    ei_scores,
    lcb_scores,
    pi_scores,
    score_and_select,
)
from metalsurfer.ml.schema import ComputationContext
from metalsurfer.placement import _constants as placement_constants
from metalsurfer.placement import geometry as placement_geometry
from metalsurfer.surface_prep import Substrate
from metalsurfer.symmetry import SymmetryAnalyzer

from .conftest import make_slab

# ---------------------------------------------------------------------------
# valid construction
# ---------------------------------------------------------------------------


def test_valid_device_values():
    for device in ("cuda", "cpu", "cuda:0", "cuda:3"):
        cfg = AdsorptionConfig(device=device)
        assert cfg.device == device


@pytest.mark.parametrize("device", ["gpu", "", "CUDA", "cuda:abc", "cuda:-1"])
def test_invalid_device_raises(device):
    with pytest.raises(ValueError, match="device"):
        AdsorptionConfig(device=device)


def test_positive_int_rejects_bool():
    with pytest.raises(ValueError, match="positive integer"):
        AdsorptionConfig(num_conformers=True)


def test_initial_distance_order_validated():
    with pytest.raises(ValueError, match="min_initial_distance must be <="):
        AdsorptionConfig(min_initial_distance=5.0, max_initial_distance=2.0)


def test_strict_contact_window_rejects_empty_admissible_range():
    with pytest.raises(ValueError, match="empty admissible contact window"):
        AdsorptionConfig(
            strict_initial_placement=True,
            min_initial_distance=2.0,
            max_closest_approach=1.0,
        )
    with pytest.raises(ValueError, match="empty admissible contact window"):
        AdsorptionConfig(
            require_multiple_contact=True,
            min_initial_distance=3.0,
            max_closest_approach=1.0,
        )


def test_default_config():
    config = AdsorptionConfig()
    assert config.model_name == "uma-s-1p2"
    assert config.task_name == "oc25"
    assert config.dispersion == "none"
    assert config.num_conformers == 10
    assert config.fmax == 0.05
    assert config.write_vasp_inputs is False
    assert config.adaptive_parallel_fraction is True
    assert config.placement_distance_recovery is True
    assert config.placement_clash_descent is True
    assert config.occupancy_use_footprint is True
    assert config.occupancy_footprint_scale == 0.85
    assert config.site_probe_radius == numeric_defaults.DEFAULT_SITE_PROBE_RADIUS
    assert (
        config.site_contact_tolerance == numeric_defaults.DEFAULT_SITE_CONTACT_TOLERANCE
    )
    assert config.site_include_voids is True
    assert config.site_void_min_clearance is None
    assert config.placement_x_range is None
    assert config.placement_y_range is None
    assert config.flat_aromatic_parallel_fraction is None
    assert config.placement_retry_oversample_max == 2.0
    assert config.placement_retry_enabled is True
    assert config.placement_fill_clamp_to_capacity is True
    assert config.placement_materialize_workers is None
    assert config.n_jobs == -2
    assert (
        config.min_initial_distance
        == numeric_defaults.MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    )
    assert config.min_contact_ratio == numeric_defaults.MIN_CONTACT_RATIO_DEFAULT
    assert (
        config.max_closest_approach
        == numeric_defaults.CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM
    )
    assert (
        config.contact_covalent_scale == numeric_defaults.CONTACT_COVALENT_SCALE_DEFAULT
    )
    assert config.symmetry_tolerance == numeric_defaults.DEFAULT_SYMMETRY_TOLERANCE
    assert (
        config.site_equivalence_tolerance
        == numeric_defaults.DEFAULT_SITE_EQUIVALENCE_TOLERANCE
    )
    assert config.saturation_temperature == numeric_defaults.STANDARD_TEMPERATURE_K
    assert config.saturation_pressure == numeric_defaults.STANDARD_PRESSURE_BAR
    assert config.saturation_activities is None
    assert config.saturation_omega_shift is None


def test_placement_retry_oversample_max_rejects_below_one():
    with pytest.raises(ValueError, match="placement_retry_oversample_max"):
        AdsorptionConfig(placement_retry_oversample_max=0.5)


def test_placement_fill_clamp_to_capacity_defaults_true():
    config = AdsorptionConfig()
    assert config.placement_fill_clamp_to_capacity is True


def test_placement_materialize_workers_rejects_zero():
    with pytest.raises(ValueError, match="placement_materialize_workers"):
        AdsorptionConfig(placement_materialize_workers=0)


def test_placement_materialize_workers_rejects_non_int():
    with pytest.raises(ValueError, match="placement_materialize_workers"):
        AdsorptionConfig(placement_materialize_workers=-2.0)
    with pytest.raises(ValueError, match="placement_materialize_workers"):
        AdsorptionConfig(placement_materialize_workers=True)


def test_n_jobs_validation_and_inheritance():
    """Global n_jobs validates like placement_materialize_workers and is inherited."""
    assert AdsorptionConfig().n_jobs == -2
    with pytest.raises(ValueError, match=r"\bn_jobs\b"):
        AdsorptionConfig(n_jobs=0)
    with pytest.raises(ValueError, match=r"\bn_jobs\b"):
        AdsorptionConfig(n_jobs=None)
    with pytest.raises(ValueError, match=r"\bn_jobs\b"):
        AdsorptionConfig(n_jobs=-1.5)
    with pytest.raises(ValueError, match=r"\bn_jobs\b"):
        AdsorptionConfig(n_jobs=True)
    with pytest.raises(ValueError, match=r"\bn_jobs\b"):
        AdsorptionConfig(n_jobs=4.0)


def test_seed_rejects_non_int():
    with pytest.raises(ValueError, match="seed"):
        AdsorptionConfig(seed=42.0)
    with pytest.raises(ValueError, match="seed"):
        AdsorptionConfig(seed=True)
    with pytest.raises(ValueError, match="seed"):
        AdsorptionConfig(seed="42")


def test_numeric_defaults_single_source_of_truth():
    """Config, ML context, symmetry, and placement share the same defaults."""
    cfg = AdsorptionConfig()
    ctx = ComputationContext(material_type="slab")
    assert ctx.min_initial_distance == cfg.min_initial_distance
    assert ctx.min_contact_ratio == cfg.min_contact_ratio
    assert ctx.contact_covalent_scale == cfg.contact_covalent_scale
    assert ctx.symmetry_tolerance == cfg.symmetry_tolerance
    assert ctx.site_equivalence_tolerance == cfg.site_equivalence_tolerance

    analyzer = SymmetryAnalyzer(make_slab())
    assert analyzer.symmetry_tolerance == numeric_defaults.DEFAULT_SYMMETRY_TOLERANCE

    assert (
        placement_constants._MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
        == numeric_defaults.MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    )
    assert (
        placement_constants._MIN_CONTACT_RATIO_DEFAULT
        == numeric_defaults.MIN_CONTACT_RATIO_DEFAULT
    )
    _cipd_params = inspect.signature(
        placement_geometry.check_initial_placement_distance
    ).parameters
    assert (
        _cipd_params["min_distance"].default
        == numeric_defaults.MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
    )
    assert (
        _cipd_params["min_contact_ratio"].default
        == numeric_defaults.MIN_CONTACT_RATIO_DEFAULT
    )

    _ei_params = inspect.signature(ei_scores).parameters
    _pi_params = inspect.signature(pi_scores).parameters
    assert _ei_params["xi"].default == numeric_defaults.ACQUISITION_XI_DEFAULT
    assert _pi_params["xi"].default == numeric_defaults.ACQUISITION_XI_DEFAULT
    assert (
        BOTransferConfig().exploration_fraction
        == numeric_defaults.DEFAULT_TRANSFER_EXPLORATION_FRACTION
    )
    transfer = BOTransferConfig()
    transfer_params = inspect.signature(build_transfer_surrogate).parameters
    assert (
        cfg.site_probe_radius,
        cfg.site_contact_tolerance,
        cfg.site_void_min_clearance,
        cfg.autobatcher_max_memory_padding,
        transfer.weight_cap,
        transfer.trust_patience,
        transfer_params["weight_cap"].default,
        transfer_params["trust_patience"].default,
    ) == (
        numeric_defaults.DEFAULT_SITE_PROBE_RADIUS,
        numeric_defaults.DEFAULT_SITE_CONTACT_TOLERANCE,
        None,
        numeric_defaults.AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT,
        numeric_defaults.BO_TRANSFER_WEIGHT_CAP_DEFAULT,
        numeric_defaults.BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
        numeric_defaults.BO_TRANSFER_WEIGHT_CAP_DEFAULT,
        numeric_defaults.BO_TRANSFER_TRUST_PATIENCE_DEFAULT,
    )
    assert (
        transfer_params["similarity_lengthscale"].default
        == numeric_defaults.DEFAULT_BO_SIMILARITY_LENGTHSCALE
    )
    assert (
        transfer.similarity_lengthscale
        == numeric_defaults.DEFAULT_BO_SIMILARITY_LENGTHSCALE
    )
    assert BOConfig().ucb_kappa == numeric_defaults.DEFAULT_UCB_KAPPA
    assert (
        inspect.signature(lcb_scores).parameters["kappa"].default
        == numeric_defaults.DEFAULT_UCB_KAPPA
    )
    assert (
        inspect.signature(score_and_select).parameters["kappa"].default
        == numeric_defaults.DEFAULT_UCB_KAPPA
    )


def test_valid_custom_config():
    config = AdsorptionConfig(
        num_conformers=5,
        num_placements=50,
        fmax=0.01,
        relaxation_steps=250,
    )
    assert config.num_conformers == 5
    assert config.relaxation_steps == 250


@pytest.mark.parametrize(
    "field, default, override",
    [
        ("adaptive_parallel_fraction", True, False),
        ("export_placement_provenance", False, True),
        ("site_include_voids", True, False),
        ("debug_write_sites", False, True),
    ],
)
def test_bool_config_default_and_override(field, default, override):
    assert getattr(AdsorptionConfig(), field) is default
    assert getattr(AdsorptionConfig(**{field: override}), field) is override


def test_site_generator_auto_default_and_invalid():
    assert AdsorptionConfig().site_generator == "auto"
    cfg = AdsorptionConfig(site_generator="topology")
    assert cfg.site_generator == "topology"
    cfg_rp = AdsorptionConfig(site_generator="rolling_probe")
    assert cfg_rp.site_generator == "rolling_probe"
    with pytest.raises(ValueError, match="site_generator"):
        AdsorptionConfig(site_generator="invalid")
    with pytest.raises(ValueError, match="site_generator"):
        AdsorptionConfig(site_generator="adaptive_grid")
    with pytest.raises(ValueError, match="incompatible"):
        validate_site_generator_for_material("topology", "porous")
    with pytest.raises(ValueError, match="incompatible"):
        validate_site_generator_for_material("voronoi", "slab")
    with pytest.raises(ValueError, match="incompatible"):
        validate_site_generator_for_material("voronoi", "nanoparticle")


@pytest.mark.parametrize(
    "removed_key",
    [
        "voronoi_probe_radius",
        "voronoi_max_site_distance",
        "voronoi_site_enrichment",
        "voronoi_auto_widen",
        "site_classification_method",
        "planar_z_variance_threshold",
        "adaptive_grid_spacing",
        "adaptive_grid_refine_levels",
        "adaptive_grid_nms_framework_scale",
    ],
)
def test_removed_site_config_keys_rejected_as_unknown(removed_key):
    from metalsurfer.campaign_schema import parse_campaign_dict

    payload = {
        "campaign": "adsorption",
        "surface_type": "test",
        "substrate": {"slab": make_slab(), "material_type": "slab"},
        "molecules": [{"smiles": "O", "name": "water"}],
        "config": {removed_key: 1.0},
    }
    with pytest.raises(ValueError, match=rf"unknown keys:.*{removed_key}"):
        parse_campaign_dict(payload)


def test_site_contact_tolerance_allows_zero_and_rejects_negative():
    assert AdsorptionConfig(site_contact_tolerance=0.0).site_contact_tolerance == 0.0
    with pytest.raises(ValueError, match="site_contact_tolerance.*non-negative"):
        AdsorptionConfig(site_contact_tolerance=-0.1)


def test_adsorption_config_rejects_material_type_kwarg():
    with pytest.raises(TypeError, match="material_type"):
        AdsorptionConfig(material_type="slab")


def test_substrate_material_type_required():
    with pytest.raises(TypeError, match="material_type"):
        Substrate(make_slab())


def test_validate_site_generator_for_material_rejects_unknown():
    from metalsurfer.config import validate_site_generator_for_material

    with pytest.raises(ValueError, match="site_generator"):
        validate_site_generator_for_material("bogus_plugin", "slab")


@pytest.mark.parametrize("material_type", ["invalid", "bulk", "molecule"])
def test_substrate_material_type_invalid_rejected(material_type):
    with pytest.raises(ValueError, match="material_type"):
        Substrate(make_slab(), material_type=material_type)


def test_ts_optimizer_defaults():
    config = AdsorptionConfig()
    assert config.ts_optimizer == "fire"
    assert config.steps_between_swaps == 5


def test_ts_optimizer_custom():
    config = AdsorptionConfig(ts_optimizer="lbfgs", steps_between_swaps=10)
    assert config.ts_optimizer == "lbfgs"
    assert config.steps_between_swaps == 10


def test_slab_relaxation_defaults():
    config = AdsorptionConfig()
    assert config.slab_relaxation_mode == "ionic_only"
    assert config.slab_relaxation_optimizer == "lbfgs"
    assert config.slab_relaxation_fmax is None
    assert config.slab_relaxation_steps == 200


def test_finalize_substrate_default_freezes_entire_substrate():
    from metalsurfer.surface_prep import finalize_substrate

    slab = make_slab(nx=2, ny=2, n_layers=2)
    config = AdsorptionConfig()
    constrained = finalize_substrate(slab, config, align=False, material_type="slab")
    assert len(constrained.atoms.constraints) == 1
    frozen = constrained.atoms.constraints[0].get_indices()
    assert len(frozen) == len(slab)


@pytest.mark.parametrize("mode", ["none", "ionic_only", "cell_only", "full"])
def test_slab_relaxation_mode_values(mode):
    config = AdsorptionConfig(slab_relaxation_mode=mode)
    assert config.slab_relaxation_mode == mode


def test_slab_relaxation_custom_values():
    config = AdsorptionConfig(
        slab_relaxation_mode="full",
        slab_relaxation_optimizer="bfgs",
        slab_relaxation_fmax=0.02,
        slab_relaxation_steps=123,
    )
    assert config.slab_relaxation_mode == "full"
    assert config.slab_relaxation_optimizer == "bfgs"
    assert config.slab_relaxation_fmax == 0.02
    assert config.slab_relaxation_steps == 123


@pytest.mark.parametrize(
    ("kwargs", "error_match"),
    [
        ({"ts_optimizer": "adam"}, "ts_optimizer"),
        ({"steps_between_swaps": -1}, "steps_between_swaps"),
        ({"slab_relaxation_mode": "invalid"}, "slab_relaxation_mode"),
        (
            {"slab_relaxation_optimizer": "invalid"},
            "slab_relaxation_optimizer",
        ),
        ({"slab_relaxation_fmax": 0.0}, "slab_relaxation_fmax"),
        ({"slab_relaxation_steps": 0}, "slab_relaxation_steps"),
    ],
)
def test_optimizer_config_invalid_rejected(kwargs, error_match):
    with pytest.raises(ValueError, match=error_match):
        AdsorptionConfig(**kwargs)


def test_autobatcher_config_defaults():
    config = AdsorptionConfig()
    assert config.autobatcher_max_memory_padding == 0.5
    assert config.autobatcher_max_memory_scaler is None
    assert config.autobatcher_max_atoms_to_try is None


def test_autobatcher_config_custom():
    config = AdsorptionConfig(
        autobatcher_max_memory_padding=0.7,
        autobatcher_max_memory_scaler=500.0,
        autobatcher_max_atoms_to_try=50_000,
    )
    assert config.autobatcher_max_memory_padding == 0.7
    assert config.autobatcher_max_memory_scaler == 500.0
    assert config.autobatcher_max_atoms_to_try == 50_000


def test_autobatcher_config_custom_none_probe_cap():
    config = AdsorptionConfig(autobatcher_max_atoms_to_try=None)
    assert config.autobatcher_max_atoms_to_try is None


def test_autobatcher_max_memory_padding_out_of_range_rejected():
    with pytest.raises(ValueError, match="autobatcher_max_memory_padding.*0.1"):
        AdsorptionConfig(autobatcher_max_memory_padding=0.05)
    with pytest.raises(ValueError, match="autobatcher_max_memory_padding"):
        AdsorptionConfig(autobatcher_max_memory_padding=1.5)


@pytest.mark.parametrize("padding", [0.1, 1.0])
def test_autobatcher_max_memory_padding_inclusive_edges_accepted(padding):
    config = AdsorptionConfig(autobatcher_max_memory_padding=padding)
    assert config.autobatcher_max_memory_padding == padding


@pytest.mark.parametrize(
    ("kwargs", "error_match"),
    [
        ({"autobatcher_max_memory_scaler": -1.0}, "autobatcher_max_memory_scaler"),
        ({"autobatcher_max_atoms_to_try": 0}, "autobatcher_max_atoms_to_try.*positive"),
    ],
)
def test_autobatcher_invalid_rejected(kwargs, error_match):
    with pytest.raises(ValueError, match=error_match):
        AdsorptionConfig(**kwargs)


# ---------------------------------------------------------------------------
# positive integer checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "num_conformers",
        "num_placements",
        "relaxation_steps",
        "reference_optimization_steps",
        "vasp_nsw",
        "vasp_encut",
        "min_contact_atoms",
        "saturation_molecules_per_step",
    ],
)
def test_zero_positive_int_rejected(field):
    with pytest.raises(ValueError, match=f"{field}.*positive integer"):
        AdsorptionConfig(**{field: 0})


@pytest.mark.parametrize(
    "field",
    [
        "num_conformers",
        "num_placements",
        "relaxation_steps",
        "min_contact_atoms",
        "saturation_molecules_per_step",
    ],
)
def test_negative_int_rejected(field):
    with pytest.raises(ValueError, match=f"{field}.*positive integer"):
        AdsorptionConfig(**{field: -1})


# ---------------------------------------------------------------------------
# positive float checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "fmax",
        "min_initial_distance",
        "top_layer_tolerance",
        "site_probe_radius",
        "site_void_min_clearance",
        "min_interatomic_distance",
        "max_force_convergence",
        "binding_distance_threshold",
        "max_adsorption_energy",
        "vacuum_box_size",
        "boltzmann_temperature",
        "saturation_temperature",
        "saturation_pressure",
        "max_closest_approach",
        "symmetry_tolerance",
        "site_equivalence_tolerance",
    ],
)
def test_zero_positive_float_rejected(field):
    with pytest.raises(ValueError, match=f"{field}.*positive"):
        AdsorptionConfig(**{field: 0.0})


@pytest.mark.parametrize(
    "field",
    [
        "fmax",
        "min_initial_distance",
        "top_layer_tolerance",
        "site_probe_radius",
        "site_void_min_clearance",
        "max_closest_approach",
        "symmetry_tolerance",
        "site_equivalence_tolerance",
        "saturation_temperature",
        "saturation_pressure",
        "boltzmann_temperature",
    ],
)
def test_negative_float_rejected(field):
    with pytest.raises(ValueError, match=f"{field}.*positive"):
        AdsorptionConfig(**{field: -0.1})


def test_saturation_activities_coerce_list_and_reject_invalid():
    cfg = AdsorptionConfig(saturation_activities=[1.0, 2.5])
    assert cfg.saturation_activities == (1.0, 2.5)

    with pytest.raises(ValueError, match="non-empty"):
        AdsorptionConfig(saturation_activities=())
    with pytest.raises(ValueError, match="positive"):
        AdsorptionConfig(saturation_activities=(1.0, 0.0))
    with pytest.raises(ValueError, match="positive"):
        AdsorptionConfig(saturation_activities=(1.0, -0.5))
    with pytest.raises(ValueError, match="positive number"):
        AdsorptionConfig(saturation_activities=(1.0, True))
    with pytest.raises(ValueError, match="sequence"):
        AdsorptionConfig(saturation_activities="1.0")


def test_saturation_omega_shift_coerce_scalar_sequence_and_reject_invalid():
    assert AdsorptionConfig(saturation_omega_shift=0.05).saturation_omega_shift == 0.05
    assert AdsorptionConfig(saturation_omega_shift=-0.1).saturation_omega_shift == -0.1
    assert AdsorptionConfig(saturation_omega_shift=0.0).saturation_omega_shift == 0.0
    cfg = AdsorptionConfig(saturation_omega_shift=[0.05, 0.0])
    assert cfg.saturation_omega_shift == (0.05, 0.0)

    with pytest.raises(ValueError, match="non-empty"):
        AdsorptionConfig(saturation_omega_shift=())
    with pytest.raises(ValueError, match="finite"):
        AdsorptionConfig(saturation_omega_shift=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        AdsorptionConfig(saturation_omega_shift=(0.1, float("inf")))
    with pytest.raises(ValueError, match="finite number"):
        AdsorptionConfig(saturation_omega_shift=True)
    with pytest.raises(ValueError, match="finite number"):
        AdsorptionConfig(saturation_omega_shift=(0.1, True))
    with pytest.raises(ValueError, match="finite number"):
        AdsorptionConfig(saturation_omega_shift="0.1")


def test_saturation_temperature_pressure_reject_bool():
    with pytest.raises(ValueError, match="saturation_temperature"):
        AdsorptionConfig(saturation_temperature=True)
    with pytest.raises(ValueError, match="saturation_pressure"):
        AdsorptionConfig(saturation_pressure=True)


# ---------------------------------------------------------------------------
# non-negative float checks
# ---------------------------------------------------------------------------


def test_negative_energy_dedup_rejected():
    with pytest.raises(ValueError, match="energy_dedup_threshold.*non-negative"):
        AdsorptionConfig(energy_dedup_threshold=-0.01)


def test_zero_energy_dedup_accepted():
    config = AdsorptionConfig(energy_dedup_threshold=0.0)
    assert config.energy_dedup_threshold == 0.0


@pytest.mark.parametrize("field", ["energy_dedup_threshold", "rmsd_dedup_threshold"])
def test_dedup_threshold_non_negative(field):
    config = AdsorptionConfig(**{field: 0.0})
    assert getattr(config, field) == 0.0
    with pytest.raises(ValueError, match=f"{field}.*non-negative"):
        AdsorptionConfig(**{field: -0.1})


@pytest.mark.parametrize(
    "field",
    ["fmax", "min_initial_distance", "vacuum_box_size", "connectivity_multiplier"],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_positive_float_rejected(field, bad):
    with pytest.raises(ValueError, match=f"{field}.*positive"):
        AdsorptionConfig(**{field: bad})


@pytest.mark.parametrize("field", ["energy_dedup_threshold", "rmsd_dedup_threshold"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_dedup_threshold_rejected(field, bad):
    with pytest.raises(ValueError, match=f"{field}.*non-negative"):
        AdsorptionConfig(**{field: bad})


# ---------------------------------------------------------------------------
# range tuple checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error_match"),
    [
        ({"placement_x_range": (1.0,)}, "placement_x_range.*2-tuple.*length"),
        ({"placement_x_range": (1.0, 2.0, 3.0)}, "placement_x_range.*2-tuple.*length"),
        ({"placement_x_range": (4.0, -4.0)}, "placement_x_range.*lower bound"),
        ({"placement_y_range": (1.0, -1.0)}, "placement_y_range.*lower bound"),
        ({"placement_y_range": (1.0,)}, "placement_y_range.*2-tuple.*length"),
    ],
)
def test_placement_range_invalid_rejected(kwargs, error_match):
    with pytest.raises(ValueError, match=error_match):
        AdsorptionConfig(**kwargs)


def test_equal_xy_range_allowed_disables_lateral_recovery():
    """Equal XY bounds are valid and mean no in-plane distance recovery."""
    cfg = AdsorptionConfig(
        placement_x_range=(0.0, 0.0),
        placement_y_range=(0.0, 0.0),
    )
    assert cfg.placement_x_range == (0.0, 0.0)
    assert cfg.placement_y_range == (0.0, 0.0)


@pytest.mark.parametrize(
    "scale",
    [0.0, -0.1, 2.1, True],
)
def test_occupancy_footprint_scale_invalid_rejected(scale):
    with pytest.raises(ValueError, match="occupancy_footprint_scale"):
        AdsorptionConfig(occupancy_footprint_scale=scale)


def test_occupancy_footprint_scale_bounds_accepted():
    assert (
        AdsorptionConfig(occupancy_footprint_scale=0.01).occupancy_footprint_scale
        == 0.01
    )
    assert (
        AdsorptionConfig(occupancy_footprint_scale=2.0).occupancy_footprint_scale == 2.0
    )


# ---------------------------------------------------------------------------
# connectivity multipliers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "multiplier",
    [-0.5, 0.0, None, [1.3], True],
)
def test_invalid_connectivity_multiplier_rejected(multiplier):
    if multiplier is None or isinstance(multiplier, (list, bool)):
        match = "must be a number"
    else:
        match = "positive"
    with pytest.raises(ValueError, match=f"connectivity_multiplier.*{match}"):
        AdsorptionConfig(connectivity_multiplier=multiplier)


# ---------------------------------------------------------------------------
# VASP IO tolerances / kpoints
# ---------------------------------------------------------------------------


def test_vasp_ediff_defaults_positive():
    assert AdsorptionConfig().vasp_ediff == 1e-6


def test_vasp_ediffg_default_force_threshold_accepted():
    assert AdsorptionConfig().vasp_ediffg == -0.02


@pytest.mark.parametrize("bad", [0.0, -1e-6, float("nan"), float("inf")])
def test_vasp_ediff_invalid_rejected(bad):
    with pytest.raises(ValueError, match="vasp_ediff.*positive"):
        AdsorptionConfig(vasp_ediff=bad)


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf"), float("-inf")])
def test_vasp_ediffg_invalid_rejected(bad):
    with pytest.raises(ValueError, match="vasp_ediffg.*finite and nonzero"):
        AdsorptionConfig(vasp_ediffg=bad)


def test_vasp_ediffg_positive_energy_threshold_accepted():
    assert AdsorptionConfig(vasp_ediffg=1e-3).vasp_ediffg == 1e-3


def test_invalid_kpoints_length():
    with pytest.raises(ValueError, match="vasp_kpoints.*3-tuple"):
        AdsorptionConfig(vasp_kpoints=(4, 4))


@pytest.mark.parametrize("kpoints", [(4, 0, 1), (0, 4, 1), (4, 4, 0)])
def test_zero_kpoint_rejected(kpoints):
    with pytest.raises(ValueError, match="vasp_kpoints.*positive integer"):
        AdsorptionConfig(vasp_kpoints=kpoints)


# ---------------------------------------------------------------------------
# model_name
# ---------------------------------------------------------------------------


def test_empty_model_name_rejected():
    with pytest.raises(ValueError, match="model_name.*non-empty"):
        AdsorptionConfig(model_name="")


# ---------------------------------------------------------------------------
# task_name
# ---------------------------------------------------------------------------


def test_task_name_defaults_to_oc25():
    assert AdsorptionConfig().task_name == "oc25"


def test_task_name_accepts_oc20():
    config = AdsorptionConfig(task_name="oc20")
    assert config.task_name == "oc20"


def test_empty_task_name_rejected():
    with pytest.raises(ValueError, match="task_name.*non-empty"):
        AdsorptionConfig(task_name="")


def test_non_string_task_name_rejected():
    with pytest.raises(ValueError, match="task_name.*non-empty"):
        AdsorptionConfig(task_name=None)


@pytest.mark.parametrize(
    ("model_name", "task_name"),
    [
        ("uma-s-1p2p1", "oc25"),
        ("uma-s-1p2p1", "oc22"),
        ("uma-s-1p2p1", "omat"),
        ("uma-s-1p2p1-ft-d4rev", "omol"),
        ("uma-s-1p2p1-ft-r2scan", "omat"),
        ("uma-s-1p1", "oc20"),
        ("uma-m-1p1", "omat"),
        ("/models/uma-s-1p1.pt", "oc25"),
    ],
)
def test_known_checkpoints_accept_legal_tasks(model_name, task_name):
    config = AdsorptionConfig(model_name=model_name, task_name=task_name)
    assert config.task_name == task_name


@pytest.mark.parametrize(
    ("model_name", "task_name", "match"),
    [
        ("uma-s-1p2p1-ft-d4rev", "oc25", "only supports task_name='omol'"),
        ("uma-s-1p2p1-ft-r2scan", "omol", "only supports task_name='omat'"),
        ("uma-s-1p1", "oc25", "UMA 1.2\\+"),
        ("uma-s-1p1", "oc22", "UMA 1.2\\+"),
        ("uma-m-1p1", "oc25", "UMA 1.2\\+"),
    ],
)
def test_illegal_checkpoint_task_pairs_rejected(model_name, task_name, match):
    with pytest.raises(ValueError, match=match):
        AdsorptionConfig(model_name=model_name, task_name=task_name)


@pytest.mark.parametrize(
    ("model_name", "task_name"),
    [
        ("uma-s-1p2", "omat"),
        ("uma-s-1p2p1", "omat"),
        ("uma-s-1p1", "omat"),
        ("uma-m-1p1", "omat"),
        ("uma-s-1p2p1-ft-r2scan", "omat"),
    ],
)
def test_dispersion_d3_accepted_for_presets(model_name, task_name):
    config = AdsorptionConfig(
        model_name=model_name,
        task_name=task_name,
        dispersion="d3",
    )
    assert config.dispersion == "d3"


@pytest.mark.parametrize(
    ("model_name", "task_name", "match"),
    [
        ("uma-s-1p2", "oc25", "double-count"),
        ("uma-s-1p2p1", "omol", "double-count"),
        ("uma-s-1p2p1-ft-d4rev", "omol", "double-count"),
        ("uma-s-1p2", "odac", "double-count"),
        ("uma-s-1p2", "omc", "double-count"),
        ("uma-s-1p2", "oc20", "no RPBE preset"),
        ("uma-s-1p2", "oc22", "oc22"),
        ("/models/custom.pt", "omat", "only supported"),
    ],
)
def test_dispersion_d3_rejected_without_a_preset(model_name, task_name, match):
    with pytest.raises(ValueError, match=match):
        AdsorptionConfig(
            model_name=model_name,
            task_name=task_name,
            dispersion="d3",
        )


def test_dispersion_rejects_unknown_choice():
    with pytest.raises(ValueError, match="dispersion"):
        AdsorptionConfig(dispersion="d4")


# ---------------------------------------------------------------------------
# min_contact_ratio, max_initial_distance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["uniform", "boltzmann"])
def test_conformer_weighting_valid_values(mode):
    """conformer_weighting accepts uniform and boltzmann."""
    config = AdsorptionConfig(conformer_weighting=mode)
    assert config.conformer_weighting == mode


def test_conformer_weighting_defaults_to_boltzmann():
    assert AdsorptionConfig().conformer_weighting == "boltzmann"


def test_conformer_weighting_invalid_rejected():
    with pytest.raises(ValueError, match="conformer_weighting"):
        AdsorptionConfig(conformer_weighting="invalid")


def test_conformer_weighting_does_not_warn():
    """The live knob replaced a deprecated no-op; setting it must be silent."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        AdsorptionConfig(
            conformer_weighting="boltzmann",
            boltzmann_temperature=500.0,
        )


def test_flat_aromatic_parallel_fraction_valid():
    """flat_aromatic_parallel_fraction accepts values in [0, 1]."""
    config = AdsorptionConfig(flat_aromatic_parallel_fraction=0.5)
    assert config.flat_aromatic_parallel_fraction == 0.5
    config = AdsorptionConfig(flat_aromatic_parallel_fraction=0.0)
    assert config.flat_aromatic_parallel_fraction == 0.0
    config = AdsorptionConfig(flat_aromatic_parallel_fraction=1.0)
    assert config.flat_aromatic_parallel_fraction == 1.0


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_flat_aromatic_parallel_fraction_out_of_range_rejected(fraction):
    with pytest.raises(ValueError, match="flat_aromatic_parallel_fraction"):
        AdsorptionConfig(flat_aromatic_parallel_fraction=fraction)


def test_site_include_voids_requires_bool():
    with pytest.raises(ValueError, match="site_include_voids"):
        AdsorptionConfig(site_include_voids="yes")


def test_min_contact_ratio_valid():
    config = AdsorptionConfig(min_contact_ratio=0.9)
    assert config.min_contact_ratio == 0.9


@pytest.mark.parametrize("ratio", [0.3, 0.49, 1.21, 1.5])
def test_min_contact_ratio_out_of_range_rejected(ratio):
    with pytest.raises(ValueError, match="min_contact_ratio"):
        AdsorptionConfig(min_contact_ratio=ratio)


@pytest.mark.parametrize("ratio", [0.5, 1.2])
def test_min_contact_ratio_inclusive_edges_accepted(ratio):
    config = AdsorptionConfig(min_contact_ratio=ratio)
    assert config.min_contact_ratio == ratio


@pytest.mark.parametrize("scale", [0.49, 2.01])
def test_contact_covalent_scale_out_of_range_rejected(scale):
    with pytest.raises(ValueError, match="contact_covalent_scale"):
        AdsorptionConfig(contact_covalent_scale=scale)


@pytest.mark.parametrize("scale", [0.5, 1.35, 2.0])
def test_contact_covalent_scale_inclusive_edges_accepted(scale):
    config = AdsorptionConfig(contact_covalent_scale=scale)
    assert config.contact_covalent_scale == scale


def test_max_initial_distance_optional():
    config = AdsorptionConfig()
    assert config.max_initial_distance is None


def test_max_initial_distance_positive_when_set():
    config = AdsorptionConfig(max_initial_distance=3.5)
    assert config.max_initial_distance == 3.5


def test_max_initial_distance_zero_rejected():
    with pytest.raises(ValueError, match="max_initial_distance"):
        AdsorptionConfig(max_initial_distance=0.0)


# ---------------------------------------------------------------------------
# min_pbc_image_separation defaults
# ---------------------------------------------------------------------------


def test_default_min_pbc_image_separation():
    config = AdsorptionConfig()
    assert config.min_pbc_image_separation == 8.0


@pytest.mark.parametrize("separation", [0.0, -1.0])
def test_non_positive_min_pbc_image_separation_rejected(separation):
    with pytest.raises(ValueError, match="min_pbc_image_separation.*positive"):
        AdsorptionConfig(min_pbc_image_separation=separation)


# ---------------------------------------------------------------------------
# actionable error messages
# ---------------------------------------------------------------------------


def test_error_message_includes_field_and_value():
    with pytest.raises(ValueError) as excinfo:
        AdsorptionConfig(fmax=-0.5)
    msg = str(excinfo.value)
    assert "fmax" in msg
    assert "-0.5" in msg


# ---------------------------------------------------------------------------
# Bayesian optimisation (BO) config
# ---------------------------------------------------------------------------


def test_bo_defaults():
    c = AdsorptionConfig()
    assert c.num_placements is None
    assert c.bo.initial_random is None
    assert c.bo.initial_sampling == "spread_xyz"
    assert c.bo.batch_size is None
    assert c.bo.total_batches == 18
    assert c.bo.ucb_kappa == 1.96
    assert c.bo.acquisition == "ei"
    assert c.bo.acquisition_xi == 0.01
    assert c.bo.surrogate == "gradient_boost"
    assert c.bo.candidate_pool_size is None
    assert c.bo.include_failure_negatives is True
    assert c.bo.failure_penalty_default == 10.0
    assert c.bo.failure_penalty_overrides["generation"] > 0.0
    assert c.bo.transfer.enabled is True
    assert c.bo.transfer.mode == "weighted"
    assert c.bo.transfer.min_step_observations == 5
    assert c.bo.transfer.weight_cap == BOTransferConfig().weight_cap
    assert c.bo.transfer.similarity_lengthscale == 4.0
    assert c.bo.transfer.min_similarity == 0.05
    assert c.bo.transfer.trust_patience == 2
    assert c.bo.transfer.mae_tolerance == 0.05
    assert (
        c.bo.transfer.exploration_fraction
        == numeric_defaults.DEFAULT_TRANSFER_EXPLORATION_FRACTION
    )
    assert (
        c.bo.transfer.proximity_lengthscale == BOTransferConfig().proximity_lengthscale
    )
    assert c.bo.transfer.proximity_floor == 0.0
    assert c.bo.transfer.prior_step_window == 2
    assert c.bo.transfer.recency_lengthscale == 4.0


def test_resolved_bo_eval_budget():
    config = AdsorptionConfig(
        bo=BOConfig(initial_random=10, batch_size=5, total_batches=18),
    )
    assert resolved_bo_eval_budget(config) == 10 + 18 * 5


def test_bo_eval_schedule():
    config = AdsorptionConfig(
        bo=BOConfig(initial_random=10, batch_size=5, total_batches=18),
    )
    assert bo_eval_schedule(config) == [
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        50,
        55,
        60,
        65,
        70,
        75,
        80,
        85,
        90,
        95,
        100,
    ]


@pytest.mark.parametrize("fn", [resolved_bo_eval_budget, bo_eval_schedule])
def test_bo_eval_helpers_require_resolved_batch_fields(fn):
    config = AdsorptionConfig(bo=BOConfig())
    with pytest.raises(
        ValueError, match="requires bo.initial_random and bo.batch_size"
    ):
        fn(config)


@pytest.mark.parametrize(
    ("factory", "error_match"),
    [
        (
            lambda: BOConfig(initial_sampling=cast(Any, "latin_hypercube")),
            "bo.initial_sampling",
        ),
        (lambda: BOConfig(ucb_kappa=-1.0), "bo.ucb_kappa"),
        (lambda: BOConfig(acquisition_xi=-0.1), "bo.acquisition_xi"),
        (lambda: BOConfig(acquisition=cast(Any, "invalid")), "bo.acquisition"),
        (lambda: BOConfig(surrogate=cast(Any, "invalid")), "bo.surrogate"),
        (lambda: BOConfig(candidate_pool_size=0), "bo.candidate_pool_size"),
        (lambda: BOConfig(failure_penalty_default=-1.0), "bo.failure_penalty_default"),
        (lambda: BOConfig(initial_random=-1), "bo.initial_random"),
        (lambda: BOConfig(batch_size=0), "bo.batch_size.*positive"),
        (lambda: BOConfig(total_batches=0), "bo.total_batches.*positive"),
        (
            lambda: BOConfig(failure_penalty_overrides=cast(Any, "notadict")),
            "bo.failure_penalty_overrides.*dict",
        ),
        (
            lambda: BOConfig(failure_penalty_overrides=cast(Any, {1: 0.1})),
            "bo.failure_penalty_overrides",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(mode=cast(Any, "invalid"))),
            "bo.transfer.mode",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(min_step_observations=0)),
            "bo.transfer.min_step_observations",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(trust_patience=0)),
            "bo.transfer.trust_patience",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(prior_step_window=0)),
            "bo.transfer.prior_step_window",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(recency_lengthscale=-1.0)),
            "bo.transfer.recency_lengthscale",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(min_similarity=-0.1)),
            "bo.transfer.min_similarity",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(mae_tolerance=-1.0)),
            "bo.transfer.mae_tolerance",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(exploration_fraction=1.5)),
            "bo.transfer.exploration_fraction",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(weight_cap=1.0)),
            "bo.transfer.weight_cap",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(proximity_lengthscale=0.0)),
            "bo.transfer.proximity_lengthscale",
        ),
        (
            lambda: BOConfig(transfer=BOTransferConfig(proximity_floor=1.5)),
            "bo.transfer.proximity_floor",
        ),
    ],
)
def test_bo_invalid_config_rejected(factory, error_match):
    with pytest.raises(ValueError, match=error_match):
        AdsorptionConfig(bo=factory())


def test_bo_standalone_and_post_mutation_validation():
    """Standalone BOConfig/BOTransferConfig validate eagerly and AdsorptionConfig re-validates mutations."""
    with pytest.raises(ValueError, match="bo.transfer.weight_cap"):
        BOTransferConfig(weight_cap=1.0)
    with pytest.raises(ValueError, match="bo.ucb_kappa"):
        BOConfig(ucb_kappa=-0.5)
    bo = BOConfig()
    bo.ucb_kappa = -1.0
    with pytest.raises(ValueError, match="bo.ucb_kappa"):
        AdsorptionConfig(bo=bo)


def test_numpy_real_float_sequences_and_parse_bool_strict():
    """_coerce_float_sequence accepts numpy reals (not bool_); parse_bool_strict handles numpy/float strings."""
    import numpy as np

    from metalsurfer._csv_coerce import parse_bool_strict

    cfg = AdsorptionConfig(
        saturation_activities=[np.float32(0.5), np.int64(2)],
        saturation_omega_shift=np.float32(-0.25),
    )
    assert cfg.saturation_activities == pytest.approx((0.5, 2.0))
    assert cfg.saturation_omega_shift == pytest.approx(-0.25)
    with pytest.raises(ValueError, match="saturation_omega_shift"):
        AdsorptionConfig(saturation_omega_shift=cast(Any, np.bool_(True)))
    with pytest.raises(ValueError, match="saturation_activities"):
        AdsorptionConfig(saturation_activities=cast(Any, [np.bool_(True)]))

    assert parse_bool_strict(np.bool_(True)) is True
    assert parse_bool_strict(np.bool_(False)) is False
    assert parse_bool_strict(np.int64(1)) is True
    assert parse_bool_strict(np.int64(0)) is False
    assert parse_bool_strict(np.float32(1.0)) is True
    assert parse_bool_strict(np.float64(0.0)) is False
    assert parse_bool_strict("1.0") is True
    assert parse_bool_strict("0.0") is False
    with pytest.raises(ValueError, match="unrecognised boolean"):
        parse_bool_strict(np.float64(float("inf")))
    with pytest.raises(ValueError, match="unrecognised boolean"):
        parse_bool_strict(np.int64(2))


def test_bo_candidate_pool_size_and_failure_penalty_accepted():
    c = AdsorptionConfig(
        bo=BOConfig(
            candidate_pool_size=500,
            failure_penalty_default=22.5,
            failure_penalty_overrides={"validation": 17.0},
        ),
    )
    assert c.bo.candidate_pool_size == 500
    assert c.bo.failure_penalty_default == 22.5
    assert c.bo.failure_penalty_overrides["validation"] == 17.0


def test_bo_unknown_key_rejected_with_close_match():
    payload: dict[str, Any] = {"bo": {"total_budget": 5}}
    with pytest.raises(ValueError, match=r"bo contains unknown keys: 'total_budget'"):
        fold_bo_config(payload)


def test_bo_transfer_config_validation():
    c = AdsorptionConfig(
        bo=BOConfig(
            transfer=BOTransferConfig(
                enabled=True,
                weight_cap=0.25,
                min_step_observations=3,
                similarity_lengthscale=0.5,
                min_similarity=0.1,
                trust_patience=3,
                mae_tolerance=0.02,
                exploration_fraction=0.15,
                proximity_lengthscale=0.5,
                proximity_floor=0.1,
            ),
        ),
    )
    assert c.bo.transfer.enabled is True
    assert c.bo.transfer.weight_cap == 0.25
    assert c.bo.transfer.proximity_lengthscale == 0.5
    assert c.bo.transfer.proximity_floor == 0.1


def test_bo_transfer_wrong_type_raises_value_error():
    """Malformed transfer must raise ValueError, not AttributeError on .enabled."""
    with pytest.raises(ValueError, match="bo.transfer must be a BOTransferConfig"):
        AdsorptionConfig(
            bo=BOConfig(transfer="not_a_config"),
        )


def test_bo_transfer_requires_weighted_surrogate():
    with pytest.raises(ValueError, match="bo.transfer.enabled requires"):
        AdsorptionConfig(
            bo=BOConfig(
                surrogate="gaussian_process", transfer=BOTransferConfig(enabled=True)
            ),
        )
    for sur in ("ridge", "gradient_boost", "random_forest", "extra_trees", "ensemble"):
        c = AdsorptionConfig(
            bo=BOConfig(surrogate=sur, transfer=BOTransferConfig(enabled=True)),
        )
        assert c.bo.surrogate == sur
    gp = AdsorptionConfig(
        bo=BOConfig(
            surrogate="gaussian_process",
            transfer=BOTransferConfig(enabled=False),
        ),
    )
    assert gp.bo.surrogate == "gaussian_process"


def test_saturation_max_steps_must_be_positive_when_set():
    with pytest.raises(ValueError, match="saturation_max_steps"):
        AdsorptionConfig(saturation_max_steps=0)
    c = AdsorptionConfig(saturation_max_steps=1)
    assert c.saturation_max_steps == 1


def test_flat_bo_constructor_kwargs_rejected():
    with pytest.raises(TypeError, match="bo_initial_random"):
        AdsorptionConfig(bo_initial_random=2)


def test_fold_bo_config_extracts_nested_bo():
    payload = {"num_conformers": 3, "bo": {"initial_random": 4, "batch_size": 2}}
    bo = fold_bo_config(payload)
    assert isinstance(bo, BOConfig)
    assert bo.initial_random == 4
    assert bo.batch_size == 2
    assert payload == {"num_conformers": 3}


def test_default_config_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        AdsorptionConfig()


def test_num_conformers_rejects_float():
    with pytest.raises(ValueError, match="positive integer"):
        AdsorptionConfig(num_conformers=2.5)


def test_negative_seed_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        AdsorptionConfig(seed=-5)


def test_bool_field_rejects_non_bool_string():
    with pytest.raises(ValueError, match="skip_topology_check must be a bool"):
        AdsorptionConfig(skip_topology_check="yes")


@pytest.mark.parametrize(
    "field",
    [
        "fmax",
        "min_initial_distance",
        "vdw_overlap_scale",
        "min_adsorbate_separation",
        "placement_retry_oversample_max",
        "vasp_ediffg",
    ],
)
def test_numeric_fields_reject_bool(field):
    with pytest.raises(ValueError, match=f"{field}.*must be a number"):
        AdsorptionConfig(**{field: True})
    with pytest.raises(ValueError, match=f"{field}.*must be a number"):
        AdsorptionConfig(**{field: False})


def test_site_void_min_clearance_and_overlap_scales_validated():
    with pytest.raises(ValueError, match="site_void_min_clearance.*positive"):
        AdsorptionConfig(site_void_min_clearance=-1.0)
    with pytest.raises(ValueError, match="site_void_min_clearance.*positive"):
        AdsorptionConfig(site_void_min_clearance=float("nan"))
    with pytest.raises(ValueError, match="vdw_overlap_scale.*positive"):
        AdsorptionConfig(vdw_overlap_scale=0.0)
    with pytest.raises(ValueError, match="min_adsorbate_separation.*positive"):
        AdsorptionConfig(min_adsorbate_separation=-0.5)


def test_placement_filter_kpoints_device_and_bo_typo_hints():
    with pytest.raises(ValueError, match="placement_filter must be callable"):
        AdsorptionConfig(placement_filter="not_callable")
    cfg = AdsorptionConfig(vasp_kpoints=[2, 3, 1], placement_x_range=[-1.5, 1.5])
    assert cfg.vasp_kpoints == (2, 3, 1)
    assert cfg.placement_x_range == (-1.5, 1.5)
    with pytest.raises(ValueError, match="vasp_kpoints"):
        AdsorptionConfig(vasp_kpoints=[2, True, 1])
    with pytest.raises(ValueError, match="device"):
        AdsorptionConfig(device="cuda:\u0661")
    with pytest.raises(ValueError, match="did you mean 'ucb_kappa'"):
        fold_bo_config({"bo": {"ucb_kapa": 2.0}})
    with pytest.raises(ValueError, match="bo must be a mapping"):
        fold_bo_config({"bo": 123})


def test_bo_failure_penalty_overrides_rejects_unknown_stage_and_strips_model_task():
    with pytest.raises(ValueError, match="bo.failure_penalty_overrides"):
        AdsorptionConfig(bo=BOConfig(failure_penalty_overrides={"optimisation": 99.0}))
    cfg = AdsorptionConfig(model_name=" uma-s-1p2 ", task_name=" omat ")
    assert cfg.model_name == "uma-s-1p2"
    assert cfg.task_name == "omat"
