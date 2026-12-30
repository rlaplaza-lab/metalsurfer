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


def test_default_config():
    c = AdsorptionConfig()
    expected = {
        "model_name": "uma-s-1p2",
        "task_name": "oc25",
        "dispersion": "none",
        "num_conformers": 10,
        "num_placements": None,
        "fmax": 0.05,
        "write_vasp_inputs": False,
        "adaptive_parallel_fraction": True,
        "placement_distance_recovery": True,
        "placement_clash_descent": True,
        "occupancy_use_footprint": True,
        "occupancy_footprint_scale": 0.85,
        "site_probe_radius": numeric_defaults.DEFAULT_SITE_PROBE_RADIUS,
        "site_contact_tolerance": numeric_defaults.DEFAULT_SITE_CONTACT_TOLERANCE,
        "site_include_voids": True,
        "site_void_min_clearance": None,
        "placement_x_range": None,
        "placement_y_range": None,
        "flat_aromatic_parallel_fraction": None,
        "placement_retry_oversample_max": 2.0,
        "placement_retry_enabled": True,
        "placement_fill_clamp_to_capacity": True,
        "placement_materialize_workers": None,
        "n_jobs": -2,
        "min_initial_distance": numeric_defaults.MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
        "min_contact_ratio": numeric_defaults.MIN_CONTACT_RATIO_DEFAULT,
        "max_closest_approach": numeric_defaults.CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM,
        "contact_covalent_scale": numeric_defaults.CONTACT_COVALENT_SCALE_DEFAULT,
        "symmetry_tolerance": numeric_defaults.DEFAULT_SYMMETRY_TOLERANCE,
        "site_equivalence_tolerance": numeric_defaults.DEFAULT_SITE_EQUIVALENCE_TOLERANCE,
        "saturation_temperature": numeric_defaults.STANDARD_TEMPERATURE_K,
        "saturation_pressure": numeric_defaults.STANDARD_PRESSURE_BAR,
        "saturation_activities": None,
        "saturation_omega_shift": None,
        "ts_optimizer": "fire",
        "steps_between_swaps": 5,
        "slab_relaxation_mode": "ionic_only",
        "slab_relaxation_optimizer": "lbfgs",
        "slab_relaxation_fmax": None,
        "slab_relaxation_steps": 200,
        "autobatcher_max_memory_padding": 0.5,
        "autobatcher_max_memory_scaler": None,
        "autobatcher_max_atoms_to_try": None,
        "vasp_ediff": 1e-6,
        "vasp_ediffg": -0.02,
        "conformer_weighting": "boltzmann",
    }
    for attr, val in expected.items():
        assert getattr(c, attr) == val, attr
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        AdsorptionConfig()
        AdsorptionConfig(conformer_weighting="boltzmann", boltzmann_temperature=500.0)


@pytest.mark.parametrize(
    ("kwargs", "error_match"),
    [
        ({"device": "gpu"}, "device"),
        ({"device": ""}, "device"),
        ({"device": "CUDA"}, "device"),
        ({"device": "cuda:abc"}, "device"),
        ({"device": "cuda:-1"}, "device"),
        ({"num_conformers": True}, "positive integer"),
        (
            {"min_initial_distance": 5.0, "max_initial_distance": 2.0},
            "min_initial_distance must be <=",
        ),
        (
            {
                "strict_initial_placement": True,
                "min_initial_distance": 2.0,
                "max_closest_approach": 1.0,
            },
            "empty admissible contact window",
        ),
        (
            {
                "require_multiple_contact": True,
                "min_initial_distance": 3.0,
                "max_closest_approach": 1.0,
            },
            "empty admissible contact window",
        ),
        ({"site_contact_tolerance": -0.1}, "site_contact_tolerance.*non-negative"),
        ({"occupancy_footprint_scale": 0.0}, "occupancy_footprint_scale"),
        ({"occupancy_footprint_scale": -0.1}, "occupancy_footprint_scale"),
        ({"occupancy_footprint_scale": 2.1}, "occupancy_footprint_scale"),
        ({"occupancy_footprint_scale": True}, "occupancy_footprint_scale"),
        ({"connectivity_multiplier": -0.5}, "connectivity_multiplier.*positive"),
        ({"connectivity_multiplier": 0.0}, "connectivity_multiplier.*positive"),
        (
            {"connectivity_multiplier": None},
            "connectivity_multiplier.*must be a number",
        ),
        (
            {"connectivity_multiplier": [1.3]},
            "connectivity_multiplier.*must be a number",
        ),
        (
            {"connectivity_multiplier": True},
            "connectivity_multiplier.*must be a number",
        ),
        ({"vasp_ediff": 0.0}, "vasp_ediff.*positive"),
        ({"vasp_ediff": -1e-6}, "vasp_ediff.*positive"),
        ({"vasp_ediff": float("nan")}, "vasp_ediff.*positive"),
        ({"vasp_ediff": float("inf")}, "vasp_ediff.*positive"),
        ({"vasp_ediffg": 0.0}, "vasp_ediffg.*finite and nonzero"),
        ({"vasp_ediffg": float("nan")}, "vasp_ediffg.*finite and nonzero"),
        ({"vasp_ediffg": float("inf")}, "vasp_ediffg.*finite and nonzero"),
        ({"vasp_ediffg": float("-inf")}, "vasp_ediffg.*finite and nonzero"),
        ({"vasp_kpoints": (4, 0, 1)}, "vasp_kpoints.*positive integer"),
        ({"vasp_kpoints": (0, 4, 1)}, "vasp_kpoints.*positive integer"),
        ({"vasp_kpoints": (4, 4, 0)}, "vasp_kpoints.*positive integer"),
        ({"saturation_max_steps": 0}, "saturation_max_steps"),
        ({"placement_retry_oversample_max": 0.5}, "placement_retry_oversample_max"),
        ({"placement_materialize_workers": 0}, "placement_materialize_workers"),
        ({"placement_materialize_workers": -2.0}, "placement_materialize_workers"),
        ({"placement_materialize_workers": True}, "placement_materialize_workers"),
        ({"n_jobs": 0}, r"\bn_jobs\b"),
        ({"n_jobs": None}, r"\bn_jobs\b"),
        ({"n_jobs": -1.5}, r"\bn_jobs\b"),
        ({"n_jobs": True}, r"\bn_jobs\b"),
        ({"n_jobs": 4.0}, r"\bn_jobs\b"),
        ({"seed": 42.0}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": "42"}, "seed"),
        ({"saturation_temperature": True}, "saturation_temperature"),
        ({"saturation_pressure": True}, "saturation_pressure"),
        ({"energy_dedup_threshold": -0.01}, "energy_dedup_threshold.*non-negative"),
        ({"vasp_kpoints": (4, 4)}, "vasp_kpoints.*3-tuple"),
        ({"model_name": ""}, "model_name.*non-empty"),
        ({"task_name": ""}, "task_name.*non-empty"),
        ({"task_name": None}, "task_name.*non-empty"),
        ({"dispersion": "d4"}, "dispersion"),
        ({"conformer_weighting": "invalid"}, "conformer_weighting"),
        ({"num_conformers": 2.5}, "positive integer"),
        ({"seed": -5}, "non-negative"),
        ({"skip_topology_check": "yes"}, "skip_topology_check must be a bool"),
        (
            {"autobatcher_max_memory_padding": 0.05},
            "autobatcher_max_memory_padding.*0.1",
        ),
        ({"autobatcher_max_memory_padding": 1.5}, "autobatcher_max_memory_padding"),
        ({"autobatcher_max_memory_scaler": -1.0}, "autobatcher_max_memory_scaler"),
        ({"autobatcher_max_atoms_to_try": 0}, "autobatcher_max_atoms_to_try.*positive"),
        ({"ts_optimizer": "adam"}, "ts_optimizer"),
        ({"steps_between_swaps": -1}, "steps_between_swaps"),
        ({"slab_relaxation_mode": "invalid"}, "slab_relaxation_mode"),
        ({"slab_relaxation_optimizer": "invalid"}, "slab_relaxation_optimizer"),
        ({"slab_relaxation_fmax": 0.0}, "slab_relaxation_fmax"),
        ({"slab_relaxation_steps": 0}, "slab_relaxation_steps"),
        ({"placement_x_range": (1.0,)}, "placement_x_range.*2-tuple.*length"),
        ({"placement_x_range": (1.0, 2.0, 3.0)}, "placement_x_range.*2-tuple.*length"),
        ({"placement_x_range": (4.0, -4.0)}, "placement_x_range.*lower bound"),
        ({"placement_y_range": (1.0, -1.0)}, "placement_y_range.*lower bound"),
        ({"placement_y_range": (1.0,)}, "placement_y_range.*2-tuple.*length"),
        ({"flat_aromatic_parallel_fraction": -0.1}, "flat_aromatic_parallel_fraction"),
        ({"flat_aromatic_parallel_fraction": 1.5}, "flat_aromatic_parallel_fraction"),
        ({"site_include_voids": "yes"}, "site_include_voids"),
        ({"min_contact_ratio": 0.3}, "min_contact_ratio"),
        ({"min_contact_ratio": 0.49}, "min_contact_ratio"),
        ({"min_contact_ratio": 1.21}, "min_contact_ratio"),
        ({"min_contact_ratio": 1.5}, "min_contact_ratio"),
        ({"contact_covalent_scale": 0.49}, "contact_covalent_scale"),
        ({"contact_covalent_scale": 2.01}, "contact_covalent_scale"),
        ({"max_initial_distance": 0.0}, "max_initial_distance"),
    ],
)
def test_single_field_invalid_values_rejected(kwargs, error_match):
    with pytest.raises(ValueError, match=error_match):
        AdsorptionConfig(**kwargs)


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
    custom_kwargs = {
        "num_conformers": 5,
        "num_placements": 50,
        "fmax": 0.01,
        "relaxation_steps": 250,
        "ts_optimizer": "lbfgs",
        "steps_between_swaps": 10,
        "slab_relaxation_mode": "full",
        "slab_relaxation_optimizer": "bfgs",
        "slab_relaxation_fmax": 0.02,
        "slab_relaxation_steps": 123,
        "autobatcher_max_memory_padding": 0.7,
        "autobatcher_max_memory_scaler": 500.0,
        "autobatcher_max_atoms_to_try": 50_000,
        "vasp_ediffg": 1e-3,
        "task_name": "oc20",
        "placement_x_range": (0.0, 0.0),
        "placement_y_range": (0.0, 0.0),
    }
    cfg = AdsorptionConfig(**custom_kwargs)
    for attr, val in custom_kwargs.items():
        assert getattr(cfg, attr) == val, attr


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


def test_adsorption_config_rejects_material_type_kwarg():
    with pytest.raises(TypeError, match="material_type"):
        AdsorptionConfig(material_type="slab")


def test_substrate_material_type_required():
    with pytest.raises(TypeError, match="material_type"):
        Substrate(make_slab())


def test_validate_site_generator_for_material_rejects_unknown():

    with pytest.raises(ValueError, match="site_generator"):
        validate_site_generator_for_material("bogus_plugin", "slab")


@pytest.mark.parametrize("material_type", ["invalid", "bulk", "molecule"])
def test_substrate_material_type_invalid_rejected(material_type):
    with pytest.raises(ValueError, match="material_type"):
        Substrate(make_slab(), material_type=material_type)


def test_finalize_substrate_default_freezes_entire_substrate():
    from metalsurfer.surface_prep import finalize_substrate

    slab = make_slab(nx=2, ny=2, n_layers=2)
    config = AdsorptionConfig()
    constrained = finalize_substrate(slab, config, align=False, material_type="slab")
    assert len(constrained.atoms.constraints) == 1
    frozen = constrained.atoms.constraints[0].get_indices()
    assert len(frozen) == len(slab)


# ---------------------------------------------------------------------------
# positive integer checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [0, -1])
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
def test_nonpositive_int_rejected(field, bad_val):
    with pytest.raises(ValueError, match=f"{field}.*positive integer"):
        AdsorptionConfig(**{field: bad_val})


# ---------------------------------------------------------------------------
# positive float checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [0.0, -0.1])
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
        "vdw_overlap_scale",
        "min_adsorbate_separation",
        "min_pbc_image_separation",
    ],
)
def test_nonpositive_float_rejected(field, bad_val):
    with pytest.raises(ValueError, match=f"{field}.*positive"):
        AdsorptionConfig(**{field: bad_val})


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


# ---------------------------------------------------------------------------
# non-negative float checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["energy_dedup_threshold", "rmsd_dedup_threshold"])
def test_dedup_threshold_non_negative(field):
    assert getattr(AdsorptionConfig(**{field: 0.0}), field) == 0.0
    for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match=f"{field}.*non-negative"):
            AdsorptionConfig(**{field: bad})


@pytest.mark.parametrize(
    "field",
    [
        "fmax",
        "min_initial_distance",
        "vacuum_box_size",
        "connectivity_multiplier",
        "site_void_min_clearance",
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_positive_float_rejected(field, bad):
    with pytest.raises(ValueError, match=f"{field}.*positive"):
        AdsorptionConfig(**{field: bad})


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


@pytest.mark.parametrize(
    ("kwargs", "expected_attr", "expected_val"),
    [
        ({"device": "cuda"}, "device", "cuda"),
        ({"device": "cpu"}, "device", "cpu"),
        ({"device": "cuda:0"}, "device", "cuda:0"),
        ({"device": "cuda:3"}, "device", "cuda:3"),
        ({"slab_relaxation_mode": "none"}, "slab_relaxation_mode", "none"),
        ({"slab_relaxation_mode": "ionic_only"}, "slab_relaxation_mode", "ionic_only"),
        ({"slab_relaxation_mode": "cell_only"}, "slab_relaxation_mode", "cell_only"),
        ({"slab_relaxation_mode": "full"}, "slab_relaxation_mode", "full"),
        (
            {"autobatcher_max_memory_padding": 0.1},
            "autobatcher_max_memory_padding",
            0.1,
        ),
        (
            {"autobatcher_max_memory_padding": 1.0},
            "autobatcher_max_memory_padding",
            1.0,
        ),
        ({"conformer_weighting": "uniform"}, "conformer_weighting", "uniform"),
        ({"conformer_weighting": "boltzmann"}, "conformer_weighting", "boltzmann"),
        ({"site_contact_tolerance": 0.0}, "site_contact_tolerance", 0.0),
        ({"occupancy_footprint_scale": 0.01}, "occupancy_footprint_scale", 0.01),
        ({"occupancy_footprint_scale": 2.0}, "occupancy_footprint_scale", 2.0),
        ({"saturation_max_steps": 1}, "saturation_max_steps", 1),
        (
            {"flat_aromatic_parallel_fraction": 0.0},
            "flat_aromatic_parallel_fraction",
            0.0,
        ),
        (
            {"flat_aromatic_parallel_fraction": 0.5},
            "flat_aromatic_parallel_fraction",
            0.5,
        ),
        (
            {"flat_aromatic_parallel_fraction": 1.0},
            "flat_aromatic_parallel_fraction",
            1.0,
        ),
        ({"min_contact_ratio": 0.5}, "min_contact_ratio", 0.5),
        ({"min_contact_ratio": 0.9}, "min_contact_ratio", 0.9),
        ({"min_contact_ratio": 1.2}, "min_contact_ratio", 1.2),
        ({"contact_covalent_scale": 0.5}, "contact_covalent_scale", 0.5),
        ({"contact_covalent_scale": 1.35}, "contact_covalent_scale", 1.35),
        ({"contact_covalent_scale": 2.0}, "contact_covalent_scale", 2.0),
        ({}, "max_initial_distance", None),
        ({"max_initial_distance": 3.5}, "max_initial_distance", 3.5),
        ({}, "min_pbc_image_separation", 8.0),
    ],
)
def test_placement_and_pbc_bounds_valid(kwargs, expected_attr, expected_val):
    assert getattr(AdsorptionConfig(**kwargs), expected_attr) == expected_val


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


def test_bo_defaults_and_eval_helpers():
    bo = AdsorptionConfig().bo
    for attr, val in {
        "initial_random": None,
        "initial_sampling": "spread_xyz",
        "batch_size": None,
        "total_batches": 18,
        "ucb_kappa": 1.96,
        "acquisition": "ei",
        "acquisition_xi": 0.01,
        "surrogate": "gradient_boost",
        "candidate_pool_size": None,
        "include_failure_negatives": True,
        "failure_penalty_default": 10.0,
    }.items():
        assert getattr(bo, attr) == val, attr
    assert bo.failure_penalty_overrides["generation"] > 0.0
    for attr, val in {
        "enabled": True,
        "mode": "weighted",
        "min_step_observations": 5,
        "weight_cap": numeric_defaults.BO_TRANSFER_WEIGHT_CAP_DEFAULT,
        "similarity_lengthscale": 4.0,
        "min_similarity": 0.05,
        "trust_patience": 2,
        "mae_tolerance": 0.05,
        "exploration_fraction": numeric_defaults.DEFAULT_TRANSFER_EXPLORATION_FRACTION,
        "proximity_lengthscale": 1.0,
        "proximity_floor": 0.0,
        "prior_step_window": 2,
        "recency_lengthscale": 4.0,
    }.items():
        assert getattr(bo.transfer, attr) == val, attr

    scheduled = AdsorptionConfig(
        bo=BOConfig(initial_random=10, batch_size=5, total_batches=18)
    )
    assert resolved_bo_eval_budget(scheduled) == 100
    assert bo_eval_schedule(scheduled) == list(range(10, 105, 5))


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


def test_bo_custom_config_and_transfer_validation():
    c = AdsorptionConfig(
        bo=BOConfig(
            candidate_pool_size=500,
            failure_penalty_default=22.5,
            failure_penalty_overrides={"validation": 17.0},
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
    assert c.bo.candidate_pool_size == 500
    assert c.bo.failure_penalty_default == 22.5
    assert c.bo.failure_penalty_overrides["validation"] == 17.0
    assert c.bo.transfer.enabled is True
    assert c.bo.transfer.weight_cap == 0.25
    assert c.bo.transfer.proximity_lengthscale == 0.5
    assert c.bo.transfer.proximity_floor == 0.1

    with pytest.raises(ValueError, match="bo.transfer must be a BOTransferConfig"):
        BOConfig(transfer="not_a_config")
    with pytest.raises(TypeError, match="bo_initial_random"):
        AdsorptionConfig(bo_initial_random=2)
    payload: dict[str, Any] = {
        "num_conformers": 3,
        "bo": {"initial_random": 4, "batch_size": 2},
    }
    cfg_from_dict = AdsorptionConfig.from_dict(payload)
    assert isinstance(cfg_from_dict.bo, BOConfig)
    assert cfg_from_dict.num_conformers == 3
    assert cfg_from_dict.bo.initial_random == 4
    assert cfg_from_dict.bo.batch_size == 2
    assert "bo" in payload


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"bo": {"tranfer": {"enabled": False}}}, "did you mean 'transfer'"),
        ({"bo": {"total_budget": 5}}, r"bo contains unknown keys: 'total_budget'"),
        ({"bo": {"ucb_kapa": 2.0}}, "did you mean 'ucb_kappa'"),
        ({"bo": 123}, "bo must be a mapping"),
    ],
)
def test_from_dict_bo_config_errors(payload, match):
    with pytest.raises(ValueError, match=match):
        AdsorptionConfig.from_dict(payload)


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

    # Ergonomics: omitting transfer auto-disables transfer for gaussian_process.
    gp_auto = BOConfig(surrogate="gaussian_process")
    assert gp_auto.surrogate == "gaussian_process"
    assert gp_auto.transfer.enabled is False
    assert AdsorptionConfig(bo=gp_auto).bo.transfer.enabled is False

    # Same through AdsorptionConfig.from_dict and YAML campaign parsing.
    from_dict_gp = AdsorptionConfig.from_dict({"bo": {"surrogate": "gaussian_process"}})
    assert from_dict_gp.bo.surrogate == "gaussian_process"
    assert from_dict_gp.bo.transfer.enabled is False

    from metalsurfer.campaign_schema import parse_campaign_dict

    doc = parse_campaign_dict(
        {
            "campaign": "adsorption_bo",
            "surface_type": "gp_yaml",
            "substrate": {"slab": make_slab(), "material_type": "slab"},
            "molecules": [{"smiles": "O", "name": "water"}],
            "config": {"bo": {"surrogate": "gaussian_process"}},
        }
    )
    assert doc.config.bo.surrogate == "gaussian_process"
    assert doc.config.bo.transfer.enabled is False

    # Explicit transfer enabled in YAML still fails loud.
    with pytest.raises(ValueError, match="bo.transfer.enabled requires"):
        parse_campaign_dict(
            {
                "campaign": "adsorption_bo",
                "surface_type": "gp_yaml_bad",
                "substrate": {"slab": make_slab(), "material_type": "slab"},
                "molecules": [{"smiles": "O", "name": "water"}],
                "config": {
                    "bo": {
                        "surrogate": "gaussian_process",
                        "transfer": {"enabled": True},
                    }
                },
            }
        )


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


def test_placement_filter_kpoints_device_and_failure_penalty_overrides():
    with pytest.raises(ValueError, match="placement_filter must be callable"):
        AdsorptionConfig(placement_filter="not_callable")
    cfg = AdsorptionConfig(
        vasp_kpoints=[2, 3, 1],
        placement_x_range=[-1.5, 1.5],
        model_name=" uma-s-1p2 ",
        task_name=" omat ",
    )
    assert cfg.vasp_kpoints == (2, 3, 1)
    assert cfg.placement_x_range == (-1.5, 1.5)
    assert cfg.model_name == "uma-s-1p2" and cfg.task_name == "omat"
    with pytest.raises(ValueError, match="vasp_kpoints"):
        AdsorptionConfig(vasp_kpoints=[2, True, 1])
    with pytest.raises(ValueError, match="device"):
        AdsorptionConfig(device="cuda:\u0661")
    with pytest.raises(ValueError, match="bo.failure_penalty_overrides"):
        AdsorptionConfig(bo=BOConfig(failure_penalty_overrides={"optimisation": 99.0}))


def test_numpy_scalars_accepted_and_yaml_nanoparticle_full_relax_rejected():
    """AdsorptionConfig accepts numpy int/bool scalars; nanoparticle rejects full cell relax."""
    import numpy as np

    from metalsurfer.campaign_schema import parse_campaign_dict

    cfg = AdsorptionConfig(
        num_conformers=np.int64(20),
        skip_topology_check=np.bool_(True),
    )
    assert cfg.num_conformers == 20
    assert bool(cfg.skip_topology_check) is True

    with pytest.raises(ValueError, match="not supported on non-periodic"):
        parse_campaign_dict(
            {
                "campaign": "adsorption",
                "surface_type": "np_bad",
                "substrate": {
                    "slab": make_slab(),
                    "material_type": "nanoparticle",
                    "slab_relaxation_mode": "full",
                },
                "molecules": [{"smiles": "O", "name": "water"}],
            }
        )


def test_bo_penalty_reason_tokens_default_transfer_and_unhashable_campaign_doc():
    from collections.abc import Hashable

    from metalsurfer.campaign_schema import parse_campaign_dict

    # Documented reason tokens are accepted while typos remain rejected.
    cfg = AdsorptionConfig(
        bo=BOConfig(
            failure_penalty_overrides={
                "too_close": 19.0,
                "vdw_overlap": 17.0,
                "empty_adsorbate": 16.0,
                "empty_geometry": 15.5,
                "insufficient_contact_atoms": 15.0,
                "contact_distance_variance_too_high": 15.0,
            }
        )
    )
    assert cfg.bo.failure_penalty_overrides["too_close"] == 19.0
    assert cfg.bo.failure_penalty_overrides["empty_adsorbate"] == 16.0
    assert cfg.bo.failure_penalty_overrides["insufficient_contact_atoms"] == 15.0
    from metalsurfer.reporting import BO_FAILURE_PENALTY_REASONS

    assert "distance_check_failed" not in BO_FAILURE_PENALTY_REASONS
    for expected_reason in (
        "empty_adsorbate",
        "empty_geometry",
        "insufficient_contact_atoms",
        "contact_distance_variance_too_high",
        "too_close",
        "too_far",
        "vdw_overlap",
    ):
        assert expected_reason in BO_FAILURE_PENALTY_REASONS

    # Explicit default BOTransferConfig() and transfer=None work on gaussian_process
    # (and reusing one default instance does not mutate it).
    import inspect

    assert "enabled" in inspect.signature(BOTransferConfig).parameters
    shared_default = BOTransferConfig()
    assert BOConfig(
        surrogate="gradient_boost", transfer=shared_default
    ).transfer.enabled
    gp_default = BOConfig(surrogate="gaussian_process", transfer=shared_default)
    assert gp_default.transfer.enabled is False
    gp_none = BOConfig(surrogate="gaussian_process", transfer=cast(Any, None))
    assert gp_none.transfer.enabled is False
    gb_none = BOConfig(surrogate="gradient_boost", transfer=cast(Any, None))
    assert gb_none.transfer.enabled is True

    # CampaignDocument is unhashable rather than exposing a broken frozen __hash__.
    doc = parse_campaign_dict(
        {
            "campaign": "adsorption",
            "surface_type": "hash_check",
            "substrate": {"slab": make_slab(), "material_type": "slab"},
            "molecules": [{"smiles": "O", "name": "water"}],
        }
    )
    assert not isinstance(doc, Hashable)
    with pytest.raises(TypeError, match="unhashable"):
        hash(doc)


def test_fmax_must_not_exceed_max_force_convergence():
    """AdsorptionConfig rejects fmax > max_force_convergence."""
    with pytest.raises(ValueError, match="fmax must be <= max_force_convergence"):
        AdsorptionConfig(fmax=0.1)
    cfg = AdsorptionConfig(fmax=0.1, max_force_convergence=0.1)
    assert cfg.fmax == pytest.approx(0.1)
    assert cfg.max_force_convergence == pytest.approx(0.1)


def test_from_dict_rejects_non_string_unknown_keys_cleanly():
    """Non-string unknown keys raise ValueError instead of TypeError."""
    with pytest.raises(ValueError, match="unknown keys"):
        AdsorptionConfig.from_dict(cast(Any, {1: "bad", "z_unknown": 2}))


@pytest.mark.parametrize("bad_device", ["cuda:00", "cuda:007", "cuda:01"])
def test_cuda_device_rejects_leading_zeros(bad_device: str):
    """Non-canonical leading-zero CUDA device indices are rejected."""
    with pytest.raises(ValueError, match="device must be"):
        AdsorptionConfig(device=bad_device)
