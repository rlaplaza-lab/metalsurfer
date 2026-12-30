"""Internal shared numeric defaults for AdsorptionConfig, placement, and BO.

Private module (leading underscore): prefer ``AdsorptionConfig`` fields as the
user-facing API. Kept outside ``placement`` so ``config`` can import without
loading ``placement.generators`` (circular import).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

DEFAULT_SYMMETRY_TOLERANCE: float = 0.1
DEFAULT_SITE_EQUIVALENCE_TOLERANCE: float = 0.05
DEFAULT_SITE_PROBE_RADIUS: float = 1.0
DEFAULT_SITE_CONTACT_TOLERANCE: float = 0.12
DEFAULT_SITE_VOID_MIN_CLEARANCE: float = 1.5
DEFAULT_TOP_LAYER_TOLERANCE: float = 0.5
DEFAULT_SEED: int = 42
DEFAULT_FMAX: float = 0.05
DEFAULT_MODEL_NAME: str = "uma-s-1p2"
DEFAULT_TASK_NAME: str = "oc25"
DEFAULT_DISPERSION: Literal["none", "d3"] = "none"
DEFAULT_DEVICE: str = "cuda"
DEFAULT_NUM_CONFORMERS: int = 10
DEFAULT_RELAXATION_STEPS: int = 200
DEFAULT_REFERENCE_OPTIMIZATION_STEPS: int = 100
DEFAULT_SLAB_RELAXATION_STEPS: int = 200
DEFAULT_STEPS_BETWEEN_SWAPS: int = 5
DEFAULT_PLACEMENT_XY_RANGE: tuple[float, float] = (-0.5, 0.5)
DEFAULT_FLAT_AROMATIC_PARALLEL_FRACTION: float = 0.5
DEFAULT_VDW_OVERLAP_SCALE: float = 1.0
DEFAULT_MIN_INTERATOMIC_DISTANCE_ANG: float = 0.5
DEFAULT_MAX_ADSORPTION_ENERGY_EV: float = 5.0
DEFAULT_CONNECTIVITY_MULTIPLIER: float = 1.3
DEFAULT_VACUUM_BOX_SIZE_ANG: float = 20.0
DEFAULT_VASP_ENCUT: int = 400
DEFAULT_VASP_EDIFF: float = 1e-6
DEFAULT_VASP_EDIFFG: float = -0.02
DEFAULT_VASP_NSW: int = 100
DEFAULT_VASP_KPOINTS: tuple[int, int, int] = (4, 4, 1)
DEFAULT_PLACEMENT_RETRY_OVERSAMPLE_MAX: float = 2.0
# Bottom anchor (Å): skip a no-op translate, then reject a slab still off zero.
DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS: float = 1e-6
DEFAULT_BOTTOM_ANCHOR_MAX_OFFSET_ANG: float = 0.05
DEFAULT_FROZEN_SUBSTRATE_DISPLACEMENT_TOL_ANG: float = 0.01
# Joblib-style CPU workers: -2 = all but one CPU (shared by config, sites, BO).
DEFAULT_N_JOBS: int = -2

MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM: float = 1.5
MIN_ADSORBATE_SEPARATION_DEFAULT_ANGSTROM: float = 1.5
MIN_CONTACT_RATIO_DEFAULT: float = 0.8
# Scale on the incoming in-plane footprint radius used under coverage occupancy.
OCCUPANCY_FOOTPRINT_SCALE_DEFAULT: float = 0.85
# Closest adsorbate-substrate contact distance (Å) required when strict contact is on.
CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM: float = 3.0
# Scale on (r_i + r_j) for counting an adsorbate atom as in contact.
CONTACT_COVALENT_SCALE_DEFAULT: float = 1.35
MIN_CALCULATOR_CELL_C_ANG: float = 18.0
CELL_C_PERP_TOL_ANG: float = 1e-9
# Vacuum (Å) ensured above the top surface layer by ensure_slab_z_alignment.
DEFAULT_SLAB_TOP_VACUUM_ANG: float = 15.0
# Farther than this (Å) from the nearest substrate atom counts as desorption.
BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM: float = 4.0
# Default in-plane image separation (Å) enforced during substrate preparation.
MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM: float = 8.0
# BO transfer and surrogate defaults.
DEFAULT_BO_ACQUISITION: Literal["lcb", "ei", "pi"] = "ei"
DEFAULT_BO_TOTAL_BATCHES: int = 18
DEFAULT_BO_N_ESTIMATORS: int = 100
DEFAULT_BO_AUTO_POOL_CAP: int = 2_500
# Auto pool keeps at least this many candidates per BO evaluation.
DEFAULT_BO_POOL_EVAL_OVERSAMPLE: int = 4
DEFAULT_BO_MIN_STEP_OBSERVATIONS: int = 5
DEFAULT_BO_PROXIMITY_LENGTHSCALE: float = 1.0
BO_TRANSFER_MIN_SIMILARITY_DEFAULT: float = 0.05
BO_TRANSFER_WEIGHT_CAP_DEFAULT: float = 0.35
BO_TRANSFER_PROXIMITY_FLOOR_DEFAULT: float = 0.0
BO_TRANSFER_TRUST_PATIENCE_DEFAULT: int = 2
BO_TRANSFER_MAE_TOLERANCE_DEFAULT: float = 0.05
BO_TRANSFER_RECENCY_LENGTHSCALE_DEFAULT: float = 4.0
AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT: float = 0.5
# Gas-phase conformer and local-pose dedup: centred RMSD (Å) and energy diff (eV).
RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM: float = 0.35
ENERGY_DEDUP_THRESHOLD_DEFAULT_EV: float = 0.05
# Degeneracy guards and orthonormal basis reference-axis switch dot threshold.
# |det| at or below CELL_DET_EPS -> no usable 3D volume (MIC/PBC disabled).
CELL_DET_EPS: float = 1e-12
SURFACE_NORMAL_FALLBACK_NORM_EPS: float = 1e-8
SURFACE_CELL_GEOM_DET_EPS: float = 1e-8
AXIS_ALIGNMENT_SWITCH_DOT: float = 0.9
FRAME_REF_ALIGNMENT_DOT_THRESHOLD: float = 0.95
BOUNDING_BOX_CELL_PAD_ANGSTROM: float = 5.0
SITE_BASE_PREFIX_ATOL_ANG: float = 1e-4
MIN_VALIDATED_SLAB_VACUUM_FRACTION: float = 0.5
DEFAULT_SUBSTRATE_N_VARIANTS: int = 5
DEFAULT_ADATOM_ADSORPTION_HEIGHT_ANG: float = 1.8
XYZ_HASH_DECIMALS: int = 6
# Min vacuum gap (Å) by which -a×b must exceed +a×b to select the lower face.
SLAB_VACUUM_FACE_MARGIN_ANG: float = 1.0
ACQUISITION_XI_DEFAULT: float = 0.01
ACQUISITION_SIGMA_FLOOR: float = 1e-9
RESIDUAL_SIGMA_DISTANCE_TEMPER: float = 0.25
RESIDUAL_SIGMA_MAX_INFLATION: float = 2.0
RESIDUAL_OOF_MIN_SAMPLES: int = 4
RESIDUAL_OOF_MAX_FOLDS: int = 3
POSE_SCALER_STD_FLOOR: float = 1e-2
DEFAULT_BO_PRIOR_STEP_WINDOW: int = 2
DEFAULT_BO_FAILURE_PENALTY: float = 10.0
DEFAULT_BO_FAILURE_PENALTY_OVERRIDES: Mapping[str, float] = MappingProxyType(
    {
        "generation": 18.0,
        "optimization": 20.0,
        "validation": 14.0,
        "energy_cap": 12.0,
        "filter": 11.0,
    }
)
DEFAULT_BO_SURROGATE_WARMUP_TRIALS: int = 3
CONFIG_KEY_SUGGESTION_CUTOFF: float = 0.6
CONTACT_COVALENT_SCALE_BOUNDS: tuple[float, float] = (0.5, 2.0)
MIN_CONTACT_RATIO_BOUNDS: tuple[float, float] = (0.5, 1.2)
OCCUPANCY_FOOTPRINT_SCALE_MAX: float = 2.0
AUTOBATCHER_MEMORY_PADDING_BOUNDS: tuple[float, float] = (0.1, 1.0)
BO_TRANSFER_UNIT_INTERVAL_BOUNDS: tuple[float, float] = (0.0, 1.0)
GP_PHYSICAL_ALPHA: float = 1e-4
GP_PENALTY_ALPHA: float = 0.25
GP_CONSTANT_BOUNDS: tuple[float, float] = (1e-2, 1e2)
GP_LENGTH_SCALE_BOUNDS: tuple[float, float] = (1e-1, 1e2)
GP_MATERN_NU: float = 2.5
GP_N_RESTARTS_OPTIMIZER: int = 2
OOM_BACKOFF_FACTOR: float = 0.5
OOM_BACKOFF_STEPS: int = 2
FRAC_WRAP_EPS: float = 1e-12
DEFAULT_CAPACITY_PROBE_SPECS: int = 8
DEFAULT_ZERO_SLAB_ENERGY_EPS_EV: float = 1e-6
DEFAULT_TRANSFER_EXPLORATION_FRACTION: float = 0.2
DEFAULT_BO_SIMILARITY_LENGTHSCALE: float = 4.0
DEFAULT_UCB_KAPPA: float = 1.96  # two-sided 95% normal quantile
# CODATA 2018 exact Boltzmann constant (eV/K) and IUPAC SATP reservoir defaults.
K_B_EV_PER_K: float = 8.617333262e-5
STANDARD_TEMPERATURE_K: float = 298.15
STANDARD_PRESSURE_BAR: float = 1.0  # p° in Ω = E_ads − k_B T ln(a · p / p°)
# Conformer prior temperature (K). Distinct from STANDARD_TEMPERATURE_K (SATP).
DEFAULT_BOLTZMANN_TEMPERATURE_K: float = 300.0
DEFAULT_BULK_MILLER_INDICES: tuple[int, int, int] = (0, 0, 1)
DEFAULT_BULK_SUPERCELL: tuple[int, int, int] = (2, 2, 1)
INT32_SEED_MODULUS: int = 2**31
BO_RNG_SLAB_SEED_MIXER: int = 1_000_003
BO_RNG_MOL_SEED_MIXER: int = 7_385_609
# Periodic lattice-offset deduplication precision (shared by symmetry and site_coords).
PERIODIC_OFFSET_DEDUP_DECIMALS: int = 9
# BO surrogate hyperparameters and residual-sigma floors (shared by regression/surrogate).
DEFAULT_TREE_MIN_SAMPLES_LEAF: int = 2
DEFAULT_RIDGE_ALPHA: float = 1.0
DEFAULT_HGB_MAX_DEPTH: int = 4
DEFAULT_HGB_LEARNING_RATE: float = 0.1
DEFAULT_HGB_MIN_SAMPLES_LEAF: int = 5
SMALL_N_LEAF_DIVISOR: int = 3
RESIDUAL_STD_FLOOR: float = 1e-3
RESIDUAL_STD_RELATIVE_FLOOR: float = 0.05
RESIDUAL_ANCHOR_WEIGHT_FRACTION: float = 0.5
NN_LENGTHSCALE_FLOOR: float = 1e-3
