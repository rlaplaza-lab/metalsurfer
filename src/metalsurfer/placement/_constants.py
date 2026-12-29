"""Internal constants for placement numerics and physical heuristics."""

import math

from ase.data import atomic_numbers
from ase.data import covalent_radii as ase_covalent_radii

from .. import _numeric_defaults

# Re-export shared defaults under placement-private names (used by geometry/sites).
_CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM = (
    _numeric_defaults.CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM
)
_MIN_CONTACT_RATIO_DEFAULT = _numeric_defaults.MIN_CONTACT_RATIO_DEFAULT
_MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM = (
    _numeric_defaults.MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM
)
_SURFACE_NORMAL_FALLBACK_NORM_EPS = _numeric_defaults.SURFACE_NORMAL_FALLBACK_NORM_EPS

RECOVERABLE_DISTANCE_REASONS = frozenset(
    {
        "adsorbate_overlap",
        "too_close",
        "too_far",
        "vdw_overlap",
        "contact_distance_too_large",
        "insufficient_contact_atoms",
    }
)

# Skip Packmol clash when normal-direction penetration exceeds this multiple of
# the remaining height window (molecule clearly through the surface).
_RECOVERY_NORMAL_PENETRATION_WINDOW_FACTOR: float = 2.0

# Dot-product threshold: max pair penetration is "mostly in-plane" when the
# unit vector from mol to slab has |n · dir| below this (skip height nudge).
_RECOVERY_INPLANE_PENETRATION_DOT: float = 0.5


def _compute_mean_framework_covalent_radius() -> float:
    """Mean covalent radius of common framework (metal) elements."""
    elements = ("Cu", "Pt", "Pd", "Ag", "Au", "Ni", "Fe", "Al", "Co")
    radii = [float(ase_covalent_radii[atomic_numbers[el]]) for el in elements]
    return float(sum(radii) / len(radii))


# ---------------------------------------------------------------------------
# Site deduplication and surface geometry numerics
# ---------------------------------------------------------------------------

# Minimum separation (Å) used to deduplicate coincident candidate vertices.
_SITE_DEDUP_TOLERANCE_ANG: float = 0.1
# Periodic image-shell and KDTree accessibility-margin padding (Å).
_PERIODIC_IMAGE_MARGIN_PAD_ANG: float = 0.1
# Coincident sites whose normals differ by >= 45 deg stay distinct (e.g. tilted bridges).
_DISTINCT_NORMAL_DOT_MAX: float = math.cos(math.radians(45.0))
_DISTANCE_ZERO_EPS: float = 1e-12
_SURFACE_COVALENT_RADIUS_FALLBACK: float = _compute_mean_framework_covalent_radius()

# Include one terrace below the primary band only when this close to h_max.
_STEP_TERRACE_MAX_GAP_ANGSTROM: float = 1.0

# ---------------------------------------------------------------------------
# Dissociative placement (e.g. H₂ → 2 H on hollow sites)
# ---------------------------------------------------------------------------
# Adaptive min/max fragment separation from atomic radii and hollow NN geometry;
# see dissociative placement implementation for the constraint formulas.
_DISSOCIATIVE_MIN_FRAGMENT_SEP_RADIUS_SCALE: float = 0.7
_DISSOCIATIVE_MIN_FRAGMENT_SEP_NN_SCALE: float = 0.8
_DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM: float = 1.0
_DISSOCIATIVE_MAX_ADJACENT_SEP_NN_SCALE: float = 1.2
# Close-packed fcc(111)/hcp(0001) hollow honeycombs place same-sublattice NNs
# (fcc-fcc / hcp-hcp, sharing 1 atom) at sqrt(3) * mean_nn_sep (~1.732x).
_DISSOCIATIVE_SLAB_MAX_ADJACENT_SEP_NN_SCALE: float = 1.8
_DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM: float = 1.5
_DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM: float = 3.2
_DISSOCIATIVE_NP_MAX_ADJACENT_SEP_CAP_ANGSTROM: float = 5.0
_DISSOCIATIVE_PAIR_DIST_MIN_ANGSTROM: float = 1e-3
_DISSOCIATIVE_PAIR_DIST_TIE_TOL_ANGSTROM: float = 0.25
_DISSOCIATIVE_PAIR_WINDOW_SPAN_ANGSTROM: float = 1.25

# ---------------------------------------------------------------------------
# Nanoparticle / ligand topology helpers
# ---------------------------------------------------------------------------

# Ligand-substrate covalent bond range (scale on covalent-radius sum).
_NP_BOND_MIN_COVALENT_SCALE: float = 0.5
_NP_NN_BOND_MAX_SCALE: float = 1.2
# Atom counts as on the convex hull when max facet signed distance exceeds -eps.
_NP_HULL_SURFACE_EPS: float = 1e-6
# 4-fold hollows must be planar within this fraction of the metal-metal nn.
_NP_PLANAR_4RING_TOL_SCALE: float = 0.15

# ---------------------------------------------------------------------------
# Site clustering and symmetry
# ---------------------------------------------------------------------------
_BOUNDING_BOX_CELL_PAD_ANGSTROM: float = (
    _numeric_defaults.BOUNDING_BOX_CELL_PAD_ANGSTROM
)

# ---------------------------------------------------------------------------
# Geometry numerics and shape/orientation heuristics
# ---------------------------------------------------------------------------
_QUATERNION_NORM_EPS: float = 1e-12
_FRAME_PROJECTION_TIE_EPS: float = 1e-6
_VECTOR_NORM_EPS: float = 1e-12
_GEOM_TOL_FINE: float = 1e-6
_GEOM_TOL_TIGHT: float = 1e-8
_GEOM_TOL_TINY: float = 1e-9
_GEOM_TOL_H2: float = 1e-10
_NEWTON_GRAD_TOL: float = 1e-13
_NEWTON_DET_EPS: float = 1e-24
_NEWTON_ARMIJO_EPS: float = 1e-15
_BRIDGE_REPULSION_BALANCE_FRAC: float = 0.05
_LINEAR_SYMMETRY_TOL_ANGSTROM: float = 0.05
_SITE_COORD_SHELL_BASE_K: int = 12
_FRAME_REF_ALIGNMENT_DOT_THRESHOLD: float = (
    _numeric_defaults.FRAME_REF_ALIGNMENT_DOT_THRESHOLD
)
_ROTATION_ALIGN_DOT_PARALLEL: float = 1.0 - 1e-12
_ROTATION_ALIGN_DOT_ANTIPARALLEL: float = -(1.0 - 1e-12)
_ROTATION_ALIGN_AXIS_SWITCH_DOT: float = _numeric_defaults.AXIS_ALIGNMENT_SWITCH_DOT
_INERTIA_EPS: float = 1e-8
_LINEAR_SHAPE_RATIO_MAX: float = 0.02
_FLAT_PLANARITY_MAX_EXCESS: float = 0.08
_FLAT_SHAPE_I1_I3_MAX: float = 0.55
_FLAT_SHAPE_I2_I3_MIN: float = 0.45
_BINDER_VECTOR_MIN_NORM: float = 0.1
_PRINCIPAL_AXIS_ROTATION_STEPS: int = 36
_PRINCIPAL_AXIS_ROTATION_STEP_DEG: float = 360.0 / _PRINCIPAL_AXIS_ROTATION_STEPS
_PRINCIPAL_AXIS_SCORE_TIE_TOL: float = 1e-9

# Contact counting: d <= scale * (r_i + r_j).
_CONTACT_QUALITY_COVALENT_SUM_SCALE: float = (
    _numeric_defaults.CONTACT_COVALENT_SCALE_DEFAULT
)
# Max variance of contact distances when requiring multi-atom contact (Å²).
_CONTACT_ATOM_VARIANCE_MAX: float = 0.5

# ---------------------------------------------------------------------------
# Policy and generator grids
# ---------------------------------------------------------------------------
_PARALLEL_FRACTION_NO_BINDERS: float = 0.8
_PARALLEL_FRACTION_SINGLE_BINDER: float = 0.3
_PARALLEL_FRACTION_LOW_BINDER_RATIO: float = 0.8
_PARALLEL_FRACTION_NO_RING: float = 0.5
_PARALLEL_FRACTION_HIGH_BINDER_RATIO: float = 0.3
_PARALLEL_FRACTION_MEDIUM_BINDER_RATIO: float = 0.5
_PARALLEL_FRACTION_HIGH_RATIO_CUTOFF: float = 0.5
_PARALLEL_FRACTION_MEDIUM_RATIO_CUTOFF: float = 0.2
_PLACEMENT_GRID_COUNT_SEED: int = 0
# Second independent stream (en-down versus parallel, ligand versus substrate).
_POLICY_BRANCH_SEED_STEP: int = 1
# Distinct stream offset for workflow placement-fill diversity retry.
_PLACEMENT_RETRY_SEED_STEP: int = 10_007
# Grouping key for grid floats. 0.1 and 0.3 are not exact in binary.
_GRID_AXIS_KEY_DECIMALS: int = 5
# Same-type MIC distances inside this window are one neighbour shell.
# The window is max(abs, rel * shell length): 0.05 Å matches site identity,
# and 2% keeps a relaxed or noisy slab from splitting a symmetric shell.
_SITE_NEIGHBOR_REL_TOL: float = 0.02
_SITE_NEIGHBOR_ABS_TOL_ANGSTROM: float = 0.05
# Occupancy strata count occupied catalog sites out to this neighbor-graph
# distance on the same site type. 1 is the nearest shell; 2 is the next
# lattice shell of that binding mode.
_OCCUPANCY_NEIGHBOR_GRAPH_DISTANCE: int = 2
# Peak sigma scale and outer edge of the lateral contact shell
# (multiples of connectivity_multiplier).
_OCCUPANCY_SIGMA_SHELL_SCALE: float = 2.0
_GRID_BUILD_CAP: int = 10**9
# Hard upper bound on materialized Python PlacementSpec objects per policy draw.
_MAX_MATERIALIZED_SPECS_CAP: int = 250_000
# Working-set multiplier for early-cap policy paths (dissociative / heavy filters).
_EARLY_CAP_WORKING_SET_MULTIPLIER: int = 8
_TILT_FULL: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)
_TILT_PARALLEL: tuple[float, ...] = (0.0, 15.0, 30.0)
_AZIMUTH: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
_AZIMUTH_IN_PLANE: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
_Z_FRACTIONS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
# Wall and dissociative samples. 0.5 is covalent contact, 0.7 is halfway,
# 0.9 is the van der Waals standoff (see pose height interval).
_WALL_Z_FRACTIONS: tuple[float, ...] = (0.5, 0.7, 0.9)
_Z_FRACTION_NOMINAL: float = _WALL_Z_FRACTIONS[0]
# ``_com_height_from_z_fraction`` maps this fraction onto the vdW landing
# when the lower bound equals the contact: (0.9 - 0.5) / 0.5 = 0.8.
_WALL_VDW_Z_FRACTION: float = 0.9
# Keep the three wall samples from collapsing onto one height.
_WALL_SHELL_MIN_GAP_ANGSTROM: float = 0.8
# Buffer two wall-shell gaps when estimating 3D-PBC max wall travel.
_PBC3D_WALL_TRAVEL_GAP_FACTOR: float = 2.0
# Fallback clearance (Å) and cap on void height-window half-span when site.clearance is unset.
_VOID_DEFAULT_CLEARANCE_ANGSTROM: float = 2.0
# Porous/slab occupancy cloud depth, height, and physisorption contact windows (Å).
_BEHIND_SITE_DEPTH_ANGSTROM: float = 2.0
_FRONT_SITE_HEIGHT_ANGSTROM: float = 4.0
_OCCUPANCY_TAPER_SPAN_FRACTION: float = 0.5
_PHYSISORPTION_SURFACE_CUTOFF_ANGSTROM: float = 4.2
_PHYSISORPTION_H_SURFACE_CUTOFF_ANGSTROM: float = 3.6
_PHYSISORPTION_NEIGHBOR_COVALENT_SCALE: float = 1.9
# Wall-openness probe distances (Å) and lateral-contact motif novelty weight.
_WALL_OPENNESS_PROBE_OFFSETS_ANGSTROM: tuple[float, ...] = (1.5, 2.5)
_WALL_OPENNESS_TREE_MAX_DISTANCE_ANGSTROM: float = 6.0
_MOTIF_NOVELTY_WEIGHT: float = 0.5
# A lower atom is covered when a higher atom lies inside this fraction of the
# median nearest-neighbour distance (lateral). 0.75 hides an FCC subsurface
# hollow (~0.58 nn) and leaves a monatomic step edge (~1 nn).
_EXPOSED_SHADOW_NN_SCALE: float = 0.75

# Soft priors when stratifying the placement grid down to n_desired: prefer
# milder tilts and mid-window heights (still seeded / deterministic).
_POLICY_PRIOR_TILT_WEIGHT_PER_DEG: float = 0.02
_POLICY_PRIOR_Z_FRACTION_TARGET: float = 0.5
_POLICY_PRIOR_Z_FRACTION_WEIGHT: float = 2.0

# Working-set size for pore-only site lists before stratified sampling.
_PORE_SITE_CAP_NUM_PLACEMENTS_DEFAULT: int = 20
_PORE_SITE_CAP_MULTIPLIER: int = 20
_PORE_SITE_CAP_FLOOR: int = 80

# Discrete XY jitter attempts when clash descent is disabled.
_DISTANCE_RECOVERY_XY_ATTEMPTS: int = 4
# Deterministic mixers for XY recovery RNG (seed ^ placement ^ site).
_XY_RECOVERY_SEED_MIXER: int = 1_000_003
_XY_RECOVERY_PLACEMENT_MIXER: int = 97
_XY_RECOVERY_SITE_MIXER: int = 1_009

# Round Cartesian positions to this many decimals before hashing (Å).
# Matches the precision used for dissociative / occupancy position digests.
_XYZ_HASH_DECIMALS: int = _numeric_defaults.XYZ_HASH_DECIMALS

# Packmol-style rigid-body clash descent (recovery + n-tuplet).
_CLASH_DESCENT_MAXITER: int = 40
_CLASH_DESCENT_AZIMUTH_BOUND_DEG: float = 20.0
# Lateral salvage travel as a scale on the incoming in-plane footprint
# (or mean covalent radius for single atoms).
_CLASH_LATERAL_FOOTPRINT_SCALE: float = 1.0
_CLASH_LATERAL_MIN_HALF_ANGSTROM: float = abs(
    float(_numeric_defaults.DEFAULT_PLACEMENT_XY_RANGE[0])
)
_MERIT_CLEARANCE_PAD_ANGSTROM: float = 1e-4
# L-BFGS-B function-evaluation budget for rigid clash descent.
_CLASH_DESCENT_MAXFUN: int = 60
# Minimum azimuth lever arm (Å) so tiny adsorbates keep a usable rotation scale.
_CLASH_AZIMUTH_MIN_LEVER_ARM_ANGSTROM: float = 0.25
# Treat azimuth deltas smaller than this as zero when composing quaternions.
_CLASH_AZIMUTH_DELTA_EPS_DEG: float = 1e-8
# n-tuplet near-miss rescue skips when min distance is below this fraction of
# the smallest covalent-pair sum (stacked nuclei).
_TUPLET_CLASH_RESCUE_COVALENT_SCALE: float = 0.5

# Fingerprint distance quantization (Å) for shared site env fingerprints.
_SITE_ENV_FP_DIST_BIN: float = 0.25

# Clash tolerance on expanded-sphere rolling-probe contacts (Å).
_ROLLING_PROBE_CLASH_TOL: float = 1e-4
# Ray-exposure defaults shared by site_coords.ray_exposure_mask and rolling_probe.
_EXPOSURE_STEPS_OPEN: int = 4
_EXPOSURE_STEP_SKIN_FRACTION: float = 0.25

# Extra lateral margin (Å) on the contact cylinder beyond molecule extent + pair gate.
_CONTACT_SHELL_MARGIN_ANGSTROM: float = 0.5
# Float pad so reconstructed MIC distances sit strictly outside a closed cutoff.
_CONTACT_CLEARANCE_PAD_ANGSTROM: float = 1e-6
# Below this many specs, threaded materialization costs more than it saves.
_PARALLEL_MATERIALIZE_MIN_TASKS: int = 16
# Direct O(n²) MIC nearest neighbours beat a periodic-replica KDTree up to this size.
_MIC_NN_DIRECT_MAX_POINTS: int = 128
# Fraction of a capped site list reserved for wall sites when voids exist.
_SITE_CAP_WALL_RESERVE_FRACTION: float = 0.25
# Streamed backfill budgets in policy._stream_flats when filtering large grids.
_STREAM_DENSE_CAP_MULT: int = 16
_STREAM_DENSE_MIN: int = 4_096
_STREAM_RANDOM_CAP_MULT: int = 64
_STREAM_RANDOM_MIN: int = 16_384
_STREAM_RANDOM_MAX_DRAW_FACTOR: int = 2
_ELECTRONEGATIVE_BINDERS: frozenset[str] = frozenset(
    {"O", "N", "P", "S", "F", "Cl", "Br", "I"}
)
# Direct-overhead roof occlusion-cone thresholds for 3D-PBC porous walls:
# roof > 0.5 * work_allowed above support and lateral < 0.5 * fw_above_support.
_ROOF_CONE_WORK_FRACTION: float = 0.5
_ROOF_CONE_SLOPE: float = 2.0
# Crowded site overlap threshold and merged-site tolerance for workflows.
_CROWDED_SITE_OVERLAP_THRESHOLD: int = 3
_MERGED_SITE_DIST_TOL_ANG: float = 1e-3
# SplitMix64 bit-mixing constants for deterministic XY recovery RNG seeding.
_SPLITMIX64_MASK: int = 0xFFFFFFFFFFFFFFFF
_SPLITMIX64_MUL1: int = 0xBF58476D1CE4E5B9
_SPLITMIX64_MUL2: int = 0x94D049BB133111EB
