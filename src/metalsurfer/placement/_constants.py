"""Internal constants for placement numerics and physical heuristics."""

from ase.data import atomic_numbers
from ase.data import covalent_radii as ase_covalent_radii

from .. import _numeric_defaults

# Re-export shared defaults under placement-private names (used by geometry/sites).
_CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM = (
    _numeric_defaults.CONTACT_MAX_CLOSEST_APPROACH_ANGSTROM
)
_DEFAULT_PLANAR_Z_VARIANCE_THRESHOLD = (
    _numeric_defaults.DEFAULT_PLANAR_Z_VARIANCE_THRESHOLD
)
_DEFAULT_SITE_EQUIVALENCE_TOLERANCE = (
    _numeric_defaults.DEFAULT_SITE_EQUIVALENCE_TOLERANCE
)
_DEFAULT_SYMMETRY_TOLERANCE = _numeric_defaults.DEFAULT_SYMMETRY_TOLERANCE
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
    }
)

# Skip Packmol clash when normal-direction penetration exceeds this multiple of
# the remaining height window (molecule clearly through the surface).
_RECOVERY_NORMAL_PENETRATION_WINDOW_FACTOR: float = 2.0

# Dot-product threshold: max pair penetration is "mostly in-plane" when the
# unit vector from mol to slab has |n · dir| below this (skip height nudge).
_RECOVERY_INPLANE_PENETRATION_DOT: float = 0.5


# Mean covalent radius of element sets from ASE data.
def _mean_tabulated_covalent_radius(elements: list[str]) -> float:
    """Mean positive covalent radius over *elements* present in ASE tables."""
    radii = []
    for elem in elements:
        z = atomic_numbers.get(elem)
        if z is not None and z < len(ase_covalent_radii):
            r = float(ase_covalent_radii[z])
            if r > 0.0:
                radii.append(r)
    if not radii:
        raise ValueError(f"No positive covalent radii found for elements {elements!r}")
    return float(sum(radii) / len(radii))


def _compute_mean_framework_covalent_radius() -> float:
    """Mean covalent radius of common framework (metal) elements.

    Used as the surface-radius fallback when a slab/framework exposes no
    recognised covalent radii.
    """
    return _mean_tabulated_covalent_radius(
        ["Cu", "Pt", "Pd", "Ag", "Au", "Ni", "Fe", "Al", "Co"]
    )


# ---------------------------------------------------------------------------
# Voronoi site detection
# ---------------------------------------------------------------------------

# Minimum separation (Å) used to deduplicate Voronoi vertices as the same site.
_VORONOI_DEDUP_TOLERANCE: float = 0.1
_DISTANCE_ZERO_EPS: float = 1e-12
_DISTANCE_RATIO_FLOOR_EPS: float = 1e-8

# Number of nearest framework atoms used to estimate local geometry.
_NORMAL_K_NEIGHBOURS: int = 4
_SITE_CLASSIFICATION_NEIGHBOURS: int = 6

# Site-type classification based on d_i / d_1 distance ratios, where d_1 is
# the distance to the nearest framework atom and d_i is the i-th closest.
_ATOP_RATIO: float = 1.3  # d_2 / d_1 > this → atop site
_BRIDGE_EQ_TOL: float = 0.15  # |d_2 - d_1| / d_1 < this → bridge candidate
_BRIDGE_FAR_RATIO: float = 1.2  # d_3 / d_1 > this → confirmed bridge (not hollow)
_HOLLOW_EQ_TOL: float = 0.15  # |d_2,3 - d_1| / d_1 < this → hollow site

# Voronoi vertex classified as a pore site when nearest-atom distance exceeds
# gamma * mean(top-layer covalent radius), with a hard floor for sparse systems.
_PORE_THRESHOLD_COVALENT_SCALE: float = 2.5
_PORE_THRESHOLD_MIN_ANGSTROM: float = 2.0

# Drop wall anchors whose nearest coordinating atom is farther than
# max(scale * max support covalent radius, nn_scale * framework median NN).
# Real hollows sit inside one metal–metal spacing; PBC-image ghosts do not.
_SUPPORT_LOCALITY_COVALENT_SCALE: float = 3.5
_SUPPORT_LOCALITY_NN_SCALE: float = 1.5

# Radius-derived Voronoi accessibility window:
# probe_radius = alpha * mean(top-layer covalent radius)
# max_distance = beta * mean(top-layer covalent radius)
_VORONOI_PROBE_RADIUS_COVALENT_SCALE: float = 1.25
_VORONOI_MAX_DISTANCE_COVALENT_SCALE: float = 4.25
_SURFACE_COVALENT_RADIUS_FALLBACK: float = _compute_mean_framework_covalent_radius()

# Ridge-based geodesic enrichment
# Subdivide Voronoi edges longer than _ENRICHMENT_SPACING_BETA × median(nn_distance).
_ENRICHMENT_SPACING_BETA: float = 1.2
# Hard cap on subdivisions per edge to prevent runaway on very long ridges.
_ENRICHMENT_MAX_SUBDIVISIONS: int = 6

# Top-layer depth for slab filtering based on local covalent radii.
_TOP_LAYER_DEPTH_COVALENT_SCALE: float = 1.8
_TOP_LAYER_DEPTH_MIN_ANGSTROM: float = 0.5
# Cap derived depth so FCC-like interlayers (~2.1 A) stay a single primary layer.
_TOP_LAYER_DEPTH_MAX_ANGSTROM: float = 1.2
# Default flatness tolerance (z-band half-width) for top-layer planarity checks.
# Distinct from _TOP_LAYER_DEPTH_MIN_ANGSTROM, which floors the derived depth.
_PLANAR_TOP_LAYER_TOLERANCE_ANGSTROM: float = (
    _numeric_defaults.DEFAULT_TOP_LAYER_TOLERANCE
)
# Include one terrace below the primary band only when this close to h_max.
_STEP_TERRACE_MAX_GAP_ANGSTROM: float = 1.0

# Delaunay reference classification.
_DELAUNAY_BRIDGE_THRESHOLD_FRACTION: float = 0.3

# ---------------------------------------------------------------------------
# Dissociative placement (e.g. H₂ → 2 H on hollow sites)
# ---------------------------------------------------------------------------
# Adaptive min/max fragment separation from atomic radii and hollow NN geometry;
# see dissociative placement implementation for the constraint formulas.
_DISSOCIATIVE_MIN_FRAGMENT_SEP_RADIUS_SCALE: float = 0.7
_DISSOCIATIVE_MIN_FRAGMENT_SEP_NN_SCALE: float = 0.8
_DISSOCIATIVE_MIN_FRAGMENT_SEP_FLOOR_ANGSTROM: float = 1.0
_DISSOCIATIVE_MAX_ADJACENT_SEP_NN_SCALE: float = 1.2
_DISSOCIATIVE_MAX_ADJACENT_SEP_FLOOR_ANGSTROM: float = 1.5
_DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM: float = 3.2

# ---------------------------------------------------------------------------
# Atop site injection
# ---------------------------------------------------------------------------

# Height factor for injected atop sites: site_z = atom_z + factor × median(nn_distance).
_ATOP_INJECTION_HEIGHT_FACTOR: float = 0.8

# ---------------------------------------------------------------------------
# Nanoparticle surface topology (hull + NN graph)
# ---------------------------------------------------------------------------

# Surface-atom nearest-neighbour edges accepted as bridges (scale on metal-metal nn).
_NP_NN_BOND_MIN_SCALE: float = 0.8
_NP_NN_BOND_MAX_SCALE: float = 1.2
# Atom counts as on the convex hull when max facet signed distance exceeds -eps.
_NP_HULL_SURFACE_EPS: float = 1e-6
# 4-fold hollows must be planar within this fraction of the metal-metal nn.
_NP_PLANAR_4RING_TOL_SCALE: float = 0.15

# ---------------------------------------------------------------------------
# Site clustering and symmetry
# ---------------------------------------------------------------------------
_BOUNDING_BOX_CELL_PAD_ANGSTROM: float = 5.0
_SLAB_Z_ABS_TOLERANCE_DEFAULT_ANGSTROM: float = (
    _numeric_defaults.DEFAULT_TOP_LAYER_TOLERANCE
)
_KD_RADIUS_SEARCH_PADDING: float = 1.5

# ---------------------------------------------------------------------------
# Geometry numerics and shape/orientation heuristics
# ---------------------------------------------------------------------------
_QUATERNION_NORM_EPS: float = 1e-12
_FRAME_PROJECTION_TIE_EPS: float = 1e-6
_VECTOR_NORM_EPS: float = 1e-12
_FRAME_REF_ALIGNMENT_DOT_THRESHOLD: float = 0.95
_ROTATION_ALIGN_DOT_PARALLEL: float = 1.0 - 1e-12
_ROTATION_ALIGN_DOT_ANTIPARALLEL: float = -(1.0 - 1e-12)
_ROTATION_ALIGN_AXIS_SWITCH_DOT: float = _numeric_defaults.AXIS_ALIGNMENT_SWITCH_DOT
_INERTIA_EPS: float = 1e-8
_LINEAR_SHAPE_RATIO_MAX: float = 0.02
_FLAT_PLANARITY_MAX_EXCESS: float = 0.08
_FLAT_SHAPE_I1_I3_MAX: float = 0.55
_FLAT_SHAPE_I2_I3_MIN: float = 0.45
_BINDER_VECTOR_MIN_NORM: float = 0.1
_BINDER_ALIGNMENT_TARGET_DOT: float = 1.0 - 1e-12
_PRINCIPAL_AXIS_SHORT_ALIGN_MAX_DOT: float = 0.7
_PRINCIPAL_AXIS_LONG_ALIGN_MIN_DOT: float = 0.3
_PRINCIPAL_AXIS_ROT_AXIS_MIN_NORM: float = 1e-6
_PRINCIPAL_AXIS_ROTATION_STEPS: int = 36
_PRINCIPAL_AXIS_ROTATION_STEP_DEG: float = 360.0 / _PRINCIPAL_AXIS_ROTATION_STEPS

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
# ``_com_height_from_z_fraction`` maps this fraction onto the vdW landing
# when the lower bound equals the contact: (0.9 - 0.5) / 0.5 = 0.8.
_WALL_VDW_Z_FRACTION: float = 0.9
# Keep the three wall samples from collapsing onto one height.
_WALL_SHELL_MIN_GAP_ANGSTROM: float = 0.8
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

# Lateral-offset in-plane basis: switch Cartesian ref when nearly parallel to
# the site normal. Intentionally looser than
# ``_FRAME_REF_ALIGNMENT_DOT_THRESHOLD`` (0.95) used by
# ``compute_surface_site_frame`` — recovery only needs a non-degenerate basis,
# not a high-quality frame.
_LATERAL_OFFSET_REF_SWITCH_DOT: float = _numeric_defaults.AXIS_ALIGNMENT_SWITCH_DOT

# Round Cartesian positions to this many decimals before hashing (Å).
# Matches the precision used for dissociative / occupancy position digests.
_XYZ_HASH_DECIMALS: int = _numeric_defaults.XYZ_HASH_DECIMALS

# Packmol-style rigid-body clash descent (recovery + n-tuplet).
_CLASH_DESCENT_MAXITER: int = 40
_CLASH_DESCENT_AZIMUTH_BOUND_DEG: float = 20.0
# Lateral salvage travel as a scale on the incoming in-plane footprint
# (or mean covalent radius for single atoms).
_CLASH_LATERAL_FOOTPRINT_SCALE: float = 1.0
# L-BFGS-B function-evaluation budget for rigid clash descent.
_CLASH_DESCENT_MAXFUN: int = 60
# Minimum azimuth lever arm (Å) so tiny adsorbates keep a usable rotation scale.
_CLASH_AZIMUTH_MIN_LEVER_ARM_ANGSTROM: float = 0.25
# Treat azimuth deltas smaller than this as zero when composing quaternions.
_CLASH_AZIMUTH_DELTA_EPS_DEG: float = 1e-8
# n-tuplet near-miss rescue skips when min distance is below this fraction of
# the smallest covalent-pair sum (stacked nuclei).
_TUPLET_CLASH_RESCUE_COVALENT_SCALE: float = 0.5
# One-shot Voronoi accessibility widen when the first window finds no sites.
_VORONOI_AUTO_WIDEN_PROBE_SCALE: float = 0.8
_VORONOI_AUTO_WIDEN_MAX_SCALE: float = 1.25

# ---------------------------------------------------------------------------
# Adaptive-grid site generator
# ---------------------------------------------------------------------------
# Default coarse shell increment (Å). Exposed as AdsorptionConfig.adaptive_grid_spacing.
_ADAPTIVE_GRID_DEFAULT_SPACING: float = _numeric_defaults.ADAPTIVE_GRID_DEFAULT_SPACING
# Default refine depth (0 = coarse shell only). Exposed as adaptive_grid_refine_levels.
_ADAPTIVE_GRID_DEFAULT_REFINE_LEVELS: int = (
    _numeric_defaults.ADAPTIVE_GRID_DEFAULT_REFINE_LEVELS
)
_ADAPTIVE_GRID_FINE_SCALE: float = 0.25
_ADAPTIVE_GRID_H_MIN: float = 0.35
# NMS merge radius: max(nms_scale * h_fine, nms_length_scale * L).
_ADAPTIVE_GRID_NMS_SCALE: float = 0.75
_ADAPTIVE_GRID_NMS_LENGTH_SCALE: float = 0.5
# Soft per-chunk work budget: each shell/refine chunk keeps
# n_seeds × n_offsets ≤ this (all atoms are still seeded).
_ADAPTIVE_GRID_WORK_BUDGET: int = 250_000
# Floor merge radius as a fraction of framework median NN (adaptive_grid default).
_ADAPTIVE_GRID_NMS_FRAMEWORK_SCALE: float = (
    _numeric_defaults.ADAPTIVE_GRID_NMS_FRAMEWORK_SCALE
)
# Bin-prethin when the coarse cloud exceeds this many points.
_ADAPTIVE_GRID_BIN_PRETHIN: int = 8_000
# Bin size (Å) for optional large-cloud prethin.
_ADAPTIVE_GRID_PRETHIN_BIN: float = 0.25
# Exposure probe step along the outward unit vector (Å).
_ADAPTIVE_GRID_EXPOSURE_STEP: float = 0.25
# Multi-step ray exposure along the local normal.
_ADAPTIVE_GRID_EXPOSURE_N_STEPS: int = 4
# Support-shell threshold on effective (radius-subtracted) distance (Å).
_ADAPTIVE_GRID_SUPPORT_DELTA: float = 0.35
_ADAPTIVE_GRID_MAX_SUPPORT: int = 8
# Stationarity score weights (clearance target + tangential gradient).
_ADAPTIVE_GRID_SCORE_W_CLEARANCE: float = 1.0
_ADAPTIVE_GRID_SCORE_W_GRADIENT: float = 0.5
_ADAPTIVE_GRID_SCORE_W_BALANCE: float = 0.25
# Lateral edge-length balance for multi-atom supports (bridge/hollow).
_ADAPTIVE_GRID_SCORE_W_EDGE: float = 0.50
# Reject triangle circumcenters farther than this × mean edge from the centroid.
_ADAPTIVE_GRID_CIRCUMCENTER_MAX_CENTROID_SCALE: float = 0.35
_ADAPTIVE_GRID_STATIONARITY_STEP: float = 0.15
# Basin refine convergence tolerances.
_ADAPTIVE_GRID_REFINE_POS_TOL: float = 0.05
_ADAPTIVE_GRID_REFINE_SCORE_TOL: float = 0.02
# Fingerprint distance quantization (Å) for shared site env fingerprints.
_SITE_ENV_FP_DIST_BIN: float = 0.25

# ---------------------------------------------------------------------------
# Rolling-probe site generator (wall-near Connolly / SAS contacts)
# ---------------------------------------------------------------------------
# Max local neighbours considered per atom for pair / triplet contacts.
_ROLLING_PROBE_NEIGHBOR_K: int = 14
# Fibonacci-sphere samples for order-1 (atop) contacts.
_ROLLING_PROBE_ATOP_SAMPLES: int = 24
# Samples on the two-sphere tangent circle for order-2 (bridge) contacts.
_ROLLING_PROBE_BRIDGE_SAMPLES: int = 8
# Clash tolerance on expanded-sphere contacts (Å).
_ROLLING_PROBE_CLASH_TOL: float = 1e-4
# Skip pair/triplet work when no exposed atop and coordination is high and
# no contact-range neighbour remains (true bulk interior).
_ROLLING_PROBE_BURY_CN: int = 10
# Shorter ray exposure under full 3D PBC so opposite walls do not reject
# valid wall-near chemisorption contacts.
_ROLLING_PROBE_POROUS_EXPOSURE_N_STEPS: int = 2
# Minimum unit-normal alignment with the selected slab face.
_ROLLING_SLAB_NORMAL_DOT_MIN: float = 0.35
# Absolute floor (Å) on the sampled contact clearance when the derived
# shell target would sit below the framework's own minimum clearance.
_ROLLING_PROBE_MIN_CLEARANCE_FLOOR_ANG: float = 0.05

# Outward-normal probe: step = max(scale * probe_radius, floor) in Å.
_OUTWARD_NORMAL_STEP_PROBE_SCALE: float = 0.2
_OUTWARD_NORMAL_STEP_FLOOR_ANGSTROM: float = 0.15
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
