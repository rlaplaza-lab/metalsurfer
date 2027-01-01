Site Detection and Placement
============================

How Metalsurfer enumerates adsorption sites across slabs, nanoparticles, and
porous frameworks, prunes occupied sites under coverage, and materializes
geometry-valid poses. See :doc:`architecture` for overall flow and
:doc:`configuration` for tuning recipes.

Site detection
--------------

Implementation lives in ``placement/site_*`` and ``placement/site_plugins.py``
(entry point ``get_unified_sites``; plugin names in ``site_plugin_ids.py``).
Generation follows the local surface normal (``a × b`` on slabs), never
Cartesian ``z``. Catalog ``Site.xyz`` is always the unlifted anchor
(support-plane projection for wall sites, void centre for pores); the only
adsorbate lift happens during pose height solving.

.. list-table:: Site-generator plugins by material type
   :header-rows: 1
   :widths: 16 18 44 22

   * - ``site_generator``
     - Materials
     - Strategy
     - Primary knobs
   * - ``auto`` *(default)*
     - all
     - ``slab`` / ``nanoparticle`` → ``rolling_probe``; ``porous`` →
       ``rolling_probe`` (pore walls) + ``voronoi`` (free-volume voids when
       ``site_include_voids=True``).
     - All applicable below
   * - ``rolling_probe``
     - all
     - Exact Connolly / SAS probe sphere (``R_i = r_i + site_probe_radius``)
       tangent to 1 (atop), 2 (bridge), or 3+ (hollow) framework atoms, with
       support-shell completion within ``site_contact_tolerance``, non-support
       sightline occlusion filtering, and unified outward ray exposure. Covers
       flat/stepped/oxide slabs, nanoparticles (including dents and 2D flakes),
       and porous walls.
     - ``site_probe_radius``, ``site_contact_tolerance``, ``side_policy``
       (slab), ``n_jobs``
   * - ``voronoi``
     - ``porous``
     - 3D periodic Voronoi free-volume pore centres with per-element clearance
       ``>= site_void_min_clearance`` (capped at ``binding_distance_threshold``
       so detached mesopore centres do not fail desorption) and long-channel
       ridge subdivision. Emits ``pore`` / ``void`` sites only.
     - ``site_void_min_clearance``, ``site_include_voids`` (under ``auto``)
   * - ``topology``
     - ``slab``, ``nanoparticle``
     - Fast crystal / convex-hull mesh: 2D Delaunay atop / bridge / 3- and
       4-fold hollow motifs on flat slabs (respecting ``side_policy`` and
       ``top_layer_tolerance``) and convex-hull + covalent-radius NN motifs on
       nanoparticles, filtered by clearance ``>= site_probe_radius``.
     - ``site_probe_radius``, ``side_policy`` (slab), ``top_layer_tolerance``
       (slab)

Shared post-processing knobs ``site_equivalence_tolerance`` and
``symmetry_tolerance`` apply after every plugin.

Shared site pipeline
~~~~~~~~~~~~~~~~~~~~

1. Resolve the plugin tuple from ``site_generator``, ``material_type``, and
   ``site_include_voids``.
2. Run each plugin's ``generate`` → ``SiteCandidateBatch`` carrying pre-anchored
   ``vertices``, exact ``atom_indices`` (empty for voids), outward ``normals``,
   and radius-subtracted ``clearances``.
3. Classify by exact support cardinality in ``build_site_records``:
   ``0 → pore (void)``, ``1 → atop (wall)``, ``2 → bridge (wall)``,
   ``≥3 → hollow (wall, hollow_order = len(support))``. Placement branches on
   ``Site.kind`` (``wall`` vs ``void``); ``site_type`` drives stratified
   sampling and CSV provenance.
4. Deduplicate in three layers: (a) hemisphere-aware thinning inside plugins;
   (b) order-independent catalog clustering within
   ``site_equivalence_tolerance`` using Cartesian MIC for the material PBC mask
   when sites share ``env_fingerprint`` (support symbols + distance bins + side
   label, not ``site_source`` or ``site_type``) and non-opposing normals;
   (c) optional spglib symmetry reduction on clean substrates (keeping distinct
   ``site_type`` separate; cluster mode wraps transformed fractional coords in
   the padded box without folding site–site deltas).
5. Sort deterministically by fractional coordinates to stabilize
   ``site_index``. Sampling priority prefers voids, then hollow / bridge / atop,
   then larger clearance, reserving room for wall sites when capped.

``SiteContext`` and caching
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``resolve_site_context_for_sampling`` (backed by a bounded geometry-and-settings
cache) returns a ``SiteContext`` containing both ``sites`` (the molecular
sampling catalog) and ``clustered_sites`` (the full pre-symmetry clustered
catalog used by dissociative pairing and adatom hollow selection):

- On a **clean** substrate with unbroken symmetry, ``sites`` is
  spglib-reduced. Adsorbates are stripped before checking substrate
  reconstruction so coverage never latches ``symmetry_broken``.
- Once an adsorbate suffix is present, when ``saturation_molecules_per_step > 1``,
  or when substrate symmetry breaks, ``sites`` expands to the full
  ``clustered_sites`` lattice so unoccupied equivalent copies remain sampleable.

Occupancy pruning and surface views
-----------------------------------

- **Site-base vs covered slab** — ``_build_surface_reference_slab`` slices the
  bare substrate prefix (``base_slab_for_sites`` / ``base_slab_for_sites_n``)
  for site enumeration and substrate contact checks, while saturation appends
  adsorbates as a suffix and relaxes the full slab. Freeze constraints remain
  independent on the post-prep substrate.
- **Occupancy mask** — ``_sites_clearance_and_anchor_mask``
  (``placement/occupancy.py``) filters ``SiteContext.sites`` without remapping
  ``site_index`` (preserving replay/BO alignment). A site survives when its
  shortest distance to existing adsorbate atoms is ≥ ``min_adsorbate_separation``
  (bounded-column in-plane MIC tapering smoothly to 3D Euclidean across pore
  cavities for wall sites; 3D Euclidean MIC for voids). Existing atoms more
  than 2 Å behind the site normal (``mic · n > 2``) are ignored so far-side
  ligands on nanoparticles do not block the opposite face.
- **Footprint ranking** — when ``occupancy_use_footprint=True``, survivors are
  ranked by ``kind``, coordination, and clearance against the incoming molecule
  disk (scaled by ``occupancy_footprint_scale``) rather than applying a second
  hard reject mask. Empty available sites yield zero specs (no random-XY
  fallback). Multi-molecule saturation allocates budgets proportionally to
  conformer count via ``distribute_placement_budget``.

Pose policy, orientation, and height solving
--------------------------------------------

- **Stratified sampling** (``placement/policy.py``) — builds the deterministic
  Cartesian pool (conformers × sites × orientation knobs) and takes a seeded
  stratified draw of ``n_desired`` specs:

  - On bare substrates, buckets are ``site_type`` (preferring pores).
  - Under coverage, buckets are occupied-neighbor counts (same ``site_type`` at
    neighbor-graph distance 1 or 2), rotated evenly with ``site_type`` inside
    each count; short covered draws reserve one upright contact pose on the
    clearest open site of each type. Joint n-tuplet packs apply the same
    occupancy-count round-robin against sites already in the group.
  - Draws cycle wall height shells (contact, halfway, vdW), then ``site_type``,
    spanned site (opening on tightest non-overlapping and farthest clearances),
    azimuth, and conformer last.

- **Orientation & binder tags** (``placement/orientation.py``) — uses aromatic
  heuristics (``adaptive_parallel_fraction``) and ``orient_from_spec``. EN-down
  binders are electronegative atoms (O, N, S, halogens) union formally charged
  atoms — unless the SMILES contains ``[atom:map]`` tags (``[C:1]``,
  ``[N:2]``), which then become the *exclusive* binder set rotated on the
  EN-down axis.
- **Feasible height interval** (``placement/pose/height.py``) — solved once per
  rigid pose family along ``site.normal`` from local ``surface_ref``:
  ``z_fraction`` 0.5 = covalent contact, 0.7 = halfway, 0.9 = vdW standoff
  (``vdw_overlap_scale`` × summed vdW radii, ≥ 0.8 Å above contact); wall values
  below 0.5 are dropped. Void sites stay at the free-volume centre with matching
  step scale. Empty intervals fail as ``infeasible_pose``; failed multi-contact
  defers to recovery only when ``placement_distance_recovery=True`` and lateral
  XY recovery range is non-zero (otherwise fails as
  ``insufficient_contact_atoms``).
- **Parallel materialization** (``placement/generators.py``) —
  ``generate_placements_from_specs`` supports threaded materialization via
  ``resolve_materialize_workers`` (mapping joblib-style ``n_jobs`` /
  ``placement_materialize_workers``, defaulting to ``DEFAULT_N_JOBS = -2``).

Distance recovery, clash descent, and dissociative placement
------------------------------------------------------------

- **Distance recovery** (``placement/pose/recovery.py``, default on) — handles
  residual ``too_close``, ``too_far``, ``contact_distance_too_large``,
  ``insufficient_contact_atoms``, and ``vdw_overlap`` via one analytic height
  nudge clamped to the feasible window (skipping height for in-plane clashes or
  ``adsorbate_overlap``; reversing on overhead obstacles ``n_dot > 0``;
  inverting toward the free-volume centre for ``kind == "void"``), followed by
  chemistry-scaled clash descent when ``placement_clash_descent=True`` (or
  discrete XY offsets when off). Flat-slab in-plane offsets wrap periodic
  fractional coords; tilted slab sites and 3D-PBC frameworks stay unwrapped.
  ``site_xy_frac_a/b`` record wrapped crystal fractions of the COM.
- **Dissociative placement** (``placement/dissociative.py``) — handles
  homonuclear diatomics when ``enable_dissociative_placement=True`` (pair with
  ``skip_topology_check=True``). Pairs wall hollow/bridge sites from
  ``SiteContext.clustered_sites`` using Cartesian MIC (3D length on porous
  systems, in-plane vector on slabs; voids are never anchors) with a shared
  averaged lift normal and local support-plane heights. Descriptor COM +
  identity quaternion feed ML; ``fragment_positions`` are replay-only.

Placement fill, geometry checks, and ML injectivity
---------------------------------------------------

- **One-shot fill & diversity retry** (``workflow/placement_fill.py``) —
  enumerates ``effective_target * placement_retry_oversample_max`` specs
  (clamped to enumerable ``capacity`` when ``placement_fill_clamp_to_capacity=True``),
  materializes in chunks of ``effective_target``, and stops early once filled.
  If short with ``placement_retry_enabled=True`` and failures, contact-family
  bans, or an undersized initial pool occurred, one diversity round
  re-enumerates excluding failed keys plus reason-aware bans
  (``adsorbate_overlap`` bans same-``z_fraction`` siblings and bans
  ``(conformer_index, site_index)`` after 3 repeats; ``too_close`` /
  ``vdw_overlap`` ban same-``z_fraction`` siblings; ``insufficient_contact_*``
  / ``infeasible_pose`` ban the orientation/tilt family). BO batches consume
  pre-materialized cache hits directly without backfill.
- **Initial geometry validation** (``placement/pose/checks.py``) — enforces the
  covalent floor ``max(min_initial_distance, covalent_sum * min_contact_ratio)``
  (rejecting ``d <= floor``), optional ``max_initial_distance``, and optional
  ``reject_vdw_overlaps`` across both adsorbate–substrate and
  adsorbate–adsorbate pairs, plus adsorbate–adsorbate disconnection via
  ``connectivity_multiplier`` (bonded when ``d <= m * (r_i + r_j)``). When
  ``strict_initial_placement`` or ``require_multiple_contact`` is enabled, also
  checks closest approach, ≥ ``min_contact_atoms`` contacts within
  ``contact_covalent_scale * (r_i + r_j)`` (default 1.35), and contact variance.
  Rejections emit typed ``PlacementFailureEvent`` records (``too_close``,
  ``too_far``, ``vdw_overlap``, ``adsorbate_overlap``, …).
- **ML injectivity** — ``PlacementSpec`` → ``generate_placement_from_spec`` →
  ``PlacementDescriptor`` / :class:`~metalsurfer.models.PlacementPose` →
  ``extract_descriptor_features`` (8 numeric features: absolute COM ``x/y/z``,
  ``conformer_index``, and unit quaternion). BO builds features via
  ``build_spec_features_geometry_aware`` and replays poses via
  ``generate_placement_from_pose``. See :doc:`architecture_outputs` for Schema
  4.0 columns.
