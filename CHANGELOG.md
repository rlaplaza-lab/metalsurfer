# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.12.0] - 2026-12-22

### Added

- Native TorchSim 0.7+ batched relaxation for substrate equilibration
  (``relax_substrate``) and single-batch multi-variant ``deposit_adatoms``
  (``relax_structures_batched``), plus ``TorchSimCalculator.from_precomputed``
  so relaxed structures reuse the optimizer's final energy and forces without
  an extra model pass.
- ``charge`` and ``spin`` forwarding from ``Atoms.info`` into
  ``TorchSimCalculator`` and ``batch_static`` (``ts.io.atoms_to_state`` +
  ``ts.static``), alongside a self-retiring ``fairchem-core<=2.26`` 2D-PBC
  compatibility bridge for TorchSim 0.7+ and a ``fairchem-core>=2.27``
  ``download_large_files`` import bridge in ``create_slab_from_bulk``.
- Saturation ``process_kwargs`` can set an explicit site-base cut via
  ``base_slab_for_sites_n`` or ``base_slab_for_sites``, resolved by
  ``resolve_saturation_slab_refs`` / ``SaturationSlabRefs``. Campaign helpers
  ``run_saturation`` and ``run_saturation_bo`` forward the same dict, and
  screening / joint paths accept optional ``base_slab_for_sites`` independently
  of the freeze reference.
- Path-traversal validation (``validate_safe_path_label``) for ``surface_type``
  and molecule labels across result directories and campaign outputs.
- Scheduled/manual ``slow`` pytest workflow (``.github/workflows/slow.yml``)
  for porous-catalog and edge-chemistry coverage, consolidated CI quality
  checks (``.github/actions/quality-checks`` with ``ruff``, ``mypy``,
  ``vulture``), and ``CUDA_VISIBLE_DEVICES: ""`` in ``publish-pypi.yml``.

### Changed

- Upgraded MLIP dependency to ``torch-sim-atomistic>=0.7.0``, widened NumPy
  compatibility to ``numpy>=1.26,<2.5``, and extended Python compatibility and
  CI matrix testing to Python 3.14; consolidated
  ``metalsurfer.optimization`` around native ``ts.optimize()``
  (``InFlightAutoBatcher``), ``ts.static(..., autobatcher=BinningAutoBatcher)``,
  ``ts.constraints.FixAtoms``, ``TorchSimCalculator(Calculator)``, and a
  unified ``(model_id, device, padding)`` memory-scaler cache.
- ``bo.acquisition`` defaults to ``"ei"`` (was ``"pi"``), with
  ``bo.acquisition_xi`` (default ``0.01``) forwarded to EI and PI; auto-sized
  BO candidate pools are capped at 2,500 specs (or four per BO evaluation,
  whichever is larger) when ``bo.candidate_pool_size`` is unset.
- Cross-step BO transfer uses a single ``weight_cap`` (``0.35``) with a true
  upper-bound cap (never amplifying small prior pools) and measures similarity
  with the antipodal-invariant ``_PoseMetricScaler`` metric (unified onto
  ``_POSE_SCALER_STD_FLOOR = 1e-2``), which tree and gradient-boosting
  surrogates also use internally.
- Gaussian-process surrogates use pure epistemic
  ``ConstantKernel * Matern(nu=2.5)`` (``length_scale_bounds=(1e-1, 1e2)``)
  with deterministic MLIP nugget ``alpha=1e-4`` (``0.25`` on synthetic penalty
  rows) and ``normalize_y=True`` (no ``WhiteKernel`` aleatoric floor or
  small-*N* noise collapse).
- Joint n-tuplet packing (``assemble_joint_config_groups``,
  ``assemble_quota_joint_configs``, and joint BO assembly) adds a
  chemistry-agnostic non-bonded lateral-contact regime ranked by
  equilibrium-shell fit plus bounded species-pair-keyed ``S² × S²``
  body-frame orientation diversity, holding the regime across cluster members,
  deferring motif commits until multi-species packs succeed, and persisting
  phase/motif state across joint-BO batches.
- Unified auto-vs-explicit configuration defaults: ``placement_x_range``,
  ``placement_y_range``, and ``flat_aromatic_parallel_fraction`` now default to
  ``None`` (automatic footprint scaling / adaptive aromatic ratio), while
  explicit values are respected verbatim without silent widening or override.
- Monoatomic adsorbates (``shape="atomic"``) collapse their orientation grid to
  a single ``(tilt=0, az=0)`` pose per ``(site, z)`` (eliminating 48× duplicate
  placements); asymmetric linear molecules (e.g. ``CO``, ``NO``) sample both
  poles (``face_flip in (False, True)``) by default; and multi-binder
  non-aromatic molecules cycle across all binding atoms.
- ``resize_substrate_for_molecule`` performs material-aware 3D supercell
  expansion for ``porous`` frameworks alongside 2D in-plane expansion for
  ``slab`` substrates; slab topology merges cocircular right-triangle pairs
  into 4-fold hollows (``(100)`` squares and ``(110)`` rectangles) and detects
  chordless planar 6-rings (graphene / h-BN); 2D nanoflakes emit dual-face
  normals; porous wall-site occupancy uses a bounded overhead column tapering
  smoothly to 3D MIC distance; and saturation freeze defaults to the full
  prepared covered substrate independently of the site cut.
- ``metalsurfer`` exports ``Substrate`` at the top level with static
  ``TYPE_CHECKING`` re-exports for lazy public symbols; ``pyproject.toml``
  adds ``readme``, ``[project.urls]``, PEP 639 ``license``, and dynamic
  version metadata from ``metalsurfer._version.__version__``.
- Named numerical constants centralized in ``_numeric_defaults`` /
  ``placement._constants`` (exact CODATA 2018 ``k_B``, eliminating scattered
  inline literals across geometry, pose, optimization, ML/BO, and workflow
  modules), unified ``_PoseMetricScaler`` pipeline wrapping, CSV coercion, PBC
  pairwise distances, and adsorbate unit-count checks, and removed dead code
  and redundant fallbacks (unused ``step_prefix``, stale multi-single
  truncation warning, dead ``_PoseBatchCache.dissociative_pairs``, unused
  private re-exports in ``placement.pose``, pass-through wrappers in
  ``workflow.composite``, and redundant post-relaxation filter passes).
  ``SiteContext`` is frozen (``@dataclass(frozen=True)``) with read-only
  ``plugin_vertices`` and cloned list fields on cache hits.
- Unified ``BindingCampaignResult`` onto
  ``failure_summary: dict[str, FailureSummary]`` and
  ``format_failure_summary(self)``; missing reference energies in joint
  n-tuplet screening respect ``fail_on_missing_reference``; direct
  instantiation of ``BOConfig`` / ``BOTransferConfig``, ``prepare_substrate``,
  ``relax_structures_batched``, and YAML ``molecules[]`` validate inputs early;
  and TorchSim/ASE surface-prep relaxations emit consistent max-step warnings.
- Reduced complexity and removed redundant code paths across core, placement,
  workflow, ML/BO, optimization, and Kaggle CI scripts: unified Miller/supercell
  validation, 2D-PBC slab cell/side-policy masking, relaxation failure
  classification, VDW threshold and PBC pair-distance helpers, union-find
  occupancy clustering, and Kaggle log-dump helpers; removed subsumed
  per-step saturation symmetry re-checks, dead post-filter BO penalty
  replacement, and stale cache metadata; wrapped ``_SHELL_GRAPH_CACHE`` entries
  in read-only ``MappingProxyType`` views; and consolidated duplicate test
  fixtures and assertions.

### Fixed

- **Porous geometry, 3D-PBC height solving & site detection**:
  - ``_wall_cleared_bounds_from_frame`` enforces per-atom overhead ceilings
    strictly from framework height above the support plane (independent of
    adsorbate height, preventing multi-atom wall tunneling), includes
    ``floor_d`` in ``valid_wall`` above protruding supports, caps wall poses at
    opposite pore walls, and expands multi-image 3D-PBC frames for large
    adsorbates in narrow anisotropic channels; void heights use exact
    closed-form intervals.
  - ``_directional_mic_half_span`` computes exact Gauss-reduced Wigner-Seitz
    half-spans (exact on 60° hexagonal/sheared cells and ``inf`` along
    non-periodic tilted slab axes).
  - ``_resolve_porous_wall_normals`` uses radius-subtracted clearance
    ``d_nn - r_framework_atom``, ``dt <= 0.5 * r_block``, and Gauss-reduced
    periodic distances on skewed cells so rays block on staggered solid walls
    instead of tunneling into neighboring pores.
  - ``top_layer_mask_by_normal`` measures terrace gaps from the primary band
    bottom while capping total bulk depth at ``tol + _STEP_TERRACE_MAX_GAP_ANGSTROM``.
  - ``ligand_local_sites`` preserves porous primary M–L bridges and bottom-face
    slab bridges, and emits only normals that pass ``ray_exposure_mask``;
    ``_phased_axis_order`` forwards ``ligand_sites`` recursively and
    ``_stratified_sample`` restricts void round-robin to pure-void buckets.
  - ``_bin_prethin`` uses a 3-bit octant key and ``_wrap_dedup_mask`` is
    normal-aware so opposing axial and equatorial pore walls are preserved;
    ``SiteContext`` computes ``_base_context_digest`` fresh from current lists.
  - ``_principal_axis_rotation`` breaks clearance ties by smallest circular
    rotation angle (preferring ``0°`` and ``-10°`` over ``180°``);
    ``occupied_neighbor_counts`` uses non-pore median fallback spacing;
    ``dissociative`` skips ``pose_cache`` under coverage, keys clean batches
    by geometry/config/context digest, caps sparse-NP ``max_adjacent_sep``,
    and handles zero-cell NPs and pre-adsorbate clouds cleanly.
  - Primitive ``1×1`` / ``1×2`` slabs preserve cross-boundary bridges/hollows
    and vacuum-outward normals; rolling-probe breaks equal-skin ties by void
    openness and snaps heteronuclear bridges to MIC midpoints;
    ``should_keep_opposing_normals`` avoids duplicate opposing NP atops;
    ``wrap_fractional`` snaps ``1 - ε`` canonically into ``[0, 1)``; covered
    chain/3D footprints project along the molecular long axis; and
    ``TopologySlabGenerator`` / ``VoronoiGenerator`` share Voronoi filtering
    and atop/exposed-atom floors.
  - Fixed curved-wall polyatomic false ceilings, ``not any_active``
    wall-jumping, ``require_multiple_contact`` capping, and pre-adsorbate VDW
    enforcement in ``pose/height.py``; preserved exact-floor nudges, avoided
    overhead-wall nudges, guarded cached radii lengths, and stopped wrapping
    3D-PBC porous lateral shifts in ``pose/recovery.py``; keyed covered-slab
    ``height_intervals`` by ligand-suffix geometry digest in ``pose/build.py``;
    added exact ``query_ball_point`` fallback certificates in
    ``batch_clearances`` / rolling-probe, ``void_max_distance`` margins and
    clearance-sorted deduplication in ``site_voronoi``, normalized 6-ring RMS
    and unclamped void clearances in ``site_topology``, horizontal-normal
    deadband in ``site_classify``, ``None`` uncomputed clearances in
    ``site_ligands``, preserved auto-relaxed porous ``SiteContext`` across
    ``fill_materialized_placements`` / ``_prepare_bo_pool_stage``, fixed
    ``_stratified_sample`` / bounded ``_stream_flats`` / COM-binder fallback /
    ``SiteNeighborTable`` self-exclusion and ``cross_type`` limits.
- **Optimization & ML/BO**:
  - ``TorchSimCalculator.check_state`` tracks ``charge`` / ``spin`` and
    restricts PBC cache exemption strictly to the ``{(T,T,T), (T,T,F)}`` slab
    pair; ``calculate`` commits ``self.results`` atomically only after
    validating finite forces and stress; ``_make_convergence_fn`` uses
    ``int32`` ``index_add_`` for NaN/Inf early retirement; ``batch_static``
    shares progressive OOM backoff; and ``optimize_adsorbate_slab_batched``
    preserves ``atoms.info``, forwards ``compute_stress``, guards empty/invalid
    batches, and drains CUDA in ``finally``.
  - ``select_candidates_batch_diverse`` uses an explicit ``mixed_log_tail``
    contract (removing the ``<= -1.0`` magnitude heuristic cliff on ``-mu``
    fallbacks); ``_apply_log_tail_fallback`` guards against ``-DBL_MAX``
    overflow to ``NaN``; ``lcb_scores`` and improvement inputs validate
    pre-ravel shapes and mask negative/NaN sigmas; ``ei_scores`` avoids
    deep-tail ``z^2`` overflow; ``_min_feature_distances`` fits
    ``_PoseMetricScaler`` on finite rows only; transfer OOF trust gating
    avoids held-out anchor leakage and rejects non-finite MAEs; penalty rows
    are excluded from residual-uncertainty floors and best-energy tracking;
    ``spread_xyz`` uses raw isotropic coordinates; and
    ``predict_with_uncertainty`` detects ``BaseForest`` and forwards ``n_jobs``.
  - ``batch_static`` resolves ``config.device`` when ``ts_model.device`` is
    ``None``; ``_run_batched_optimize`` validates ``optimizer_name`` and
    ``frozen_indices_per_system`` uniformly before early returns and
    ``_build_constrained_sim_state`` raises instead of silently dropping
    constraints; ``transfer.py`` short-circuits zero-weight priors before
    trust-gating and removes ``partial.keywords`` / ``DataFrame.attrs``
    side-channels; ``acquisition.py`` skips non-finite rows when seeding
    farthest-point sampling.
- **Workflow, Campaigns, Core, IO, Symmetry & Surface Prep**:
  - Lateral-contact packing handles ``None`` quaternions safely, unwraps
    PBC-split fragment COM/radius, prevents ``id(frag)`` cache aliasing in BO
    joint packing, suppresses spurious novelty for single-atom adsorbates,
    and avoids mutating motif history on failed multi-species packs.
  - Multi-molecule joint saturation retains failure summaries for species
    absent from ``valid_configs`` and updates ``slots_by_molecule`` after
    unspent budget redistribution; ``save_saturation_results`` prunes stale
    rows across all saturation CSVs (including ``saturation_placements_detailed.csv``
    when rerunning with ``save_all=False``).
  - ``campaign_schema`` validates substrate options early while accepting
    ``0.0`` (disabled) for ``alloy_fraction`` and ``adatom_coverage``;
    ``MoleculeCampaignSummary.from_results`` counts only finite adsorption
    energies.
  - ``_import_fairchem_bulk_slab`` is thread-safe with package ``__path__``
    and ``fairchem.core.scripts`` binding; ``create_slab_from_bulk`` clears
    FairChem ``FixAtoms`` before clean-slab relaxation;
    ``_maybe_align_rotated_cluster_box`` skips outer-shell ``spglib`` probes on
    non-degenerate C1 clusters and recovers full 48-op ``O_h`` symmetry on
    large rotated Wulff shells; periodic symmetry KDTree matching uses the
    Gauss-reduced basis on sheared cells.
  - Fixed all porous ``SymmetryAnalysisError`` orbit failures by skipping the
    identity op ``(I, 0)`` during orbit merging, blocking orbits by
    ``(site_type, hollow_order, support_species)``, tightening normal
    compatibility to ``dot > 0.95``, and computing origin- and wrap-invariant
    intrinsic translations in ``_operations_fingerprint``; added 3D
    Minkowski/Selling body-diagonal PBC reduction in ``_geom_pbc``.
  - Rolling-probe site enumeration preserves distinct blocked bridge/hollow
    pockets (``>= 45°``), emits analytical SO(3)-invariant normals for
    unblocked 360° bridge rings and dual ``±normal`` candidates for coplanar
    multi-atom rings/vacancy windows, exposes hollow nanotube interiors and
    concave dents on 0D clusters, evaluates sightlines in the wrapped primary
    frame with exact support-coordinate exclusion (fixing 1×1 primitive slabs),
    and floors dissociative fragment spacing above adsorbate fusion cutoffs
    (enabling heteroatomic/diatomic dissociative placement such as ``O2`` and
    ``Cl2``).
  - Propagated ``charge`` / ``spin`` on slab+adsorbate and composite assembly,
    validated all atoms' forces when ``FixAtoms`` is absent, honored OOM
    backoff caps in ``estimate_parallel_relaxation_capacity``, forced all atoms
    frozen in ``relax_structures_batched(mode="cell_only")``, fixed
    ``_PoseMetricScaler.fit`` NaN-row parity, validated ``FixAtoms`` bounds in
    ``resolve_saturation_slab_refs``, and made ``check_decomposition``
    reload-safe.
  - Fixed pre-v1.0.0 audit defects across core, placement, workflow,
    optimization, and CI: left-handed slab vacuum inversion, missing-CSV
    preflight directory creation when ``skip_existing=False``,
    ``MultiMolSaturationRunResult.to_flattened_runs()`` species label
    preservation and benchmark summary ``include_structure_paths=False``,
    ``campaign_schema`` rejecting ``miller_indices``/``supercell`` without
    ``bulk_id``, ``bo:`` config key typo suggestions including ``"transfer"``,
    ``batch_static`` config forwarding in conformers/alloy ranking,
    ``site_coords.periodic_image_shifts`` 0-D margin handling,
    ``side_policy`` propagation in ligand sites, non-z 2D-PBC rolling-probe
    unblocked atops, central-binder vertical orientation and exact-floor
    ``signed_n_dot`` tie-breaking, ``O(cap)`` pair orientation spreading and
    Hamilton Boltzmann conformer apportionment, covered-spec retry loops,
    stepped-slab/3D-PBC dissociative pairing and real failure-reason propagation, oblique-normal
    and porous-overhead height recovery plus complete ``height_intervals``
    cache keys and slab-length/PBC pose-cache guards, ``site_index=-1``
    composite sentinel collision, joint-tuplet fallback budget starvation and
    cached fallback neighbor tables, BO transfer ``label_kind`` validation and
    minimum-observation gating, ``int(charge or 0)`` reference handling,
    ``clear_autobatcher_cache()`` weakref finalizer cleanup, and Kaggle CI
    status-token parsing, wall-clock timeout, credential permissions, and safe
    template rendering.
  - Fixed premature pool truncation, pre-adsorbed coverage checks with
    ``placement_clash_descent=False``, ``NaN``/``pd.NA`` parsing,
    ``skip_existing`` resume behavior, unreadable CSV error handling,
    ``PlacementDescriptor.from_row`` mixed lean+rich CSV reading,
    ``_link_or_copy_replace`` same-inode writes, ``_build_run_metadata``
    callable skipping, ``debug_write_initial_placements`` on BO/joint-BO paths,
    and startup bugs in shipped scripts and ``surface_engineering.rst``.
  - Hardened pre-v1.0 edge cases: ``campaign_schema`` rejects YAML ``null`` on
    non-optional substrate fields and accepts NumPy integers in
    ``parse_int_strict``; ``validate_safe_path_label`` rejects all ASCII
    control characters; ``_write_run_metadata_file`` catches
    ``UnicodeDecodeError``; ``PlacementRecord.to_flat_dict`` rejects
    unmaterialized ``spec_placeholder`` records; ``prepare_atoms_for_calculator``
    checks cell volume and perpendicular height; ``wrap_cartesian`` preserves
    in-cell coordinates bit-for-bit; ``reciprocal_plane_spacings`` handles 1D–3D
    reduced bases; ``parallel_map`` validates ``n_jobs`` early;
    ``ensure_slab_z_alignment`` computes top/bottom vacuum along the physical
    ``c`` axis on left-handed cells; ``_surfaces.py`` restores constraints/PBC
    before precomputed caching and falls through when batch static energies are
    invalid; ``symmetry.py`` normalizes eigenvalue spread and verifies orbits
    with the full closed group ``frac_ops`` (avoiding false
    ``SymmetryAnalysisError`` on order-2 merges); ``workflow/bayesian.py`` runs
    connectivity checks even when ``reference_smiles is None``;
    ``workflow/reference.py``, ``saturation.py``, ``composite.py``,
    ``joint_tuplet.py``, ``placement_fill.py``, and ``core.py`` tighten
    non-finite/empty/budget/failure-summary handling.
  - **Pre-v1.0 deep audit fixes**:
    - ``site_topology`` rejects occupied 6-rings around interior (111) atoms
      and expands slab images over the Gauss-reduced 2D basis (fixing skewed
      cells); periodic deduplication (``_deduplicate_points``,
      ``deduplicate_points_hemisphere_aware``, ``_cluster_equivalent_sites``)
      wraps multi-cell unwrapped coordinates; ``ligand_local_sites`` preserves
      symmetric 1×1 periodic bridges and ``drop_sites_near_catalog`` zeroes
      void normals; ``VoronoiGenerator`` uses ``query_ball_point`` fallback on
      >12-atom cages; ``site_voronoi`` requires both ridge endpoints to pass
      void gates; ``rolling_probe`` covers full 3-step openness reach;
      ``deposit_adatoms`` forwards ``binding_distance_threshold`` as
      ``void_max_distance``; and zero-caller wrappers
      (``save_multi_mol_saturation_results``, ``write_run_metadata``) were
      removed in favor of ``save_saturation_results`` / ``write_run_settings``.
    - ``_analytic_height_recovery`` projects oblique ``too_close`` shortfalls
      onto ``n_hat`` with clearance padding; ``_feasible_height_interval``
      evaluates nominal distances against the full substrate slice for
      ``max_closest_approach`` / ``max_initial_distance``;
      ``_DISSOCIATIVE_PAIR_CACHE`` keys on ``top_layer_tolerance`` for all
      generators; narrow-pore auto-void fallback stays consistent between
      enumeration and materialization; ``_apply_lateral_offset`` preserves
      tilted-slab normal projections; ``_pose_from_spec`` aligns frame
      resolution with ``_context_from_pose``; ``_recover_distance_failure``
      restores adsorbate coordinates on failure; dissociative support fallbacks
      project onto shared ``n_hat``; and covered-spec contact prefixes pass
      ``is_void``.
    - ``TorchSimCalculator.matches_setup`` and ``_scaler_key`` canonicalize
      bare ``"cuda"`` to ``"cuda:<current_device>"`` (preventing duplicate GPU
      MLIP reloads); ``estimate_parallel_relaxation_capacity`` captures
      TorchSim output and rejects non-positive probes; progressive OOM backoff
      steps geometrically (``0.5× -> 0.25× -> floor``) before pinning serial.
    - ``ComputationContext`` coerces field types in ``__post_init__`` so
      ``settings_hash()`` and ``from_flat_dict()`` round-trip identically;
      ``_min_feature_distances`` / ``cumulative_refit_training_set`` handle
      empty ``X_current``; ensemble ``_transfer_trust_gate`` compares against
      the deployable unweighted 4-member baseline; ``_attach_residual_uncertainty``
      filters non-finite anchors; ``_stratified_conformer_indices``,
      ``_greedy_farthest_fill``, ``select_candidates``, and
      ``select_candidates_batch_diverse`` harden ``NaN``/``±inf`` ordering; and
      ``_quat_to_half_rotmat_vec`` raises on zero-norm quaternions.
    - ``_joint_topology_check`` validates per-unit ``check_decomposition``
      whenever ``skip_topology_check=False`` (even when
      ``saturation_discard_topology_rearrangements=False``); ``_pose_com`` uses
      ``material_aware_pbc`` and MST unwrapping; Step 2+ slab energies fail fast
      on non-finite values; non-BO ``_relax_groups`` reports ``FilterFailure``
      on all-topology failures; bare slabs no longer emit spurious permanent-slab
      ``FixAtoms`` warnings; ``_read_molecules_csv`` strips UTF-8 BOMs;
      ``total_configs`` accounts for joint n-tuplet size; and ``validate_substrate``,
      ``ensure_slab_z_alignment``, ``check_desorption``,
      ``check_frozen_substrate_displacement``, ``_prepare_cached_local_pose``,
      and ASE slab relaxation reject non-finite coordinates/distances while
      ``prepare_substrate`` / ``create_slab_from_bulk`` validate inputs upfront.
    - Kaggle GPU CI scripts fail on dataset-readiness timeout, fix ``--dataset``
      defaults, drop unused ``--emit-outputs`` secret export, share redacted log
      dumping, recognize unextracted dataset archives, validate
      ``KAGGLE_API_TOKEN`` unconditionally, clear stale logs before download,
      guard ``owner/slug`` formatting, use ``TemporaryDirectory`` staging,
      validate NumPy via ``packaging``, and resolve ``conda`` via ``shutil.which``.
    - Additional pre-v1.0 hardening and consolidation:
      ``local_surface_normal`` preserves SO(3)-equivariant outward normals on
      non-planar 3D support pockets (recovering an additional outward 4-fold
      hollow on ``RUBTAK01``); ``drop_sites_near_catalog`` blocks only matching
      ``kind`` (voids no longer suppress exposed ligand wall sites);
      ``mic_nn_distances`` solves skewed 1-atom periodic cells exactly via the
      reduced basis and ``median_nn_or_fallback`` filters zero/non-finite
      spacings; ``_LIGAND_CONTEXT_CACHE`` preserves ``raw_unclustered`` /
      ``plugin_vertices`` and hashes ``tangent_basis``; Qhull wrappers narrow
      catches to ``QhullError``; ``build_wall_framework_setup`` rejects
      mismatched ``symbols`` length; ``allow_auto_void_relax`` matches resolved
      site-generator sources; ``_upright_contact_spec`` centers void poses at
      ``z_fraction=0.5``; ``_wall_cleared_bounds_from_frame`` anchors lifted
      plugin wall sites on ``support_plane_h`` and drops dead
      ``apply_anchor_floor=False`` branches; slab dissociative pairing uses
      ``_get_clustered_sites`` uniformly with MIC porous support normals;
      ``build_batch_placement_specs`` / ``enumerate_placement_specs`` guard
      zero/negative counts; ``transfer.py`` forwards ``is_penalty`` to
      ``base_fold``, scores ``transfer_oof_resid`` on ``active_eval``, and
      filters zero-norm/non-finite quaternion rows; ``_valid_positive_scaler``
      accepts NumPy numeric scalars; ``_batch_energies_to_numpy`` raises
      ``OptimizationError`` instead of swallowing conversion errors;
      ``TorchSimCalculator.calculate`` honors ``self._device`` when
      ``model.device is None``; ``joint_tuplet`` continues to ``fallback_cands``
      when ``non_anchor_cands`` is empty, propagates auto-relaxed
      ``SiteContext``, tries unfunded species on unspent budget, and preserves
      pose ``site_type`` labels in BO fallback tables; ``filters`` compiles
      reference fingerprints via shared ``compile_reference_fingerprint``,
      rejects single-atom non-finite coordinates, and tightens
      ``occupancy_sigma_scale`` on ``-inf``/``NaN``; ``surface_prep`` rejects
      non-finite cached ASE energies, ``NaN`` conformer diameters, and invalid
      numeric parameters; ``campaign_schema`` strips ``freeze_symbols``; and
      hot paths in ``site_classify``, ``site_topology``, ``site_coords``,
      ``acquisition``, ``symmetry``, and ``composite`` avoid redundant work.
    - Final pre-v1.0.0 audit fixes & complexity reduction:
      enforced neutral/untracked ``charge`` and ``spin`` on periodic (PBC)
      substrates while tracking them only on non-PBC nanoparticles and
      stripping inherited slab ``charge``/``spin`` from sliced n-tuplet
      fragments (preventing ``(n + 1)`` multiplication); unwrapped cluster-mode
      symmetry operations about box center ``0.5`` (fixing sites past the
      padded box radius) and lowered rotated-cluster alignment to ``>= 2``
      atoms; fixed prolate 3D rod misclassification as ``"flat"`` in
      ``_classify_molecule_shape``, coincident opposite-face site shell
      collapse in ``_nearest_shell_graph``, central-COM binder orientation,
      sheared 3D Voronoi voids via the reduced basis, auto-void
      ``symmetry_broken`` preservation, covered-slab dissociative
      stratification, blocked count-0 terrace lockout, dissociative pair window
      inversion, multi-atom porous overhead ceiling reduction, ``pose_cache``
      ``mat_type``/site-geometry/length guards, and ``slab_scratch.pbc``
      validation in clash descent; deduplicated TorchSim ``FixAtoms`` indices,
      released failed autobatchers before CUDA drain on OOM backoff, added
      ``cell_forces`` and output ``positions``/``cell`` finiteness checks,
      normalized ``_device_key`` case, validated 0D nanoparticle stress modes
      before model reloads, and guarded empty ``_relax_variant_batch``;
      short-circuited all-penalty BO transfer trust gating, validated finite
      ``mae_tolerance``/``min_similarity``, preserved ``None`` fractional
      coordinates and rejected all-null rich rows in ``PlacementRecord``,
      stopped step > 1 steric saturation stops from polluting
      ``failure_summary_out``, recorded ``FilterFailure`` on full topology
      rejection, fixed non-UMA TorchSim single-atom references, atomic
      ``run_metadata.json`` config replacement, CRLF log-line handling, YAML
      ``miller_indices: null``/``supercell: null`` handling, non-int filter
      prefix validation, and stale ``ERROR``/``CANCELLED`` + ``null``-username
      Kaggle CI guards; removed dead helpers and consolidated duplicated code
      and tests across the repository.
    - Additional pre-v1.0.0 audit hardening & LOC reduction:
      kept porous void adatoms at pore centers in ``deposit_adatoms`` (instead
      of shifting ``+adsorption_height`` along ``+z``), re-raised typed errors
      in ``_rank_alloy_variants``, rejected ``miller_indices``/``supercell`` when
      ``bulk_id`` is unset in ``prepare_substrate``, and guarded ``calc.results``
      being ``None`` and ``None`` relaxation fields in ``surface_prep``;
      enforced ``min_distance`` in ``mic_nn_distances`` widening/``n == 1``
      branches, preserved symmetry reduction on auto-void relaxation from
      ``source="no_sites"``, fixed ``_context_from_pose`` negative-``site_index``
      descriptors, skipped per-spec coverage SHA-256 rehashing in
      ``_pose_from_spec``, enabled the KDTree fast path for non-periodic
      ``ray_exposure_mask``, broke the ``site_coords``/``geometry`` circular
      import, and removed the unused ``z_abs_tolerance`` branch; preserved
      unconstrained ``frozen_reference`` force checks in
      ``_validate_relaxed_structure_common``, rejected ``spec_placeholder``
      rows in ``extract_features_from_dataset``, re-emitted non-``ConvergenceWarning``
      warnings during GP fitting, rejected empty ``EnsembleRegressor`` member
      lists and mismatched ``prior_recency`` lengths, fixed KDTree feature-dim
      rebuilding in ``_sigma_from_residual``, stopped blaming unfunded species
      for funded failures in multi-mol joint-tuplet saturation, unified
      FairChem single-atom backbone detection in ``calculate_reference_energies``,
      and included unit-count filtering in ``t_filtering``; fixed stale-log
      refusal, dataset concurrency serialization, redundant failure log-dump,
      and pytest ``-v`` OOM-line matching in Kaggle CI scripts; froze
      module-level default mappings with ``MappingProxyType`` and consolidated
      duplicated helpers, validators, and tests.
    - Pre-v1.0.0 deep bug, performance & complexity pass: rejected non-finite
      positions in ``count_adsorbate_connected_components`` and non-finite cell
      vectors in ``ensure_slab_z_alignment`` / ``slab_normal`` /
      ``_slab_ortho_basis``; validated ``substitute_alloy`` relaxation settings
      upfront, propagated 0D-nanoparticle ``ValueError`` unwrapped, and checked
      post-relax energy finiteness; expanded tilted-normal 2D-PBC height
      intervals on small slabs, fixed left-handed slab ``site=None`` pose
      replay, hashed ``site.tangent_basis`` in height cache keys, switched
      oblique ``too_far`` / ``contact_distance_too_large`` recovery to exact
      chord steps, widened dense non-PBC ``mic_nn_distances`` clusters,
      preserved ``symmetry_broken=True`` across ``source="no_sites"`` auto-void
      relaxation, and gated 2D-slab dissociative pairs on 3D MIC lengths;
      eliminated 1-ULP BO transfer trust-gate boundary disagreement, preserved
      ``bool`` lengthscale rejection, handled 0-row inputs across all 6
      surrogates, installed the PyTorch 2.13+ ``torch.jit.script`` shim before
      importing FairChem/TorchSim, fixed the ``_put_bounded_cache`` finalizer
      TOCTOU race, honored explicit ``batch_static(..., max_memory_padding=)``
      with ``config``, and rejected ``compute_stress=False`` models on
      ``cell_only`` / ``full`` modes in ``relax_structures_batched``; guarded
      empty groups in ``evaluate_composite_batch``, retained
      ``slots_by_molecule`` on sub-viable multi-mol joint-tuplet pools,
      populated per-molecule relaxation failures alongside winning species, and
      scaled auto BO pool caps by ``poses_per_eval``; fixed Kaggle CI
      self-destructing ``PYTEST_MARKER`` template replacement, truncated
      JSON/JSONL log parsing, whitespace-stdout ``stderr`` fallback,
      never-active stale-log downloads, and word-bounded dataset readiness
      polling. Consolidated ``assemble_joint_config_groups`` onto
      ``assemble_quota_joint_configs``, unified saturation step callbacks and
      ``omega_sort_key`` / ``freeze_ref`` / ``_normalize_molecules_input`` /
      ``_pack_f64_bytes`` / ``_build_periodic_images``, removed dead code
      (``_validate_distinct_bo_memories``, ``_train_surrogate_for_bo``,
      ``_predictor_atom_refs``, write-only
      ``_JointBOPackingState.fallback_positions``, unreachable
      ``not unique_sites`` branch, unused internal kwargs, redundant
      ``deepcopy``), and centralized placement epsilon constants.

### Performance

- SVD-free cached reduced PBC basis with BLAS matrix-form
  ``minimum_image_cartesian_delta`` (cached ``corr_norm_sq``), direct
  minimum-image nearest neighbours for small point sets, ``query_ball_tree``
  periodic pair matching, O(1) precomputed wall-near image shifts, shared
  ``k=6`` Voronoi queries, and batched ray-exposure queries in site detection.
- Upper-triangle MIC pairwise distances/unwrapping in ``filters``, vectorized
  ``query_ball_point`` in ``surface_prep/freeze.py``, zero-threshold dedup
  short-circuits in ``filters`` / ``conformers``, single shared
  ``_PoseMetricScaler`` in ``EnsembleRegressor``, O(1) masking in
  ``_greedy_farthest_fill``, and cached adsorbate fragments / hoisted neighbor
  tables and stubs in joint-tuplet workflows.
- BFS occupancy neighbour counts over a cached shell graph, incremental
  tuplet packing, direct tree-prediction uncertainty for random forests /
  extra trees, precomputed RDKit reference fingerprints in ``filter_results``
  and BO batches, precomputed read-only MIC correction tables, KDTree
  nearest-neighbor lookup in ``_min_feature_distances`` and large
  ``build_site_neighbor_table`` catalogs, vectorized COM MIC checks in
  ``workflow.composite``, reach-filtered 3D-PBC contact-frame expansion,
  single-variant alloy construction when ``calculator is None``, skipping
  redundant filter passes when already verified,
  bucketed ``max_atoms_to_try`` in ``batch_static``, pre-flight
  ``skip_existing`` short-circuiting before ``prepare_substrate``, vectorized
  simplex edge distances and direct ``support_positions`` emission in
  ``site_topology``, singleton-skipping openness rays and cached
  ``framework_radii`` / ``support_positions`` in ``rolling_probe``, hoisted
  reduced PBC bases in ``resolve_rigid_clash``, cached batch full-slab/dissociative
  pairs in pose materialization, precomputed array-level covalent ratios in
  lateral packing and BO occupancy scoring, and avoiding duplicate
  ``_SITE_CONTEXT_CACHE`` / rotated-box symmetry evaluations.
- Dropped the package's sole ``scipy.stats`` import in ``ml.bayesian.acquisition``
  via a masked ``_norm_pdf`` helper (also fixing deep-tail overflow warnings),
  cached slab/adsorbate radii on ``_PoseBatchCache`` / ``_SlabDistanceScratch``,
  reused ``periodic_accessibility_tree`` in ``ligand_local_sites``, skipped
  unused norms in ``_pbc_merge_pair_set`` and double ``_PoseMetricScaler``
  transforms in ``_attach_residual_uncertainty``, precomputed slab rescue
  clouds and avoided eager combined-slab stub copies in joint-tuplet packing,
  and skipped duplicate sizing/dedup/validation work in ``surface_prep``,
  ``filters``, and ``optimization``.

### Removed

- ``AdsorptionConfig`` fields ``placement_z_range``,
  ``placement_z_scale_by_covalent_radius``, ``stage1_steps``, ``stage2_steps``,
  ``optimize_isolated_sequentially``, ``saturation_autobatcher_reuse``,
  ``saturation_autobatcher_reuse_growth_atoms``, and
  ``saturation_autobatcher_reuse_growth_fraction`` (along with legacy
  ``_BO_RENAMED_KEYS`` / ``_REMOVED_CONFIG_KEYS`` migration tables).
- ``minimum_image_fractional_delta``, ``BO_CUMULATIVE_REFIT_WEIGHT_CAP_DEFAULT``,
  unused ``molecule`` / ``surface_id`` parameters of
  ``build_spec_features_geometry_aware``, ``write_run_metadata_from_out``,
  ``placement.cutoffs.clear_of_cutoff``, ``examples/compare_adaptive_grid_ab.py``,
  private ``_capped_prior_weights`` re-export from ``metalsurfer.ml.bayesian``,
  redundant ``clear_capacity`` parameter on ``clear_autobatcher_cache``, dead
  pre-0.7 ``initialize_state`` fallback, unused ``inv_cell`` / ``dot_min`` /
  ``local_tree`` / ``surface_type`` / ``slab`` internal parameters, and
  zero-caller shims (``overlap_penalty``, ``project_supported_anchor``,
  ``resolve_site_generator``, ``_com_height_from_frame``,
  ``_deduplicate_points_with_mapping``, and private binder wrappers in
  ``placement.orientation``).
- Redundant placement modules ``placement/site_wall_common.py``,
  ``placement/site_np.py``, and the 5-file ``placement/site_plugins/`` package
  (consolidated into ``placement/site_plugins.py``,
  ``placement/site_topology.py``, ``placement/site_coords.py``, and
  ``placement/site_rolling_probe.py`` with public re-exports preserved).

### Tests

- Edge-placement snapshots regenerated with exact pins plus
  ``tests/test_edge_snapshots_fresh.py`` (``slow``); stricter ``co2_mof`` GPU
  gate; dynamic signature-binding drift guards in
  ``tests/test_examples_scripts_api.py`` and ``tests/test_docs_drift.py``;
  ``python -m build && twine check dist/*`` verification in CI; and unit
  regression coverage across 3D-PBC multi-atom wall heights, Wigner-Seitz
  half-spans, staggered porous walls, ligand bridges, lateral-contact packing,
  joint-BO persistence, real PyTorch ``int32`` ``index_add_``, pure epistemic
  GP surrogates, and rotated ``O_h``/C1 cluster symmetry.
- Tightened 23 weak/loose assertions across ``tests/`` and ``tests/placement/``,
  closed 9 placement coverage gaps (azimuth/PBC clash descent, ``cutoffs``,
  ``spec_height_policy``, ``site_coords`` exposure masks, pose recovery,
  dissociative failure gates, ``tangent_basis`` orientation, mismatched PBC,
  and parallel ``rolling_probe`` determinism), added targeted regression tests
  for all audit fixes, and consolidated duplicated test fixtures and
  parametrized suites for a net LOC reduction.

## [0.11.0] - 2026-12-01

### Changed

- Optional positive config fields (``max_initial_distance``,
  ``voronoi_probe_radius``, ``autobatcher_max_memory_scaler``) and
  ``bo.ucb_kappa`` reject NaN and non-finite values, same as the other
  numeric checks.
- Choice allow-lists (``*_OPTIONS``) are derived from the field ``Literal``
  aliases. An unknown campaign kind uses the same ``must be a, b, or c``
  message as the other choice checks.
- ``SiteCandidateBatch`` no longer carries ``has_topology_atop`` or
  ``topology_median_nn``. Enumeration uses the plugin accessibility tree
  when the plugin built one.
- Model, task, device, dispersion, relaxation-step, and placement-z defaults
  are the shared constants in ``metalsurfer._numeric_defaults``. Quick CI
  and the PyPI publish test job install with ``pip install -e ".[dev]"``.
- Substrate helpers take ``substrate`` instead of ``slab`` as the
  substrate-parameter name: ``coerce_substrate``, ``finalize_substrate``,
  ``relax_substrate``, ``resize_substrate_for_molecule``,
  ``validate_substrate``, ``validate_substrate_conformer_sizing``, and
  ``auto_resize_substrate_for_molecule`` (breaking for keyword callers;
  positional callers are unaffected). ``prepare_substrate(slab=...)`` keeps
  its name — it selects the starting structure alongside ``slab_file``.
- ``finalize_substrate`` no longer requires ``material_type`` when a
  :class:`Substrate` is passed; it reads ``substrate.material_type``.
  ``material_type`` is still required for bare ``Atoms``, and a passed
  ``material_type`` must still match the Substrate's.
- ``bo.total_budget`` in Python or YAML configs is rejected with
  "renamed to 'total_batches' in 0.10.0" instead of a bare unknown-key error.
- ``remove_duplicate_conformers`` kwarg defaults now match the config fields
  they mirror (``distance_threshold`` 0.35 Å = ``rmsd_dedup_threshold``,
  ``energy_threshold`` 0.05 eV = ``energy_dedup_threshold``).
- Rolling-probe ``side_policy="external"`` on slab PBC now matches the shared
  side policy (no face filter) instead of behaving like ``positive``;
  ``external`` stays the nanoparticle COM-outward semantic.
- Shared numeric defaults live in ``metalsurfer._numeric_defaults``:
  ``BINDING_DISTANCE_THRESHOLD_DEFAULT_ANGSTROM``,
  ``MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM``,
  ``BO_TRANSFER_MIN_SIMILARITY_DEFAULT``,
  ``BO_TRANSFER_WEIGHT_CAP_DEFAULT``, ``BO_TRANSFER_TRUST_PATIENCE_DEFAULT``,
  ``ADAPTIVE_GRID_DEFAULT_SPACING``, ``ADAPTIVE_GRID_DEFAULT_REFINE_LEVELS``,
  ``ADAPTIVE_GRID_NMS_FRAMEWORK_SCALE``,
  ``AUTOBATCHER_MAX_MEMORY_PADDING_DEFAULT``,
  ``SATURATION_AUTOBATCHER_REUSE_GROWTH_ATOMS``,
  ``SATURATION_AUTOBATCHER_REUSE_GROWTH_FRACTION``,
  ``RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM``,
  ``ENERGY_DEDUP_THRESHOLD_DEFAULT_EV``, and ``DEFAULT_SLAB_TOP_VACUUM_ANG``.
  Config fields and helper kwarg defaults share one value per knob.
  Cumulative-refit library defaults stay
  ``BO_CUMULATIVE_REFIT_WEIGHT_CAP_DEFAULT`` (``0.5``) and
  ``BO_CUMULATIVE_REFIT_PROXIMITY_FLOOR_DEFAULT`` (``0.0``, aligned with
  ``bo.transfer.proximity_floor``).
- An empty adsorption campaign worklist emits a ``UserWarning`` only.
  Saturation still logs the same message with ``logger.warning``.
- Unknown campaign ``config:`` keys are reported together in one error, each
  with a close-match hint.
- Batched TorchSim relaxation (isolated molecules and slab+adsorbate) clears
  the CUDA cache before the first attempt. The out-of-memory retry still
  clears again after a failure.
- Delaunay and convex-hull failures are logged at debug from the shared Qhull
  wrapper.
- Nearest-neighbour MIC distances, the median fallback, and periodic
  accessibility trees live in ``site_coords``. Dissociative adjacent pairs and
  PBC dedup share one minimum-image pair helper. Similarity transfer and
  cumulative refit share one training round;
  :class:`TransferSurrogateResult` defaults every field except ``surrogate``.

### Removed

- Unused cell-frame helper ``shift_along_slab_normal`` (and its
  ``_shift_along_slab_normal`` re-export) with no production callers.
- The redundant ``material_type`` membership re-check inside
  ``validate_substrate``; ``require_atoms_pbc_matches_material`` performs the
  same validation.
- Private re-exports ``metalsurfer.ml.bayesian._align_to_columns`` and
  ``_transfer_trust_gate``. ``_capped_prior_weights`` stays importable.

### Fixed

- Saturation records a missing molecule reference and a failed conformer
  generation on ``failure_summary_out``. Both joint paths stop before the
  step when the conformer pack is missing. Joint Bayesian early exits return
  an empty ``BOTransferInfo``, and saturation stores the joint
  ``failure_summary``. A finished joint BO step with no ``transfer_info``
  raises, same as sequential BO.
- Joint-config unit tie-break uses ``require_saturation_activity``, so a
  missing activity is the same clear ``KeyError`` as the other Ω ranking.
- Voronoi neighbor classification labels a site ``hollow`` only when it has
  at least three supports. Fewer supports are ``bridge`` or ``atop``.
- ``build_transfer_surrogate(..., similarity_lengthscale=)`` defaults to
  ``4.0`` (``DEFAULT_BO_SIMILARITY_LENGTHSCALE``), matching
  ``BOTransferConfig``. Acquisition ``kappa`` and ``bo.ucb_kappa`` share
  ``DEFAULT_UCB_KAPPA`` (``1.96``).
- Porous atop injection assigns the centroid lift only after the
  degenerate-``None`` check, so the normal stays an ``ndarray``.
- ``run_saturation`` and ``run_saturation_bo`` docs require ``config``.
  ``surface_type`` still defaults to ``"manual"``.
- BO pool capacity is the ``workflow.shared`` binding of
  ``estimate_placement_spec_capacity``. Quick-suite patches follow that call.
- The MLIP setuptools pin is ``>=65,<81`` (81 dropped ``pkg_resources``),
  including CPU MLIP CI and the Kaggle runner. The coverage gate is
  ``fail_under`` in ``.coveragerc``.
- Slab MIC vectors in ``placement.geometry._mol_slab_pairwise_mic`` come from
  the shared ``minimum_image_cartesian_delta`` instead of a local
  ``ase.geometry.find_mic`` call, so all catalog MIC math shares one helper.
- Exposure (clearance monotonicity) is defined once in
  ``site_coords.clearance_monotonic_mask``; the adaptive-grid / rolling-probe
  KDTree backend and the pairwise periodic backend both feed it.
- The slab face-alignment test is one parameterized helper
  (``site_wall_near_common._side_policy_mask``, new ``dot_min`` kwarg);
  rolling-probe contact filtering passes its 0.35 threshold through it.
- The 1.35 contact scale in porous atop-injection coverage now reads
  ``CONTACT_COVALENT_SCALE_DEFAULT``.
- Ligand site offsets use the shared periodic delta, so a singular cell
  returns the Cartesian delta instead of raising ``LinAlgError``.

## [0.10.0] - 2026-11-11

### Changed

- ``material_type`` is required on ``Substrate`` (and YAML
  ``substrate.material_type``); it is removed from ``AdsorptionConfig``.
  ``SlabContainer`` / ``coerce_slab_container`` are renamed to ``Substrate`` /
  ``coerce_substrate`` (no alias). Campaign APIs take ``run_*(substrate=...)``
  instead of ``slab=``. Atoms PBC must match the declared type (slab ``TTF``,
  nanoparticle ``FFF``, porous ``TTT``); mismatches raise instead of rewriting
  PBC or inferring from vacuum gaps. Site enumeration, placement, filters, and
  clustering read ``atoms.get_pbc()`` after that check.
- Slab site paths explore the vacuum-richer face along ``a×b`` by default
  (``side_policy="positive"``). ``negative`` is the opposite face; ``all`` keeps
  both. Near-ties keep ``+a×b`` via ``SLAB_VACUUM_FACE_MARGIN_ANG``.
- Catalog MIC distances share ``metalsurfer._geom_pbc.mic_point_distance``.
- Adaptive-grid and rolling-probe engines share wall-near clearance / empty-
  result / exposure helpers in ``site_wall_near_common``.
- CPU parallelism defaults to ``n_jobs=-2`` (all but one CPU) everywhere:
  ``AdsorptionConfig``, site plugins / enumeration, Voronoi ridge enrich, and
  BO surrogate / transfer helpers share
  ``metalsurfer._numeric_defaults.DEFAULT_N_JOBS``. Workflow stages still
  forward ``config.n_jobs``; direct library calls without ``n_jobs`` now match
  that same default instead of sklearn-style ``-1`` or serial ``1``.
- ``bo.total_budget`` is now ``bo.total_batches``. It still counts acquisition
  batches after the initial random batch, not total evaluations. Existing
  Python and YAML configs that pass ``total_budget`` are rejected.
- Normal, sequential, and n-tuple screens share one stratified height-shell
  walk. Inside a shell the sample moves to the next site type, then the next
  spanned site, then the next azimuth; conformer is last. Under coverage the
  bucket is how many occupied sites of the same type lie within two
  neighbor-graph steps. Those counts are drawn equally, and ``site_type``
  still rotates inside a count. A covered short draw keeps one upright
  contact pose on the clearest open site of each type, including a clearance
  tie, then fills the rest by occupancy count. A bare surface keeps ``site_type`` buckets, with pores
  preferred. The catalog is not truncated for saturation or n-tuple budgets.
- Joint n-tuple partners use the same occupancy-count round-robin against
  sites already in the group. A ratio at or below the connectivity cutoff is
  a hard clash. Poses are consumed across groups, and the count rotation
  continues from one group to the next.
- Wall and dissociative heights use ``z_fraction`` 0.5, 0.7, and 0.9 as the
  covalent contact, the halfway point, and the van der Waals standoff. A short
  draw cycles those shells. Exposed step, vacancy, and nanoparticle-dent atoms
  within one metal–metal neighbour are meshed; a covered second layer is not.
  A preadsorbed ligand gets an atop site and bridges to nearby metal, and a
  short batch keeps about half its draws on the substrate.
- Clash, contact, and connectivity share one cutoff helper. Covalent radii
  gate bonds, adsorbate fusion, the mol–substrate crash floor, and contact
  counting (``contact_covalent_scale``, default 1.35). Van der Waals radii
  gate optional steric overlap only. A missing table entry is interpolated
  within the same period and warned once. Clash descent accepts a pose only
  when every pair is strictly outside the cutoff; the optimizer still aims
  0.0001 Å beyond it.
- ML placement schema **3.2** records ``contact_covalent_scale`` on
  ``ComputationContext``. ``contact_distance_threshold`` is removed.
- Lattice-image mapping and the rigid-pose family key each live in one helper.

### Fixed

- Support-plane anchors and placement heights use the Cartesian MIC of the
  coordinating atoms. Full-3D periodic dissociative pairs place fragment 2 on
  that image and gate on its length; slabs still gate on the in-plane part.
- Voronoi ridge samples follow the Cartesian minimum-image edge. Slab
  clustering measures the in-plane part of that same vector and still requires
  matching height along the slab normal.
- Symmetry orbit confirmation uses the Cartesian minimum image under the
  symmetry periodic-boundary flags. Cluster mode still does not fold
  site–site deltas. ``symmetry_equivalent_sites`` stores each member's
  ``xyz``.
- A rolling-probe hollow is kept only when the chosen image coordinates
  themselves lie inside the pair cutoff.
- Slab lateral recovery wraps fractional *a* and *b* and leaves fractional
  *c* unchanged, preserving height along ``a × b``. ``site_xy_frac_a/b``,
  including dissociative centroids, are those wrapped crystal fractions.
- Symmetry-orbit pruning stays on a clean single-molecule substrate. N-tuplet
  mode, coverage, and a broken substrate rebuild the full clustered catalog on
  the current atoms instead of reusing an earlier reduced set.
- Planar symmetry orbits keep sites with a slab-normal gap outside
  ``symmetry_tolerance`` distinct. The periodic site matcher includes
  cell-corner images.

### Removed

- Unused helpers with no production callers: ``nearest_site_ids``,
  ``site_context_for_occupied_surface``, ``_contact_atom_index``,
  ``_pairwise_contact_com_height``, ``site_footprint_clearances``,
  ``project_sites_to_support_plane``, ``is_top_layer_planar``, and the private
  CSV-coerce, SMILES-fingerprint, adsorbate-RMSD, and hull-outside helpers.

## [0.9.7] - 2026-10-29

### Added

- Opt-in UMA 1.2.1 checkpoints (`uma-s-1p2p1`, `uma-s-1p2p1-ft-d4rev`,
  `uma-s-1p2p1-ft-r2scan`) and ``dispersion="d3"``. The library default stays
  ``uma-s-1p2`` / ``oc25`` with dispersion off. D3 is TorchSim
  ``SumModel`` + DFT-D3(BJ) for base ``omat`` (PBE) and the r²SCAN fine-tune
  only. Heads that already include dispersion, including ``oc25``, reject it.
- ML placement schema **3.1** records ``dispersion`` on ``ComputationContext``
  so corrected and uncorrected runs do not share a context hash.

### Changed

- Pose dedup treats the same centered adsorbate geometry on another terrace
  site or periodic image as one pose. Atoms are matched per element with no
  rotation. Copies whose adsorption energies differ by at least
  ``energy_dedup_threshold`` stay separate.
- The ``mlip`` extra requires ``torch-sim-atomistic>=0.6.2`` and
  ``fairchem-core>=2.25`` so those checkpoints resolve. ``uma-s-1p1`` and
  ``uma-m-1p1`` reject ``oc22`` and ``oc25``, which those checkpoints do not
  have.

### Fixed

- The skip-desorption warning uses one message, so the filter pipeline and
  per-placement validation no longer disagree about which text is shown.

## [0.9.6] - 2026-10-19

### Changed

- Occupancy ignores adsorbate atoms more than 2 Å behind a site normal, so a
  ligand on the far side of a nanoparticle does not occupy the opposite face.
  Footprint clearance only ranks the sites that remain.
- Competitive multi-molecule n-tuplet funds each species' pure pack before
  mixed packs (largest-remainder shares); a short ``num_placements`` leaves
  mixtures unfunded instead of raising.
- ``commit_best_joint_config`` returns
  ``(pool_best, committed, ranked_group)`` so unbound steps can still log the
  Ω-best pack.
- Docs, ``CORE_SYSTEM_EXPLANATION.md``, and
  ``examples/water_oh_rutile_saturation.py`` match pure-first composition
  funding and the ``placement/pose/`` + ``ml/bayesian/`` package layout.

### Removed

- ``workflow.composite.evaluate_composite_commit`` (use
  ``evaluate_composite_batch``).

## [0.9.5] - 2026-10-02

### Changed

- Adsorbate–adsorbate disconnect, clash radii, and BO occupancy-sigma ratios
  share one covalent-radius lookup and **fail loud** when a tabulated radius
  is missing (no silent ``min_adsorbate_separation / 2`` floor).
- Ranking for single-unit and joint commits shares one helper
  (``joint_config_ranking_energy``); BO occupancy sigma inflation is shared
  between sequential and joint BO loops.
- ``scripts/oh_pt111_ntuple_saturation.py`` renamed to
  ``scripts/oh_pt111_ntuplet_saturation.py`` (matches n-tuplet naming).

### Removed

- `placement.occupancy.results_mutually_clear` (call
  ``filters.adsorbates_mutually_disconnected`` directly).

## [0.9.4] - 2026-10-02

### Changed

- **n-tuplet saturation** (`saturation_molecules_per_step > 1`) now screens
  joint configs of exactly *n* adsorbates relaxed together via TorchSim.
  There is no single-adsorbate MLIP screening pass and no partial-tuplet /
  single-winner fallback.
- Stored `energy_adsorption` for joint configs is **per molecule**
  (`E_ads_total / n`); composite totals remain on `energy_adslab` /
  `energy_adsorbate`. Stop and ranking use Ω_tuplet (equivalently Ω/n at
  default reservoir conditions).
- Workload autotune divides `num_placements`, `bo.initial_random`, and
  `bo.batch_size` by *n* (each eval is an n-body relax).
- Single-molecule BO in n-tuplet mode proposes joint configs from the
  single-site surrogate and records shared Ω/n labels per member site.
- Clash descent uses per-fixed-atom clearance scales (substrate: covalent
  radius sum; pre-adsorbed / packed adsorbates: `connectivity_multiplier` on
  the radius sum) and re-checks packs with the shared adsorbate disconnect
  gate. Exact n-tuplet packing rejects overlapping packs when clash descent
  is off.
- Competitive multi-molecule n-tuplet enumerates every species composition
  of size *n* and ranks packs by Ω_tuplet; joint BO with that combination
  raises.

### Added

- `workflow.joint_tuplet` for homogeneous and multi-molecule joint screening
  plus joint BO placement bias.
- `assemble_quota_joint_configs` / `evaluate_composite_batch` helpers in
  `workflow.composite`.
- `scripts/co_pt111_ntuplet_phases.py`: independent one-step high-*n* joint
  searches on the Gunasooriya & Saeys CO/Pt(111) coverage cells (site
  histograms and gap to the literature bridge:top ratio).

### Removed

- `scripts/co_pt111_ordered_coverages.py` (hand-seeded literature registries;
  superseded by the n-tuplet phase-discovery script above).
- `BOTransferConfig.occupancy_lengthscale` / `occupancy_floor` (BO sigma
  inflation beside occupied adsorbates now uses the shared connectivity
  covalent-sum ratio vs ``connectivity_multiplier``).
- `placement.geometry.check_adsorbate_separation` (adsorbate–adsorbate
  legality is ``filters.adsorbates_mutually_disconnected``).
