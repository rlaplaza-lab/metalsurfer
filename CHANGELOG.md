# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- ``AdsorptionConfig`` fields ``placement_z_range``,
  ``placement_z_scale_by_covalent_radius``, ``stage1_steps`` and
  ``stage2_steps``. Initial heights are solved from pairwise contact
  clearances, and TorchSim relaxation is a single pass controlled by
  ``relaxation_steps`` (default ``200``). Old keys raise an actionable
  migration error.
- ``minimum_image_fractional_delta``, ``BO_CUMULATIVE_REFIT_WEIGHT_CAP_DEFAULT``
  and the unused ``molecule`` / ``surface_id`` parameters of
  ``build_spec_features_geometry_aware``. The ML record schema is now ``4.0``.

### Changed

- ``bo.acquisition`` defaults to ``"ei"`` (was ``"pi"``), with a new
  ``bo.acquisition_xi`` (default ``0.01``) forwarded to EI and PI.
- Auto-sized BO candidate pools are capped at 2,500 specs (or four per BO
  evaluation, whichever is larger) when ``bo.candidate_pool_size`` is unset.
- Cross-step BO transfer uses a single ``weight_cap`` (``0.35``) and measures
  similarity with the antipodal-invariant ``_PoseMetricScaler`` metric, which
  tree and gradient-boosting surrogates now also use internally.
- Numerical literals across placement, site detection, BO and workflow paths
  are named constants in ``_numeric_defaults`` / ``placement._constants``;
  ``k_B`` uses the exact CODATA 2018 value.

### Fixed

- Wall-site pose heights no longer double-apply the lateral clearance lift,
  and void heights use exact closed-form intervals instead of bisection.
- Under coverage, chain and 3D adsorbates project their footprint across the
  long molecular axis (not the plate normal), so upright oleic acid no longer
  looks like a 10 Å disc that blocks every neighbour site.
- Penalty rows no longer leak into the transfer trust-gate MAE, residual
  spread floors, or best-observation recomputation; failed BO batches no
  longer crash in ``PlacementRecord.from_spec``.
- ``fairchem-core<=2.26`` on TorchSim 0.7 received no ``charge`` / ``spin``
  when ``Atoms.info`` omitted them; they now default to ``0`` per system.
- ``batch_static`` shares the progressive OOM backoff (halve the failed
  memory scaler, then fall back to ``max_n_atoms``) used by batched relaxation.

### Performance

- SVD-free cached reduced PBC basis, direct minimum-image nearest neighbours
  for small point sets, and batched ray-exposure queries in site detection.
- Occupancy neighbour counts run a BFS from occupied sites over a cached
  shell graph; tuplet packing appends incrementally.
- Random-forest / extra-trees uncertainty reads tree predictions directly.

### Tests

- Edge-placement snapshots regenerated from current code with exact pins, plus
  ``tests/test_edge_snapshots_fresh.py`` (``slow``) that fails when committed
  fixtures drift from what the code generates.
- Stricter ``co2_mof`` GPU gate (every start unique, one site per structure,
  best E_ads below −0.27 eV) and a deterministic ligand-pruning check.

## [0.12.0] - 2026-12-14

### Added

- Native TorchSim 0.7+ batched relaxation for substrate equilibration
  (``relax_substrate``) and single-batch multi-variant ``deposit_adatoms``
  (``relax_structures_batched``), plus ``TorchSimCalculator.from_precomputed``
  so relaxed structures reuse the optimizer's final energy and forces without
  an extra model pass.
- ``charge`` and ``spin`` forwarding from ``Atoms.info`` into
  ``TorchSimCalculator`` and ``batch_static`` (``ts.io.atoms_to_state`` +
  ``ts.static``), alongside a self-retiring ``fairchem-core<=2.26`` 2D-PBC
  compatibility bridge for TorchSim 0.7+.
- Saturation ``process_kwargs`` can set an explicit site-base cut via
  ``base_slab_for_sites_n`` or ``base_slab_for_sites``, resolved by
  ``resolve_saturation_slab_refs`` / ``SaturationSlabRefs``. Campaign helpers
  ``run_saturation`` and ``run_saturation_bo`` forward the same dict, and
  screening / joint paths accept optional ``base_slab_for_sites`` independently
  of the freeze reference.
- Path-traversal validation (``validate_safe_path_label``) for ``surface_type``
  and molecule labels across result directories and campaign outputs.
- Scheduled/manual ``slow`` pytest workflow (``.github/workflows/slow.yml``)
  for porous-catalog and edge-chemistry coverage, plus a ``vulture`` dead-code
  gate in ``.github/workflows/ci.yml``.

### Changed

- Upgraded MLIP dependency to ``torch-sim-atomistic>=0.7.0`` and widened NumPy
  compatibility to ``numpy>=1.26,<2.5``.
- Consolidated ``metalsurfer.optimization`` around native ``ts.optimize()``
  (``InFlightAutoBatcher``), ``ts.static(..., autobatcher=BinningAutoBatcher)``,
  ``ts.constraints.FixAtoms``, ``TorchSimCalculator(Calculator)``, and a
  unified ``(model_id, device, padding)`` memory-scaler cache.
- ``resize_substrate_for_molecule`` now performs material-aware 3D supercell
  expansion for ``porous`` frameworks alongside 2D in-plane expansion for
  ``slab`` substrates.
- ``(100)`` square-lattice slab topology merges cocircular right-triangle pairs
  into 4-fold hollows (``hollow_order == 4``) while suppressing shared diagonal
  pseudo-bridges.
- Porous wall-site occupancy uses a bounded overhead adsorption column that
  tapers continuously to 3D Euclidean MIC distance across pore cavities, while
  void sites use 3D Euclidean MIC distance directly.
- Saturation freeze defaults to the full prepared covered substrate
  (``FixAtoms`` on that structure). The site cut is independent and defaults
  to the full prepared substrate (bare-slab parity). Passing only
  ``base_slab_for_frozen`` still sets both roles (adsorption-style dual use).

### Fixed

- Primitive ``1×1`` and ``1×2`` periodic slabs preserve cross-boundary bridge
  and hollow motifs and exact vacuum-outward slab normals during topology
  enumeration.
- Rolling-probe wall-site enumeration breaks equal-skin contact ties by outward
  void openness and projects heteronuclear 2-atom bridges onto their MIC bond
  midpoint before radius NMS.
- ``should_keep_opposing_normals`` restricts two-sided support retention to 3D
  porous frameworks and two-sided 2D slab policies (``"all"``, ``"external"``),
  preventing duplicate opposing atops on 0D nanoparticles.
- Periodic ``wrap_fractional`` snaps ``1 - ε`` boundary roundoff canonically
  into ``[0, 1)``.
- Pre-adsorbed permanent suffix atoms are no longer treated as surface when
  an explicit site-base cut is provided, so occupancy and dissociative hollow
  pairs recover on covered slabs.
- Dissociative placement logs a clearer error when hollow site pairs are
  empty, pointing at a likely wrong site-base cut.
- Pose height-interval cache skips ligand-suffix slabs so growing coverage
  cannot reuse stale ``com_lo``/``com_nominal``/``com_hi``.
- Degenerate ``site.normal`` orients and lifts along the same slab outward
  normal (tilted slabs no longer mix +z orientation with a tilted lift).
- ``extract_features_from_dataset`` keeps ``X`` on ``df.index`` so label-aligned
  joins with ``y`` cannot silently mispair rows.
- Transfer OOF trust gating recomputes prior weights from each fold's train
  anchors only (no held-out feature leakage into ``transfer_mae``).
- ``prepare_substrate(top_layer_tolerance=...)`` threads the override into
  alloy substitution and adatom deposition, not only finalize.
- Unreadable existing results CSVs raise instead of being treated as missing
  and overwritten.
- Site classify no longer overwrites plugin/Voronoi labels from raw support
  counts; RDKit parse treats only ``MolFromSmiles is None`` as unparseable.
- Cumulative-refit ``proximity_floor`` default matches
  ``bo.transfer.proximity_floor`` (``0.0``).

### Removed

- Obsolete ``AdsorptionConfig`` fields ``optimize_isolated_sequentially``,
  ``saturation_autobatcher_reuse``,
  ``saturation_autobatcher_reuse_growth_atoms``, and
  ``saturation_autobatcher_reuse_growth_fraction`` (with actionable
  ``"removed in 0.12.0"`` diagnostics in Python and YAML campaigns).
- Unused ``write_run_metadata_from_out`` helper and the unreachable saturation
  stop branch that claimed Ω ≥ 0 after a non-empty commit.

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
