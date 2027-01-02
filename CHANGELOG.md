# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.12.0] - 2027-01-02

### Added

- **TorchSim 0.8+ native batched relaxation & precomputed reuse**: native
  batched `ts.optimize()` for substrate equilibration (`relax_substrate`),
  multi-variant `deposit_adatoms` (`relax_structures_batched`), and
  `TorchSimCalculator.from_precomputed` so relaxed structures reuse final
  energies and forces without a redundant model pass.
- **Per-system convergence tracking**: batched TorchSim relaxations evaluate
  per-system ionic and optional cell-force convergence against `fmax`, log
  unconverged structures, and propagate `converged` into `ScreeningResult` and
  CSV exports.
- **Charge & spin propagation**: `charge` and `spin` in `Atoms.info` are
  forwarded into `TorchSimCalculator` and `batch_static` (enforcing neutral
  periodic slabs while tracking charged/open-shell adsorbates and 0D
  nanoparticles), with ground-state Hund's-rule neutral-atom spins, triplet
  `O2`/`S2`, and `warn_once` fallback warnings for d/f-block ions, polyatomic
  complexes, and unmapped actinides.
- **Auditable outputs & config round-trips**: added `pack_size` to
  `ScreeningResult` (exported on multi-unit composite rows), canonical
  `AdsorptionConfig.to_dict()` / `AdsorptionConfig.from_dict()` (used by
  `run_metadata.json` with `placement_filter_set` and per-run/molecule
  `resolved_configs`, and `campaign_schema`), resume-time `context_hash`
  conflict rejection in `_select_molecules_for_processing`, and deterministic
  JSON serialization for `per_molecule_budgets` and `molecule_counts` in
  multi-molecule saturation CSVs.
- **Saturation site-base overrides & safety**: explicit `base_slab_for_sites` /
  `base_slab_for_sites_n` in saturation `process_kwargs`
  (`resolve_saturation_slab_refs` / `SaturationSlabRefs`), path-traversal and
  200-byte UTF-8 length validation (`validate_safe_path_label`) on
  `surface_type` and molecule labels (with 180-byte hash truncation in
  `saturation_molecule_label`), and `fmax <= max_force_convergence` config
  validation.
- **CI, packaging & release gates**: added `.github/workflows/slow.yml` for
  weekly/manual slow tests (edge-placement snapshot parity and porous/multi-unit
  checks), `.github/actions/quality-checks` (`ruff`, `mypy`, `vulture`),
  `.github/scripts/check_packaging_resolution.py` (wheel & `[mlip]` resolution
  checks in `ci.yml` and `publish-pypi.yml`), `twine check` packaging builds,
  and self-contained Kaggle GPU CI (`kaggle_run_kernel.py` +
  `kaggle_gpu_runner.template.py`) with `RUN_STAMP` verification and automatic
  kernel cancellation.

### Changed

- **Dependency & Python support**: upgraded `[mlip]` floors to `torch>=2.13`,
  `torch-sim-atomistic>=0.8.0`, `fairchem-core>=2.27` (with explicit DFT-D3
  `D3Parameters` loading via `_load_dftd3_parameters` /
  `METALSURFER_D3_PARAM_FILE`), and `fairchem-data-oc>=1.0.2`; widened core
  bounds to `numpy>=1.26,<3` and `rdkit>=2024.9`; extended support and CI to
  Python 3.12–3.14; updated GitHub Actions pins to Node 24 majors
  (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/cache@v6`).
- **Bayesian optimization & surrogates**: `bo.acquisition` now defaults to
  `"ei"` (with `bo.acquisition_xi=0.01`); auto-sized candidate pools cap at
  `max(2500, 4 * eval_budget * poses_per_eval)`; cross-step transfer uses a
  single upper-bound `weight_cap` (`0.35`) with antipodal-invariant
  `_PoseMetricScaler` similarity and `GroupKFold` OOF trust gating; GP
  surrogates use pure epistemic `ConstantKernel * Matern(nu=2.5)` with
  deterministic nugget `alpha=1e-4` (`0.25` on penalty rows) and auto-disabled
  default `bo.transfer`; `BaseForest` uncertainty uses `O(N)`-memory Welford
  streaming; and `_PoseMetricScaler` dropped the unused `quat_cols` parameter.
- **Placement, site detection & packing**:
  - `placement_x_range`, `placement_y_range`, and
    `flat_aromatic_parallel_fraction` now default to `None` (automatic scaling
    while honoring explicit values verbatim).
  - Monoatomic adsorbates collapse to a single `(tilt=0, az=0)` pose per
    `(site, z)`; asymmetric linear adsorbates sample both poles
    (`face_flip in (False, True)`); multi-binder non-aromatics cycle across all
    binders.
  - Slab topology merges cocircular right-triangle pairs into 4-fold hollows
    and detects chordless planar 6-rings (graphene / h-BN); 2D nanoflakes emit
    dual-face normals; `resize_substrate_for_molecule` expands porous 3D
    supercells alongside 2D slabs; and saturation freeze defaults to the full
    prepared covered substrate independently of the site cut.
  - Joint n-tuplet packing adds chemistry-agnostic non-bonded lateral-contact
    packing with `S² × S²` orientation diversity, persisting phase and motif
    state across joint-BO batches; `saturation_omega_shift` is applied linearly
    in energy space.
- **Package surface & metadata**: defaulted `surface_type` to `"default"`
  (replacing `"manual"` / `results_manual` with `results_default`) across all
  campaign, workflow, I/O, surface-prep, and YAML APIs; exported `Substrate` at
  top level with `TYPE_CHECKING` re-exports for lazy public symbols; added PEP
  639 license, `readme`, `[project.urls]`, and dynamic
  `metalsurfer._version.__version__` metadata in `pyproject.toml`; centralized
  numeric constants in `_numeric_defaults` and `placement._constants`; froze
  `SiteContext` and
  wrapped module default mappings / shell-graph caches in read-only views;
  serialized multi-molecule saturation `per_molecule_budgets` and
  `molecule_counts` CSV fields as deterministic sorted-key JSON (see
  *Auditable outputs & config round-trips* under *Added*); and
  routed all optional MLIP/D3 imports through `optimization/_deps.py`.
- **Surface prep defaults & artifacts**: raised `deposit_adatoms`'s default
  `min_adatom_separation` to `max(2.0 * r_cov, 1.5 * r_vdw)` so light adatoms
  (H, O, N) do not clash across adjacent fcc–hcp hollow sites; allowed
  `results_dir=None` on `create_slab_from_bulk`, `substitute_alloy`, and
  `deposit_adatoms`; updated `prepare_substrate` to write a single finalized
  reference artifact (with combined stem
  `clean_{host}_{guest}_{pct}_slab_{symbol}{adatom_pct}` when alloy and adatoms
  are combined); and aligned `ligand_local_sites` / `attach_ligand_sites`
  default `side_policy` to `"positive"`.
- **Metadata & rerun cleanup**: enforced strict RFC 8259 JSON in
  `run_metadata.json` (`allow_nan=False`, `TypeError` on non-JSON objects),
  preserved prior saturation `resolved_configs` when a binding campaign shares
  the same results directory, unified direct `save_saturation_results`
  `n_molecules` to unique species count (adding `n_saturation_runs`), pruned
  stale screening CSV rows via `save_summary_results(..., prune_keys=...)`, and
  added regex-scoped pruning of superseded generated placement/saturation XYZ
  and VASP files while preserving user DFT outputs.
- **Documentation & API reference**: reorganized Sphinx guides and API pages,
  split `architecture.rst` into a concise overview plus three focused deep-dives
  (`architecture_sites_placement`, `architecture_relaxation_bo`,
  `architecture_outputs`), converted `docs/api/config.rst` into compact
  4-column `list-table` references, and trimmed `CORE_SYSTEM_EXPLANATION.md`
  and `README.md` to eliminate cross-page duplication.
- **Test-suite & CI hygiene**: raised quick coverage gate to 95%, isolated
  reload-based `dependency_behavior` tests from `-m cpu`, marked the
  multi-thread barrier stress test `@pytest.mark.slow`, removed vestigial
  `integration`/`docs` markers, and replaced string-grep checks in
  `tests/test_gpu_runner.py` with behavioral execution tests.

### Fixed

- **PBC, symmetry & surface preparation**:
  - Projected partial-PBC `wrap_cartesian` orthogonally onto the periodic
    subspace (reconstructing 2D slabs from `slab_normal`), added 2D Gauss and
    3D Minkowski/Selling reduced periodic bases in `_geom_pbc`, and rejected
    non-finite or singular cells with `GeometryValidationError` across all
    material types.
  - Fixed `ensure_slab_z_alignment` vacuum/exposed-face handling on left-handed
    and `c`-face-straddling slabs, clarified left-handed diagnostics in
    `validate_substrate`, preserved attached calculators across z-shifts in
    `_anchor_atoms_bottom`, fixed `slab_vacuum_face_sign` /
    `identify_relaxable_surface_indices` on decorated/adatom slabs, applied MIC
    displacements and `[min, max]` overflow logging in `freeze.py`, and fixed porous `SymmetryAnalysisError` orbit
    merging, cluster-mode symmetry unwrapping, and rotated `O_h`/C1 cluster box
    alignment.
- **Site detection, pose height, recovery & dissociative placement**:
  - Enforced pre-adsorbate `min_initial_distance` and `reject_vdw_overlaps`
    (including void-interval vdW gap medians) and per-atom overhead ceilings
    with multi-image 3D-PBC expansion in `pose/height.py` (preventing wall
    tunneling in narrow/anisotropic pores), exact Wigner-Seitz half-spans,
    radius-subtracted porous wall normals, order-independent transitive
    union-find deduplication and both-endpoint ridge gating in `site_voronoi.py`,
    and probe-clearance / SO(3)-equivariant normals in `site_topology.py` and
    `site_rolling_probe.py`.
  - Deferred `insufficient_contact_atoms` to analytic downward-nudge recovery
    when `placement_distance_recovery=True` (including when starting at
    `com_lo`), restored pre-nudge origins when upward clash recovery overshoots
    into `too_far` so rigid clash descent still runs, raised porous contact
    shells above covalent contact floors before clipping to wall bounds,
    recorded zero-width `degenerate_families` in `pose/build.py`, preserved
    orientation diversity in `_working_set_pair_round_robin`, validated SMILES
    binder indices against conformer atom counts/symbols in `_marked_binders`,
    validated cell/numbers/positions once per spec on `_PoseBatchCache` hits,
    and fixed alkaline-earth `[Ra]` neutral spin multiplicity (`1`) and
    inverted-slab `identify_relaxable_surface_indices` peeling.
  - Stabilized dissociative `spec.site_index` against occupancy shifts via
    unfiltered bare-substrate pair indexing with wall-aware lateral occupancy,
    propagated actual `bridge`/`hollow` `site_type`, and widened the 2D-slab
    dissociative hollow-pair scale to `1.8 * mean_nn_sep` (capped at `3.2 Å`)
    so close-packed `fcc(111)`/`hcp(0001)` surfaces sample vertex-sharing
    `fcc–fcc`/`hcp–hcp` pairs alongside edge-sharing `fcc–hcp` pairs.
- **Optimization, ML/BO & workflows**:
  - Rejected non-canonical leading-zero CUDA device strings (e.g. `"cuda:007"`)
    in `_check_device` and canonicalized bare `"cuda"` to
    `"cuda:<current_device>"` via `_device_key` across calculator reuse and
    scaler caches, fixed `TorchSimCalculator.check_state` for falsy-zero
    `charge`/`spin` and PBC parity, aligned `TorchSimCalculator.implemented_properties`
    with `compute_stress` and defensively copied precomputed arrays, matched
    `D3DispersionModel` and `D3Parameters` float32 coercion for half-precision
    or `None` backbone dtypes, moved initial autobatcher construction inside
    progressive OOM backoff, preserved `stress`/`cell_forces` on zero-step
    batched relaxations, and hardened `torchsim_output_capture()` against
    `wandb`/stdio wrappers.
  - Filtered zero-weight rows consistently across surrogates/OOF, raised on
    negative or zero-sum sample weights, validated `precomputed_oof_residuals`
    (finite, `>= 2` entries, weight-aware RMS) without leaking ensemble-level
    residuals into individual `EnsembleRegressor` members, fit
    `_PoseMetricScaler` on the full candidate pool in `score_and_select`,
    eliminated transfer OOF anchor leakage and 1-ULP boundary disagreement, and
    fixed acquisition deep-tail overflow and `NaN`/`±inf` ordering.
  - Fixed `_grow_packed_group` dropping `next_phase` write-back during
    `n >= 3` round-robin packing, recorded fallback species slots in
    `screen_joint_tuplet_multi`, propagated per-run/molecule autotuned
    saturation `resolved_configs` into campaign persistence (preserving
    as-authored `config`), routed empty inline molecule
    lists to the same early exit as empty CSVs, warned on saturation CSV
    prune-key mismatches, rejected lean CSV rows missing `context_hash`, matched
    `PANDAS_NA_VALUES` case-sensitively so `"Na"` (sodium) is never treated as
    missing, and added `__reduce__` to custom exceptions for pickle round-trips.
  - Fixed `resize_substrate_for_molecule` raising `TypeError` instead of
    `AttributeError` on invalid non-`Substrate`/`Atoms` inputs.
  - Fixed `TorchSimCalculator.from_precomputed` stress attachment for wrappers
    without a `.compute_stress` attribute, and dropped non-finite stress on
    zero-step (`max_steps <= 0`) cell-force relaxations.
  - Normalized residual weights before `np.average` in
    `_attach_residual_uncertainty` to prevent float64 overflow on extreme
    weights, validated molecule names and SMILES when
    `run_campaign(..., skip_existing=False)` is called, and ignored non-finite
    cached TorchSim energies in `_compute_slab_energy`.
  - Narrowed `finalize_substrate`'s constraint guard to check specifically for
    `FixAtoms` (preserving non-`FixAtoms` constraints while still attaching
    default `FixAtoms` when absent), eliminated shared mutable ASE calculator
    aliasing across multi-variant relaxation, stamped `atoms.info["converged"]`
    on ASE prep relaxations, allowed multi-variant serial salvage on all-NaN
    batched ranking, normalized NumPy `frozen_indices_per_system` arrays safely
    in batched relaxation, and scaled `max_steps <= 0` static `(3, 3)` stresses
    to `CellFilter.unit` cell forces `-(volume / n_atoms) * stress`.
  - Decoupled `ACQUISITION_SIGMA_FLOOR` from per-candidate division in
    `_improvement_scores` (continuous EI/PI across `sigma > 0`), switched
    flat-aromatic parallel quota rounding to half-up
    `math.floor(n_desired * parallel_fraction + 0.5)`, added heavy-atom
    composition checks between conformers and SMILES in `orientation.py`,
    validated `Site.xyz` finiteness and `None`-margin PBC accessibility trees,
    added per-SMILES ASE fallback on batched reference length mismatch,
    triggered placement-fill diversity retry on `contact_families` bans,
    recorded `"packing_infeasible"` penalties for unpacked joint-BO anchors,
    and separated `"Optimization failures:"` from `validation_failures`.
  - Removed unreachable branches across `_logging.py`, `io_results.py`, and
    `workflow/shared.py` (`mypy --warn-unreachable` clean), flattened
    `_results_dir_lock` nesting, eliminated remaining `ruff` modernization and
    global-state smells, and decomposed all functions above McCabe complexity 19
    across `conformers`, `surface_prep`, `placement`, `ml/bayesian`, and
    `workflow`.
  - Fixed Kaggle GPU runner dependency resolution, signal/timeout kernel
    cancellation, stale-log guards, and auto-extracted `<dataset>/metalsurfer-src/`
    input layout detection.

### Performance

- Cached SVD-free reduced periodic bases, BLAS matrix-form MIC deltas,
  precomputed wall-near image shifts, BFS occupancy neighbor graphs, KDTree
  nearest-neighbor lookups, precomputed RDKit reference fingerprints, scalar
  `normalize_quaternion` fast path, shared read-only `Site.tangent_basis`
  arrays, pose-cache-backed `_build_slab_distance_scratch` slicing, cached
  slab rescue clouds and lateral pose covalent radii in joint n-tuplet packing,
  and deduplicated frozen-index sorting in batched optimization;
  vectorized simplex edge distances, rolling-probe contacts, and orbit
  connectivity; dropped the sole `scipy.stats` import via masked `_norm_pdf`;
  and added pre-flight `skip_existing` short-circuiting and zero-threshold
  dedup fast paths.

### Removed

- Legacy `AdsorptionConfig` fields (`placement_z_range`,
  `placement_z_scale_by_covalent_radius`, `stage1_steps`, `stage2_steps`,
  `optimize_isolated_sequentially`, `saturation_autobatcher_reuse*`,
  `adaptive_grid_*`, `voronoi_*`, `site_classification_method`,
  `planar_z_variance_threshold`), the `adaptive_grid` plugin,
  `site_generator="voronoi"` on slabs, `side_policy="external"`, legacy config
  migration tables, and obsolete `fairchem-core<=2.26` / TorchSim 0.7 shims.
- Redundant placement modules (`site_wall_near_common.py`, `site_np.py`,
  `site_adaptive_grid.py`, and the 10-file `site_plugins/` package consolidated
  into `site_plugins.py`, `site_topology.py`, `site_coords.py`, and
  `site_rolling_probe.py`), `examples/compare_adaptive_grid_ab.py`, and
  redundant public exports, shims, and internal fallbacks (`fold_bo_config`,
  `top_layer_indices_by_height`, `substrate_indices`, `load_molecules`,
  `results_dir_or_manual`, `save_single_molecule_results`, `pack_exact_tuplet`,
  `screen_joint_tuplet_homogeneous`, `assemble_joint_config_groups`,
  `estimate_conformer_count`, `atom_radii_for_symbols`, `_compute_inertia_tensor`,
  historical `site_coords` `_geom_pbc` underscore aliases, de-exported
  `get_hollow_sites_for_adatoms`, `_PoseMetricScaler` unnamed 8-D `ndarray`
  pose heuristic, `_LEAN_DEFAULT_HASH_TO_MATERIAL` fallback, duplicate
  `initial_surface_ref_z_abs` / `placement_index` CSV aliases, overlapping
  `run_metadata.json` `campaign_kind`/`mode` keys, unused `PlacementRecord` /
  `extract_features` / `placement_pose_from_features` / `ml.bayesian.types` /
  `ModelType` / `ei_scores` / `pi_scores` / `select_candidates` stack,
  `adsorbates_mutually_disconnected` / `min_interadsorbate_covalent_ratio` /
  `surface_symbols` filtering, `substitute_alloy(..., relax=...)` and redundant
  `surface_prep` re-exports (`coerce_substrate`, `accept_substrate_for_api`,
  `apply_material_pbc`, `compute_minimum_supercell`,
  `auto_resize_substrate_for_molecule`, `format_atom_index_ranges`,
  `max_frozen_substrate_displacement`), `Site.xy` /
  `Site.symmetry_equivalent_sites` / `with_symmetry`, `SiteContext.raw_unclustered`,
  `_span_ranked_clearances`, `_dedupe_same_height_specs`, `reset_warned_once` /
  `log_prefix_context`, `screening_run_result`,
  `placement.occupancy.filter_sites_by_occupancy`,
  `placement.geometry.framework_radii_from_symbols`, unused
  `resolve_rigid_clash` parameters (`fixed_pair_scales`, `rotate_azimuth`),
  and duplicate private constant re-exports in `placement._constants`).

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
