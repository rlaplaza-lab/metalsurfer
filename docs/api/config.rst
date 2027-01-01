Configuration
=============

For workflow context see :doc:`../guides/quickstart`, :doc:`../guides/configuration`,
and :doc:`../guides/surface_engineering`.

.. py:class:: metalsurfer.AdsorptionConfig

   Configuration for adsorption screening, Bayesian search, and saturation.
   Primary knobs: ``model_name``, ``num_conformers``, and ``num_placements``.
   Select BO mode via ``run_*_bo`` (or YAML ``campaign: adsorption_bo`` /
   ``saturation_bo``); nested ``bo`` (:class:`~metalsurfer.BOConfig`) /
   ``bo.transfer`` hold hyperparameters only (flat ``bo_*`` keys are rejected).
   See the tables below and :doc:`../guides/configuration` (source:
   ``metalsurfer.config``).

Field reference
---------------

Every attribute on :class:`~metalsurfer.AdsorptionConfig`,
:class:`~metalsurfer.BOConfig`, and :class:`~metalsurfer.BOTransferConfig` is
documented below by pipeline stage.

Substrate-related settings
~~~~~~~~~~~~~~~~~~~~~~~~~~

``material_type`` is set on the substrate (:doc:`surface_prep`), not on
:class:`~metalsurfer.AdsorptionConfig`.

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``top_layer_tolerance``
     - ``float``
     - ``0.5``
     - Surface-normal thickness (Å) for the ``topology`` slab plugin and for
       ``relax_top_layer=True`` surface-layer clustering during prep.
   * - ``symmetry_tolerance``
     - ``float``
     - ``0.1``
     - Spglib distance tolerance (Å) for reducing crystallographically
       equivalent sites after geometric clustering (molecular sampling only).
   * - ``min_pbc_image_separation``
     - ``float``
     - ``8.0``
     - Minimum periodic-image separation (Å) enforced by
       :func:`~metalsurfer.surface_prep.resize_substrate_for_molecule` and
       :func:`~metalsurfer.surface_prep.validate_substrate`.
   * - ``vacuum_box_size``
     - ``float``
     - ``20.0``
     - Cubic cell edge length (Å) for isolated conformer generation and
       gas-phase reference energy calculations.
   * - ``slab_relaxation_mode``
     - ``Literal``
     - ``"ionic_only"``
     - Prep relaxation mode in :func:`~metalsurfer.surface_prep.prepare_substrate`:
       ``"none"``, ``"ionic_only"``, ``"cell_only"``, or ``"full"`` (cell modes
       require stress and are rejected on 0D nanoparticles).
   * - ``slab_relaxation_optimizer``
     - ``Literal``
     - ``"lbfgs"``
     - Prep relaxation optimizer: ``"lbfgs"``, ``"bfgs"``, or ``"fire"``.
   * - ``slab_relaxation_fmax``
     - ``float | None``
     - ``None``
     - Prep force convergence threshold (eV/Å); ``None`` falls back to ``fmax``.
       Not subject to the placement ``fmax <= max_force_convergence`` check.
   * - ``slab_relaxation_steps``
     - ``int``
     - ``200``
     - Maximum optimizer steps for prep-time slab relaxation.

Conformers
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``num_conformers``
     - ``int``
     - ``10``
     - Number of distinct 3D conformers generated per SMILES before placement.
   * - ``conformer_weighting``
     - ``Literal``
     - ``"boltzmann"``
     - Deterministic conformer prior (``"uniform"`` or ``"boltzmann"``); falls
       back to uniform with a warning when conformer energies are unavailable.
   * - ``boltzmann_temperature``
     - ``float``
     - ``300.0``
     - Weighting temperature (K) for ``conformer_weighting="boltzmann"``
       (deterministic slot allocation, not a stochastic pre-filter).

Site detection
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``site_generator``
     - ``Literal``
     - ``"auto"``
     - Site plugin: ``"auto"``, ``"rolling_probe"``, ``"voronoi"`` (porous
       only), or ``"topology"`` (slab / nanoparticle only).
   * - ``site_probe_radius``
     - ``float``
     - ``1.0``
     - Rolling probe radius (Å) outside each atom's covalent radius; also sets
       the minimum clearance floor for ``topology`` and auto porous voids.
   * - ``site_contact_tolerance``
     - ``float``
     - ``0.12``
     - Co-tangency shell tolerance (Å) for support-shell completion in
       ``rolling_probe`` (merges 4-fold and higher-order hollows).
   * - ``site_include_voids``
     - ``bool``
     - ``True``
     - On porous frameworks with ``site_generator="auto"``, include 3D Voronoi
       pore centres alongside ``rolling_probe`` wall sites.
   * - ``site_void_min_clearance``
     - ``float | None``
     - ``None``
     - Minimum radius-subtracted clearance (Å) for porous Voronoi voids;
       ``None`` adapts to adsorbate size (``1.5`` Å standalone fallback).
   * - ``side_policy``
     - ``Literal``
     - ``"positive"``
     - 2D slab face filter (``"all"``, ``"positive"``, ``"negative"``);
       ``"positive"`` keeps the vacuum-richer face. Ignored on 0D/3D.
   * - ``site_equivalence_tolerance``
     - ``float``
     - ``0.05``
     - Shortest-periodic-distance tolerance (Å) for fingerprint-aware
       deduplication of raw sites (shared across molecular, dissociative, and
       adatom workflows).

Placement generation
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``num_placements``
     - ``int | None``
     - ``None``
     - Target placements per molecule (non-BO); ``None`` autotunes from GPU
       memory probing (set explicitly on CPU).
   * - ``placement_x_range``
     - ``tuple[float, float] | None``
     - ``None``
     - In-plane *x* salvage box (Å) for clash descent and XY recovery; ``None``
       auto-scales to ``±max(0.5 Å, r_footprint)`` (``(-0.5, 0.5)`` for XY).
   * - ``placement_y_range``
     - ``tuple[float, float] | None``
     - ``None``
     - In-plane *y* salvage box (Å) for clash descent and XY recovery; ``None``
       auto-scales to ``±max(0.5 Å, r_footprint)`` (``(-0.5, 0.5)`` for XY).
   * - ``placement_distance_recovery``
     - ``bool``
     - ``True``
     - Attempt analytic height nudge and clash descent (or discrete XY jitter)
       on initial distance/contact/vdW failures; ``False`` is binary reject.
   * - ``placement_clash_descent``
     - ``bool``
     - ``True``
     - Rigid-body overlap descent during recovery and n-tuplet packing; uses
       ``min_initial_distance`` with ``min_contact_ratio`` (substrate) and
       ``connectivity_multiplier`` (adsorbate–adsorbate), plus vdW if enabled.
   * - ``flat_aromatic_parallel_fraction``
     - ``float | None``
     - ``None``
     - Explicit parallel fraction in ``[0, 1]`` for flat aromatics; ``None``
       defers to ``adaptive_parallel_fraction`` (or ``0.5`` when disabled).
   * - ``adaptive_parallel_fraction``
     - ``bool``
     - ``True``
     - Molecule-aware parallel fraction estimate when
       ``flat_aromatic_parallel_fraction`` is ``None``.
   * - ``placement_filter``
     - ``Callable | None``
     - ``None``
     - Optional callback ``Callable[[PlacementSpec], bool]`` receiving a
       :class:`~metalsurfer.models.PlacementSpec`; return ``False`` to skip.
   * - ``placement_retry_enabled``
     - ``bool``
     - ``True``
     - Run one diversity retry round when the first fill pass falls short,
       excluding failed-spec keys, bad-height siblings, and failed pose families.
   * - ``placement_retry_oversample_max``
     - ``float``
     - ``2.0``
     - Cap (``>= 1.0``) on specs requested for one-shot fill as a multiple of
       ``num_placements`` (stops early once the target is met).
   * - ``placement_fill_clamp_to_capacity``
     - ``bool``
     - ``True``
     - Clamp the effective placement target to the enumerable occupancy-pruned
       spec capacity.
   * - ``n_jobs``
     - ``int``
     - ``-2``
     - Global joblib-style CPU parallelism (``1`` serial, ``-1`` all CPUs,
       ``-2`` all but one; nonzero; shared ``DEFAULT_N_JOBS`` across site
       discovery, materialization, and BO surrogates).
   * - ``placement_materialize_workers``
     - ``int | None``
     - ``None``
     - Thread-pool override (joblib-style nonzero ``int``) for placement
       materialization (``generate_placements_from_specs`` /
       ``resolve_materialize_workers``); ``None`` inherits ``n_jobs``.

Initial placement validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``min_initial_distance``
     - ``float``
     - ``1.5``
     - Absolute distance floor (Å) on both mol–substrate and pre-adsorbed /
       co-packed adsorbate–adsorbate pairs (combined via ``max`` with
       ``min_contact_ratio`` for substrate and ``connectivity_multiplier`` for
       adsorbates; limits light atoms like H).
   * - ``min_adsorbate_separation``
     - ``float``
     - ``1.5``
     - In-plane occupancy clearance (Å) for pruning site anchors near existing
       adsorbates under coverage (atoms >2 Å behind the site are ignored).
   * - ``occupancy_use_footprint``
     - ``bool``
     - ``True``
     - Rank surviving sites under coverage by lateral footprint clearance
       (ranking only; does not prune sites).
   * - ``occupancy_footprint_scale``
     - ``float``
     - ``0.85``
     - Scale in ``(0, 2]`` on the incoming in-plane footprint radius used for
       coverage ranking and clash-descent lateral bounds.
   * - ``min_contact_ratio``
     - ``float``
     - ``0.8``
     - Covalent crash floor in ``[0.5, 1.2]`` on mol–substrate pairs
       (``d <= ratio * (r_i + r_j)``, raised to ``min_initial_distance``).
   * - ``max_initial_distance``
     - ``float | None``
     - ``None``
     - Optional upper bound (Å) on initial adsorbate–surface distance.
   * - ``strict_initial_placement``
     - ``bool``
     - ``False``
     - Enable the contact-quality gate (``max_closest_approach`` and
       ``min_contact_atoms`` within ``contact_covalent_scale``).
   * - ``reject_vdw_overlaps``
     - ``bool``
     - ``False``
     - Reject mol–substrate, pre-adsorbed, and co-packed adsorbate–adsorbate
       pairs with ``d <= vdw_overlap_scale * (R_i + R_j)`` on tabulated van der
       Waals radii; independent of ``strict_initial_placement``.
   * - ``vdw_overlap_scale``
     - ``float``
     - ``1.0``
     - Multiplier on summed tabulated van der Waals radii when
       ``reject_vdw_overlaps=True`` (not multiplied by
       ``connectivity_multiplier``).
   * - ``max_closest_approach``
     - ``float``
     - ``3.0``
     - Upper bound (Å) on closest adsorbate–surface distance when contact
       quality is enabled (must be ``>= min_initial_distance``).
   * - ``min_contact_atoms``
     - ``int``
     - ``1``
     - Minimum adsorbate atoms in covalent contact with the surface under
       contact-quality checks.
   * - ``contact_covalent_scale``
     - ``float``
     - ``1.35``
     - Scale in ``[0.5, 2.0]`` on summed covalent radii for counting an
       adsorbate atom as in surface contact.
   * - ``require_multiple_contact``
     - ``bool``
     - ``False``
     - Enable contact quality requiring ``>= max(2, min_contact_atoms)``
       contacting atoms with bounded contact-distance spread.

Relaxation and MLIP
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``model_name``
     - ``str``
     - ``"uma-s-1p2"``
     - FairChem/UMA model identifier (or local checkpoint path) passed to
       TorchSim for energy and force evaluation.
   * - ``task_name``
     - ``str``
     - ``"oc25"``
     - UMA task head; ``"oc22"`` / ``"oc25"`` require 1.2+ checkpoints,
       ``uma-s-1p2p1-ft-d4rev`` requires ``"omol"``, and
       ``uma-s-1p2p1-ft-r2scan`` requires ``"omat"``.
   * - ``dispersion``
     - ``Literal``
     - ``"none"``
     - Optional TorchSim DFT-D3(BJ) via ``SumModel`` (``"none"`` or ``"d3"``);
       ``"d3"`` is allowed only on base UMA ``omat`` (PBE) and
       ``uma-s-1p2p1-ft-r2scan`` (r²SCAN). Set ``METALSURFER_D3_PARAM_FILE``
       offline.
   * - ``device``
     - ``str``
     - ``"cuda"``
     - Compute device: ``"cpu"``, ``"cuda"``, or ``"cuda:<int>"``. On CPU,
       set ``num_placements`` / BO batch sizes explicitly.
   * - ``fmax``
     - ``float``
     - ``0.05``
     - Force convergence threshold (eV/Å) for placement and reference
       relaxations; must be ``<= max_force_convergence``.
   * - ``relaxation_steps``
     - ``int``
     - ``200``
     - Maximum TorchSim optimization steps for adsorbate–slab relaxations.
   * - ``reference_optimization_steps``
     - ``int``
     - ``100``
     - Maximum optimizer steps for isolated gas-phase reference molecules.
   * - ``ts_optimizer``
     - ``Literal``
     - ``"fire"``
     - TorchSim optimizer for MLIP relaxation: ``"fire"``, ``"lbfgs"``, or
       ``"bfgs"``.
   * - ``steps_between_swaps``
     - ``int``
     - ``5``
     - Step interval at which TorchSim's ``InFlightAutoBatcher`` checks
       convergence and swaps finished systems.
   * - ``autobatcher_max_memory_padding``
     - ``float``
     - ``0.5``
     - GPU memory headroom fraction in ``[0.1, 1.0]`` during parallel batch
       capacity probing.
   * - ``autobatcher_max_memory_scaler``
     - ``float | None``
     - ``None``
     - Optional positive TorchSim memory-scaler override (skips probing); when
       ``None``, the probed scaler is cached across later BO / saturation steps.
   * - ``autobatcher_max_atoms_to_try``
     - ``int | None``
     - ``None``
     - Optional atom-count cap for TorchSim memory probes; ``None`` computes a
       conservative per-call cap.

Post-relaxation validation
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``min_interatomic_distance``
     - ``float``
     - ``0.5``
     - Post-relaxation clash filter (Å): reject structures with any pair closer
       than this distance.
   * - ``max_force_convergence``
     - ``float``
     - ``0.05``
     - Reject relaxed structures whose max force exceeds this threshold (eV/Å);
       must be ``>= fmax``.
   * - ``binding_distance_threshold``
     - ``float``
     - ``4.0``
     - Post-relaxation desorption cutoff (Å): reject if minimum
       adsorbate–surface distance exceeds this value (unless
       ``skip_desorption_check=True``).
   * - ``skip_desorption_check``
     - ``bool``
     - ``False``
     - Disable the post-relaxation adsorbate–surface desorption check.
   * - ``enable_dissociative_placement``
     - ``bool``
     - ``False``
     - Enable dissociative hollow/bridge site-pair placements for homonuclear
       diatomics (e.g. H₂ → 2H); usually paired with
       ``skip_topology_check=True``.
   * - ``skip_topology_check``
     - ``bool``
     - ``False``
     - Disable post-relaxation molecular connectivity / decomposition checks so
       fragmented adsorbates can survive (does not enable dissociative
       placement by itself).
   * - ``connectivity_multiplier``
     - ``float``
     - ``1.3``
     - Covalent-contact multiplier: bonded when ``d <= multiplier * (r_i + r_j)``
       (adsorbate–adsorbate fusion also enforces ``min_initial_distance``).
       Shared by intramolecular connectivity, clash descent, n-tuplet packing,
       and occupancy sigma.
   * - ``max_adsorption_energy``
     - ``float``
     - ``5.0``
     - Reject configurations with adsorption energy above this cap (eV).

Deduplication
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``energy_dedup_threshold``
     - ``float``
     - ``0.05``
     - Energy window (eV) within which surviving placements are compared for
       structural deduplication (lowest energy wins).
   * - ``rmsd_dedup_threshold``
     - ``float``
     - ``0.35``
     - Centred local-pose RMSD cutoff (Å) for deduplicating trailing adsorbates
       within ``energy_dedup_threshold`` (heavy atoms only when ``>= 2``;
       coordination distances for monoatomics) and gas-phase Kabsch conformer
       dedup.

Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~

Used by :func:`~metalsurfer.run_adsorption_bo` and
:func:`~metalsurfer.run_saturation_bo` (and YAML ``campaign: adsorption_bo`` /
``saturation_bo``). Flat ``bo_*`` / ``bo_transfer_*`` keys are rejected.

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``bo``
     - :class:`~metalsurfer.BOConfig`
     - ``BOConfig()``
     - Nested Bayesian hyperparameters (``config.bo.*`` in Python; nested
       ``bo:`` block in YAML).
   * - ``bo.transfer``
     - :class:`~metalsurfer.BOTransferConfig`
     - ``BOTransferConfig()``
     - Nested cross-step transfer hyperparameters for ``run_saturation_bo``
       (auto-disabled when omitted with ``surrogate="gaussian_process"``).
   * - ``bo.initial_random``
     - ``int | None``
     - ``None``
     - Initial random-batch evaluations before surrogate-guided acquisition;
       ``None`` autotunes to GPU parallel capacity.
   * - ``bo.initial_sampling``
     - ``Literal``
     - ``"spread_xyz"``
     - Initial batch selection strategy: ``"random"``, ``"spread"``,
       ``"spread_xyz"`` (farthest-point on Cartesian COM), or ``"stratified"``.
   * - ``bo.batch_size``
     - ``int | None``
     - ``None``
     - Placements per acquisition batch after initial random; ``None``
       autotunes to GPU capacity.
   * - ``bo.total_batches``
     - ``int``
     - ``18``
     - Number of acquisition batches after initial random (total evaluations =
       ``bo.initial_random + bo.total_batches * bo.batch_size``; see
       :func:`~metalsurfer.config.resolved_bo_eval_budget`).
   * - ``bo.ucb_kappa``
     - ``float``
     - ``1.96``
     - Non-negative exploration weight for ``"lcb"`` acquisition only (ignored
       for ``"ei"`` and ``"pi"``).
   * - ``bo.acquisition``
     - ``Literal``
     - ``"ei"``
     - Acquisition function: ``"lcb"`` (lower confidence bound), ``"ei"``
       (expected improvement), or ``"pi"`` (probability of improvement).
   * - ``bo.acquisition_xi``
     - ``float``
     - ``0.01``
     - Non-negative exploration jitter (eV) for ``"ei"`` and ``"pi"`` (ignored
       for ``"lcb"``).
   * - ``bo.surrogate``
     - ``Literal``
     - ``"gradient_boost"``
     - Surrogate model: ``"random_forest"``, ``"extra_trees"``,
       ``"gradient_boost"``, ``"ridge"``, ``"gaussian_process"`` (no sample
       weights / transfer), or ``"ensemble"``.
   * - ``bo.n_estimators``
     - ``int``
     - ``100``
     - Trees / boosting iterations for tree-based surrogates and ensemble
       members (ignored by ``"ridge"`` and ``"gaussian_process"``).
   * - ``bo.candidate_pool_size``
     - ``int | None``
     - ``None``
     - Cap on unexecuted candidate specs per acquisition step; ``None`` caps at
       ``max(2500, 4 * resolved_bo_eval_budget * poses_per_eval)``.
   * - ``bo.include_failure_negatives``
     - ``bool``
     - ``True``
     - Train the surrogate on failed placements using penalty energies so BO
       avoids bad regions.
   * - ``bo.failure_penalty_default``
     - ``float``
     - ``10.0``
     - Default penalty energy (eV) for failed placements when
       ``bo.include_failure_negatives=True``.
   * - ``bo.failure_penalty_overrides``
     - ``dict[str, float]``
     - ``{"generation": 18.0, "optimization": 20.0, "validation": 14.0, "energy_cap": 12.0, "filter": 11.0}``
     - Stage- or reason-specific failure penalty energies (eV) overriding
       ``bo.failure_penalty_default``.
   * - ``bo.transfer.enabled``
     - ``bool``
     - ``True``
     - Reuse prior saturation-step observations in ``run_saturation_bo``
       (requires a transfer-capable surrogate; raises if forced on GP).
   * - ``bo.transfer.mode``
     - ``Literal``
     - ``"weighted"``
     - Transfer strategy: ``"weighted"`` (downweighted prior rows) or
       ``"cumulative_refit"`` (proximity-weighted union refit).
   * - ``bo.transfer.min_step_observations``
     - ``int``
     - ``5``
     - Minimum current-step observations required before prior-step transfer
       weights apply.
   * - ``bo.transfer.weight_cap``
     - ``float``
     - ``0.35``
     - Maximum fraction in ``[0, 1)`` of total training weight contributed by
       transferred prior-step observations.
   * - ``bo.transfer.similarity_lengthscale``
     - ``float``
     - ``4.0``
     - Feature-space length scale gating prior rows by similarity to
       current-step observations.
   * - ``bo.transfer.min_similarity``
     - ``float``
     - ``0.05``
     - Minimum similarity score in ``[0, 1]`` for a prior row to receive
       non-zero transfer weight.
   * - ``bo.transfer.trust_patience``
     - ``int``
     - ``2``
     - Consecutive acquisition rounds with degraded transfer MAE before
       disabling transfer for the rest of the step.
   * - ``bo.transfer.mae_tolerance``
     - ``float``
     - ``0.05``
     - Maximum tolerated out-of-fold MAE increase (eV) over the baseline
       surrogate before a round counts against ``trust_patience``.
   * - ``bo.transfer.exploration_fraction``
     - ``float``
     - ``0.2``
     - Fraction in ``[0, 1]`` of each transfer-active batch reserved for random
       unexplored picks.
   * - ``bo.transfer.proximity_lengthscale``
     - ``float``
     - ``1.0``
     - Feature-space decay length for ``cumulative_refit`` proximity weighting.
   * - ``bo.transfer.proximity_floor``
     - ``float``
     - ``0.0``
     - Minimum sample weight in ``[0, 1]`` for prior rows after proximity decay.
   * - ``bo.transfer.prior_step_window``
     - ``int | None``
     - ``2``
     - Number of most recent prior saturation steps eligible for transfer
       (``None`` uses all prior steps).
   * - ``bo.transfer.recency_lengthscale``
     - ``float``
     - ``4.0``
     - Exponential decay length vs step age within ``prior_step_window``.

Saturation
~~~~~~~~~~

Used by :func:`~metalsurfer.run_saturation` and
:func:`~metalsurfer.run_saturation_bo`.

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``multi_molecule_saturation``
     - ``bool``
     - ``False``
     - Competitive adsorption: all loaded species compete each step and the
       lowest grand potential :math:`\Omega` wins.
   * - ``saturation_temperature``
     - ``float``
     - ``298.15``
     - Reservoir temperature (K) for
       :math:`\Omega = E_\mathrm{ads} - k_B T \ln(a_i p / p^\circ)` (distinct
       from ``boltzmann_temperature``; stored energies stay electronic).
   * - ``saturation_pressure``
     - ``float``
     - ``1.0``
     - Reservoir pressure (bar; :math:`p^\circ = 1` bar). Leave at ``1.0`` when
       activities already encode :math:`p_i / p^\circ`.
   * - ``saturation_activities``
     - ``tuple[float, ...] | None``
     - ``None``
     - Dimensionless positive activities parallel to the molecule list
       (``None`` sets all :math:`a_i = 1`).
   * - ``saturation_omega_shift``
     - ``float | tuple[float, ...] | None``
     - ``None``
     - Per-species ranking offset :math:`\delta` (eV) using
       :math:`\Omega' = \Omega - \delta` (scalar broadcasts or sequence per
       species; ``None`` / ``0`` leave ranking unchanged).
   * - ``saturation_save_all_placements``
     - ``bool``
     - ``True``
     - Persist every validated placement per step under
       ``step_{NNN}_placements/`` and ``saturation_placements_detailed.csv``
       (``False`` keeps only per-step winners).
   * - ``save_benchmark_dataset``
     - ``bool``
     - ``False``
     - Flatten all saturation-step placements into
       ``adsorption_energies_detailed.csv`` for ML / benchmark export.
   * - ``export_placement_provenance``
     - ``bool``
     - ``False``
     - Write extra ``initial_*`` pre-relax placement provenance and ``ctx_*``
       settings columns to detailed CSVs (default lean rows keep ML features,
       energies, and ``context_hash``).
   * - ``saturation_discard_topology_rearrangements``
     - ``bool``
     - ``True``
     - Discard saturation candidates whose full adsorbate pool fails a
       cross-adsorbate fragment-count check before advancing (also skipped when
       ``skip_topology_check=True``).
   * - ``saturation_max_steps``
     - ``int | None``
     - ``None``
     - Hard cap on saturation depth; ``None`` runs until empty commit,
       :math:`\Omega \ge 0`, or no valid placements remain.
   * - ``saturation_molecules_per_step``
     - ``int``
     - ``1``
     - Adsorbates placed per step (``1`` = sequential; ``> 1`` = joint exact
       *n*-tuplet packs relaxed together and ranked by
       :math:`\Omega_\mathrm{tuplet}`; joint BO is single-species only).

Reproducibility, strictness, and I/O
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 14 14 48

   * - Field
     - Type
     - Default
     - Description
   * - ``seed``
     - ``int``
     - ``42``
     - Master random seed for conformer generation, placement sampling, and BO
       stochastic choices.
   * - ``fail_on_missing_reference``
     - ``bool``
     - ``False``
     - Raise ``ValueError`` instead of skipping a molecule when an isolated
       reference energy is missing.
   * - ``fail_on_conformer_failure``
     - ``bool``
     - ``False``
     - Raise instead of skipping a molecule when conformer generation fails.
   * - ``debug_write_initial_placements``
     - ``bool``
     - ``False``
     - Write pre-relaxation placement XYZ files alongside optimized structures
       under ``xyz_structures/<molecule>_all/``.
   * - ``debug_write_sites``
     - ``bool``
     - ``False``
     - Write ``sites_plugin*.xyz`` and ``sites_final*.xyz`` overlays with
       ``Z=0`` markers under ``xyz_structures/``.
   * - ``write_vasp_inputs``
     - ``bool``
     - ``False``
     - Write POSCAR/INCAR/KPOINTS bundles and reference-slab POSCAR files (XYZ
       and CSV outputs are always written).
   * - ``vasp_encut``
     - ``int``
     - ``400``
     - VASP ``ENCUT`` (eV) when ``write_vasp_inputs=True``.
   * - ``vasp_ediff``
     - ``float``
     - ``1e-6``
     - VASP ``EDIFF`` (eV) when ``write_vasp_inputs=True``.
   * - ``vasp_ediffg``
     - ``float``
     - ``-0.02``
     - VASP ``EDIFFG`` (eV/Å) when ``write_vasp_inputs=True``.
   * - ``vasp_nsw``
     - ``int``
     - ``100``
     - VASP ``NSW`` ionic step limit when ``write_vasp_inputs=True``.
   * - ``vasp_kpoints``
     - ``tuple[int, int, int]``
     - ``(4, 4, 1)``
     - Monkhorst-Pack k-point grid written to ``KPOINTS`` when
       ``write_vasp_inputs=True``.

Helper functions
----------------

.. autofunction:: metalsurfer.config.resolved_bo_eval_budget

.. autofunction:: metalsurfer.config.bo_eval_schedule

.. autofunction:: metalsurfer.config.validate_site_generator_for_material

Nested BO types
---------------

.. py:class:: metalsurfer.BOConfig

   Bayesian placement-selection hyperparameters nested at
   ``AdsorptionConfig.bo``. See the *Bayesian Optimization* table above for all
   fields and defaults.

.. py:class:: metalsurfer.BOTransferConfig

   Saturation BO transfer-learning hyperparameters nested at
   ``AdsorptionConfig.bo.transfer``. See the *Bayesian Optimization Transfer*
   table above for all fields and defaults.

Site plugin identifiers
-----------------------

Canonical site-generator and side-policy identifiers shared across configuration
and placement live in ``metalsurfer.site_plugin_ids``:

- ``SITE_GENERATORS``: ``("rolling_probe", "voronoi", "topology")``
- ``SIDE_POLICY_OPTIONS``: ``("all", "positive", "negative")``
- ``PLUGIN_ALLOWED_MATERIALS``: mapping each generator ID to its supported
  ``material_type`` values.
