Relaxation, Validation, and Bayesian Search
===========================================

How Metalsurfer executes batched MLIP relaxations on GPU/CPU, validates
relaxed candidates, and runs Bayesian placement search with saturation
transfer. See :doc:`architecture` for overall flow and :doc:`configuration`
for tuning recipes.

TorchSim batched relaxation
---------------------------

All batched MLIP operations live in ``metalsurfer.optimization``. On CUDA,
``optimize_adsorbate_slab_batched``, ``optimize_isolated_molecules_batched``,
and ``relax_structures_batched`` delegate to TorchSim 0.8+'s native
``ts.optimize()`` (chunked ``BinningAutoBatcher`` initialization feeding an
``InFlightAutoBatcher`` hot-swap loop), while ``batch_static`` uses
``ts.static(..., autobatcher=BinningAutoBatcher)``. On CPU or single-system
batches, ``autobatcher=False`` runs directly while retiring converged systems
early.

``dispersion="d3"`` attaches TorchSim DFT-D3(BJ) via ``SumModel`` (95 Bohr
cutoff) for base ``omat`` (PBE) or ``uma-s-1p2p1-ft-r2scan``; it defaults to
off and is rejected on ``oc25`` (which already includes D3).

.. list-table:: Batching and GPU capacity mechanisms
   :header-rows: 1
   :widths: 42 58

   * - Mechanism
     - Role
   * - ``ts.optimize`` + ``InFlightAutoBatcher``
     - Chunked init + inflight wave packing with early eviction of converged or
       non-finite systems.
   * - ``estimate_parallel_relaxation_capacity``
     - One-time GPU memory probe returning parallel width and
       ``max_memory_scaler`` (with monotonic OOM backoff caps that persist
       across retries).
   * - ``(model_id, device, padding, mode, ...)`` scaler cache
     - Automatically reuses the probed scaler across BO rounds and growing
       saturation slabs without re-probing.
   * - ``resolve_workload_config`` / ``resolve_workload_from_geometry``
     - Autotunes ``num_placements`` and BO batch counts when left ``None`` and
       persists the probed ``autobatcher_max_memory_scaler``.
   * - ``relaxation_steps`` & ``ts_optimizer``
     - Total FIRE / LBFGS / BFGS step budget (default FIRE).

Leaving ``num_placements`` and BO batch fields as ``None`` is recommended: the
library sizes work to GPU memory and reuses the probed scaler across waves.
Large explicit ``num_placements`` values remain safe on small GPUs because only
the active inflight batch occupies CUDA memory.

PBC boundaries, charge/spin, and prep vs adsorption
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **PBC parity** — ``material_type`` on the substrate must match ASE PBC
  (``slab`` ``[T,T,F]``, ``nanoparticle`` ``[F,F,F]``, ``porous`` ``[T,T,T]``);
  mismatches raise immediately. At the UMA boundary, copies may be promoted to
  full periodic via ``calculator_pbc_for_atoms`` (slabs enforce perpendicular
  *c* ≥ 18 Å, :data:`~metalsurfer.MIN_CALCULATOR_CELL_C_ANG`), and stored
  ``ScreeningResult.atoms`` restore ``material_aware_pbc`` afterward so
  post-relax checks never invent vacuum wraps.
- **Charge and spin** — non-PBC nanoparticles propagate non-zero adsorbate
  ``charge`` and open-shell ``spin`` onto combined systems even when the bare
  cluster carries no charge/spin metadata; periodic substrates stay neutral.
- **Prep vs adsorption** — TorchSim-backed prep relaxations (``ionic_only`` on
  all materials, 3D ``cell_only``/``full`` via ``CellFilter.unit``, and batched
  multi-variant ``deposit_adatoms``) use ``ts.optimize()``; plain ASE
  calculators, custom non-``FixAtoms`` constraints, and 2D masked slab cell
  relaxations (``UnitCellFilter``) fall back to ASE. Adsorption freeze masks
  come solely from prep ``FixAtoms`` (in saturation, from the prepared covered
  slab unless ``base_slab_for_frozen`` overrides it).

Validation layers and convergence
---------------------------------

1. **Per-candidate** (``_evaluate_optimized_candidate``) — checks finite
   energy, ``min_interatomic_distance``, adsorbate force cap
   (``max_force_convergence``), desorption (``binding_distance_threshold``;
   skippable), and ``max_adsorption_energy``.
2. **Batch filtering** (``filter_results``) — checks decomposition against
   reference SMILES connectivity (disabled by ``skip_topology_check``),
   re-checks desorption, and deduplicates. Dedup unwraps the trailing adsorbate
   along an MST bonded MIC path, subtracts its centroid, and matches same-element
   atoms without rotation (monoatomic adsorbates compare per-element sorted
   nearest-substrate distances so distinct sites remain distinct). Equivalent
   binding poses collapse to the lowest energy within ``energy_dedup_threshold``.
3. **Saturation step checks** — ``_filter_adsorbate_unit_count`` verifies the
   expected connected adsorbate-fragment count (unless
   ``saturation_discard_topology_rearrangements=False`` or
   ``skip_topology_check=True``). Joint n-tuplet mode also runs per-unit
   ``check_decomposition`` in ``_joint_topology_check`` when topology checking
   is enabled.

``fmax`` is the optimizer stop tolerance and ``max_force_convergence`` is the
post-relax reject cap — raise both when accepting looser convergence. Batched
TorchSim runs judge free-atom (and optional cell) force convergence against
``fmax``, warn on unconverged finite structures, and stamp ``converged`` on
``atoms.info``, ``ScreeningResult``, and CSV exports. Stage-typed
``PlacementFailureEvent`` records (``placement_id``, ``stage``, ``reason``)
feed ``FailureSummary`` on campaign results and optional BO penalty labels
(``bo.include_failure_negatives``).

Bayesian screening and saturation transfer
------------------------------------------

``run_adsorption_bo`` / ``run_saturation_bo`` search the finite materialized
``PlacementSpec`` pool:

1. Draw the initial batch via ``bo.initial_sampling`` (default ``spread_xyz``)
   and extract 8-column geometry-aware features.
2. Fit a surrogate (``bo.surrogate``: ``gradient_boost`` default,
   ``random_forest``, ``extra_trees``, ``ridge``, ``gaussian_process``, or
   ``ensemble``). Every surrogate wraps inputs in ``_PoseMetricScaler``,
   embedding unit quaternions with the antipodal-invariant chordal map
   :math:`\tfrac{1}{2}\operatorname{vec}(R(q))` (aligned with OOF-calibrated
   residual 1-NN uncertainty for ``gradient_boost``/``ridge`` and ``spread``
   diversity); tree/HGB surrogates also apply small-sample leaf clamping early.
3. Score candidates with ``bo.acquisition`` (``ei`` default with
   ``bo.acquisition_xi=0.01``, ``lcb``, or ``pi``) for ``bo.total_batches``
   rounds. EI and PI evaluate continuously for all ``sigma > 0``, use the exact
   Dirac limit only at ``sigma == 0``, and fall back to ``-mu`` only when every
   candidate has ``sigma <= ACQUISITION_SIGMA_FLOOR``.

Decomposed or rearranged poses are fed back as penalty observations so invalid
structures never poison ``best_energy`` or ``BOStepMemory``. Once autotuned,
the total evaluation budget is
``bo.initial_random + bo.total_batches * bo.batch_size``. BO hyperparameters
live strictly under nested :class:`~metalsurfer.BOConfig` (``config.bo``) and
:class:`~metalsurfer.BOTransferConfig` (``config.bo.transfer``).

Saturation transfer and run-mode loop
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In sequential saturation (``workflow/saturation.py`` and
``workflow/joint_tuplet.py``), each step screens candidates, commits the best
``Ω < 0`` (or ``Ω_tuplet < 0``) structure, refreshes ``E_slab``, and repeats
until an empty commit, ``Ω ≥ 0``, no open sites, or ``saturation_max_steps``.

When BO is active, each step emits a ``BOStepMemory`` and records
``BOTransferInfo`` on ``SaturationStepResult.transfer`` (multi-molecule:
``transfer_by_molecule``). Subsequent steps receive prior memory via
``_bo_transfer_memory_in``:

- ``weighted`` *(default)* — windowed priors (``bo.transfer.prior_step_window``)
  with recency, occupancy, and similarity weights capped by
  ``bo.transfer.weight_cap``.
- ``cumulative_refit`` — merges all prior step memories.

OOF trust gating auto-disables transfer when it hurts surrogate fit.
``gaussian_process`` does not accept sample weights (omitting ``bo.transfer``
auto-disables transfer for standalone GP; inside ``ensemble``, GP is omitted
when transfer weights are active while OOF trust compares against the
deployable unweighted 4-member baseline). Multi-molecule saturation maintains
independent per-species memory chains without cross-species sharing.
